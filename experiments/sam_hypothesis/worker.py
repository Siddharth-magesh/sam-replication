import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import traceback

from .artifacts import (append_json, atomic_bytes, digest, file_hash, now, read_json,
                        read_rows, reconcile_steps, sources, write_json)
from .runtime import initialize, synchronize


class MemorySampler:
    def __init__(self, path):
        self.path = path
        self.stop = threading.Event()
        self.phase = 'initialization'
        self.peaks = {}
        for row in read_rows(path):
            value = row.get('process_memory_mib')
            if value is not None:
                self.peaks[row['phase']] = max(self.peaks.get(row['phase'], 0), value)
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                    '--format=csv,noheader,nounits'], text=True, timeout=5)
                values = [float(line.split(',')[1]) for line in raw.splitlines()
                          if line.split(',')[0].strip() == str(os.getpid())]
                value = sum(values) if values else None
                if value is not None:
                    self.peaks[self.phase] = max(self.peaks.get(self.phase, 0), value)
                append_json(self.path, dict(time=now(), phase=self.phase,
                                            process_memory_mib=value, pid=os.getpid()))
            except (ValueError, subprocess.SubprocessError, OSError) as error:
                append_json(self.path, dict(time=now(), phase=self.phase, unavailable=str(error)))
            self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=6)


def execute(args, run, sampler, stop_requested):
    study = Path(args.output)
    protocol = read_json(study / 'protocol.json')
    from .study import jobs, run_id, check_sources
    if (args.method, args.rho, args.seed) not in jobs(args.phase, protocol, study):
        raise RuntimeError('This run is not part of the saved study plan.')
    if args.run_id != run_id(args.phase, args.method, args.rho, args.seed):
        raise RuntimeError('Run directory does not match its configuration.')
    if protocol['smoke'] != (args.phase == 'smoke'):
        raise RuntimeError('Smoke and research runs must use separate study directories.')
    check_sources(study, protocol)
    if args.evaluate_only:
        from .focused import evaluation_jobs
        if (args.phase, (args.method, args.rho, args.seed)) not in evaluation_jobs(study, protocol):
            raise RuntimeError('Checkpoint is not in the frozen test evaluation plan.')
    environment = initialize()
    import flax
    from flax import serialization
    import jax
    import jax.numpy as jnp
    import numpy as np
    from sam.sam_jax.models import wide_resnet
    from .data import prepare, load_split, normalized, training_batches, evaluation_batches
    from .gradients import make_step, make_eval, finite
    from .diagnostics import diagnostic_suite, make_kernels

    config = protocol['config']
    environment_contract = {name: environment[name] for name in ('python', 'packages', 'cuda_packages', 'pip_freeze', 'env')}
    environment_path = study / 'environment_contract.json'
    if environment_path.exists():
        if read_json(environment_path) != environment_contract:
            raise RuntimeError('The study environment changed between runs; use the recorded environment or a new study.')
    else:
        write_json(environment_path, environment_contract)
    images, labels, split, data_info = prepare(study, args.data_dir, config, protocol['smoke'])
    if args.phase == 'confirm':
        selection = read_json(study / 'selection.json')
        if selection['protocol_hash'] != digest(protocol):
            raise RuntimeError('Frozen selection belongs to a different protocol.')
    identity = dict(protocol_hash=digest(protocol), split_sha256=data_info['split_sha256'],
                    packages=environment['packages'], python=environment['python'],
                    cuda_packages=environment['cuda_packages'],
                    pip_freeze=environment['pip_freeze'], method=args.method, rho=args.rho,
                    seed=args.seed, phase=args.phase, runtime=environment['env'])
    manifest = run / 'manifest.json'
    if manifest.exists():
        if read_json(manifest)['identity'] != identity:
            raise RuntimeError('Run identity differs; refusing to mix outputs or resume.')
        if not args.evaluate_only and read_json(run / 'status.json').get('status') == 'complete':
            print('Already complete:', run, flush=True)
            return
    else:
        write_json(manifest, dict(identity=identity, created=now()))
    if not args.evaluate_only:
        write_json(run / 'environment.json', environment)
    status_path = run / ('test-status.json' if args.evaluate_only else 'status.json')
    write_json(status_path, dict(status='running', time=now(), pid=os.getpid()))
    module = wide_resnet.WideResnet.partial(blocks_per_group=4, channel_multiplier=10, num_outputs=10)
    with flax.nn.stateful() as initial_state:
        with flax.nn.stochastic(jax.random.PRNGKey(0)):
            _, params = module.init_by_shape(jax.random.PRNGKey(args.seed),
                [((config['local_batch_size'], 32, 32, 3), jnp.float32)])
    model = flax.nn.Model(module, params)
    optimizer = flax.optim.Momentum(learning_rate=0.0, beta=config['momentum'], nesterov=True).create(model)
    groups = config['batch_size'] // config['local_batch_size']
    states = jax.tree_map(lambda x: jnp.stack([x] * groups), initial_state)
    initialization = dict(parameters=int(sum(x.size for x in jax.tree_leaves(params))),
        params_sha256=hashlib.sha256(serialization.to_bytes(params)).hexdigest(),
        architecture='authors WideResnet28x10', batchnorm='separate local states; retain first pass')
    if (run / 'initialization.json').exists() and read_json(run / 'initialization.json') != initialization:
        raise RuntimeError('Seeded initialization changed since this run was created.')
    if protocol.get('workflow') == 'focused':
        reference = study / 'runs' / run_id('pilot', 'sam', config['reference_radius'], config['pilot_seed']) / 'initialization.json'
        if reference.exists() and read_json(reference)['params_sha256'] != initialization['params_sha256']:
            raise RuntimeError('Focused configurations must use identical initial parameters.')
    if not args.evaluate_only:
        write_json(run / 'initialization.json', initialization)
    checkpoint = run / 'checkpoint.msgpack'
    progress = dict(epoch=0, batch=0, step=0, epochs=[], current=[],
                    training_seconds=0.0, compilation_seconds=0.0, evaluation_seconds=0.0,
                    diagnostic_seconds=0.0, checkpoint_seconds=0.0)
    if checkpoint.exists():
        restored = serialization.msgpack_restore(checkpoint.read_bytes())
        if restored['identity_hash'] != digest(identity):
            raise RuntimeError('Checkpoint identity mismatch.')
        optimizer = serialization.from_state_dict(optimizer, restored['optimizer'])
        states = serialization.from_state_dict(states, restored['states'])
        progress = json.loads(restored['progress'])
    if not args.evaluate_only:
        reconcile_steps(run / 'steps.jsonl', progress['step'])
        write_json(run / 'epochs.json', progress['epochs'])

    def save():
        start = time.perf_counter()
        synchronize((optimizer, states))
        content = dict(identity_hash=digest(identity), optimizer=serialization.to_state_dict(optimizer),
                       states=serialization.to_state_dict(states), progress=json.dumps(progress, allow_nan=False))
        atomic_bytes(checkpoint, serialization.msgpack_serialize(content))
        elapsed = time.perf_counter() - start
        progress['checkpoint_seconds'] += elapsed
        append_json(run / 'checkpoint_timing.jsonl', dict(time=now(), step=progress['step'], seconds=elapsed))

    evaluate = make_eval(module)

    def evaluation(xs, ys, indices):
        totals = dict(loss_sum=0.0, errors=0.0, count=0.0)
        mean_state = jax.tree_map(lambda x: jnp.mean(x, axis=0), states)
        for bx, by, mask in evaluation_batches(xs, ys, indices, split, config['eval_batch_size']):
            if stop_requested.is_set():
                raise InterruptedError('Evaluation interrupted; resume with the same study command.')
            values = synchronize(evaluate(optimizer.target.params, mean_state, bx, by, mask))
            for name in totals:
                totals[name] += float(values[name])
        if not all(math.isfinite(v) for v in totals.values()) or totals['count'] != len(indices):
            raise FloatingPointError('Invalid evaluation totals or sample count.')
        error = 100 * totals['errors'] / totals['count']
        return dict(loss=totals['loss_sum'] / totals['count'], error_pct=error,
                    accuracy_pct=100 - error, examples=int(totals['count']))

    steps_per_epoch = len(split['train']) // config['batch_size']
    if (int(optimizer.state.step) != progress['step'] or
            progress['step'] != progress['epoch'] * steps_per_epoch + progress['batch']):
        raise RuntimeError('Checkpoint optimizer step and data cursor disagree.')
    if not bool(synchronize(finite((optimizer, states)))):
        raise FloatingPointError('Checkpoint contains non-finite state.')
    total_steps = steps_per_epoch * config['epochs']
    if args.evaluate_only:
        if progress['epoch'] != config['epochs'] or progress['step'] != total_steps or progress['batch'] != 0:
            raise RuntimeError('Test evaluation requires the final full-horizon checkpoint.')
        summary = read_json(run / 'summary.json')
        checkpoint_hash = file_hash(checkpoint)
        if checkpoint_hash != summary['checkpoint_sha256']:
            raise RuntimeError('Final checkpoint differs from the frozen training summary.')
        sampler.phase = 'test_evaluation'
        started = time.perf_counter()
        test_images, test_labels = load_split(args.data_dir, 'test')
        metrics = evaluation(test_images, test_labels, np.arange(len(test_labels)))
        write_json(run / 'test.json', dict(protocol_hash=digest(protocol),
            selection_hash=file_hash(study / 'selection.json'), summary_hash=file_hash(run / 'summary.json'),
            checkpoint_sha256=checkpoint_hash, test=metrics,
            test_evaluation_seconds=time.perf_counter() - started, evaluated=now(),
            sampled_process_peak_memory_mib=dict(sampler.peaks)))
        write_json(status_path, dict(status='complete', time=now(), step=progress['step']))
        print(json.dumps(dict(run=args.run_id, test=metrics)), flush=True)
        return
    step_fn = make_step(module, config, args.method)
    diagnostic_kernels = make_kernels(module, config)
    first_call = True
    trained_in_process = False
    run_started = time.perf_counter()
    try:
        while progress['epoch'] < config['epochs']:
            epoch = progress['epoch']
            epoch_started = time.perf_counter()
            for batch_index, (bx, by) in enumerate(training_batches(
                    images, labels, split, config, args.seed, epoch, progress['batch']), progress['batch']):
                if stop_requested.is_set():
                    save()
                    write_json(run / 'status.json', dict(status='interrupted', time=now(), step=progress['step']))
                    return
                step = progress['step']
                lr = config['learning_rate'] * 0.5 * (1 + math.cos(math.pi * step / total_steps))
                key = jax.random.fold_in(jax.random.PRNGKey(args.seed), step)
                sampler.phase = 'compile_first_step' if first_call else 'train'
                started = time.perf_counter()
                candidate_opt, candidate_states, metrics = synchronize(step_fn(
                    optimizer, states, bx, by, key, np.float32(args.rho), np.float32(lr)))
                seconds = time.perf_counter() - started
                metrics = {name: float(value) for name, value in metrics.items()}
                if metrics['finite'] != 1.0 or not all(math.isfinite(x) for x in metrics.values()):
                    write_json(run / 'numerical_failure.json', dict(step=step, epoch=epoch, time=now()))
                    raise FloatingPointError('Non-finite gradient, loss, state, or optimizer; last good checkpoint retained.')
                optimizer, states = candidate_opt, candidate_states
                trained_in_process = True
                metrics.update(step=step + 1, epoch=epoch + 1, batch=batch_index,
                               step_seconds=seconds, compilation_included=first_call)
                cost_key = 'compilation_seconds' if first_call else 'training_seconds'
                progress[cost_key] += seconds
                first_call = False
                progress['step'], progress['batch'] = step + 1, batch_index + 1
                progress['current'].append(metrics)
                append_json(run / 'steps.jsonl', metrics)
                if progress['step'] % config['checkpoint_every_steps'] == 0:
                    sampler.phase = 'checkpoint'
                    save()
                if progress['step'] % 10 == 0:
                    print(json.dumps(dict(epoch=epoch + 1, step=progress['step'],
                        loss=metrics['base_data_loss'], step_seconds=seconds)), flush=True)
            sampler.phase = 'evaluation'
            if stop_requested.is_set():
                save()
                write_json(run / 'status.json', dict(status='interrupted', time=now(), step=progress['step']))
                return
            started = time.perf_counter()
            train_eval = evaluation(images, labels, split['train'])
            validation = evaluation(images, labels, split['validation'])
            elapsed_eval = time.perf_counter() - started
            progress['evaluation_seconds'] += elapsed_eval
            records = progress['current']
            steady = [r['step_seconds'] for r in records if not r['compilation_included']]
            record = dict(epoch=epoch + 1, step=progress['step'], train_eval=train_eval,
                validation=validation, validation_loss_gap=validation['loss'] - train_eval['loss'],
                clipping_fraction=float(np.mean([r['clipped'] for r in records])),
                actual_step_norm_mean=float(np.mean([r['actual_step_norm'] for r in records])),
                train_augmented_base_loss=float(np.mean([r['base_data_loss'] for r in records])),
                train_augmented_probe_loss=float(np.mean([r['probe_data_loss'] for r in records])),
                training_step_seconds=sum(r['step_seconds'] for r in records),
                steady_step_seconds_mean=float(np.mean(steady)) if steady else None,
                evaluation_seconds=elapsed_eval)
            if epoch == 0 or (epoch + 1) % config['diagnostic_every'] == 0 or epoch + 1 == config['epochs']:
                if trained_in_process:
                    save()
                    print('Checkpoint boundary: restarting before diagnostics to release training GPU memory.', flush=True)
                    return 75
                sampler.phase = 'diagnostics'
                selected = split['diagnostic']
                diagnostics = diagnostic_suite(module, optimizer, states,
                    normalized(images[selected], split['mean'], split['std']), labels[selected],
                    config, args.seed, epoch + 1, args.rho, diagnostic_kernels)
                write_json(run / ('diagnostics-%03d.json' % (epoch + 1)), diagnostics)
                progress['diagnostic_seconds'] += diagnostics['elapsed_seconds']
            record['current_attempt_epoch_seconds_before_checkpoint'] = time.perf_counter() - epoch_started
            progress['epochs'].append(record)
            progress.update(epoch=epoch + 1, batch=0, current=[])
            sampler.phase = 'checkpoint'
            save()
            write_json(run / 'epochs.json', progress['epochs'])
            print(json.dumps(record), flush=True)
            if not trained_in_process:
                print('Checkpoint boundary: restarting after diagnostics to release diagnostic GPU memory.', flush=True)
                return 75
        final = progress['epochs'][-1]
        summary = dict(method=args.method, rho=args.rho, seed=args.seed, phase=args.phase,
            epochs=config['epochs'], step=progress['step'], smoke=protocol['smoke'],
            train_eval=final['train_eval'], validation=final['validation'],
            costs={k: progress[k] for k in progress if k.endswith('_seconds')},
            sampled_process_peak_memory_mib=dict(sampler.peaks),
            memory_sampling_interval_seconds=1, checkpoint_sha256=file_hash(checkpoint))
        if args.phase == 'confirm':
            sampler.phase = 'test_evaluation'
            test_started = time.perf_counter()
            test_images, test_labels = load_split(args.data_dir, 'test')
            summary['test'] = evaluation(test_images, test_labels, np.arange(len(test_labels)))
            summary['costs']['test_evaluation_seconds'] = time.perf_counter() - test_started
        summary['current_attempt_wall_seconds'] = time.perf_counter() - run_started
        summary['costs']['checkpoint_seconds'] = sum(r['seconds'] for r in read_rows(run / 'checkpoint_timing.jsonl'))
        write_json(run / 'summary.json', summary)
        write_json(run / 'status.json', dict(status='complete', time=now(), step=progress['step']))
    except BaseException:
        # Save only the last accepted finite optimizer state.
        save()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--phase', choices=['pilot', 'confirm', 'smoke', 'matched'], required=True)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--method', choices=['sam', 'cr'], required=True)
    parser.add_argument('--rho', type=float, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    run = Path(args.output) / 'runs' / args.run_id
    run.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        with MemorySampler(run / ('test-gpu_memory.jsonl' if args.evaluate_only else 'gpu_memory.jsonl')) as sampler:
            result = execute(args, run, sampler, stop)
    except BaseException as error:
        write_json(run / ('test-status.json' if args.evaluate_only else 'status.json'), dict(status='failed', time=now(), error=str(error),
                                           traceback=traceback.format_exc()))
        raise
    if stop.is_set():
        raise SystemExit(130)
    if result == 75:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
