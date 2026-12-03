import argparse
import io
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import zipfile

from .artifacts import (ROOT, append_json, atomic_bytes, bundle, digest, file_hash, git_info, now, read_json,
                        snapshot, sources, study_lock, write_json)


def validate(config):
    required = set(read_json(Path(__file__).with_name('config.json')))
    if set(config) != required:
        raise ValueError('Configuration keys differ: ' + str(set(config) ^ required))
    positive_ints = ('epochs', 'batch_size', 'local_batch_size', 'validation_size',
        'diagnostic_every', 'diagnostic_size', 'sharpness_steps', 'sharpness_restarts',
        'checkpoint_every_steps', 'eval_batch_size', 'smoke_train_size', 'smoke_eval_size')
    for name in positive_ints:
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(name + ' must be a positive integer.')
    if config['batch_size'] != 256 or config['local_batch_size'] != 32:
        raise ValueError('This protocol requires eight logical groups of 32.')
    if config['diagnostic_size'] != config['batch_size']:
        raise ValueError('Paired diagnostics require one complete global batch.')
    if not 0 < config['validation_size'] < 50000 or config['validation_size'] % 10:
        raise ValueError('Validation size must be a multiple of ten below 50,000.')
    if not 0 <= config['momentum'] < 1 or not 0 <= config['weight_decay']:
        raise ValueError('Invalid momentum or weight decay.')
    for name in ('learning_rate', 'clip_norm', 'diagnostic_tau', 'sharpness_radius',
                 'budget_hours', 'derivative_tolerance'):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError('Invalid ' + name)
    for name in ('radii', 'diagnostic_radii'):
        values = config[name]
        if not values or len(set(values)) != len(values) or any(not math.isfinite(r) or r <= 0 for r in values):
            raise ValueError('Invalid ' + name)
    if config['reference_radius'] not in config['radii']:
        raise ValueError('Reference radius must be included in the pilot grid.')
    seeds = config['confirm_seeds']
    if not 3 <= len(seeds) <= 5 or len(set(seeds)) != len(seeds) or config['pilot_seed'] in seeds:
        raise ValueError('Use 3-5 distinct fresh confirmatory seeds.')
    if any(type(s) is not int or not 0 <= s < 2 ** 31 for s in seeds + [config['pilot_seed'], config['split_seed']]):
        raise ValueError('Seeds must be nonnegative 31-bit integers.')
    if type(config['lanczos_steps']) is not int or not 0 <= config['lanczos_steps'] <= 30:
        raise ValueError('Lanczos steps must be between 0 and 30.')
    if not config['batch_size'] <= config['smoke_train_size'] <= 50000 - config['validation_size']:
        raise ValueError('Invalid smoke subset size.')
    if config['smoke_eval_size'] > config['validation_size']:
        raise ValueError('Smoke evaluation exceeds validation split.')


def run_id(phase, method, rho, seed):
    return '%s_%s_rho-%s_seed-%d' % (phase, method, format(rho, '.8g'), seed)


def check_sources(output, protocol, accept_repair=False):
    current = sources()
    if current == protocol['sources']:
        return
    path = output / 'operational-repair.json'
    if path.exists():
        repair = read_json(path)
        if repair['protocol_hash'] == digest(protocol) and repair['sources'] == current:
            if file_hash(output / 'operational-repair-source.zip') != repair['snapshot_sha256']:
                raise RuntimeError('Operational repair source archive changed.')
            return
        raise RuntimeError('Source differs from the recorded operational repair.')
    changed = {p for p in set(current) | set(protocol['sources']) if current.get(p) != protocol['sources'].get(p)}
    allowed = {'experiments/sam_hypothesis/study.py', 'experiments/sam_hypothesis/worker.py'}
    if not accept_repair or not changed <= allowed or protocol['git']['revision'] != '769f720c9c7a0a78abef24fd2b98d17e32d02258':
        raise RuntimeError('Code changed; use a fresh study or the explicit reviewed operational repair.')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for relative in current:
            archive.write(str(ROOT / relative), relative)
    archive_path = output / 'operational-repair-source.zip'
    atomic_bytes(archive_path, buffer.getvalue())
    write_json(path, dict(protocol_hash=digest(protocol), sources=current, git=git_info(), time=now(),
        changed_files=sorted(changed), snapshot_sha256=file_hash(archive_path),
        reason='Isolate training and unchanged diagnostics in fresh processes at durable checkpoint boundaries; '
               'retain original protocol, checkpoint identities, source archive and deadline.'))


def initialize_study(args):
    config = read_json(args.config)
    focused = args.phase == 'focused'
    if args.epochs is not None:
        if args.phase != 'smoke':
            raise ValueError('--epochs is a smoke override only; edit the frozen config for a new study.')
        if args.epochs not in (1, 2):
            raise ValueError('Use one or two smoke epochs.')
        config['epochs'] = args.epochs
    if args.phase == 'smoke':
        config['epochs'] = args.epochs or 1
        config['diagnostic_every'] = 1
        config['sharpness_steps'] = 2
        config['lanczos_steps'] = 3
        config['diagnostic_radii'] = [0.005, 0.01, 0.05]
    validate(config)
    if focused:
        from .focused import validate as validate_focused
        validate_focused(config)
    output = Path(args.output)
    path = output / 'protocol.json'
    current_sources = sources()
    if path.exists():
        protocol = read_json(path)
        check_sources(output, protocol, args.accept_operational_repair)
        if focused != (protocol.get('workflow') == 'focused'):
            raise RuntimeError('Study workflow differs; use its original command or a fresh output directory.')
        if args.phase in ('all', 'pilot', 'smoke', 'focused') and (config != protocol['config'] or
                                               protocol['smoke'] != (args.phase == 'smoke')):
            raise RuntimeError('Configuration changed; use a new study directory.')
        return protocol
    if args.phase not in ('all', 'pilot', 'smoke', 'focused'):
        raise RuntimeError('Start the pilot before freezing or confirming.')
    if output.exists() and any(p.name != '.study.lock' for p in output.iterdir()):
        raise RuntimeError('Output contains files without a protocol; choose a fresh study directory.')
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(schema_version=2, created=now(), config=config, sources=current_sources,
        deadline_unix=time.time() + 3600 * config['budget_hours'],
        scope='Short-horizon radius calibration; not a converged generalization replication.',
        smoke=args.phase == 'smoke', selection_rule=['final validation error', 'final validation loss', 'smaller rho'],
        incomplete_batch='drop training remainder, mask evaluation padding',
        numerical_failure='stop study; no exclusion or automatic fallback', git=git_info())
    if focused:
        from .focused import SCOPE
        protocol.update(schema_version=3, workflow='focused', scope=SCOPE,
                        test_policy='Evaluate all final checkpoints only after CR selection and matched SAM training.')
    if args.deadline_from:
        previous = read_json(Path(args.deadline_from) / 'protocol.json')
        protocol['deadline_unix'] = min(protocol['deadline_unix'], previous['deadline_unix'])
        protocol['budget_predecessor'] = str(Path(args.deadline_from).resolve())
        if protocol['deadline_unix'] <= time.time():
            raise RuntimeError('The inherited study deadline has already expired.')
    snapshot(output, current_sources)
    write_json(path, protocol)
    return protocol


def freeze(output, protocol):
    if protocol['smoke']:
        raise RuntimeError('Smoke runs cannot select research radii or unlock the test set.')
    config = protocol['config']
    selected, inputs = {}, {}
    for method in ('sam', 'cr'):
        candidates = []
        for rho in config['radii']:
            name = run_id('pilot', method, rho, config['pilot_seed'])
            run = output / 'runs' / name
            if not (run / 'status.json').exists() or read_json(run / 'status.json')['status'] != 'complete':
                raise RuntimeError('Cannot freeze an incomplete grid: ' + name)
            summary = read_json(run / 'summary.json')
            if summary['epochs'] != config['epochs'] or summary['smoke']:
                raise RuntimeError('Invalid pilot endpoint: ' + name)
            inputs[name] = file_hash(run / 'summary.json')
            candidates.append((summary['validation']['error_pct'], summary['validation']['loss'], rho))
        selected[method] = min(candidates)[2]
    result = dict(protocol_hash=digest(protocol), selected=selected, pilot_summary_hashes=inputs,
                  confirm_seeds=config['confirm_seeds'], frozen=now(),
                  grid_boundary={m: r in (min(config['radii']), max(config['radii'])) for m, r in selected.items()})
    path = output / 'selection.json'
    if path.exists():
        previous = read_json(path)
        for key in ('protocol_hash', 'selected', 'pilot_summary_hashes', 'confirm_seeds'):
            if previous[key] != result[key]:
                raise RuntimeError('Frozen selection would change. Create a new study.')
        return previous
    write_json(path, result)
    return result


def jobs(phase, protocol, output):
    config = protocol['config']
    if protocol.get('workflow') == 'focused':
        from .focused import initial_jobs, matched_jobs
        if phase == 'pilot':
            return initial_jobs(config)
        if phase == 'matched':
            return matched_jobs(output, protocol)
        raise ValueError('Unsupported phase for the focused study: ' + phase)
    if phase in ('pilot', 'smoke'):
        order = [config['reference_radius']] + [r for r in config['radii'] if r != config['reference_radius']]
        return [(method, rho, config['pilot_seed']) for rho in order for method in ('sam', 'cr')]
    selection = read_json(output / 'selection.json')
    if protocol['smoke'] or selection['protocol_hash'] != digest(protocol):
        raise RuntimeError('A matching, frozen research pilot is required for confirmation.')
    for name, expected in selection['pilot_summary_hashes'].items():
        if file_hash(output / 'runs' / name / 'summary.json') != expected:
            raise RuntimeError('Pilot results changed after selection was frozen.')
    return [(method, rho, seed) for seed in config['confirm_seeds'] for method in ('sam', 'cr')
            for rho in sorted(set([config['reference_radius'], selection['selected'][method]]))]


def launch(args, protocol, evaluate_only=False):
    output = Path(args.output)
    plan = [(args.phase, job) for job in jobs(args.phase, protocol, output)] if not evaluate_only else None
    if evaluate_only:
        from .focused import evaluation_jobs, read_test
        plan = evaluation_jobs(output, protocol)
    for phase, (method, rho, seed) in plan:
        name = run_id(phase, method, rho, seed)
        run = output / 'runs' / name
        run.mkdir(parents=True, exist_ok=True)
        if evaluate_only and read_test(output, protocol, run) is not None:
            print('Skipping complete test evaluation:', name, flush=True)
            continue
        if not evaluate_only and (run / 'status.json').exists() and read_json(run / 'status.json')['status'] == 'complete':
            if protocol.get('workflow') == 'focused':
                from .focused import completed
                completed(output, protocol, phase, (method, rho, seed))
            print('Skipping complete run:', name, flush=True)
            continue
        while True:
            remaining = protocol['deadline_unix'] - time.time()
            if remaining <= 0:
                raise RuntimeError('Study wall-clock budget exhausted; completed results are retained.')
            command = [sys.executable, '-u', '-m', 'experiments.sam_hypothesis.worker',
                '--output', str(output), '--data-dir', args.data_dir, '--run-id', name,
                '--phase', phase, '--method', method, '--rho', str(rho), '--seed', str(seed)]
            if evaluate_only:
                command.append('--evaluate-only')
            operation = 'test' if evaluate_only else 'train'
            status_path = run / ('test-status.json' if evaluate_only else 'status.json')
            append_json(output / 'events.jsonl', dict(time=now(), event='launch', run=name, operation=operation, command=command))
            print('Starting: %s (%.2f hours until study deadline)' % (name, remaining / 3600), flush=True)
            started = time.perf_counter()
            with (run / ('test-console.log' if evaluate_only else 'console.log')).open('a', encoding='utf-8') as log:
                process = subprocess.Popen(command, cwd=str(ROOT), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
                def terminate_group(sig):
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, sig)
                        except ProcessLookupError:
                            pass
                timers = [threading.Timer(remaining, terminate_group, (signal.SIGTERM,)),
                          threading.Timer(remaining + 120, terminate_group, (signal.SIGKILL,))]
                for timer in timers:
                    timer.daemon = True
                    timer.start()
                def stop(signum, frame):
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
                finally:
                    for timer in timers:
                        timer.cancel()
                    if process.poll() is None:
                        terminate_group(signal.SIGTERM)
                        try:
                            process.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            terminate_group(signal.SIGKILL)
                            process.wait()
                    for sig, handler in old.items():
                        signal.signal(sig, handler)
            append_json(output / 'events.jsonl', dict(time=now(), event='exit', run=name, returncode=code,
                                                    operation=operation, attempt_wall_seconds=time.perf_counter() - started))
            if code == 75:
                if not (run / 'checkpoint.msgpack').exists():
                    raise RuntimeError('Boundary restart has no durable checkpoint.')
                append_json(output / 'events.jsonl', dict(time=now(), event='checkpoint_restart', run=name))
                continue
            if code:
                if not status_path.exists() or read_json(status_path)['status'] == 'running':
                    write_json(status_path, dict(status='failed', returncode=code, time=now()))
                raise RuntimeError('Run failed or interrupted: %s. Same command resumes saved progress.' % name)
            if not status_path.exists() or read_json(status_path)['status'] != 'complete':
                raise RuntimeError('Worker exited without completing %s: %s' % (operation, name))
            from .report import create_report
            create_report(output)
            print('Updated bundle:', bundle(output), flush=True)
            break


def main():
    parser = argparse.ArgumentParser(description='Controlled legacy-JAX SAM radius experiment.')
    parser.add_argument('phase', choices=['all', 'pilot', 'freeze', 'confirm', 'smoke', 'focused', 'report', 'bundle'])
    parser.add_argument('--output')
    parser.add_argument('--data-dir', default=os.environ.get('TFDS_DATA_DIR', 'data/tensorflow_datasets'))
    parser.add_argument('--config')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--deadline-from', help='Inherit an earlier study deadline for a repair restart.')
    parser.add_argument('--include-checkpoints', action='store_true')
    parser.add_argument('--accept-operational-repair', action='store_true',
                        help='Record the reviewed process-isolation repair for the existing focused study.')
    args = parser.parse_args()
    args.config = args.config or str(Path(__file__).with_name('focused50.json' if args.phase == 'focused' else 'config.json'))
    args.output = args.output or ('results/hypothesis-focused50-seed0' if args.phase == 'focused' else 'results/hypothesis')
    args.output = str(Path(args.output).resolve())
    args.data_dir = str(Path(args.data_dir).resolve())
    output = Path(args.output)
    with study_lock(output):
        if args.phase == 'bundle':
            print(bundle(output, args.include_checkpoints))
            return
        from .report import create_report
        if args.phase == 'report':
            create_report(output)
            print(bundle(output))
            return
        protocol = initialize_study(args)
        try:
            if args.phase == 'focused':
                from .focused import freeze as freeze_focused
                args.phase = 'pilot'
                launch(args, protocol)
                print(freeze_focused(output, protocol), flush=True)
                args.phase = 'matched'
                launch(args, protocol)
                launch(args, protocol, evaluate_only=True)
            elif args.phase == 'all':
                args.phase = 'pilot'
                launch(args, protocol)
                print(freeze(output, protocol), flush=True)
                args.phase = 'confirm'
                launch(args, protocol)
            elif args.phase == 'freeze':
                print(freeze(output, protocol))
            else:
                launch(args, protocol)
        finally:
            create_report(output)
            print('Download bundle:', bundle(output), flush=True)


if __name__ == '__main__':
    main()
