import math

from .artifacts import digest, file_hash, now, read_json, write_json


SCOPE = ('Focused 50-epoch, seed-0 exploratory comparison of chain-rule correction and radius; '
         'not an equal-budget independent radius search or multi-seed confirmation.')


def validate(config):
    expected = dict(epochs=50, batch_size=256, local_batch_size=32, learning_rate=0.1,
        momentum=0.9, weight_decay=0.0005, clip_norm=5.0, reference_radius=0.05,
        pilot_seed=0, validation_size=5000, split_seed=2026, diagnostic_every=10)
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError('Focused study differs from the prescribed 50-epoch configuration.')
    if config['radii'] != [0.05, 0.025, 0.01]:
        raise ValueError('Focused CR radii must be ordered as 0.05, 0.025, 0.01.')


def initial_jobs(config):
    return [('sam', config['reference_radius'], config['pilot_seed'])] + [
        ('cr', rho, config['pilot_seed']) for rho in config['radii']]


def completed(output, protocol, phase, job):
    from .study import run_id
    method, rho, seed = job
    name = run_id(phase, method, rho, seed)
    run = output / 'runs' / name
    if not (run / 'status.json').exists() or read_json(run / 'status.json')['status'] != 'complete':
        raise RuntimeError('Required training run is incomplete: ' + name)
    summary = read_json(run / 'summary.json')
    config = protocol['config']
    expected = dict(method=method, rho=rho, seed=seed, phase=phase,
        epochs=config['epochs'], step=((50000 - config['validation_size']) // config['batch_size']) * config['epochs'],
        smoke=False)
    if any(summary.get(key) != value for key, value in expected.items()):
        raise RuntimeError('Invalid focused training endpoint: ' + name)
    if read_json(run / 'manifest.json')['identity']['protocol_hash'] != digest(protocol):
        raise RuntimeError('Training run belongs to another protocol: ' + name)
    validation = summary['validation']
    if (validation['examples'] != config['validation_size'] or
            not all(math.isfinite(validation[key]) for key in ('error_pct', 'loss'))):
        raise RuntimeError('Invalid final validation measurements: ' + name)
    if 'test' in summary or not (run / 'checkpoint.msgpack').exists():
        raise RuntimeError('Expected validation-only training summary and retained checkpoint: ' + name)
    return name, summary


def freeze(output, protocol):
    config = protocol['config']
    inputs, candidates, initializations = {}, [], set()
    for job in initial_jobs(config):
        name, summary = completed(output, protocol, 'pilot', job)
        run = output / 'runs' / name
        inputs[name] = file_hash(run / 'summary.json')
        initializations.add(read_json(run / 'initialization.json')['params_sha256'])
        if summary['method'] == 'cr':
            candidates.append((summary['validation']['error_pct'], summary['validation']['loss'], summary['rho']))
    if len(initializations) != 1:
        raise RuntimeError('Focused runs do not have identical initial parameters.')
    rho = min(candidates)[2]
    result = dict(protocol_hash=digest(protocol), selected={'cr': rho},
        pilot_summary_hashes=inputs, frozen=now(), selection_rule=protocol['selection_rule'],
        grid_boundary={'cr': rho in (min(config['radii']), max(config['radii']))},
        matched_sam_radius=rho, reuse_reference=rho == config['reference_radius'], scope=SCOPE)
    path = output / 'selection.json'
    if path.exists():
        previous = read_json(path)
        if any(previous.get(key) != value for key, value in result.items() if key != 'frozen'):
            raise RuntimeError('Frozen focused selection changed; refusing to continue.')
        return previous
    write_json(path, result)
    return result


def matched_jobs(output, protocol):
    selection = freeze(output, protocol)
    if selection['reuse_reference']:
        return []
    return [('sam', selection['selected']['cr'], protocol['config']['pilot_seed'])]


def evaluation_jobs(output, protocol):
    if protocol.get('workflow') != 'focused' or not (output / 'selection.json').exists():
        raise RuntimeError('Focused test evaluation requires an already frozen selection.')
    matched = matched_jobs(output, protocol)
    plan = [('pilot', job) for job in initial_jobs(protocol['config'])] + [('matched', job) for job in matched]
    initializations = set()
    for phase, job in plan:
        name, _ = completed(output, protocol, phase, job)
        initializations.add(read_json(output / 'runs' / name / 'initialization.json')['params_sha256'])
    if len(initializations) != 1:
        raise RuntimeError('Matched run initialization differs from the pilot.')
    return plan


def read_test(output, protocol, run):
    path = run / 'test.json'
    if not path.exists():
        return None
    result = read_json(path)
    summary = read_json(run / 'summary.json')
    expected = dict(protocol_hash=digest(protocol), selection_hash=file_hash(output / 'selection.json'),
        summary_hash=file_hash(run / 'summary.json'), checkpoint_sha256=summary['checkpoint_sha256'])
    if any(result.get(key) != value for key, value in expected.items()):
        raise RuntimeError('Test evaluation provenance differs from the frozen study: ' + run.name)
    if (result['test']['examples'] != 10000 or
            not all(math.isfinite(result['test'][key]) for key in ('loss', 'error_pct', 'accuracy_pct'))):
        raise RuntimeError('Invalid test evaluation: ' + run.name)
    return result
