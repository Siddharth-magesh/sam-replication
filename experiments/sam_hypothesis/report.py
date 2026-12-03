from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from .artifacts import read_json, read_rows, write_csv, write_json


def flatten(value, prefix=''):
    result = {}
    for key, item in value.items():
        name = prefix + key
        if isinstance(item, dict):
            result.update(flatten(item, name + '_'))
        elif not isinstance(item, list):
            result[name] = item
    return result


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(str(directory / (name + '.png')), dpi=160)
    fig.savefig(str(directory / (name + '.pdf')))
    plt.close(fig)


def statistics(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    sd = float(values.std(ddof=1)) if n > 1 else None
    se = sd / np.sqrt(n) if n > 1 else None
    mean = float(values.mean())
    radius = float(t.ppf(.975, n - 1) * se) if n > 1 else None
    return dict(n=n, mean=mean, sd=sd, se=se,
                ci95_low=mean - radius if radius is not None else None,
                ci95_high=mean + radius if radius is not None else None)


def paired_analysis(output, summaries, protocol):
    if not (output / 'selection.json').exists():
        return {}
    selected = read_json(output / 'selection.json')['selected']
    config = protocol['config']
    if protocol.get('workflow') == 'focused':
        lookup = {(s['method'], s['rho']): s for s in summaries}
        rows = []
        for comparison, rho in (('shared_radius', config['reference_radius']), ('cr_selected_radius', selected['cr'])):
            sam, cr = lookup.get(('sam', rho)), lookup.get(('cr', rho))
            if sam is None or cr is None:
                continue
            row = dict(comparison=comparison, rho=rho, seed=config['pilot_seed'])
            for split in ('validation', 'test'):
                if split in sam and split in cr:
                    row.update({split + '_sam_error_pct': sam[split]['error_pct'],
                        split + '_cr_error_pct': cr[split]['error_pct'],
                        split + '_cr_minus_sam_pp': cr[split]['error_pct'] - sam[split]['error_pct']})
            rows.append(row)
        write_csv(output / 'report' / 'exploratory_comparisons.csv', rows)
        write_json(output / 'report' / 'exploratory_comparisons.json', dict(comparisons=rows,
            scope=protocol['scope'], note='Single seed; no confidence interval. SAM is matched to the CR-selected radius, '
                'not independently tuned. Equal selected/reference radii reuse the same runs.'))
        return {}
    lookup = {(s['method'], s['rho'], s['seed']): s for s in summaries
              if s['phase'] == 'confirm' and 'test' in s}
    rows, contrasts = [], {}
    for seed in config['confirm_seeds']:
        row = dict(seed=seed)
        for method in ('sam', 'cr'):
            for comparison, rho in (('shared', config['reference_radius']), ('selected', selected[method])):
                summary = lookup.get((method, rho, seed))
                if summary:
                    row[method + '_' + comparison] = summary['test']['error_pct']
        for comparison in ('shared', 'selected'):
            if all(m + '_' + comparison in row for m in ('sam', 'cr')):
                row['delta_' + comparison] = row['cr_' + comparison] - row['sam_' + comparison]
        if 'delta_shared' in row and 'delta_selected' in row:
            row['gap_reduction'] = row['delta_shared'] - row['delta_selected']
        rows.append(row)
    complete = all('gap_reduction' in row for row in rows)
    if complete:
        for key in ('delta_shared', 'delta_selected', 'gap_reduction',
                    'sam_shared', 'sam_selected', 'cr_shared', 'cr_selected'):
            contrasts[key] = statistics([row[key] for row in rows])
    write_csv(output / 'report' / 'paired_seeds.csv', rows)
    result = dict(complete=complete, expected_seeds=config['confirm_seeds'], contrasts=contrasts,
                  units='percentage points', interval='paired Student-t, limited seed count',
                  note='No equivalence claim; no aggregate inference until all prespecified seeds complete.')
    write_json(output / 'report' / 'paired_statistics.json', result)
    return result


def create_report(output):
    output = Path(output)
    protocol = read_json(output / 'protocol.json') if (output / 'protocol.json').exists() else None
    directory = output / 'report'
    directory.mkdir(exist_ok=True)
    summaries, grid, curves, local, geometry, aggregate, statuses, ritz = [], [], [], [], [], [], [], []
    for run in sorted((output / 'runs').glob('*')):
        if not run.is_dir():
            continue
        identity = read_json(run / 'manifest.json')['identity'] if (run / 'manifest.json').exists() else {}
        metadata = {key: identity.get(key) for key in ('method', 'rho', 'seed', 'phase')}
        metadata['run'] = run.name
        status = read_json(run / 'status.json') if (run / 'status.json').exists() else {'status': 'not_started'}
        status_row = dict(metadata, **flatten(status))
        if (run / 'test-status.json').exists():
            status_row.update(flatten(read_json(run / 'test-status.json'), 'test_'))
        statuses.append(status_row)
        rows = read_rows(run / 'steps.jsonl')
        write_csv(run / 'steps.csv', rows)
        epochs = read_json(run / 'epochs.json') if (run / 'epochs.json').exists() else []
        last_epoch = max([e['epoch'] for e in epochs], default=0)
        for record in epochs:
            curves.append(dict(metadata, **flatten(record)))
        for file in sorted(run.glob('diagnostics-*.json')):
            record = read_json(file)
            if record['geometry']['epoch'] > last_epoch:
                continue
            for row in record['local']:
                local.append(dict(metadata, training_rho=metadata['rho'], **{k: v for k, v in row.items() if k != 'seed'}))
            geometry.append(dict(metadata, **flatten(record['geometry'])))
            aggregate.append(dict(metadata, **record['aggregate']))
            for index, value in enumerate(record['geometry'].get('hessian_ritz_values', [])):
                ritz.append(dict(metadata, epoch=record['geometry']['epoch'], index=index, eigenvalue=value))
        if status['status'] == 'complete' and (run / 'summary.json').exists():
            summary = read_json(run / 'summary.json')
            if protocol and protocol.get('workflow') == 'focused':
                from .focused import read_test
                test = read_test(output, protocol, run)
                if test is not None:
                    summary['test'] = test['test']
                    summary['costs']['test_evaluation_seconds'] = test['test_evaluation_seconds']
            summaries.append(summary)
            grid.append(dict(run=run.name, **flatten(summary)))
    for name, rows in (('runs', grid), ('status', statuses), ('epochs', curves),
                       ('local_diagnostics', local), ('geometry', geometry), ('aggregate_diagnostics', aggregate),
                       ('hessian_ritz_values', ritz)):
        write_csv(directory / (name + '.csv'), rows)
    if not (output / 'protocol.json').exists():
        return
    write_json(directory / 'interpretation.json', dict(
        scope=protocol.get('scope', 'Original protocol'), epochs=protocol['config']['epochs'],
        note=('Exploratory seed-0 CR radius selection; matched SAM is not an independent radius search. '
              'Report boundary selections and do not infer multi-seed significance.'
              if protocol.get('workflow') == 'focused' else
              'Radius selection and paired contrasts apply only to this training horizon. '
              'Incomplete seeds, boundary selections, and wide intervals must be reported.')))
    paired = paired_analysis(output, summaries, protocol)
    if paired.get('complete'):
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = ['delta_shared', 'delta_selected', 'gap_reduction']
        means = [paired['contrasts'][k]['mean'] for k in labels]
        errors = [paired['contrasts'][k]['ci95_high'] - paired['contrasts'][k]['mean'] for k in labels]
        ax.errorbar(range(3), means, yerr=errors, fmt='o', capsize=5)
        ax.axhline(0, color='gray', linewidth=1)
        ax.set(xticks=range(3), xticklabels=['Shared gap', 'Selected gap', 'Gap reduction'],
               ylabel='Percentage points (paired 95% t interval)')
        save(fig, directory, 'paired_comparison')
    write_json(directory / 'costs.json', dict(
        completed_training_core_seconds=sum(s['costs']['training_seconds'] + s['costs']['compilation_seconds']
                                            for s in summaries),
        completed_diagnostic_seconds=sum(s['costs']['diagnostic_seconds'] for s in summaries),
        completed_pilot_core_seconds=sum(s['costs']['training_seconds'] + s['costs']['compilation_seconds']
                                         for s in summaries if s['phase'] == 'pilot'),
        completed_pilot_diagnostic_seconds=sum(s['costs']['diagnostic_seconds']
                                               for s in summaries if s['phase'] == 'pilot'),
        completed_test_evaluation_seconds=sum(s['costs'].get('test_evaluation_seconds', 0) for s in summaries),
        all_finished_attempt_wall_seconds=sum(e.get('attempt_wall_seconds', 0)
                                              for e in read_rows(output / 'events.jsonl') if e['event'] == 'exit'),
        note='Completed accepted steps only; per-attempt events and logs retain failed/replayed work.'))
    if grid:
        fig, ax = plt.subplots(figsize=(10, 5))
        names = [r['run'] for r in grid]
        ax.bar(range(len(grid)), [r['costs_training_seconds'] for r in grid], label='Steady training steps')
        ax.set(xticks=range(len(grid)), xticklabels=names, ylabel='Seconds')
        plt.setp(ax.get_xticklabels(), rotation=60, ha='right', fontsize=7)
        ax.legend()
        save(fig, directory, 'training_cost')
    if curves:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for name in sorted(set(row['run'] for row in curves)):
            data = [r for r in curves if r['run'] == name]
            for ax, key in zip(axes.flat, ('train_eval_loss', 'validation_loss',
                                          'validation_error_pct', 'clipping_fraction')):
                ax.plot([r['epoch'] for r in data], [r[key] for r in data], label=name)
                ax.set(xlabel='Epoch', ylabel=key.replace('_', ' '))
        axes[0, 0].legend(fontsize=6)
        save(fig, directory, 'learning_curves')
    pilots = [s for s in summaries if s['phase'] in ('pilot', 'smoke')]
    if pilots:
        fig, ax = plt.subplots(figsize=(7, 4))
        for method in ('sam', 'cr'):
            points = sorted((s['rho'], s['validation']['error_pct']) for s in pilots if s['method'] == method)
            if points:
                ax.plot(*zip(*points), marker='o', label=method)
        ax.set(xlabel='Training radius', ylabel='Final validation error (%)',
               title='Smoke output only' if protocol['smoke'] else 'Validation-only radius selection')
        ax.legend()
        save(fig, directory, 'radius_grid')
    if local:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for name in sorted(set(r['run'] for r in local)):
            subset = [r for r in local if r['run'] == name]
            latest = max(r['epoch'] for r in subset)
            subset = [r for r in subset if r['epoch'] == latest]
            radii = sorted(set(r['rho'] for r in subset))
            for ax, key in zip(axes, ('correction_norm', 'gradient_cosine', 'taylor_residual')):
                values = [np.mean([r[key] for r in subset if r['rho'] == radius and r[key] is not None])
                          for radius in radii]
                ax.plot(radii, values, marker='.', label=name)
                ax.set(xscale='log', xlabel='Diagnostic radius (fixed checkpoint)', ylabel=key)
                if key == 'correction_norm':
                    ax.set_yscale('log')
        axes[0].legend(fontsize=5)
        save(fig, directory, 'radius_diagnostics')
    if geometry:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name in sorted(set(r['run'] for r in geometry)):
            data = [r for r in geometry if r['run'] == name]
            ax.plot([r['epoch'] for r in data], [r['sharpness_lower_bound'] for r in data], marker='.', label=name)
        ax.set(xlabel='Epoch', ylabel='Common-radius sharpness lower-bound estimate')
        ax.legend(fontsize=5)
        save(fig, directory, 'sharpness')
