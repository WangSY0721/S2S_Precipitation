"""Plot daily >=10/25/50 mm TS, POD, FAR and frequency BIAS from saved NC."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

DEFAULT_RUN_DIR = Path(__file__).resolve().parent / 'results/1'


def values(variable, key):
    return np.ma.asarray(variable[key], dtype=np.float64).filled(np.nan)


def scores(h, f, m):
    def ratio(a, b):
        return a / b if b else np.nan
    return dict(TS=ratio(h, h + f + m), POD=ratio(h, h + m),
                FAR=ratio(f, h + f), BIAS=ratio(h + f, h + m))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument('--nc-file', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    source = args.nc_file or args.run_dir / 'predictions/global_corrected.nc'
    output = args.output_dir or args.run_dir / 'daily_event_diagnostics'
    output.mkdir(parents=True, exist_ok=True)
    thresholds = (10, 25, 50)
    labels = ['EC deterministic tp', 'Corrected']
    rows = []
    with nc.Dataset(source) as ds:
        for name in ('truth', 'forecast', 'corrected', 'land_mask'):
            if name not in ds.variables:
                raise ValueError(f'Missing {name} in {source}')
        shape = ds['truth'].shape
        if len(shape) != 4 or any(ds[name].shape != shape for name in ('forecast', 'corrected')):
            raise ValueError('Expected matching (init, lead, lat, lon) precipitation arrays')
        land = values(ds['land_mask'], slice(None)) > .5
        if land.shape != shape[-2:]:
            raise ValueError('Land mask and precipitation grid differ')
        has_members = 'forecast_members' in ds.variables
        if has_members:
            member = ds['forecast_members']
            if member.shape[:-1] != shape or member.shape[-1] not in (10, 11):
                raise ValueError('forecast_members must have member as last axis (10 or 11 fields)')
            names = str(getattr(member, 'tp_variable_names', '')).split(',')
            if member.shape[-1] == 11 and names != ['tp'] + [f'tp_{i}' for i in range(2, 12)]:
                raise ValueError('11-field mean requires recorded tp,tp_2,...,tp_11 order')
            labels.append(f'EC {member.shape[-1]}-field mean')
        # Stream by initialization; do not load the entire multi-year NC.
        counts = np.zeros((shape[1], 3, len(labels), 4), dtype=np.int64)
        for i in range(shape[0]):
            truth = values(ds['truth'], i)
            forecasts = [values(ds['forecast'], i), values(ds['corrected'], i)]
            if has_members:
                forecasts.append(values(member, i).mean(axis=-1))
            valid = np.broadcast_to(land, truth.shape).copy() & np.isfinite(truth)
            for field in forecasts:
                valid &= np.isfinite(field)
            for q, threshold in enumerate(thresholds):
                event = truth >= threshold
                for j, field in enumerate(forecasts):
                    predicted = field >= threshold
                    for k, mask in enumerate((event & predicted, ~event & predicted,
                                              event & ~predicted, np.ones_like(event))):
                        counts[:, q, j, k] += np.count_nonzero(mask & valid, axis=(-2, -1))
        windows = [('D1-46' if shape[1] == 46 else f'D1-{shape[1]}', 1, shape[1])]
        windows += [(f'D{a}-{b}', a, b) for a, b in
                    ((15, 21), (22, 28), (29, 35), (36, 42), (43, 46)) if b <= shape[1]]
        for scale, groups in [('daily', [(f'D{d}', d, d) for d in range(1, shape[1] + 1)]),
                              ('window', windows)]:
            for label, first, last in groups:
                total = counts[first - 1:last].sum(axis=0)
                for q, threshold in enumerate(thresholds):
                    for j, name in enumerate(labels):
                        h, f, m, n = map(int, total[q, j])
                        rows.append(dict(scale=scale, window=label, lead_start=first,
                                         lead_end=last, threshold_mm_day=threshold, source=name,
                                         hits=h, false_alarms=f, misses=m, valid_day_cells=n,
                                         **scores(h, f, m)))
        metadata = dict(nc_file=str(source.resolve()), initializations=shape[0],
                        evaluation_split=str(getattr(ds, 'evaluation_split', 'not recorded')),
                        thresholds_mm_day=list(thresholds), sources=labels,
                        event_definition='Daily precipitation >= threshold; no accumulation',
                        sample_policy='Common finite cells for every source, intersected with NC land_mask',
                        FAR_definition='false_alarms / (hits + false_alarms)',
                        undefined_scores='NaN when denominator is zero',
                        window_policy='Pool daily contingency counts, then compute scores')
    with (output / 'daily_event_scores.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'diagnostic_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(3, 4, figsize=(17, 10), sharex=True)
    colors = ('#3274a1', '#e1812c', '#3a923a')
    for i, threshold in enumerate(thresholds):
        for j, metric in enumerate(('TS', 'POD', 'FAR', 'BIAS')):
            ax = axes[i, j]
            for name, color in zip(labels, colors):
                selected = [r for r in rows if r['scale'] == 'daily' and
                            r['threshold_mm_day'] == threshold and r['source'] == name]
                ax.plot([r['lead_start'] for r in selected], [r[metric] for r in selected],
                        label=name, color=color, linewidth=1.6)
            ax.set_title(f'>= {threshold} mm/day | {metric}')
            ax.axvspan(1, 14, color='0.9', alpha=.5)
            ax.axhline(1 if metric == 'BIAS' else (0 if metric == 'FAR' else 1),
                       color='0.5', linestyle='--', linewidth=.8)
            ax.set_xlim(1, shape[1])
            if metric != 'BIAS':
                ax.set_ylim(0, 1.02)
            else:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=.25)
            if i == 2:
                ax.set_xlabel('Lead day (initialization date = D1)')
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc='upper center', ncol=len(labels))
    fig.suptitle('Daily event verification | common China land cells | gray: D1-14 auxiliary', y=.94)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(output / 'daily_event_scores.png', dpi=250, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved PNG, CSV and metadata: {output}')


if __name__ == '__main__':
    main()
