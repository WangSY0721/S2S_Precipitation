"""Score D15–42 grid-cell shares against the frozen same-day and off forecasts."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from data.rainfall_postprocess import POSTPROCESS_VERSION
from diagnose_daily_event_30mm import BOOTSTRAP_DAYS, BOOTSTRAP_DRAWS, SEED, select_at_quota
from diagnose_rainfall_transitions import input_layout, label, read, write_csv
from modules.gridcell_shares import BASELINE_FIELD, LEADS, WINDOWS as MODEL_WINDOWS
from plot_lead_adaptive_metrics import fss_components
from verify_holdout_30mm import sum_errors
from verify_rainfall_changes import count_events
from verify_temporal_allocation import (
    FSS_WINDOWS, IDENTITY_FIELDS, THRESHOLDS, YEARS, summarize, within_one_day,
)

WINDOWS = tuple((start + 1, stop) for start, stop in MODEL_WINDOWS)
PERIODS = ((15, 35), LEADS, *WINDOWS)
SOURCES = ('ec_tp', 'ec_ensemble_mean', 'off', 'same_day', 'gridcell_shares')
CONTRASTS = (('same_day', 'gridcell_shares'), ('off', 'gridcell_shares'))
DIAGNOSTICS = ('same_count_as_same_day', 'within_one_day')
ACTIVE = slice(LEADS[0] - 1, LEADS[1])
OUTSIDE = np.r_[0:ACTIVE.start, ACTIVE.stop:46]
BALANCE_TOLERANCE_MM = .001


def aligned_layout(datasets, training):
    layout = input_layout(datasets[0])
    dates = layout[0]
    if {str(date.year) for date in dates} != set(YEARS[1:]):
        raise ValueError('Expected both development years, 2020 and 2021')
    identity = {key: datasets[0].getncattr(key) for key in IDENTITY_FIELDS}
    for arm, dataset in zip(('off', 'same_day', 'same_day'), datasets):
        other = input_layout(dataset)
        if other[0] != dates or not all(np.array_equal(a, b) for a, b in zip(layout[1:], other[1:])):
            raise ValueError('Grid-cell share predictions do not share the reference dates, grid and mask')
        if (any(dataset.getncattr(key) != value for key, value in identity.items())
                or getattr(dataset, 'temporal_allocation_arm', None) != arm
                or getattr(dataset, 'rainfall_postprocessing', None) != POSTPROCESS_VERSION):
            raise ValueError('Grid-cell share predictions do not share the expected frozen products')
    for field in ('temporal_allocation_base_sha256', 'temporal_allocation_checkpoint_sha256',
                  'training_normalization_sha256', 'checkpoint_step'):
        training_key = {'temporal_allocation_base_sha256': 'base_checkpoint_sha256',
                        'checkpoint_step': 'base_checkpoint_step'}.get(field, field)
        if training[training_key] != identity[field]:
            raise ValueError(f'Training metadata mismatch for {field}')
    output = datasets[-1]
    if (tuple(getattr(output, 'gridcell_shares_leads', ())) != LEADS
            or BASELINE_FIELD not in output.variables
            or output[BASELINE_FIELD].shape != output['corrected'].shape):
        raise ValueError('Missing D15–42 share output or its paired same-day baseline')
    identity['gridcell_shares_checkpoint_sha256'] = output.getncattr('gridcell_shares_checkpoint_sha256')
    return dates, layout[3], identity


def collect(datasets, dates, land):
    counts = np.zeros((len(dates), len(PERIODS), len(SOURCES), len(THRESHOLDS), 3), dtype=np.int64)
    diagnostic = np.zeros((len(dates), len(PERIODS), len(SOURCES), len(DIAGNOSTICS), 3), dtype=np.int64)
    neighborhood = np.zeros((len(dates), len(PERIODS), len(SOURCES), len(FSS_WINDOWS), 2))
    weekly = np.zeros((len(dates), len(WINDOWS), len(SOURCES), 3))
    manifest = []
    max_balance = 0.
    changed = 0
    for i, init in enumerate(dates):
        key = (i, ACTIVE)
        raw, truth, members = (read(datasets[0], name, key) for name in ('forecast', 'truth', 'forecast_members'))
        for dataset in datasets[1:]:
            for name, expected in (('forecast', raw), ('truth', truth), ('forecast_members', members)):
                if not np.array_equal(expected, read(dataset, name, key), equal_nan=True):
                    raise ValueError(f'Inconsistent {name} on {init:%Y-%m-%d}')

        reference = read(datasets[1], 'corrected', i)
        before = read(datasets[-1], BASELINE_FIELD, i)
        after = read(datasets[-1], 'corrected', i)
        if not np.allclose(before, reference, atol=1e-4, rtol=0., equal_nan=True):
            raise ValueError(f'Saved same-day product did not reproduce on {init:%Y-%m-%d}')
        if (not np.array_equal(after[OUTSIDE], before[OUTSIDE], equal_nan=True)
                or not np.array_equal(after[:, ~land], before[:, ~land], equal_nan=True)):
            raise ValueError(f'Grid-cell shares changed an excluded lead or grid cell on {init:%Y-%m-%d}')
        off, baseline, corrected = read(datasets[0], 'corrected', key), before[ACTIVE], after[ACTIVE]
        forecast_valid = land & np.isfinite(raw) & np.isfinite(members).all(axis=-1)
        valid = forecast_valid & np.isfinite(truth)
        for amount in (off, baseline, corrected):
            if not np.all(np.isfinite(amount[forecast_valid]) & (amount[forecast_valid] >= 0.)):
                raise ValueError(f'Invalid rain amount on {init:%Y-%m-%d}')
        changed += int(((corrected != baseline) & forecast_valid).sum())
        for start, stop in MODEL_WINDOWS:
            leads = slice(start - ACTIVE.start, stop - ACTIVE.start)
            complete = forecast_valid[leads].all(axis=0)
            if not np.array_equal(corrected[leads][:, ~complete], baseline[leads][:, ~complete], equal_nan=True):
                raise ValueError(f'Changed an incomplete forecast window on {init:%Y-%m-%d}')
            delta = corrected[leads][:, complete].astype(np.float64) - baseline[leads][:, complete]
            max_balance = max(max_balance, float(np.abs(delta.sum(axis=0)).max(initial=0.)))

        manifest.append(dict(init_date=init.date().isoformat(), year=str(init.year),
                             valid_grid_days=int(valid.sum()),
                             forecast_grid_days_without_truth=int((forecast_valid & ~valid).sum())))
        forecasts = (raw, members.mean(axis=-1), off, baseline, corrected)
        for p, (start, stop) in enumerate(PERIODS):
            leads = slice(start - LEADS[0], stop - LEADS[0] + 1)
            mask, observed = valid[leads], truth[leads]
            strong = observed >= 30.
            quota = int(((baseline[leads] >= 30.) & mask).sum())
            for s, field in enumerate(forecasts):
                amount = field[leads]
                for q, threshold in enumerate(THRESHOLDS):
                    counts[i, p, s, q] = count_events(amount >= threshold, observed >= threshold, mask)
                ranked, _, _ = select_at_quota(amount, mask, quota)
                diagnostic[i, p, s, 0] = count_events(ranked, strong, mask)
                diagnostic[i, p, s, 1] = within_one_day((amount >= 30.) & mask, strong & mask)
                for f, width in enumerate(FSS_WINDOWS):
                    numerator, denominator = fss_components(amount, observed, mask, threshold=30., window=width)
                    neighborhood[i, p, s, f] = numerator.sum(), denominator.sum()
                if (start, stop) in WINDOWS:
                    weekly[i, WINDOWS.index((start, stop)), s] = sum_errors(amount, observed, mask)
    if max_balance > BALANCE_TOLERANCE_MM:
        raise ValueError(f'Grid-cell window conservation failed: {max_balance:.6g} mm')
    if not counts.any():
        raise ValueError('No valid verification events')
    return counts, diagnostic, neighborhood, weekly, manifest, max_balance, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('off', 'same_day', 'shares'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    training = json.loads(args.training.read_text(encoding='utf-8'))
    with ExitStack() as stack:
        datasets = [stack.enter_context(nc.Dataset(path)) for path in (args.off, args.same_day, args.shares)]
        dates, land, identity = aligned_layout(datasets, training)
        counts, diagnostic, neighborhood, weekly, manifest, max_balance, changed = collect(datasets, dates, land)
    daily, paired, amounts, event_rows, fss_rows, lengths = summarize(
        dates, counts, diagnostic, neighborhood, weekly, periods=PERIODS, windows=WINDOWS,
        sources=SOURCES, contrasts=CONTRASTS, diagnostic_names=DIAGNOSTICS)
    metadata = dict(primary_window='D15-35', primary_threshold_mm_day=30, training_leads_inclusive=list(LEADS),
                    evaluation_split='validation', primary_contrast='gridcell_shares vs same_day',
                    baseline_matches_archived_same_day=True, D43_D46_and_D1_D14_match_baseline=True,
                    changed_grid_days=changed, max_cell_window_balance_error_mm=max_balance,
                    cell_window_tolerance_mm=BALANCE_TOLERANCE_MM,
                    ranking_budget='Same-day event count per initialization and evaluated lead window',
                    initializations_by_year={year: sum(row['year'] == year for row in manifest) for year in YEARS[1:]},
                    valid_grid_days=sum(row['valid_grid_days'] for row in manifest),
                    bootstrap=dict(method='paired circular moving blocks within each year', target_days=BOOTSTRAP_DAYS,
                                   initializations_per_block=lengths, replicates=BOOTSTRAP_DRAWS, seed=SEED),
                    **{key: value.item() if hasattr(value, 'item') else value for key, value in identity.items()})
    output = args.output_dir
    output.mkdir(parents=True)
    for name, rows in (('daily_scores', daily), ('paired_differences', paired), ('weekly_amount', amounts),
                       ('event_diagnostics', event_rows), ('spatial_fss', fss_rows), ('sample_manifest', manifest)):
        write_csv(output / f'{name}.csv', rows)
    for name, record in (('verification_metadata.json', metadata), ('training.json', training)):
        (output / name).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(f'[Grid-cell share verification] {output}', flush=True)


if __name__ == '__main__':
    main()
