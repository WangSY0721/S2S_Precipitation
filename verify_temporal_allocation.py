"""Compare frozen base, same-day, and adjacent-day allocation on 2020–2021."""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from data.rainfall_postprocess import POSTPROCESS_VERSION
from diagnose_daily_event_30mm import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_DAYS, SEED, bootstrap_by_year, metrics, paired_intervals, select_at_quota,
)
from diagnose_rainfall_transitions import LEAD_SLICE, WINDOWS, input_layout, label, read, write_csv
from plot_lead_adaptive_metrics import fss_components
from verify_25mm_inference import BEFORE_FIELD, max_tile_error
from verify_holdout_30mm import sum_errors
from verify_rainfall_changes import count_events

YEARS = ('2020-2021', '2020', '2021')
PERIODS = ((15, 46), *WINDOWS)
THRESHOLDS = (25, 30, 50)
SOURCES = ('ec_tp', 'ec_ensemble_mean', 'off', 'same_day', 'adjacent_day')
ARMS = SOURCES[2:]
DIAGNOSTICS = ('same_count_as_off', 'within_one_day')
FSS_WINDOWS = (3, 9)
CONTRASTS = (('off', 'same_day'), ('off', 'adjacent_day'), ('same_day', 'adjacent_day'))
IDENTITY_FIELDS = ('temporal_allocation_base_sha256', 'temporal_allocation_checkpoint_sha256',
                   'training_normalization_sha256', 'checkpoint_step', 'redistribution_tile_grid_cells')


def aligned_layout(datasets, training):
    baseline = datasets[0]
    layout = input_layout(baseline)
    dates = layout[0]
    if {str(start.year) for start in dates} != set(YEARS[1:]):
        raise ValueError('Expected initialization dates in both development years')
    identity = {name: baseline.getncattr(name) for name in IDENTITY_FIELDS}
    if (identity['temporal_allocation_base_sha256'] != training['base_checkpoint_sha256']
            or identity['training_normalization_sha256'] != training['training_normalization_sha256']
            or identity['checkpoint_step'] != training['base_checkpoint_step']):
        raise ValueError('Training metadata differs from the frozen inference inputs')
    for arm, ds in zip(ARMS, datasets):
        other = input_layout(ds)
        if other[0] != dates or not all(np.array_equal(a, b) for a, b in zip(layout[1:], other[1:])):
            raise ValueError(f'{arm} does not share the common dates, coordinates and mask')
        if any(not value or ds.getncattr(name) != value for name, value in identity.items()):
            raise ValueError(f'{arm} does not share the frozen weights or redistribution grid')
        if (getattr(ds, 'temporal_allocation_arm', None) != arm
                or getattr(ds, 'rainfall_postprocessing', None) != POSTPROCESS_VERSION
                or getattr(ds, 'rainfall_swap_30mm', None) is not None
                or BEFORE_FIELD not in ds.variables or ds[BEFORE_FIELD].shape != ds['corrected'].shape):
            raise ValueError(f'Unexpected configuration for {arm}')
    return dates, layout[3], identity


def within_one_day(forecast, observed):
    """Match each forecast to the earliest unused event within one day at that cell."""
    unused = observed.copy()
    hits = 0
    for day, predicted in enumerate(forecast):
        remaining = predicted.copy()
        for target in range(max(0, day - 1), min(len(unused), day + 2)):
            matches = remaining & unused[target]
            hits += int(matches.sum())
            remaining &= ~matches
            unused[target] &= ~matches
    return hits, int(forecast.sum()) - hits, int(observed.sum()) - hits


def collect(datasets, dates, land, tile):
    counts = np.zeros((len(dates), len(PERIODS), len(SOURCES), len(THRESHOLDS), 3), dtype=np.int64)
    diagnostics = np.zeros((len(dates), len(PERIODS), len(SOURCES), len(DIAGNOSTICS), 3), dtype=np.int64)
    neighborhood = np.zeros((len(dates), len(PERIODS), len(SOURCES), len(FSS_WINDOWS), 2))
    weekly = np.zeros((len(dates), len(WINDOWS), len(SOURCES), 3))
    changes = dict.fromkeys(ARMS[1:], 0)
    before_balance = dict.fromkeys(ARMS[1:], 0.)
    repair_balance = dict.fromkeys(ARMS, 0.)
    sample_manifest = []
    full_grid = np.ones_like(land)
    for i, init in enumerate(dates):
        key = (i, LEAD_SLICE)
        raw, truth, members = (read(datasets[0], name, key) for name in ('forecast', 'truth', 'forecast_members'))
        forecast_valid = land & np.isfinite(raw) & np.isfinite(members).all(axis=-1)
        valid = forecast_valid & np.isfinite(truth)
        before = [read(ds, BEFORE_FIELD, i) for ds in datasets]
        products = [read(ds, 'corrected', i) for ds in datasets]
        for arm, ds, original, final in zip(ARMS, datasets, before, products):
            for name, reference in (('forecast', raw), ('truth', truth), ('forecast_members', members)):
                if not np.array_equal(read(ds, name, key), reference, equal_nan=True):
                    raise ValueError(f'{arm} uses different {name} for {init:%Y-%m-%d}')
            if (not np.array_equal(original[:14], before[0][:14], equal_nan=True)
                    or not np.array_equal(final[:14], before[0][:14], equal_nan=True)):
                raise ValueError(f'{arm} changed D1–14 rainfall for {init:%Y-%m-%d}')
            earlier, later = original[LEAD_SLICE], final[LEAD_SLICE]
            if not all(np.isfinite(field[forecast_valid]).all() for field in (earlier, later)):
                raise ValueError(f'{arm} has missing rainfall on the forecast grid for {init:%Y-%m-%d}')
            # The learned allocation uses the model mask. The legacy repair uses the China mask.
            repair_balance[arm] = max(repair_balance[arm], float(max_tile_error(earlier, later, land, tile, WINDOWS)))
            if arm != 'off':
                baseline = before[0][LEAD_SLICE]
                changes[arm] += int(np.count_nonzero((earlier != baseline) & forecast_valid))
                before_balance[arm] = max(before_balance[arm],
                    float(max_tile_error(baseline, earlier, full_grid, tile, WINDOWS)))
        sample_manifest.append(dict(init_date=init.date().isoformat(), year=str(init.year),
                                    last_valid_date=(init + timedelta(days=45)).date().isoformat(),
                                    valid_grid_days=int(valid.sum()),
                                    forecast_grid_days_without_truth=int((forecast_valid & ~valid).sum())))
        forecasts = (raw, members.mean(axis=-1), *(amount[LEAD_SLICE] for amount in products))
        for p, (start, stop) in enumerate(PERIODS):
            leads = slice(start - 15, stop - 14)
            mask, observed = valid[leads], truth[leads]
            strong = (observed >= 30.) & mask
            quota = int(((forecasts[2][leads] >= 30.) & mask).sum())
            for s, field in enumerate(forecasts):
                amount = field[leads]
                for q, threshold in enumerate(THRESHOLDS):
                    counts[i, p, s, q] = count_events(amount >= threshold, observed >= threshold, mask)
                selected, _, _ = select_at_quota(amount, mask, quota)
                diagnostics[i, p, s, 0] = count_events(selected, strong, mask)
                diagnostics[i, p, s, 1] = within_one_day((amount >= 30.) & mask, strong)
                for f, width in enumerate(FSS_WINDOWS):
                    numerator, scale = fss_components(amount, observed, mask, threshold=30., window=width)
                    neighborhood[i, p, s, f] = numerator.sum(), scale.sum()
                if p:
                    weekly[i, p - 1, s] = sum_errors(amount, observed, mask)
    if max((*before_balance.values(), *repair_balance.values())) > .01:
        raise ValueError(f'Tile-window conservation failed: allocation={before_balance}, repair={repair_balance}')
    if not counts.any():
        raise ValueError('No observed or forecast events to verify')
    checks = dict(changed_grid_days_before_25mm_repair=changes,
                  max_tile_window_balance_error_before_repair_mm=before_balance,
                  max_tile_window_balance_error_from_repair_mm=repair_balance, D1_D14_matches_off=True)
    return counts, diagnostics, neighborhood, weekly, sample_manifest, checks


def summarize(dates, counts, diagnostics, neighborhood, weekly, *, periods=PERIODS,
              windows=WINDOWS, sources=SOURCES, contrasts=CONTRASTS, diagnostic_names=DIAGNOSTICS,
              thresholds=THRESHOLDS):
    groups = {year: np.asarray(sorted((i for i, day in enumerate(dates) if str(day.year) == year),
                                     key=dates.__getitem__)) for year in YEARS[1:]}
    draws, lengths = bootstrap_by_year(dates, groups)
    groups[YEARS[0]] = np.concatenate([groups[year] for year in YEARS[1:]])
    draws[YEARS[0]] = np.concatenate([draws[year] for year in YEARS[1:]], axis=1)
    daily, paired, amounts, event_rows, fss_rows = [], [], [], [], []
    for year in YEARS:
        indices, resamples = groups[year], draws[year]
        daily_total = counts[indices].sum(axis=0)
        diagnostic_total = diagnostics[indices].sum(axis=0)
        fractions = neighborhood[indices].sum(axis=0)
        errors = weekly[indices].sum(axis=0)
        for p, period in enumerate(periods):
            scope = dict(year=year, window=label(*period))
            sampled = counts[:, p][resamples].sum(axis=1)
            for q, threshold in enumerate(thresholds):
                score = [metrics(row) for row in daily_total[p, :, q]]
                group = dict(**scope, threshold_mm_day=threshold)
                daily.extend(dict(**group, source=source, **record) for source, record in zip(sources, score))
                for reference, candidate in contrasts:
                    a, b = sources.index(reference), sources.index(candidate)
                    delta = {name + '_delta': score[b][name] - score[a][name] for name in score[a]}
                    paired.append(dict(**group, reference=reference, candidate=candidate, **delta,
                                       **paired_intervals(sampled[:, a, q], sampled[:, b, q])))
            for s, source in enumerate(sources):
                group = dict(**scope, source=source)
                for d, name in enumerate(diagnostic_names):
                    event_rows.append(dict(**group, diagnostic=name, threshold_mm_day=30,
                                           **metrics(diagnostic_total[p, s, d])))
                for width, (numerator, denominator) in zip(FSS_WINDOWS, fractions[p, s]):
                    fss_rows.append(dict(**group, threshold_mm_day=30, neighborhood_cells=width,
                                         FSS=float(1 - numerator / denominator) if denominator else None))
                if period in windows:
                    absolute, squared, n = errors[windows.index(period), s]
                    amounts.append(dict(**group, valid_cells=int(n), MAE=float(absolute / n) if n else None,
                                        RMSE=float(np.sqrt(squared / n)) if n else None))
    return daily, paired, amounts, event_rows, fss_rows, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument(arm, type=Path)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    training = json.loads(args.training.read_text(encoding='utf-8'))
    with ExitStack() as stack:
        datasets = [stack.enter_context(nc.Dataset(getattr(args, arm))) for arm in ARMS]
        dates, land, identity = aligned_layout(datasets, training)
        counts, diagnostics, neighborhood, weekly, manifest, checks = collect(
            datasets, dates, land, int(identity['redistribution_tile_grid_cells']))
    daily, paired, amounts, event_rows, fss_rows, lengths = summarize(dates, counts, diagnostics, neighborhood, weekly)
    metadata = dict(evaluation_split='validation', primary_window='D15-46', primary_threshold_mm_day=30,
                    primary_contrast='adjacent_day vs same_day', rainfall_postprocessing=POSTPROCESS_VERSION,
                    initializations_by_year={year: sum(row['year'] == year for row in manifest) for year in YEARS[1:]},
                    valid_grid_days=sum(row['valid_grid_days'] for row in manifest),
                    ranking_budget='30 mm off event count per initialization and evaluated lead window',
                    date_tolerance='One-to-one at the same grid cell within the evaluated window, up to one day',
                    bootstrap=dict(method='paired circular moving blocks within each year', target_days=BOOTSTRAP_DAYS,
                                   initializations_per_block=lengths, replicates=BOOTSTRAP_DRAWS, seed=SEED),
                    **checks, **{key: value.item() if hasattr(value, 'item') else value for key, value in identity.items()})
    output = args.output_dir
    output.mkdir(parents=True)
    for name, rows in (('daily_scores', daily), ('paired_differences', paired), ('weekly_amount', amounts),
                       ('event_diagnostics', event_rows), ('spatial_fss', fss_rows), ('sample_manifest', manifest)):
        write_csv(output / f'{name}.csv', rows)
    for filename, record in (('verification_metadata.json', metadata), ('training.json', training)):
        (output / filename).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(f'[Temporal allocation verification] {output}', flush=True)


if __name__ == '__main__':
    main()
