"""Score frozen D15–42 probability swaps on the independent 2022–2023 sample."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import maximum_filter

from data.rainfall_postprocess import POSTPROCESS_VERSION, apply_25mm_postprocessing
from data.rainfall_swap_30mm import FIRST_LEAD, LAST_LEAD, PAIR_DIGEST_FIELD, PROBABILITY_FIELD, SWAP_VERSION
from data_split_policy import HOLDOUT_SPLIT
from diagnose_daily_event_30mm import BOOTSTRAP_DAYS, BOOTSTRAP_DRAWS, SEED, bootstrap_by_year, metrics, paired_intervals
from diagnose_rainfall_transitions import LEAD_SLICE, WINDOWS, input_layout, label, read, write_csv
from verify_25mm_inference import BEFORE_FIELD, anchor_field, max_tile_error
from verify_daily_event_30mm import THRESHOLDS, equal, verify_swap_replay
from verify_rainfall_changes import count_events

YEARS = ('2022-2023', '2022', '2023')
PERIODS = ((FIRST_LEAD, LAST_LEAD), (FIRST_LEAD, WINDOWS[-1][1]), *WINDOWS)
SOURCES = ('ec_tp', 'ec_ensemble_mean', 'off', 'swap_gate')
SAMPLES = ('full', 'exclude_2023_rainstorm')
CASE_START, CASE_END = date(2023, 7, 29), date(2023, 8, 1)
IDENTITY_FIELDS = ('daily_event_30mm_base_sha256', 'daily_event_30mm_checkpoint_sha256',
                   'training_normalization_sha256', 'checkpoint_step', 'redistribution_tile_grid_cells',
                   'redistribution_donor_fraction', 'redistribution_max_gain_mm_day')


def paired_layout(off, swap):
    layout = input_layout(off, evaluation_split=HOLDOUT_SPLIT)
    aligned = input_layout(swap, evaluation_split=HOLDOUT_SPLIT)
    dates = layout[0]
    if dates != aligned[0] or not all(equal(a, b) for a, b in zip(layout[1:], aligned[1:])):
        raise ValueError('Independent predictions must have matching dates, coordinates and masks')
    if {str(start.year) for start in dates} != set(YEARS[1:]):
        raise ValueError('Expected initialization dates in both independent years')
    for name in IDENTITY_FIELDS:
        value = getattr(off, name, None)
        if not value or value != getattr(swap, name, None):
            raise ValueError(f'Missing or different frozen prediction metadata: {name}')
    for enabled, dataset in enumerate((off, swap)):
        if (getattr(dataset, 'daily_event_30mm_enabled', None) != enabled
                or getattr(dataset, 'rainfall_postprocessing', None) != POSTPROCESS_VERSION
                or BEFORE_FIELD not in dataset.variables or dataset[BEFORE_FIELD].shape != dataset['corrected'].shape):
            raise ValueError('Expected the two frozen evaluation arms after 25 mm postprocessing')
    if (getattr(off, 'rainfall_swap_30mm', None) is not None
            or getattr(swap, 'rainfall_swap_30mm', None) != SWAP_VERSION
            or PAIR_DIGEST_FIELD not in swap.variables or swap[PAIR_DIGEST_FIELD].shape != (len(dates),)
            or PROBABILITY_FIELD not in swap.variables or swap[PROBABILITY_FIELD].shape != swap['location_anchor'].shape):
        raise ValueError('Expected the verified D15–42 swap mode and corresponding diagnostics')
    return dates, layout[3], layout[4]


def sum_errors(forecast, truth, valid):
    complete = valid.all(axis=0)
    residual = (forecast[:, complete] - truth[:, complete]).sum(axis=0, dtype=np.float64)
    return np.abs(residual).sum(), np.square(residual).sum(), len(residual)


def collect(off, swap, dates, land, cells):
    counts = np.zeros((len(dates), len(SAMPLES), len(PERIODS), len(SOURCES), len(THRESHOLDS), 3), dtype=np.int64)
    amounts = np.zeros((len(dates), len(SAMPLES), len(WINDOWS), len(SOURCES), 3))
    manifest = []
    verification_windows = tuple((start - 1, end) for start, end in WINDOWS)
    totals = {label(start, end): 0 for start, end in WINDOWS if end <= LAST_LEAD}
    balance = 0.
    tile = int(off.redistribution_tile_grid_cells)
    for i, init in enumerate(dates):
        key = (i, LEAD_SLICE)
        common = {}
        for name in ('forecast', 'truth', 'forecast_members'):
            common[name] = read(off, name, key)
            if not equal(common[name], read(swap, name, key)):
                raise ValueError(f'Independent arms disagree on {name} for {init:%Y-%m-%d}')
        raw, truth, members = (common[name] for name in ('forecast', 'truth', 'forecast_members'))
        before = read(off, BEFORE_FIELD, i)
        if (not equal(before, read(swap, BEFORE_FIELD, i))
                or any(not equal(before[:FIRST_LEAD - 1], read(ds, 'corrected', (i, slice(0, FIRST_LEAD - 1))))
                       for ds in (off, swap))):
            raise ValueError(f'Frozen baseline changed before postprocessing or on D1–14 for {init:%Y-%m-%d}')
        anchor = anchor_field(off, i, cells, truth.shape)
        if not equal(anchor, anchor_field(swap, i, cells, truth.shape)):
            raise ValueError(f'Frozen rain anchor differs for {init:%Y-%m-%d}')
        forecast_valid = land & np.isfinite(raw) & np.isfinite(members).all(axis=-1)
        observed_valid = forecast_valid & np.isfinite(truth)
        disabled, enabled = (read(ds, 'corrected', key) for ds in (off, swap))
        probability = np.full((len(truth), land.size), np.nan, dtype=np.float32)
        probability[:, cells] = read(swap, PROBABILITY_FIELD, i)
        probability = probability.reshape(truth.shape)
        if (not all(np.isfinite(rain[forecast_valid]).all() for rain in (anchor, disabled, enabled))
                or not np.all((probability[forecast_valid] >= 0.) & (probability[forecast_valid] <= 1.))):
            raise ValueError(f'Invalid swap inputs on forecast grid for {init:%Y-%m-%d}')
        expected_off = apply_25mm_postprocessing(anchor, before[LEAD_SLICE], members, land, tile, verification_windows)
        if not equal(disabled, expected_off):
            raise ValueError(f'25 mm baseline does not reproduce for {init:%Y-%m-%d}')
        support = maximum_filter(members[..., 1:] >= 30, size=(1, 3, 3, 1), mode='constant').mean(-1)
        for window, n in verify_swap_replay(
                disabled, enabled, anchor, forecast_valid, truth, raw, support, probability,
                tile, float(off.redistribution_donor_fraction), float(off.redistribution_max_gain_mm_day),
                init, swap[PAIR_DIGEST_FIELD][i]).items():
            totals[window] += n
        balance = max(balance, float(max_tile_error(disabled, enabled, land, tile, WINDOWS)))
        verification_dates = [init.date() + timedelta(days=lead - 1)
                              for lead in range(FIRST_LEAD, WINDOWS[-1][1] + 1)]
        in_case = np.array([CASE_START <= day <= CASE_END for day in verification_dates])
        removed = observed_valid & in_case[:, None, None]
        manifest.append(dict(
            init_date=init.date().isoformat(), year=str(init.year), first_valid_date=init.date().isoformat(),
            last_valid_date=verification_dates[-1].isoformat(), valid_grid_days=int(observed_valid.sum()),
            forecast_grid_days_without_truth=int((forecast_valid & ~observed_valid).sum()),
            excluded_case_leads=','.join(str(FIRST_LEAD + j) for j in np.flatnonzero(in_case)),
            excluded_case_grid_days=int(removed.sum())))
        forecasts = (raw, members.mean(axis=-1), disabled, enabled)
        for s, mask in enumerate((observed_valid, observed_valid & ~removed)):
            for p, (start, end) in enumerate(PERIODS):
                section = slice(start - FIRST_LEAD, end - FIRST_LEAD + 1)
                use = mask[section]
                for j, field in enumerate(forecasts):
                    for q, threshold in enumerate(THRESHOLDS):
                        counts[i, s, p, j, q] = count_events(field[section] >= threshold, truth[section] >= threshold, use)
                    # A weekly comparison uses an entire window in both arms.
                    if p >= 2 and not (s and in_case[section].any()):
                        amounts[i, s, p - 2, j] = sum_errors(field[section], truth[section], use)
    if any(not any(row['year'] == year and row['valid_grid_days'] for row in manifest) for year in YEARS[1:]):
        raise ValueError('Both independent years must have scored precipitation grid days')
    if balance > .01:
        raise ValueError(f'Independent tile conservation failed: {balance:g} mm')
    return counts, amounts, manifest, totals, balance


def summarize(dates, counts, amounts):
    groups = {year: np.asarray(sorted((i for i, init in enumerate(dates) if str(init.year) == year),
                                      key=dates.__getitem__)) for year in YEARS[1:]}
    draws, lengths = bootstrap_by_year(dates, groups)
    groups[YEARS[0]] = np.concatenate([groups[year] for year in YEARS[1:]])
    draws[YEARS[0]] = np.concatenate([draws[year] for year in YEARS[1:]], axis=1)
    daily, paired, weekly = [], [], []
    for year in YEARS:
        resample = draws[year]
        total = counts[groups[year]].sum(axis=0)
        errors = amounts[groups[year]].sum(axis=0)
        for s, sample in enumerate(SAMPLES):
            for p, period in enumerate(PERIODS):
                scope = dict(year=year, sample=sample, window=label(*period))
                sampled = counts[:, s, p][resample].sum(axis=1)
                for q, threshold in enumerate(THRESHOLDS):
                    group = dict(**scope, threshold_mm_day=threshold)
                    score = [metrics(row) for row in total[s, p, :, q]]
                    daily.extend(dict(**group, source=name, **record) for name, record in zip(SOURCES, score))
                    for comparator in ('off', 'ec_tp'):
                        base = SOURCES.index(comparator)
                        changes = {key + '_delta': score[-1][key] - score[base][key] for key in score[-1]}
                        paired.append(dict(
                            **group, reference=comparator, candidate=SOURCES[-1], **changes,
                            **paired_intervals(sampled[:, base, q], sampled[:, -1, q])))
                if p >= 2:
                    for source, (absolute, squared, n) in zip(SOURCES, errors[s, p - 2]):
                        weekly.append(dict(**scope, source=source, valid_cells=int(n),
                                           MAE=absolute / n if n else None,
                                           RMSE=float(np.sqrt(squared / n)) if n else None))
    return daily, paired, weekly, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('off', type=Path)
    parser.add_argument('swap', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with nc.Dataset(args.off) as off, nc.Dataset(args.swap) as swap:
        dates, land, cells = paired_layout(off, swap)
        counts, amounts, samples, swaps, balance = collect(off, swap, dates, land, cells)
        identity = {key: swap.getncattr(key) for key in IDENTITY_FIELDS}
    daily, paired, weekly, lengths = summarize(dates, counts, amounts)
    total = {year: sum(sample['year'] == year for sample in samples) for year in YEARS[1:]}
    metadata = dict(
        evaluation_split=HOLDOUT_SPLIT, swap_rule=SWAP_VERSION, primary_window='D15-42', primary_threshold_mm_day=30,
        primary_reference='off', initializations_by_year=total, off_nc=str(args.off), swap_nc=str(args.swap),
        valid_grid_days=sum(sample['valid_grid_days'] for sample in samples),
        forecast_grid_days_without_truth=sum(sample['forecast_grid_days_without_truth'] for sample in samples),
        case_exclusion=dict(first_date=CASE_START.isoformat(), last_date=CASE_END.isoformat(),
                            time_convention='initialization date = D1',
                            grid_days_removed=sum(sample['excluded_case_grid_days'] for sample in samples),
                            weekly_rule='Omit affected cumulative windows from the sensitivity comparison'),
        bootstrap=dict(method='paired circular moving blocks within each year', target_days=BOOTSTRAP_DAYS,
                       initializations_per_block=lengths, replicates=BOOTSTRAP_DRAWS, seed=SEED),
        swaps_by_window=swaps, max_tile_window_balance_error_mm=balance,
        offline_replay_rainfall_matches=True, offline_replay_swap_pairs_match=True, D43_D46_matches_off=True,
        **{key: value.item() if hasattr(value, 'item') else value for key, value in identity.items()})
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (('sample_manifest.csv', samples), ('daily_scores.csv', daily),
                           ('paired_differences.csv', paired), ('weekly_amount.csv', weekly)):
        write_csv(output / filename, rows)
    (output / 'verification_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'[Independent 30 mm verification] {output}', flush=True)


if __name__ == '__main__':
    main()
