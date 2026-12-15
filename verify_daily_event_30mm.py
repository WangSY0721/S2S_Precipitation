"""Score frozen-base 30 mm on/off predictions on the same development samples."""
import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import maximum_filter

from data.rainfall_postprocess import POSTPROCESS_VERSION, apply_25mm_postprocessing
from data.rainfall_swap_30mm import LAST_LEAD, PAIR_DIGEST_FIELD, PROBABILITY_FIELD, SWAP_VERSION, swap_digest
from diagnose_rainfall_transitions import LEAD_SLICE, WINDOWS, input_layout, label, read, scores, write_csv
from plot_lead_adaptive_metrics import risk_metrics
from verify_25mm_inference import BEFORE_FIELD, anchor_field, max_tile_error
from verify_rainfall_changes import count_events

THRESHOLDS = (25, 30, 50)
PERIODS = ((15, 46), *WINDOWS)
YEARS = ('2020-2021', '2020', '2021')
SOURCES = ('ec_tp', 'ec_ensemble_mean', 'off', 'on')


def equal(first, second):
    return np.array_equal(first, second, equal_nan=True)


def verify_swap_replay(off, on, anchor, forecast_valid, truth, raw, support, probability,
                       tile, donor_fraction, max_gain, date, online_digest):
    """Rebuild the engineering forecast with the offline window replay."""
    from replay_daily_event_30mm_swaps import METHODS, PROBABILITY_GATE, replay_window

    reference = off.copy()
    pairs = []
    swaps_by_window = {}
    for start, end in WINDOWS:
        if end > LAST_LEAD:
            break
        section = slice(start - 15, end - 14)
        replayed, _, detail, _ = replay_window(
            off[section].astype(np.float64), anchor[section].astype(np.float64), forecast_valid[section],
            truth[section] >= 30, raw[section], support[section], probability[section],
            start, tile, donor_fraction, max_gain, date.strftime('%Y%m%d'), (*METHODS, PROBABILITY_GATE))
        reference[section] = replayed[-1].astype(np.float32)
        group = [(row['donor_lead'], row['donor_lat_index'], row['donor_lon_index'],
                  row['recipient_lead'], row['recipient_lat_index'], row['recipient_lon_index'],
                  row['transfer_mm']) for row in detail if row['method'] == PROBABILITY_GATE]
        swaps_by_window[label(start, end)] = len(group)
        pairs.extend(group)
        for threshold in THRESHOLDS:
            mask = forecast_valid[section]
            if np.count_nonzero(mask & (off[section] >= threshold)) != np.count_nonzero(
                    mask & (on[section] >= threshold)):
                raise ValueError(f'{threshold} mm forecast quota changed at {date:%Y-%m-%d} {label(start, end)}')
    saved_digest = online_digest.decode('ascii') if isinstance(online_digest, bytes) else str(online_digest)
    if saved_digest != swap_digest(pairs):
        raise ValueError(f'Engineering swap pairs differ from the offline replay at {date:%Y-%m-%d}')
    if not equal(reference, on):
        raise ValueError(f'Engineering rainfall differs from the offline replay at {date:%Y-%m-%d}')
    return swaps_by_window


def compare(baseline, off, on):
    dates, lats, lons, land, cells = input_layout(baseline)
    if {date.year for date in dates} != {2020, 2021}:
        raise ValueError('Paired verification requires both development years')
    tile = int(baseline.redistribution_tile_grid_cells)
    step = int(baseline.checkpoint_step)
    swap_version = getattr(on, 'rainfall_swap_30mm', None)
    if getattr(off, 'rainfall_swap_30mm', None) is not None or swap_version not in (None, SWAP_VERSION):
        raise ValueError('Unsupported 30 mm swap metadata')
    if swap_version:
        donor_fraction = float(on.redistribution_donor_fraction)
        max_gain = float(on.redistribution_max_gain_mm_day)
        if (donor_fraction != off.redistribution_donor_fraction or max_gain != off.redistribution_max_gain_mm_day
                or PAIR_DIGEST_FIELD not in on.variables or on[PAIR_DIGEST_FIELD].shape != (len(dates),)):
            raise ValueError('Expected shared redistribution bounds and one swap digest per forecast')
        swap_totals = {label(start, end): 0 for start, end in WINDOWS if end <= LAST_LEAD}
        forecast_days_without_truth = 0
    sources = (*SOURCES[:-1], 'swap_gate') if swap_version else SOURCES
    for expected, dataset in enumerate((off, on)):
        arm_dates, arm_lats, arm_lons, arm_land, arm_cells = input_layout(dataset)
        if (arm_dates != dates or not equal(arm_lats, lats) or not equal(arm_lons, lons)
                or not equal(arm_land, land) or not equal(arm_cells, cells)):
            raise ValueError('The baseline and pair must have identical dates, grids and masks')
        if (dataset.checkpoint_step != step or dataset.redistribution_tile_grid_cells != tile
                or dataset.daily_event_30mm_enabled != expected
                or dataset.rainfall_postprocessing != POSTPROCESS_VERSION
                or dataset[BEFORE_FIELD].shape != dataset['corrected'].shape):
            raise ValueError('Invalid paired inference metadata')
    for fingerprint in ('daily_event_30mm_checkpoint_sha256', 'daily_event_30mm_base_sha256'):
        left, right = getattr(off, fingerprint), getattr(on, fingerprint)
        if not left or left != right:
            raise ValueError('The two arms must use the same frozen base and head checkpoints')
    if (PROBABILITY_FIELD in off.variables
            or on[PROBABILITY_FIELD].shape != on['location_anchor'].shape):
        raise ValueError('Expected aligned daily event probabilities in the enabled arm')

    events = np.zeros((len(YEARS), len(sources), len(PERIODS), len(THRESHOLDS), 3), dtype=np.int64)
    amounts = np.zeros((len(YEARS), len(sources), len(WINDOWS), 3))
    probabilities, neighborhood, observed_events, observed_masks, weak_control = [], [], [], [], []
    grid_days = changed_before = changed_after = 0
    balance_errors = {'on_minus_off_before_25mm': 0., 'on_minus_off_after_25mm': 0.}
    full_grid = np.ones_like(land, dtype=bool)
    windows = tuple((start - 1, stop) for start, stop in WINDOWS)

    for i, date in enumerate(dates):
        raw, truth, ensemble = [read(baseline, field, (i, LEAD_SLICE))
                                for field in ('forecast', 'truth', 'forecast_members')]
        forecast_valid = land & np.isfinite(raw) & np.isfinite(ensemble).all(axis=-1)
        valid = forecast_valid & np.isfinite(truth)
        anchor = anchor_field(baseline, i, cells, truth.shape)
        original = read(baseline, 'corrected', i)
        if not equal(read(off, BEFORE_FIELD, i), original):
            raise ValueError(f'Disabled branch did not reproduce the baseline at {date:%Y-%m-%d}')
        before, after = [], []
        for dataset in (off, on):
            for field, reference in (('forecast', raw), ('truth', truth), ('forecast_members', ensemble)):
                if not equal(read(dataset, field, (i, LEAD_SLICE)), reference):
                    raise ValueError(f'Mismatched {field} at {date:%Y-%m-%d}')
            if (not equal(anchor_field(dataset, i, cells, truth.shape), anchor)
                    or not equal(read(dataset, 'corrected', (i, slice(0, 14))), original[:14])
                    or not equal(read(dataset, BEFORE_FIELD, (i, slice(0, 14))), original[:14])):
                raise ValueError(f'The frozen anchor or D1–14 changed at {date:%Y-%m-%d}')
            before.append(read(dataset, BEFORE_FIELD, (i, LEAD_SLICE)))
            after.append(read(dataset, 'corrected', (i, LEAD_SLICE)))
            if dataset is off or not swap_version:
                expected = apply_25mm_postprocessing(anchor, before[-1], ensemble, land, tile, windows)
                if not equal(after[-1], expected):
                    raise ValueError(f'25 mm postprocessing did not reproduce at {date:%Y-%m-%d}')
        for fields, name in ((before, 'on_minus_off_before_25mm'), (after, 'on_minus_off_after_25mm')):
            if not all(np.isfinite(field[valid]).all() for field in fields):
                raise ValueError(f'Missing rainfall on the common grid at {date:%Y-%m-%d}')
            balance_errors[name] = max(balance_errors[name],
                                       float(max_tile_error(*fields, full_grid, tile, WINDOWS)))

        probability = np.full((truth.shape[0], land.size), np.nan, dtype=np.float32)
        probability[:, cells] = read(on, PROBABILITY_FIELD, i)
        probability = probability.reshape(truth.shape)
        if (not np.isfinite(probability[valid]).all()
                or np.any((probability[valid] < 0) | (probability[valid] > 1))):
            raise ValueError(f'Invalid enabled-branch probabilities at {date:%Y-%m-%d}')
        probabilities.append(probability)
        local_events = ensemble[..., 1:] >= 30
        support = maximum_filter(local_events, size=(1, 3, 3, 1), mode='constant').mean(-1, dtype=np.float32)
        neighborhood.append(support)
        if swap_version:
            if not equal(before[0], before[1]):
                raise ValueError(f'The probability-only head changed rainfall before postprocessing at {date:%Y-%m-%d}')
            if not np.all((probability[forecast_valid] >= 0.) & (probability[forecast_valid] <= 1.)):
                raise ValueError(f'Missing swap probability on the forecast grid at {date:%Y-%m-%d}')
            for name, count in verify_swap_replay(
                    after[0], after[1], anchor, forecast_valid, truth, raw, support, probability,
                    tile, donor_fraction, max_gain, date, on[PAIR_DIGEST_FIELD][i]).items():
                swap_totals[name] += count
            forecast_days_without_truth += int(np.count_nonzero(forecast_valid & ~valid))
        observed_events.append(truth >= 30)
        observed_masks.append(valid)
        weak_control.append(raw < 30)

        grid_days += int(valid.sum())
        changed_before += int(np.count_nonzero(valid & (before[0] != before[1])))
        changed_after += int(np.count_nonzero(valid & (after[0] != after[1])))
        forecasts = (raw, ensemble.mean(axis=-1), *after)
        year_positions = (0, YEARS.index(str(date.year)))
        for j, field in enumerate(forecasts):
            for w, (start, end) in enumerate(PERIODS):
                section = slice(start - 15, end - 14)
                use = valid[section]
                for q, threshold in enumerate(THRESHOLDS):
                    result = count_events(field[section] >= threshold, truth[section] >= threshold, use)
                    events[list(year_positions), j, w, q] += result
                if w:
                    complete = use.all(axis=0)
                    error = (field[section, complete] - truth[section, complete]).sum(0, dtype=np.float64)
                    moments = (np.abs(error).sum(), np.square(error).sum(), error.size)
                    amounts[list(year_positions), j, w - 1] += moments

    if not grid_days or max(balance_errors.values()) > .01:
        raise ValueError(f'No common validation cells or tile/window conservation failed: {balance_errors}')
    daily, weekly, paired = [], [], []
    for y, year in enumerate(YEARS):
        for w, (start, end) in enumerate(PERIODS):
            group = dict(year=year, window=label(start, end))
            for q, threshold in enumerate(THRESHOLDS):
                rows = []
                for j, source in enumerate(sources):
                    h, f, m = events[y, j, w, q]
                    rows.append(dict(hits=int(h), false_alarms=int(f), misses=int(m), **scores(h, f, m)))
                    daily.append(dict(**group, threshold_mm_day=threshold, source=source, **rows[-1]))
                paired.append(dict(**group, threshold_mm_day=threshold,
                                   **{key + '_delta': rows[-1][key] - rows[-2][key]
                                      for key in rows[-1]}))
            if w:
                for j, source in enumerate(sources):
                    absolute, squared, n = amounts[y, j, w - 1]
                    weekly.append(dict(**group, source=source, valid_cells=int(n),
                                       MAE=absolute / n if n else None,
                                       RMSE=np.sqrt(squared / n) if n else None))

    probability_rows = []
    truth, valid, weak = map(np.stack, (observed_events, observed_masks, weak_control))
    probability_fields = (('daily_30mm_head', np.stack(probabilities)),
                          ('ec_perturbed_members_3x3', np.stack(neighborhood)))
    for year in YEARS:
        in_year = [i for i, date in enumerate(dates) if year == YEARS[0] or str(date.year) == year]
        for start, end in PERIODS:
            key = (in_year, slice(start - 15, end - 14))
            for region, use in (('all_valid', valid[key]), ('tp_below_30mm', valid[key] & weak[key])):
                n = int(use.sum())
                if not n:
                    continue
                events_in_region = truth[key]
                frequency = float(events_in_region[use].mean())
                for source, field in probability_fields:
                    metrics = risk_metrics(field[key], events_in_region, use, land, frequency)
                    probability_rows.append(dict(year=year, window=label(start, end), region=region,
                                                 source=source, valid_grid_days=n, **metrics))
    metadata = dict(checkpoint_step=step, base_sha256=on.daily_event_30mm_base_sha256,
                    daily_event_head_sha256=on.daily_event_30mm_checkpoint_sha256,
                    initializations_by_year={year: sum(str(date.year) == year for date in dates)
                                             for year in YEARS[1:]},
                    valid_grid_days=grid_days, threshold_mm_day=30, tile_size=tile,
                    off_reproduces_base=True, D1_D14_unchanged=True,
                    changed_grid_days_before_25mm=changed_before, changed_grid_days_after_25mm=changed_after,
                    postprocessing=POSTPROCESS_VERSION, max_tile_window_balance_error_mm=balance_errors)
    if swap_version:
        metadata.update(swap_postprocessing=swap_version, offline_replay_rainfall_matches=True,
                        offline_replay_swap_pairs_match=True, D43_D46_matches_off=True,
                        swaps_by_window=swap_totals, forecast_grid_days_without_truth=forecast_days_without_truth)
    return daily, weekly, paired, probability_rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('off', type=Path)
    parser.add_argument('on', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with nc.Dataset(args.baseline) as baseline, nc.Dataset(args.off) as off, nc.Dataset(args.on) as on:
        daily, weekly, paired, probability, metadata = compare(baseline, off, on)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (('daily_scores.csv', daily), ('weekly_amount.csv', weekly),
                           ('paired_differences.csv', paired), ('probability_skill.csv', probability)):
        write_csv(args.output_dir / filename, rows)
    (args.output_dir / 'verification_metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'[Daily 30 mm verification] {args.output_dir}')


if __name__ == '__main__':
    main()
