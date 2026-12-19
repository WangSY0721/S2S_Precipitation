"""Compare paired daily rain decoders and score their auxiliary predictions."""
import argparse
from datetime import timedelta
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from data.rainfall_postprocess import POSTPROCESS_VERSION
from diagnose_daily_event_30mm import BOOTSTRAP_DAYS, BOOTSTRAP_DRAWS, SEED, metrics, select_at_quota
from diagnose_rainfall_transitions import input_layout, label, read, write_csv
from modules.gridcell_shares import BASELINE_FIELD as SHARES_BASELINE_FIELD
from modules.gridcell_shares import LEADS, WINDOWS as MODEL_WINDOWS
from modules.joint_daily_rain import (
    ARMS, BASELINE_FIELD, CONDITIONAL_THRESHOLD, CONTROL_FIELD, EXCESS_FIELD, FALSE_ALARM_TOLERANCE_PERCENT,
    LEAD_DIM, PROBABILITY_FIELD, THRESHOLD_DIM, THRESHOLDS,
)
from plot_lead_adaptive_metrics import fss_components
from replay_share_concentration import DIAGNOSTICS, at_false_alarm_budget, validation_layout
from verify_gridcell_shares import ACTIVE, BALANCE_TOLERANCE_MM, OUTSIDE, PERIODS, WINDOWS
from verify_holdout_30mm import sum_errors
from verify_rainfall_changes import count_events
from verify_temporal_allocation import FSS_WINDOWS, IDENTITY_FIELDS, YEARS, summarize

SOURCES = ('same_day', 'gridcell_shares', *ARMS)
CONTRASTS = tuple((reference, ARMS[1]) for reference in SOURCES[:-1]) + (('same_day', ARMS[0]),)
PROBABILITY_BINS = np.array([0., .01, .025, .05, .1, .2, .4, .6, .8, 1.])
PRIMARY_WINDOW = (15, 35)


def aligned_layout(same_day, shares, decoded, training):
    dates, *grid = input_layout(same_day)
    if {str(date.year) for date in dates} != set(YEARS[1:]):
        raise ValueError('Expected both development years, 2020 and 2021')
    identity = {name: same_day.getncattr(name) for name in IDENTITY_FIELDS}
    for ds, layout in ((shares, validation_layout(shares)), (decoded, input_layout(decoded))):
        if (layout[0] != dates or not all(np.array_equal(a, b) for a, b in zip(grid, layout[1:]))
                or any(ds.getncattr(name) != value for name, value in identity.items())):
            raise ValueError('Expected shared dates, grid, masks and same-day model weights')
    for ds in (same_day, decoded):
        if (getattr(ds, 'temporal_allocation_arm', None) != 'same_day'
                or getattr(ds, 'rainfall_postprocessing', None) != POSTPROCESS_VERSION):
            raise ValueError('Expected the repaired same-day baseline and its allocation weights')
    for attr, key in (('temporal_allocation_base_sha256', 'base_checkpoint_sha256'),
                      ('temporal_allocation_checkpoint_sha256', 'temporal_allocation_checkpoint_sha256'),
                      ('training_normalization_sha256', 'training_normalization_sha256'),
                      ('checkpoint_step', 'base_checkpoint_step')):
        if identity[attr] != training[key]:
            raise ValueError(f'Frozen inference weights differ from training metadata for {attr}')
    if (training['training_leads_inclusive'] != list(LEADS)
            or training['thresholds_mm_day'] != list(THRESHOLDS)
            or training['conditional_threshold_mm_day'] != CONDITIONAL_THRESHOLD
            or training['false_alarm_tolerance_percent'] != FALSE_ALARM_TOLERANCE_PERCENT):
        raise ValueError('Unexpected training thresholds, leads or false-alarm tolerance')
    land = grid[2]
    auxiliary_shape = (len(dates), LEADS[1] - LEADS[0] + 1)
    if (not np.array_equal(decoded[LEAD_DIM][:], np.arange(LEADS[0], LEADS[1] + 1))
            or not np.array_equal(decoded[THRESHOLD_DIM][:], THRESHOLDS)
            or decoded[PROBABILITY_FIELD].shape != (*auxiliary_shape, len(THRESHOLDS), *land.shape)
            or decoded[EXCESS_FIELD].shape != (*auxiliary_shape, *land.shape)
            or any(decoded[field].shape != decoded['corrected'].shape for field in (BASELINE_FIELD, CONTROL_FIELD))):
        raise ValueError('Unexpected daily decoder fields or coordinates')
    identity['joint_daily_rain_checkpoint_sha256'] = decoded.getncattr('joint_daily_rain_checkpoint_sha256')
    identity['gridcell_shares_checkpoint_sha256'] = shares.getncattr('gridcell_shares_checkpoint_sha256')
    return dates, land, {key: value.item() if hasattr(value, 'item') else value for key, value in identity.items()}


def read_sample(same_day, shares, decoded, i, init, land):
    key = (i, ACTIVE)
    raw, members, truth = (read(same_day, name, key) for name in ('forecast', 'forecast_members', 'truth'))
    baseline = read(same_day, 'corrected', i)
    for ds, reference_field in ((shares, SHARES_BASELINE_FIELD), (decoded, BASELINE_FIELD)):
        if not np.allclose(read(ds, reference_field, i), baseline, atol=1e-4, rtol=0., equal_nan=True):
            raise ValueError(f'Archived same-day forecast did not reproduce on {init:%Y-%m-%d}')
        for name, expected in (('forecast', raw), ('forecast_members', members), ('truth', truth)):
            if not np.array_equal(read(ds, name, key), expected, equal_nan=True):
                raise ValueError(f'{name} differs on {init:%Y-%m-%d}')
    forecasts = [baseline[ACTIVE], read(shares, 'corrected', key)]
    outside = baseline[OUTSIDE]
    saved_baseline = read(decoded, BASELINE_FIELD, i)
    saved_active = saved_baseline[ACTIVE]
    forecast_valid = land & np.isfinite(raw) & np.isfinite(members).all(axis=-1)
    for arm, field in zip(ARMS, (CONTROL_FIELD, 'corrected')):
        amount = read(decoded, field, i)
        if (not np.array_equal(amount[OUTSIDE], saved_baseline[OUTSIDE], equal_nan=True)
                or not np.allclose(amount[OUTSIDE], outside, atol=1e-4, rtol=0., equal_nan=True)):
            raise ValueError(f'{arm} changed D1–14 or D43–46 on {init:%Y-%m-%d}')
        forecasts.append(amount[ACTIVE])
    for amount in forecasts:
        use = amount[forecast_valid]
        if not np.all(np.isfinite(use) & (use >= 0.)):
            raise ValueError(f'Invalid daily rain forecast on {init:%Y-%m-%d}')
    probability, excess = (read(decoded, field, i) for field in (PROBABILITY_FIELD, EXCESS_FIELD))
    balance = np.zeros(len(ARMS))
    auxiliary_valid = np.zeros_like(forecast_valid)
    feasible = np.zeros_like(forecast_valid)
    for start, stop in MODEL_WINDOWS:
        leads = slice(start - ACTIVE.start, stop - ACTIVE.start)
        complete = forecast_valid[leads].all(axis=0)
        original = saved_active[leads]
        auxiliary_valid[leads] = complete
        feasible[leads] = complete & (original.sum(axis=0, dtype=np.float64) >= CONDITIONAL_THRESHOLD)
        for a, amount in enumerate(forecasts[-len(ARMS):]):
            current = amount[leads]
            if not np.array_equal(current[:, ~complete], original[:, ~complete], equal_nan=True):
                raise ValueError(f'{ARMS[a]} changed an incomplete window on {init:%Y-%m-%d}')
            delta = current[:, complete].astype(np.float64) - original[:, complete]
            balance[a] = max(balance[a], float(np.abs(delta.sum(axis=0)).max(initial=0.)))
    finite = np.isfinite(probability)
    good_probabilities = probability[finite]
    if (not np.array_equal(finite, np.broadcast_to(auxiliary_valid[:, None], probability.shape))
            or not np.all((good_probabilities >= 0.) & (good_probabilities <= 1.))
            or np.any(probability[:, 1:] > probability[:, :-1])
            or not np.array_equal(np.isfinite(excess), auxiliary_valid) or np.any(excess[auxiliary_valid] < 0.)):
        raise ValueError(f'Invalid auxiliary predictions on {init:%Y-%m-%d}')
    valid = forecast_valid & np.isfinite(truth)
    return forecasts, valid, feasible, truth, probability, excess, auxiliary_valid & valid, balance


def probability_counts(probability, observed):
    bins = np.searchsorted(PROBABILITY_BINS[1:-1], probability, side='right')
    nbins = len(PROBABILITY_BINS) - 1
    return np.stack([np.bincount(bins, weights=weights, minlength=nbins) for weights in
                     (None, probability, observed, (probability - observed) ** 2)], axis=-1)


def collect(same_day, shares, decoded, dates, land):
    scope = (len(dates), len(PERIODS))
    shape = (*scope, len(SOURCES))
    counts = np.zeros((*shape, len(THRESHOLDS), 3), dtype=np.int64)
    ranking = np.zeros((*shape, len(DIAGNOSTICS), 3), dtype=np.int64)
    fss = np.zeros((*shape, len(FSS_WINDOWS), 2))
    weekly = np.zeros((len(dates), len(WINDOWS), len(SOURCES), 3))
    probability = np.zeros((*scope, len(THRESHOLDS), len(PROBABILITY_BINS) - 1, 4))
    auxiliary_ranking = np.zeros((*scope, len(DIAGNOSTICS), 3), dtype=np.int64)
    conditional = np.zeros((*scope, 3))
    limited_misses = np.zeros((*shape, 2), dtype=np.int64)
    balance = np.zeros(len(ARMS))
    manifest = []
    for i, init in enumerate(dates):
        amounts, valid, feasible, truth, probs, excess, prob_valid, sample_balance = read_sample(
            same_day, shares, decoded, i, init, land)
        balance = np.maximum(balance, sample_balance)
        manifest.append(dict(init_date=init.date().isoformat(), year=str(init.year),
                             last_valid_date=(init + timedelta(days=45)).date().isoformat(),
                             valid_grid_days=int(valid.sum()), valid_auxiliary_grid_days=int(prob_valid.sum())))
        for p, (start, stop) in enumerate(PERIODS):
            leads = slice(start - LEADS[0], stop - LEADS[0] + 1)
            observed, mask, probability_mask = truth[leads], valid[leads], prob_valid[leads]
            strong = observed >= CONDITIONAL_THRESHOLD
            alerts = (amounts[0][leads] >= CONDITIONAL_THRESHOLD) & mask
            forecast_budget = int(alerts.sum())
            false_alarm_budget = int((alerts & ~strong).sum())
            for s, field in enumerate(amounts):
                amount = field[leads]
                for q, threshold in enumerate(THRESHOLDS):
                    counts[i, p, s, q] = count_events(amount >= threshold, observed >= threshold, mask)
                selected, _, _ = select_at_quota(amount, mask, forecast_budget)
                ranking[i, p, s, 0] = count_events(selected, strong, mask)
                ranking[i, p, s, 1] = at_false_alarm_budget(amount, strong, mask, false_alarm_budget)
                missed = mask & strong & (amount < CONDITIONAL_THRESHOLD)
                limited_misses[i, p, s] = (np.count_nonzero(missed & ~probability_mask),
                                          np.count_nonzero(missed & probability_mask & ~feasible[leads]))
                for w, width in enumerate(FSS_WINDOWS):
                    error, scale = fss_components(amount, observed, mask, threshold=CONDITIONAL_THRESHOLD, window=width)
                    fss[i, p, s, w] = error.sum(), scale.sum()
                if (start, stop) in WINDOWS:
                    weekly[i, WINDOWS.index((start, stop)), s] = sum_errors(amount, observed, mask)
            for q, threshold in enumerate(THRESHOLDS):
                values = probs[leads, q][probability_mask]
                probability[i, p, q] = probability_counts(values, observed[probability_mask] >= threshold)
            prob30 = probs[leads, THRESHOLDS.index(CONDITIONAL_THRESHOLD)]
            restricted_alerts = alerts & probability_mask
            chosen, _, _ = select_at_quota(prob30, probability_mask, int(restricted_alerts.sum()))
            auxiliary_ranking[i, p, 0] = count_events(chosen, strong, probability_mask)
            auxiliary_ranking[i, p, 1] = at_false_alarm_budget(
                prob30, strong, probability_mask, int((restricted_alerts & ~strong).sum()))
            positive = strong & probability_mask
            error = excess[leads][positive] - (observed[positive] - CONDITIONAL_THRESHOLD)
            conditional[i, p] = np.abs(error).sum(), error.sum(), len(error)
    if balance.max() > BALANCE_TOLERANCE_MM:
        raise ValueError(f'Grid-cell window conservation failed: {dict(zip(ARMS, balance.tolist()))}')
    if not counts.any() or not probability[..., 0].any():
        raise ValueError('No usable daily rain or auxiliary verification samples')
    return counts, ranking, fss, weekly, probability, auxiliary_ranking, conditional, limited_misses, balance, manifest


def auxiliary_reports(dates, probability, ranking, conditional, limited_misses, daily):
    scores, reliability, rankings, intensity, misses = [], [], [], [], []
    for year in YEARS:
        use = np.array([year == YEARS[0] or str(date.year) == year for date in dates])
        for p, period in enumerate(PERIODS):
            scope = dict(year=year, window=label(*period))
            for threshold, bins in zip(THRESHOLDS, probability[use, p].sum(axis=0)):
                n, forecast, observed, squared = bins.sum(axis=0)
                row = dict(**scope, threshold_mm_day=threshold)
                scores.append(dict(**row, valid_grid_days=int(n), observed_events=int(observed),
                                   forecast_mean=float(forecast / n) if n else None,
                                   observed_frequency=float(observed / n) if n else None,
                                   brier=float(squared / n) if n else None))
                for low, high, (count, sum_p, events, _) in zip(PROBABILITY_BINS, PROBABILITY_BINS[1:], bins):
                    reliability.append(dict(**row, bin_low=low, bin_high=high, valid_grid_days=int(count),
                                            mean_probability=float(sum_p / count) if count else None,
                                            observed_frequency=float(events / count) if count else None))
            rankings.extend(dict(**scope, threshold_mm_day=CONDITIONAL_THRESHOLD, diagnostic=mode, **metrics(count))
                            for mode, count in zip(DIAGNOSTICS, ranking[use, p].sum(axis=0)))
            absolute, signed, n = conditional[use, p].sum(axis=0)
            intensity.append(dict(**scope, threshold_mm_day=CONDITIONAL_THRESHOLD, observed_events=int(n),
                                  conditional_excess_MAE=float(absolute / n) if n else None,
                                  conditional_excess_bias=float(signed / n) if n else None))
            for source, (incomplete, below_threshold) in zip(SOURCES, limited_misses[use, p].sum(axis=0)):
                misses.append(dict(**scope, source=source, threshold_mm_day=CONDITIONAL_THRESHOLD,
                                   misses_with_incomplete_window=int(incomplete),
                                   misses_with_complete_budget_below_30mm=int(below_threshold)))
    return dict(probability_scores=scores, probability_reliability=reliability, probability_ranking=rankings,
                conditional_intensity=intensity, budget_limited_misses=misses, primary_acceptance=acceptance(daily))


def acceptance(daily, candidates=ARMS, threshold=CONDITIONAL_THRESHOLD):
    primary = {(row['year'], row['source']): row for row in daily
               if row['window'] == label(*PRIMARY_WINDOW) and row['threshold_mm_day'] == threshold}
    rows = []
    for year in YEARS[1:]:
        baseline = primary[year, 'same_day']
        limit = baseline['false_alarms'] * (100 + FALSE_ALARM_TOLERANCE_PERCENT) // 100
        for arm in candidates:
            candidate = primary[year, arm]
            hits_delta = candidate['hits'] - baseline['hits']
            ts_delta = candidate['TS'] - baseline['TS']
            within = candidate['false_alarms'] <= limit
            rows.append(dict(year=year, window=label(*PRIMARY_WINDOW), threshold_mm_day=threshold,
                             candidate=arm, reference_false_alarms=baseline['false_alarms'], false_alarm_limit=limit,
                             false_alarms=candidate['false_alarms'], within_false_alarm_limit=within,
                             hits_delta=hits_delta, TS_delta=ts_delta, passes=within and hits_delta > 0 and ts_delta > 0.))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('same_day', 'shares', 'decoded'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    training = json.loads(args.training.read_text(encoding='utf-8'))
    with nc.Dataset(args.same_day) as same_day, nc.Dataset(args.shares) as shares, nc.Dataset(args.decoded) as decoded:
        dates, land, identity = aligned_layout(same_day, shares, decoded, training)
        counts, rank, fss, weekly, probs, prob_rank, conditional, misses, balance, manifest = collect(
            same_day, shares, decoded, dates, land)
    daily, paired, amounts, event_rows, fss_rows, lengths = summarize(
        dates, counts, rank, fss, weekly, periods=PERIODS, windows=WINDOWS, sources=SOURCES,
        contrasts=CONTRASTS, diagnostic_names=DIAGNOSTICS)
    reports = auxiliary_reports(dates, probs, prob_rank, conditional, misses, daily)
    metadata = dict(primary_window=label(*PRIMARY_WINDOW), primary_threshold_mm_day=CONDITIONAL_THRESHOLD,
                    primary_contrast='joint_daily_rain vs same_day', training_leads_inclusive=list(LEADS),
                    evaluation_split='validation', false_alarm_tolerance_percent=FALSE_ALARM_TOLERANCE_PERCENT,
                    primary_passes_both_years=all(row['passes'] for row in reports['primary_acceptance']
                                                  if row['candidate'] == ARMS[1]),
                    max_cell_window_balance_error_mm=dict(zip(ARMS, balance.tolist())),
                    cell_window_tolerance_mm=BALANCE_TOLERANCE_MM,
                    same_day_reproduced=True, excluded_leads_match_same_day=True,
                    initializations_by_year={year: sum(row['year'] == year for row in manifest) for year in YEARS[1:]},
                    valid_grid_days=sum(row['valid_grid_days'] for row in manifest),
                    probability_sample='Complete forecast windows on the common valid land mask',
                    ranking_budgets='Same-day forecasts or false alarms per initialization and period',
                    bootstrap=dict(method='paired circular moving blocks within each year', target_days=BOOTSTRAP_DAYS,
                                   initializations_per_block=lengths, replicates=BOOTSTRAP_DRAWS, seed=SEED), **identity)
    output = args.output_dir
    output.mkdir(parents=True)
    reports.update(daily_scores=daily, paired_differences=paired, weekly_amount=amounts, event_diagnostics=event_rows,
                   spatial_fss=fss_rows, sample_manifest=manifest)
    for name, rows in reports.items():
        write_csv(output / f'{name}.csv', rows)
    for name, record in (('verification_metadata', metadata), ('training', training)):
        (output / f'{name}.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(f"[Joint daily rain verification] {output} primary_passes_both_years={metadata['primary_passes_both_years']}",
          flush=True)


if __name__ == '__main__':
    main()
