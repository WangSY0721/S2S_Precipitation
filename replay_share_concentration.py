"""Test fixed concentration exponents on the saved D15–42 rain shares."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np

from data.rainfall_postprocess import POSTPROCESS_VERSION
from diagnose_daily_event_30mm import BOOTSTRAP_DAYS, BOOTSTRAP_DRAWS, SEED, select_at_quota
from diagnose_rainfall_transitions import input_layout, read, write_csv
from modules.adaptive_concentration import (
    BEFORE_FIELD as ADAPTIVE_BEFORE_FIELD, EXPONENT_FIELD, EXPONENT_MAX, EXPONENT_MIN,
)
from modules.gridcell_shares import BASELINE_FIELD, LEADS, WINDOWS as MODEL_WINDOWS
from plot_lead_adaptive_metrics import fss_components
from run_pipeline import allocate_run
from verify_gridcell_shares import ACTIVE, BALANCE_TOLERANCE_MM, PERIODS, WINDOWS
from verify_holdout_30mm import sum_errors
from verify_rainfall_changes import count_events
from verify_temporal_allocation import FSS_WINDOWS, THRESHOLDS, YEARS, summarize

EXPONENTS = (1.25, 1.5, 2., 2.5, 3.)
REPLAYS = {f'power_{power:g}': power for power in EXPONENTS}
SOURCES = ('same_day', 'gridcell_shares', *REPLAYS)
CONTRASTS = tuple((reference, candidate) for candidate in REPLAYS
                  for reference in ('gridcell_shares', 'same_day'))
DIAGNOSTICS = ('same_count_as_same_day', 'same_false_alarms_as_same_day')


def replay(rain, forecast_valid, power):
    """Raise daily shares to a power and renormalize within each cell and window."""
    result = rain.copy()
    max_balance = 0.
    for start, stop in MODEL_WINDOWS:
        leads = slice(start - ACTIVE.start, stop - ACTIVE.start)
        complete = forecast_valid[leads].all(axis=0)
        original = rain[leads][:, complete].astype(np.float64)
        total = original.sum(axis=0)
        # Dry windows have zero weight and stay dry after normalization.
        share = np.divide(original, total, out=np.zeros_like(original), where=total > 0.)
        weight = np.power(share, power)
        weight_sum = weight.sum(axis=0)
        redistributed = np.divide(weight * total, weight_sum, out=np.zeros_like(weight),
                                  where=weight_sum > 0.).astype(rain.dtype)
        result[leads][:, complete] = redistributed
        delta = redistributed.astype(np.float64).sum(axis=0) - total
        max_balance = max(max_balance, float(np.abs(delta).max(initial=0.)))
    return result, max_balance


def at_false_alarm_budget(amount, observed, valid, budget):
    """Score a stable rank prefix with exactly the reference number of false alarms."""
    values, truth = amount[valid], observed[valid]
    order = np.argsort(-values, kind='stable')
    events = truth[order]
    false_positions = np.flatnonzero(~events)
    # Stop before the next false alarm, breaking score ties in grid-day order.
    end = false_positions[budget] if budget < false_positions.size else len(events)
    hits = int(events[:end].sum())
    return hits, int(end) - hits, int(events.sum()) - hits


def validation_layout(dataset):
    layout = input_layout(dataset)
    if ({str(date.year) for date in layout[0]} != set(YEARS[1:])
            or tuple(getattr(dataset, 'gridcell_shares_leads', ())) != LEADS
            or getattr(dataset, 'temporal_allocation_arm', None) != 'same_day'
            or getattr(dataset, 'rainfall_postprocessing', None) != POSTPROCESS_VERSION
            or BASELINE_FIELD not in dataset.variables
            or dataset[BASELINE_FIELD].shape != dataset['corrected'].shape):
        raise ValueError('Expected the paired D15–42 grid-cell shares validation forecast')
    return layout


def read_adaptive(dataset, i, reference, baseline, common, forecast_valid, init):
    key = (i, ACTIVE)
    for name, expected in common:
        if not np.array_equal(read(dataset, name, key), expected, equal_nan=True):
            raise ValueError(f'Adaptive predictions use different {name} on {init:%Y-%m-%d}')
    if not np.allclose(read(dataset, BASELINE_FIELD, key), baseline, atol=1e-4, rtol=0., equal_nan=True):
        raise ValueError(f'Same-day forecast did not reproduce on {init:%Y-%m-%d}')
    before = read(dataset, ADAPTIVE_BEFORE_FIELD, i)
    after = read(dataset, 'corrected', i)
    if not np.allclose(before, reference, atol=1e-4, rtol=0., equal_nan=True):
        raise ValueError(f'Saved frozen share forecast did not reproduce on {init:%Y-%m-%d}')
    early = slice(None, ACTIVE.start)
    tail = slice(ACTIVE.stop, None)
    for excluded in (early, tail):
        if not np.array_equal(before[excluded], after[excluded], equal_nan=True):
            raise ValueError(f'Adaptive concentration changed excluded leads on {init:%Y-%m-%d}')
    before, after = before[ACTIVE], after[ACTIVE]
    use = after[forecast_valid]
    if not np.all(np.isfinite(use) & (use >= 0.)):
        raise ValueError(f'Invalid adaptive rainfall on {init:%Y-%m-%d}')
    powers = read(dataset, EXPONENT_FIELD, i)
    max_balance = 0.
    for w, (start, stop) in enumerate(MODEL_WINDOWS):
        leads = slice(start - ACTIVE.start, stop - ACTIVE.start)
        complete = forecast_valid[leads].all(axis=0)
        if not np.array_equal(before[leads][:, ~complete], after[leads][:, ~complete], equal_nan=True):
            raise ValueError(f'Adaptive concentration changed an incomplete window on {init:%Y-%m-%d}')
        original = before[leads][:, complete].astype(np.float64)
        delta = after[leads][:, complete].astype(np.float64) - original
        max_balance = max(max_balance, float(np.abs(delta.sum(axis=0)).max(initial=0.)))
        wet = np.zeros_like(complete)
        wet[complete] = original.sum(axis=0) > 0.
        power = powers[w][wet]
        if (not np.array_equal(np.isfinite(powers[w]), wet)
                or not np.all((power >= EXPONENT_MIN) & (power <= EXPONENT_MAX))):
            raise ValueError(f'Invalid adaptive concentration exponents on {init:%Y-%m-%d}')
    changed = int(np.count_nonzero((after != before) & forecast_valid))
    return after, max_balance, changed


def collect(dataset, dates, land, *, replays=REPLAYS, adaptive=None):
    candidates = tuple(replays) + (('adaptive_concentration',) if adaptive is not None else ())
    shape = (len(dates), len(PERIODS), 2 + len(candidates))
    counts = np.zeros((*shape, len(THRESHOLDS), 3), dtype=np.int64)
    diagnostic = np.zeros((*shape, len(DIAGNOSTICS), 3), dtype=np.int64)
    neighborhood = np.zeros((*shape, len(FSS_WINDOWS), 2))
    weekly = np.zeros((len(dates), len(WINDOWS), shape[-1], 3))
    max_balance = dict.fromkeys(candidates, 0.)
    changed = dict.fromkeys(candidates, 0)
    manifest = []

    for i, init in enumerate(dates):
        key = (i, ACTIVE)
        raw, members, truth, baseline, rain = (read(dataset, name, key) for name in
                                               ('forecast', 'forecast_members', 'truth', BASELINE_FIELD, 'corrected'))
        forecast_valid = land & np.isfinite(raw) & np.isfinite(members).all(axis=-1)
        valid = forecast_valid & np.isfinite(truth)
        for field in (baseline, rain):
            use = field[forecast_valid]
            if not np.all(np.isfinite(use) & (use >= 0.)):
                raise ValueError(f'Invalid saved rainfall on {init:%Y-%m-%d}')
        forecasts = [baseline, rain]
        for name, power in replays.items():
            concentrated, balance = replay(rain, forecast_valid, power)
            max_balance[name] = max(max_balance[name], balance)
            changed[name] += int(np.count_nonzero((concentrated != rain) & forecast_valid))
            forecasts.append(concentrated)
        if adaptive is not None:
            common = (('forecast', raw), ('forecast_members', members), ('truth', truth))
            amount, balance, cells = read_adaptive(adaptive, i, read(dataset, 'corrected', i),
                                                   baseline, common, forecast_valid, init)
            max_balance['adaptive_concentration'] = max(max_balance['adaptive_concentration'], balance)
            changed['adaptive_concentration'] += cells
            forecasts.append(amount)
        manifest.append(dict(init_date=init.date().isoformat(), year=str(init.year),
                             valid_grid_days=int(valid.sum()),
                             forecast_grid_days_without_truth=int((forecast_valid & ~valid).sum())))

        for p, (first, last) in enumerate(PERIODS):
            leads = slice(first - LEADS[0], last - LEADS[0] + 1)
            mask, observed = valid[leads], truth[leads]
            strong = observed >= 30.
            alerts = (baseline[leads] >= 30.) & mask
            forecast_budget = int(alerts.sum())
            false_alarm_budget = int((alerts & ~strong).sum())
            for s, field in enumerate(forecasts):
                amount = field[leads]
                for q, threshold in enumerate(THRESHOLDS):
                    counts[i, p, s, q] = count_events(amount >= threshold, observed >= threshold, mask)
                selected, _, _ = select_at_quota(amount, mask, forecast_budget)
                diagnostic[i, p, s, 0] = count_events(selected, strong, mask)
                diagnostic[i, p, s, 1] = at_false_alarm_budget(amount, strong, mask, false_alarm_budget)
                for f, width in enumerate(FSS_WINDOWS):
                    error, scale = fss_components(amount, observed, mask, threshold=30., window=width)
                    neighborhood[i, p, s, f] = error.sum(), scale.sum()
                if (first, last) in WINDOWS:
                    weekly[i, WINDOWS.index((first, last)), s] = sum_errors(amount, observed, mask)
    if max(max_balance.values()) > BALANCE_TOLERANCE_MM:
        raise ValueError(f'Grid-cell window conservation failed: {max_balance}')
    if not counts.any():
        raise ValueError('No valid verification events')
    return counts, diagnostic, neighborhood, weekly, manifest, max_balance, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=int, default=1, help='Base run number')
    parser.add_argument('--experiment', type=int, default=1, help='Completed grid-cell shares experiment number')
    args = parser.parse_args()
    if min(args.run, args.experiment) < 1:
        parser.error('--run and --experiment must be positive')
    root = Path(__file__).resolve().parent
    experiment = root / 'results' / str(args.run) / 'gridcell_shares' / str(args.experiment)
    prediction = experiment / 'predictions' / 'global_corrected.nc'
    if not prediction.is_file():
        parser.error(f'Completed grid-cell shares prediction missing: {prediction}')
    print(f'[Share concentration replay] Reading {prediction}', flush=True)
    with nc.Dataset(prediction) as dataset:
        dates, _, _, land, _ = validation_layout(dataset)
        digest = dataset.getncattr('gridcell_shares_checkpoint_sha256')
        counts, diagnostic, neighborhood, weekly, manifest, max_balance, changed = collect(dataset, dates, land)
    daily, paired, amounts, event_rows, fss_rows, lengths = summarize(
        dates, counts, diagnostic, neighborhood, weekly, periods=PERIODS, windows=WINDOWS,
        sources=SOURCES, contrasts=CONTRASTS, diagnostic_names=DIAGNOSTICS)
    metadata = dict(prediction=str(prediction), gridcell_shares_checkpoint_sha256=digest,
                    evaluation_split='validation', primary_window='D15-35', primary_threshold_mm_day=30,
                    applied_leads_inclusive=LEADS, exponents_by_source={'gridcell_shares': 1., **REPLAYS},
                    application='Normalize powered shares within each grid-cell forecast window using forecast validity only',
                    ranking_budgets='Same-day 30 mm forecast count and false-alarm count per initialization and evaluated window',
                    false_alarm_matching='Rank prefix ending before the next false alarm, with stable lead and grid ordering at ties',
                    initializations_by_year={year: sum(row['year'] == year for row in manifest) for year in YEARS[1:]},
                    valid_grid_days=sum(row['valid_grid_days'] for row in manifest),
                    bootstrap=dict(method='paired circular moving blocks within each year', target_days=BOOTSTRAP_DAYS,
                                   initializations_per_block=lengths, replicates=BOOTSTRAP_DRAWS, seed=SEED),
                    max_cell_window_balance_error_mm=max_balance, changed_grid_days=changed)
    attempt = allocate_run(experiment / 'share_concentration_replay')
    output = attempt / 'verification'
    with TemporaryDirectory(prefix='.verify-', dir=attempt) as pending:
        report = Path(pending) / 'verification'
        report.mkdir()
        for name, rows in (('daily_scores', daily), ('paired_differences', paired), ('weekly_amount', amounts),
                           ('event_diagnostics', event_rows), ('spatial_fss', fss_rows), ('sample_manifest', manifest)):
            write_csv(report / f'{name}.csv', rows)
        (report / 'verification_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        report.replace(output)
    print(f'[Complete] share concentration replay: {output}', flush=True)


if __name__ == '__main__':
    main()
