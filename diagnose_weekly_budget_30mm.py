"""Measure the 30 mm hit ceiling under fixed same-day grid-cell rain totals."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np

from data.rainfall_postprocess import POSTPROCESS_VERSION
from diagnose_rainfall_transitions import LEAD_SLICE, WINDOWS, input_layout, label, read, write_csv

YEARS = (2020, 2021)
THRESHOLD = 30.
COUNTS = ('valid_grid_days', 'complete_window_grid_days', 'misses_in_incomplete_windows',
          'hits', 'misses', 'misses_with_total_below_30mm', 'max_extra_hits_same_grid_total')


def window_counts(rain, truth, valid):
    complete = valid.all(axis=0)
    incomplete_misses = (valid & ~complete & (truth >= THRESHOLD) & (rain < THRESHOLD)).sum()
    rain, truth = rain[:, complete], truth[:, complete]
    observed = truth >= THRESHOLD
    hits = (observed & (rain >= THRESHOLD)).sum(axis=0)
    events = observed.sum(axis=0)
    misses = events - hits
    budget = rain.sum(axis=0, dtype=np.float64)
    # An ideal allocator spends 30 mm on each observed event until the budget runs out.
    capacity = np.floor(budget / THRESHOLD).astype(np.int64)
    extra_hits = np.minimum(events, capacity) - hits
    return (valid.sum(), rain.size, incomplete_misses, hits.sum(), misses.sum(),
            misses[budget < THRESHOLD].sum(), extra_hits.sum())


def collect(dataset):
    if (getattr(dataset, 'temporal_allocation_arm', None) != 'same_day'
            or getattr(dataset, 'rainfall_postprocessing', None) != POSTPROCESS_VERSION):
        raise ValueError('Expected the same-day temporal allocation product after 25 mm postprocessing')
    dates, _, _, land, _ = input_layout(dataset)
    if {init.year for init in dates} != set(YEARS):
        raise ValueError('Expected both development years, 2020 and 2021')

    totals = {year: np.zeros((len(WINDOWS), len(COUNTS)), dtype=np.int64) for year in YEARS}
    initializations = dict.fromkeys(YEARS, 0)
    for i, init in enumerate(dates):
        key = (i, LEAD_SLICE)
        rain, truth, raw, members = (read(dataset, field, key) for field in
                                     ('corrected', 'truth', 'forecast', 'forecast_members'))
        valid = land & np.isfinite(truth) & np.isfinite(raw) & np.isfinite(members).all(axis=-1)
        if not np.all(np.isfinite(rain[valid]) & (rain[valid] >= 0.)):
            raise ValueError(f'Invalid corrected rainfall on the verification grid for {init:%Y-%m-%d}')
        initializations[init.year] += 1
        for w, (first, last) in enumerate(WINDOWS):
            leads = slice(first - 15, last - 14)
            totals[init.year][w] += window_counts(rain[leads], truth[leads], valid[leads])
    return totals, initializations


def summarize(totals, initializations):
    periods = ((15, 46), *WINDOWS)
    combined = sum(totals.values())
    counts_by_year = {'2020-2021': combined, **{str(year): counts for year, counts in totals.items()}}
    samples_by_year = {'2020-2021': sum(initializations.values()),
                       **{str(year): count for year, count in initializations.items()}}
    for year, windows in counts_by_year.items():
        # Pool the individual window results; a grid cell cannot borrow rain from another window.
        for period, values in zip(periods, (windows.sum(axis=0), *windows)):
            counts = dict(zip(COUNTS, map(int, values)))
            misses = counts['misses']
            blocked = counts['misses_with_total_below_30mm']
            extra_hits = counts['max_extra_hits_same_grid_total']
            yield dict(year=year, window=label(*period), initializations=samples_by_year[year],
                       **counts, blocked_fraction=blocked / misses if misses else None,
                       max_recoverable_fraction=extra_hits / misses if misses else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=int, default=1, help='Base model run number (default: 1)')
    parser.add_argument('--experiment', type=int, default=1, help='Temporal allocation experiment number (default: 1)')
    args = parser.parse_args()
    if min(args.run, args.experiment) < 1:
        parser.error('--run and --experiment must be positive')

    root = Path(__file__).resolve().parent
    experiment = root / 'results' / str(args.run) / 'temporal_allocation' / str(args.experiment)
    prediction = experiment / 'predictions' / 'same_day' / 'global_corrected.nc'
    if not prediction.is_file():
        parser.error(f'Same-day prediction file does not exist: {prediction}')
    print(f'[Weekly budget 30 mm] Reading {prediction}', flush=True)
    with nc.Dataset(prediction) as dataset:
        totals, initializations = collect(dataset)
    rows = list(summarize(totals, initializations))
    if any(row['complete_window_grid_days'] == 0 for row in rows):
        raise ValueError('No complete verification windows for at least one year and lead window')
    output = experiment / 'same_day_weekly_budget_30mm.csv'
    with TemporaryDirectory(prefix='.weekly-budget-', dir=experiment) as pending:
        temporary_csv = Path(pending) / output.name
        write_csv(temporary_csv, rows)
        temporary_csv.replace(output)
    print(f'[Complete] weekly budget 30 mm: {output}', flush=True)


if __name__ == '__main__':
    main()
