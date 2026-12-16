"""Verify adaptive concentration against the frozen, fixed-2.0 and same-day products."""
import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from diagnose_daily_event_30mm import BOOTSTRAP_DAYS, BOOTSTRAP_DRAWS, SEED, bootstrap_by_year, paired_intervals
from diagnose_rainfall_transitions import label, read, write_csv
from modules.adaptive_concentration import BEFORE_FIELD, EXPONENT_FIELD
from modules.gridcell_shares import LEADS
from replay_share_concentration import DIAGNOSTICS, PERIODS, WINDOWS, collect, validation_layout
from verify_temporal_allocation import IDENTITY_FIELDS, YEARS, summarize

REPLAYS = {'power_2': 2.}
SOURCES = ('same_day', 'gridcell_shares', *REPLAYS, 'adaptive_concentration')
CONTRASTS = tuple((reference, SOURCES[-1]) for reference in SOURCES[:-1])


def aligned_layout(reference, adaptive, training):
    dates, *grid = validation_layout(reference)
    other, *candidate_grid = validation_layout(adaptive)
    if dates != other or not all(np.array_equal(first, second) for first, second in zip(grid, candidate_grid)):
        raise ValueError('Expected the same verification dates, coordinates and mask')
    attributes = (*IDENTITY_FIELDS, 'gridcell_shares_checkpoint_sha256')
    identity = {name: reference.getncattr(name) for name in attributes}
    if any(adaptive.getncattr(name) != value for name, value in identity.items()):
        raise ValueError('Adaptive forecast does not share the expected frozen weights')
    for attribute, training_key in (
            ('temporal_allocation_base_sha256', 'base_checkpoint_sha256'),
            ('training_normalization_sha256', 'training_normalization_sha256'),
            ('temporal_allocation_checkpoint_sha256', 'temporal_allocation_checkpoint_sha256'),
            ('gridcell_shares_checkpoint_sha256', 'gridcell_shares_checkpoint_sha256'),
            ('checkpoint_step', 'base_checkpoint_step')):
        if identity[attribute] != training[training_key]:
            raise ValueError(f'Adaptive training metadata differs for {attribute}')
    if training['training_leads_inclusive'] != list(LEADS):
        raise ValueError('Expected adaptive training on D15–42')
    land = grid[2]
    if (BEFORE_FIELD not in adaptive.variables or adaptive[BEFORE_FIELD].shape != adaptive['corrected'].shape
            or EXPONENT_FIELD not in adaptive.variables
            or adaptive[EXPONENT_FIELD].shape != (len(dates), len(WINDOWS), *land.shape)):
        raise ValueError('Missing saved frozen forecasts or adaptive exponents')
    identity['adaptive_concentration_checkpoint_sha256'] = adaptive.getncattr('adaptive_concentration_checkpoint_sha256')
    return dates, land, identity


def groups_by_year(dates):
    groups = {year: np.asarray(sorted((i for i, date in enumerate(dates) if str(date.year) == year),
                                     key=dates.__getitem__)) for year in YEARS[1:]}
    draws, _ = bootstrap_by_year(dates, groups)
    groups[YEARS[0]] = np.concatenate([groups[year] for year in YEARS[1:]])
    draws[YEARS[0]] = np.concatenate([draws[year] for year in YEARS[1:]], axis=1)
    return groups, draws


def exponent_summary(powers, groups):
    for year in YEARS:
        for w, period in enumerate(WINDOWS):
            values = powers[groups[year], w]
            values = values[np.isfinite(values)]
            if not len(values):
                raise ValueError(f'No active adaptive exponent for {year} {label(*period)}')
            low, center, high = np.percentile(values, (10, 50, 90))
            yield dict(year=year, window=label(*period), wet_cell_windows=int(len(values)),
                       mean=float(values.mean()), p10=float(low), median=float(center), p90=float(high),
                       near_min_fraction=float((values <= 1.1).mean()),
                       near_max_fraction=float((values >= 2.9).mean()))


def ranking_differences(diagnostic, groups, draws):
    for year in YEARS:
        for p, period in enumerate(PERIODS):
            choices = diagnostic[:, p]
            totals = choices[groups[year]].sum(axis=0)
            sampled = choices[draws[year]].sum(axis=1)
            for d, mode in enumerate(DIAGNOSTICS):
                for ref, cand in CONTRASTS:
                    a, b = SOURCES.index(ref), SOURCES.index(cand)
                    yield dict(year=year, window=label(*period), diagnostic=mode, reference=ref, candidate=cand,
                               hits_delta=int(totals[b, d, 0] - totals[a, d, 0]),
                               **paired_intervals(sampled[:, a, d], sampled[:, b, d]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('adaptive', type=Path)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    training = json.loads(args.training.read_text(encoding='utf-8'))
    with nc.Dataset(args.reference) as reference, nc.Dataset(args.adaptive) as adaptive:
        dates, land, identity = aligned_layout(reference, adaptive, training)
        counts, diagnostics, neighborhood, weekly, manifest, balance, changed = collect(
            reference, dates, land, replays=REPLAYS, adaptive=adaptive)
        powers = read(adaptive, EXPONENT_FIELD)
    daily, paired, amounts, event_rows, fss_rows, lengths = summarize(
        dates, counts, diagnostics, neighborhood, weekly, periods=PERIODS, windows=WINDOWS,
        sources=SOURCES, contrasts=CONTRASTS, diagnostic_names=DIAGNOSTICS)
    groups, draws = groups_by_year(dates)
    metadata = dict(primary_window='D15-35', primary_threshold_mm_day=30, training_leads_inclusive=LEADS,
                    evaluation_split='validation', fixed_exponent=2.,
                    ranking_budgets='Same-day 30 mm forecast and false-alarm counts per initialization and evaluated window',
                    frozen_share_forecast_reproduced=True, excluded_leads_match_frozen=True,
                    changed_grid_days=changed, max_cell_window_balance_error_mm=balance,
                    initializations_by_year={year: len(groups[year]) for year in YEARS[1:]},
                    valid_grid_days=sum(row['valid_grid_days'] for row in manifest),
                    bootstrap=dict(method='paired circular moving blocks within each year', target_days=BOOTSTRAP_DAYS,
                                   initializations_per_block=lengths, replicates=BOOTSTRAP_DRAWS, seed=SEED),
                    **{key: value.item() if hasattr(value, 'item') else value for key, value in identity.items()})
    output = args.output_dir
    output.mkdir(parents=True)
    for name, rows in (('daily_scores', daily), ('paired_differences', paired), ('weekly_amount', amounts),
                       ('event_diagnostics', event_rows), ('spatial_fss', fss_rows), ('sample_manifest', manifest),
                       ('ranking_differences', list(ranking_differences(diagnostics, groups, draws))),
                       ('exponent_summary', list(exponent_summary(powers, groups)))):
        write_csv(output / f'{name}.csv', rows)
    for name, record in (('verification_metadata.json', metadata), ('training.json', training)):
        (output / name).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(f'[Adaptive concentration verification] {output}', flush=True)


if __name__ == '__main__':
    main()
