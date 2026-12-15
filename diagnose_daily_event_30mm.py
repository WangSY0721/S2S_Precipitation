"""Diagnose 30 mm on/off predictions with the same number of forecast events."""
import argparse
import json
import math
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import maximum_filter

from data.rainfall_postprocess import POSTPROCESS_VERSION
from diagnose_rainfall_transitions import LEAD_SLICE, WINDOWS, input_layout, label, read, scores, write_csv
from plot_lead_adaptive_metrics import risk_metrics
from verify_daily_event_30mm import PERIODS, PROBABILITY_FIELD, YEARS, equal
from verify_rainfall_changes import count_events

THRESHOLD = 30.
NEAR_THRESHOLD = 27.
METHODS = ('fixed_30mm', 'matched_forecast_count')
GROUPS = ('all', 'off_27_to_30', 'tp_below_30_with_member_support',
          'tp_below_30_without_member_support', 'off_27_to_30_and_tp_below_30_with_member_support')
BOOTSTRAP_DAYS = 32
BOOTSTRAP_DRAWS = 2000
SEED = 3015


def paired_layout(off, on):
    dates, lats, lons, land, cells = input_layout(off)
    on_dates, on_lats, on_lons, on_land, on_cells = input_layout(on)
    if (dates != on_dates or not equal(lats, on_lats) or not equal(lons, on_lons)
            or not equal(land, on_land) or not equal(cells, on_cells)):
        raise ValueError('The two prediction files must have identical dates, grids and masks')
    if {str(date.year) for date in dates} != set(YEARS[1:]):
        raise ValueError('The paired diagnosis requires both validation years')
    for expected, dataset in enumerate((off, on)):
        if (getattr(dataset, 'daily_event_30mm_enabled', None) != expected
                or getattr(dataset, 'rainfall_postprocessing', None) != POSTPROCESS_VERSION):
            raise ValueError('Expected the daily 30 mm off/on pair after the same 25 mm postprocessing')
    for name in ('checkpoint_step', 'daily_event_30mm_base_sha256', 'daily_event_30mm_checkpoint_sha256'):
        value = getattr(off, name, None)
        if not value or value != getattr(on, name, None):
            raise ValueError(f'Checkpoint identity mismatch: {name}')
    if (PROBABILITY_FIELD not in on.variables
            or on[PROBABILITY_FIELD].shape != on['location_anchor'].shape):
        raise ValueError('The enabled prediction is missing aligned daily event probabilities')
    return dates, land, cells


def select_at_quota(amount, valid, quota):
    """Rank the valid grid days by amount, then by their grid order at ties."""
    indices = np.flatnonzero(valid)
    selected = np.zeros(valid.size, dtype=bool)
    if quota == 0:
        return selected.reshape(valid.shape), indices[:0], 0
    values = amount.ravel()[indices]
    order = np.argsort(-values, kind='stable')
    selected[indices[order[:quota]]] = True
    cutoff = values[order[quota - 1]]
    tied = indices[values == cutoff]
    chosen_at_cutoff = quota - int((values > cutoff).sum())
    return selected.reshape(valid.shape), tied, chosen_at_cutoff


def with_full_period(values):
    """Pool the five disjoint windows into D15–46 after window-level ranking."""
    return np.concatenate((values.sum(axis=1, keepdims=True), values), axis=1)


def collect(off, on, dates, land, cells):
    shape = (len(dates), len(WINDOWS))
    counts = np.zeros((*shape, 3, 3), dtype=np.int64)
    bounds = np.zeros((*shape, 2), dtype=np.int64)
    transitions = np.zeros((*shape, len(GROUPS), 6), dtype=np.int64)
    candidate_samples = []
    for i, date in enumerate(dates):
        key = (i, LEAD_SLICE)
        fields = {}
        for name in ('forecast', 'truth', 'forecast_members'):
            fields[name] = read(off, name, key)
            if not equal(fields[name], read(on, name, key)):
                raise ValueError(f'Mismatched {name} on initialization {date:%Y-%m-%d}')
        raw, truth, members = (fields[name] for name in ('forecast', 'truth', 'forecast_members'))
        disabled, enabled = (read(dataset, 'corrected', key) for dataset in (off, on))
        valid = land & np.isfinite(raw) & np.isfinite(truth) & np.isfinite(members).all(axis=-1)
        if not np.isfinite(disabled[valid]).all() or not np.isfinite(enabled[valid]).all():
            raise ValueError(f'Missing corrected rainfall on initialization {date:%Y-%m-%d}')
        observed = truth >= THRESHOLD
        off_event, on_event = disabled >= THRESHOLD, enabled >= THRESHOLD
        near = (disabled >= NEAR_THRESHOLD) & ~off_event
        weak_tp = raw < THRESHOLD
        support = maximum_filter(members[..., 1:] >= THRESHOLD, size=(1, 3, 3, 1),
                                 mode='constant').mean(axis=-1)
        supported = support > 0
        groups = (valid, valid & near, valid & weak_tp & supported,
                  valid & weak_tp & ~supported, valid & near & weak_tp & supported)
        changes = (observed & on_event & ~off_event, observed & off_event & ~on_event,
                   ~observed & on_event & ~off_event, ~observed & off_event & ~on_event)
        probability = np.full((len(truth), land.size), np.nan, dtype=np.float32)
        probability[:, cells] = read(on, PROBABILITY_FIELD, i)
        probability = probability.reshape(truth.shape)
        if not np.all((probability[valid] >= 0.) & (probability[valid] <= 1.)):
            raise ValueError(f'Invalid event probability on initialization {date:%Y-%m-%d}')
        candidate = valid & near & weak_tp
        candidate_samples.append((probability[candidate], support[candidate], observed[candidate]))

        for w, (start, end) in enumerate(WINDOWS):
            section = slice(start - 15, end - 14)
            use, event = valid[section], observed[section]
            reference, active = off_event[section], on_event[section]
            counts[i, w, 0] = count_events(reference, event, use)
            counts[i, w, 1] = count_events(active, event, use)
            quota = int(counts[i, w, 0, :2].sum())
            matched, tied, chosen = select_at_quota(enabled[section], use, quota)
            counts[i, w, 2] = count_events(matched, event, use)
            hits_above_cutoff = int(np.count_nonzero(event & matched))
            tied_events = event.ravel()[tied]
            hits_above_cutoff -= int(np.count_nonzero(tied_events & matched.ravel()[tied]))
            bounds[i, w] = (hits_above_cutoff + max(0, chosen - int((~tied_events).sum())),
                            hits_above_cutoff + min(chosen, int(tied_events.sum())))
            for g, group in enumerate(groups):
                selected = group[section]
                transitions[i, w, g] = [selected.sum(), (selected & event).sum(),
                                        *((selected & change[section]).sum() for change in changes)]
    if not transitions[:, :, 0, 0].any():
        raise ValueError('No common valid grid days in the prediction pair')
    return with_full_period(counts), with_full_period(bounds), with_full_period(transitions), candidate_samples


def bootstrap_by_year(dates, groups):
    rng = np.random.default_rng(SEED)
    draws, lengths = {}, {}
    for year, indices in groups.items():
        count = len(indices)
        spacing = [(dates[right] - dates[left]).days for left, right in zip(indices, indices[1:])]
        length = min(count, math.ceil(BOOTSTRAP_DAYS / np.median(spacing))) if spacing else 1
        starts = rng.integers(0, count, size=(BOOTSTRAP_DRAWS, math.ceil(count / length), 1))
        positions = ((starts + np.arange(length)) % count).reshape(BOOTSTRAP_DRAWS, -1)[:, :count]
        draws[year] = indices[positions]
        lengths[year] = length
    return draws, lengths


def metrics(counts):
    hits, false_alarms, misses = [int(value) for value in counts]
    return dict(hits=hits, false_alarms=false_alarms, misses=misses,
                forecast_events=hits + false_alarms, **scores(hits, false_alarms, misses))


def paired_row(reference, active, cutoff_bounds=None):
    off, on = metrics(reference), metrics(active)
    row = {key + '_off': value for key, value in off.items()}
    row.update({key + '_on': value for key, value in on.items()})
    row.update({key + '_delta': on[key] - value for key, value in off.items()})
    low, high = (None, None) if cutoff_bounds is None else (int(n) - off['hits'] for n in cutoff_bounds)
    row.update(hits_delta_min_from_cutoff_ties=low, hits_delta_max_from_cutoff_ties=high)
    return row


def paired_intervals(reference, active):
    def ratios(counts):
        hit, false, miss = counts.T
        union = hit + false + miss
        observed = hit + miss
        ts = np.divide(hit, union, out=np.full(len(hit), np.nan), where=union > 0)
        pod = np.divide(hit, observed, out=np.full(len(hit), np.nan), where=observed > 0)
        return ts, pod

    off_ts, off_pod = ratios(reference)
    on_ts, on_pod = ratios(active)
    results = {}
    for name, delta in (('hits', active[:, 0] - reference[:, 0]),
                        ('false_alarms', active[:, 1] - reference[:, 1]),
                        ('TS', on_ts - off_ts), ('POD', on_pod - off_pod)):
        finite = delta[np.isfinite(delta)]
        low, high = np.percentile(finite, (2.5, 97.5)).tolist() if finite.size else (None, None)
        results.update({name + '_delta_p025': low, name + '_delta_p975': high})
    return results


def candidate_skill(year, samples, indices):
    head, support, observed = (np.concatenate([samples[i][j] for i in indices]) for j in range(3))
    if not observed.size:
        return []
    frequency = float(observed.mean())
    valid = np.ones_like(observed, dtype=bool)
    rows = []
    for source, probability in (('daily_30mm_head', head), ('ec_perturbed_members_3x3', support)):
        skill = risk_metrics(probability, observed, valid, valid, frequency)
        rows.append(dict(year=year, window='D15-46', source=source, grid_days=observed.size,
                         observed_events=int(observed.sum()), event_rate=frequency,
                         ROC_AUC=skill['ROC_AUC'], average_precision=skill['PR_AUC']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path(__file__).resolve().parent / 'results' / '1')
    args = parser.parse_args()
    pair = args.run_dir / 'predictions' / 'daily_event_30mm'
    off_path, on_path = (pair / arm / 'global_corrected.nc' for arm in ('off', 'on'))
    with nc.Dataset(off_path) as off, nc.Dataset(on_path) as on:
        dates, land, cells = paired_layout(off, on)
        counts, bounds, transitions, samples = collect(off, on, dates, land, cells)
        metadata = dict(checkpoint_step=int(off.checkpoint_step), base_sha256=off.daily_event_30mm_base_sha256,
                        head_sha256=off.daily_event_30mm_checkpoint_sha256, off_nc=str(off_path), on_nc=str(on_path))
    groups = {year: np.array(sorted((i for i, date in enumerate(dates) if str(date.year) == year),
                                    key=dates.__getitem__)) for year in YEARS[1:]}
    draws, lengths = bootstrap_by_year(dates, groups)
    groups[YEARS[0]] = np.concatenate([groups[year] for year in YEARS[1:]])
    draws[YEARS[0]] = np.concatenate([draws[year] for year in YEARS[1:]], axis=1)

    summary, per_init, transitions_table, probability = [], [], [], []
    for year in YEARS:
        indices, resamples = groups[year], draws[year]
        probability.extend(candidate_skill(year, samples, indices))
        total_counts = counts[indices].sum(axis=0)
        bootstrap_counts = counts[resamples].sum(axis=1)
        for w, period in enumerate(PERIODS):
            window = label(*period)
            for group, totals in zip(GROUPS, transitions[indices, w].sum(axis=0)):
                valid, observed, gained, lost, added, removed = [int(n) for n in totals]
                transitions_table.append(dict(
                    year=year, window=window, group=group, valid_grid_days=valid, observed_events=observed,
                    gained_hits=gained, lost_hits=lost, added_false_alarms=added, removed_false_alarms=removed,
                    hits_delta=gained - lost, false_alarms_delta=added - removed))
            for target, method in enumerate(METHODS, start=1):
                matched = method == 'matched_forecast_count'
                total_bounds = bounds[indices, w].sum(axis=0) if matched else None
                summary.append(dict(year=year, window=window, method=method, initializations=len(indices),
                                    **paired_row(total_counts[w, 0], total_counts[w, target], total_bounds),
                                    **paired_intervals(bootstrap_counts[:, w, 0], bootstrap_counts[:, w, target])))
                if year != YEARS[0]:
                    for i in indices:
                        per_init.append(dict(
                            init_date=dates[i].strftime('%Y%m%d'), year=year, window=window, method=method,
                            **paired_row(counts[i, w, 0], counts[i, w, target], bounds[i, w] if matched else None)))

    metadata.update(
        threshold_mm_day=THRESHOLD, lead_windows=[label(*period) for period in WINDOWS],
        valid_grid_days=int(transitions[:, 0, 0, 0].sum()),
        initializations_by_year={year: len(groups[year]) for year in YEARS[1:]},
        quota='Number of off >=30 mm/day grid-days for each initialization and lead window',
        matching_rule='Rank on rainfall, then ascending lead/latitude-index/longitude-index at equal amounts',
        aggregation='D15-46 pools the five per-window allocations',
        transition_groups_overlap=True, neighborhood='At least one of the ten perturbed members reaches 30 mm/day in 3x3',
        candidate_probability_pool='27 <= off <30 mm/day and EC deterministic tp <30 mm/day',
        bootstrap=dict(method='paired circular moving blocks within each year',
                       target_calendar_days=BOOTSTRAP_DAYS, initializations_per_block=lengths,
                       replicates=BOOTSTRAP_DRAWS, seed=SEED),
    )
    output = args.run_dir / 'daily_event_30mm_diagnostics'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'matched_scores.csv', summary)
    write_csv(output / 'per_initialization.csv', per_init)
    write_csv(output / 'threshold_transitions.csv', transitions_table)
    write_csv(output / 'candidate_probability.csv', probability,
              ('year', 'window', 'source', 'grid_days', 'observed_events', 'event_rate',
               'ROC_AUC', 'average_precision'))
    (output / 'diagnostic_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'[Daily 30 mm diagnostics] {output}')


if __name__ == '__main__':
    main()
