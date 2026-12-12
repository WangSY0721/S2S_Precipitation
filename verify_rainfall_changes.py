"""Compare rainfall location, amount ablations and cross-year probability calibration."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.special import expit, logit

from data.china_mask import china_mask
from data_split_policy import VALIDATION_START, VALIDATION_END
from plot_daily_event_diagnostics import scores
from plot_lead_adaptive_metrics import fss_components, risk_metrics, write_rows
from run_pipeline import LOCATION_ABLATIONS

ROOT = Path(__file__).resolve().parent
THRESHOLDS = (10, 25, 50)
WINDOWS = ((15, 21), (22, 28), (29, 35), (36, 42), (43, 46))
DAILY_GROUPS = ((15, 46), *WINDOWS)
LOCATION_FIELDS = ('location_anchor', 'location_proposal', 'location_score', 'location_upper_weight')
FILE = 'predictions/global_corrected.nc'


def read(ds, name, key=slice(None)):
    return np.ma.asarray(ds[name][key], dtype=np.float32).filled(np.nan)


def label(first, last):
    return f'D{first}' if first == last else f'D{first}-{last}'


def count_events(forecast, event, valid):
    return np.array([(forecast & event & valid).sum(), (forecast & ~event & valid).sum(),
                     (~forecast & event & valid).sum()], dtype=np.int64)


def distance_km(a, b, latitude, longitude):
    lat1, lat2 = np.radians(latitude[[a, b]])
    dlon = np.radians(longitude[b] - longitude[a])
    h = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 12742.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def location_diagnostics(raw, corrected, members, truth, valid, lat, lon, fields, redistribution=False):
    names = ['EC tp', 'EC tp neighborhood', 'EC 11-field neighborhood', 'Corrected']
    if fields:
        names.extend(('Redistribution priority', 'EC intensity and neighborhood reference',
                      'Legacy amount anchor') if redistribution else
                     ('Decoder location score', 'Decoder amount proposal'))
    # hits, false alarms, misses, FSS numerator/denominator, distance and pairs,
    # plus alerts selected without an above-zero forecast score.
    totals = np.zeros((len(raw), len(THRESHOLDS), len(names), 8))
    rng = np.random.default_rng(620)
    for day in range(len(raw)):
        cells = np.flatnonzero(valid[day])
        if not cells.size:
            continue
        tie_order = rng.permutation(len(cells))
        weight = uniform_filter(valid[day].astype(float), size=3, mode='constant')
        for q, threshold in enumerate(THRESHOLDS):
            event = (truth[day] >= threshold) & valid[day]
            raw_event = (raw[day] >= threshold) & valid[day]
            budget = int(raw_event.sum())
            exceeded = (members[day] >= threshold).mean(axis=-1)
            tp_local = uniform_filter(raw_event.astype(float), size=3, mode='constant')
            ens_local = uniform_filter(exceeded * valid[day], size=3, mode='constant')
            ranking_fields = [raw[day], np.maximum(tp_local, 0)/np.maximum(weight, 1e-8),
                              np.maximum(ens_local, 0)/np.maximum(weight, 1e-8), corrected[day]]
            if fields:
                ranking_fields.extend((fields['location_score'][day], fields['location_proposal'][day]))
                if redistribution:
                    ranking_fields.append(fields['location_anchor'][day])
            # Use the same seeded tie order for all forecast scores and no truth in allocation.
            observed_peak = cells[np.lexsort((tie_order, -truth[day].ravel()[cells]))[0]]
            for j, field in enumerate(ranking_fields):
                field = field.ravel()[cells]
                order = np.lexsort((tie_order, -field))
                alerted = np.zeros(event.size, dtype=bool)
                alerted[cells[order[:budget]]] = True
                alerted = alerted.reshape(event.shape)
                row = totals[day, q, j]
                row[:3] = count_events(alerted, event, valid[day])
                numerator, denominator = fss_components(alerted[None], event[None], valid[day])
                row[3:5] = numerator[0], denominator[0]
                if budget and event.any() and field[order[0]] > 0:
                    row[5:7] = distance_km(cells[order[0]], observed_peak, lat, lon), 1
                row[7] = np.count_nonzero(field[order[:budget]] <= 0)
    return names, totals


def fit_calibration(probability, observed):
    x = logit(probability.clip(1e-5, 1-1e-5)).astype(np.float64)

    def objective(params):
        intercept, slope = params
        z = intercept + slope*x
        residual = expit(z) - observed
        offset = params - [0.0, 1.0]
        return (np.mean(np.logaddexp(0, z) - observed*z) + 0.5e-4*np.dot(offset, offset),
                np.array([residual.mean(), (residual*x).mean()]) + 1e-4*offset)

    solution = minimize(objective, [0.0, 1.0], jac=True, method='L-BFGS-B',
                        bounds=((-8.0, 8.0), (0.05, 5.0)))
    if not solution.success:
        raise ValueError(f'Probability calibration failed: {solution.message}')
    return solution.x


def probability_diagnostics(ds, mask, years, identity):
    rows = []
    quantiles = read(ds, 'risk_quantile')
    for w, (a, b) in enumerate(WINDOWS):
        for threshold in (90, 95):
            q, = np.flatnonzero(np.isclose(quantiles, threshold/100))
            valid = (read(ds, 'risk_valid', (slice(None), w, q)) > 0) & mask
            observed = read(ds, 'risk_event', (slice(None), w, q)) > 0
            model = read(ds, 'risk_probability', (slice(None), w, q))
            ensemble = read(ds, 'ensemble_risk_probability', (slice(None), w, q))
            valid &= np.isfinite(model) & np.isfinite(ensemble)
            for year in ('2020', '2021'):
                evaluation = valid & (years == year)[:, None, None]
                calibration = valid & (years != year)[:, None, None]
                y, y_fit = observed[evaluation], observed[calibration]
                if not y.size or np.unique(y_fit).size < 2:
                    raise ValueError(f'Insufficient events for cross-year calibration: {year} {label(a,b)} P{threshold}')
                intercept, slope = fit_calibration(model[calibration], y_fit)
                climate = float(y_fit.mean())
                climate_brier = np.mean((climate-y)**2)
                model_p = model[evaluation]
                calibrated = expit(intercept + slope*logit(model_p.clip(1e-5, 1-1e-5)).astype(float))
                for source, p in (('EC ensemble', ensemble[evaluation]), ('Model', model_p),
                                  ('Model cross-year calibrated', calibrated)):
                    metrics = risk_metrics(p[None], y[None], np.ones((1, len(y)), bool),
                                           np.ones(len(y), bool), 1-threshold/100)
                    budget = max(1, int(np.ceil(.05*len(y))))
                    # Calibrating monotonically should preserve the model alert budget.
                    # Use the original model ordering, including for clipped probabilities.
                    rank_scores = p if source == 'EC ensemble' else model_p
                    cutoff = np.partition(rank_scores, len(y)-budget)[-budget]
                    higher, tied = rank_scores > cutoff, rank_scores == cutoff
                    take = (budget-higher.sum()) / tied.sum()
                    top_probability = (p[higher].sum() + take*p[tied].sum())/budget
                    top_observed = (y[higher].sum() + take*y[tied].sum())/budget
                    rows.append(dict(**identity, window=label(a, b), threshold=f'P{threshold}',
                                     evaluation_year=year, fitting_year='2021' if year == '2020' else '2020',
                                     source=source, valid_cells=len(y), fit_valid_cells=len(y_fit),
                                     fit_climate_frequency=climate, observed_frequency=y.mean(),
                                     Brier=metrics['Brier'], climate_Brier=climate_brier,
                                     BSS_other_year_climatology=1-metrics['Brier']/climate_brier,
                                     BSS_sample_climatology=metrics['BSS_sample_climatology'],
                                     PR_AUC=metrics['PR_AUC'], ROC_AUC=metrics['ROC_AUC'],
                                     probability_std=metrics['Probability_std'], top5_size=budget,
                                     top5_forecast_mean=top_probability, top5_observed_frequency=top_observed,
                                     intercept=intercept if source.endswith('calibrated') else None,
                                     slope=slope if source.endswith('calibrated') else None))
    return rows


def diagnose(nc_file, identity):
    with nc.Dataset(nc_file) as ds:
        dates = tuple(x.decode() if isinstance(x, bytes) else str(x) for x in ds['time'][:])
        if (getattr(ds, 'evaluation_split', '') != 'validation' or len(dates) != len(set(dates))
                or any(not (VALIDATION_START <= date <= VALIDATION_END) or
                       (datetime.strptime(date, '%Y%m%d') + timedelta(days=45)).strftime('%Y%m%d') > VALIDATION_END
                       for date in dates) or set(date[:4] for date in dates) != {'2020', '2021'}):
            raise ValueError(f'Expected unique initialization dates and targets within 2020–2021: {nc_file}')
        if not np.array_equal(ds['lead_time'][:], np.arange(1, 47)) or list(zip(
                ds['risk_window_start'][:], ds['risk_window_end'][:])) != list(WINDOWS):
            raise ValueError(f'Expected D1–46 and the five configured risk windows: {nc_file}')
        names = str(getattr(ds['forecast_members'], 'tp_variable_names', '')).split(',')
        if names != ['tp', *[f'tp_{i}' for i in range(2, 12)]] or ds['forecast_members'].shape[-1] != 11:
            raise ValueError(f'Expected the original 11 EC inputs: {nc_file}')
        step = int(getattr(ds, 'checkpoint_step', -1))
        expected = identity['expected_step']
        if expected is not None and (step != expected or ds.selection_status != 'last_trained'):
            raise ValueError(f'{nc_file} should contain the fixed-step ablation inference at step {expected}')
        identity.update(checkpoint_step=step if step >= 0 else None,
                        checkpoint_status=getattr(ds, 'selection_status', 'unknown'))
        lats, lons = ds['lat'][:], ds['lon'][:]
        land = (read(ds, 'land_mask') > .5) & china_mask(lats, lons)
        longitude, latitude = np.meshgrid(lons, lats)
        latitude, longitude = latitude.ravel(), longitude.ravel()
        if not land.any():
            raise ValueError(f'No China land cells in {nc_file}')
        digest = hashlib.sha256()
        for array in (lats, lons, land):
            digest.update(array.tobytes())
        support = 'location_flat_cell' in ds.variables
        redistribution = identity['variant'] == 'constrained_redistribution'
        if (redistribution or identity['variant'].startswith('separate_')) and not support:
            raise ValueError(f'Missing decoder diagnostics in {nc_file}; rerun inference')
        if support:
            cells = np.asarray(ds['location_flat_cell'][:], int)
            if not np.all(np.isin(np.flatnonzero(land), cells)) or not np.array_equal(
                    ds['location_lead'][:], np.arange(15, 47)):
                raise ValueError(f'Decoder grid or leads do not cover the verification domain: {nc_file}')
            gate = getattr(ds, 'location_correction_gate', None)
        sources = ('EC tp', 'Corrected', 'Legacy amount anchor') if redistribution else ('EC tp', 'Corrected')
        event_stats = np.zeros((len(dates), len(sources), len(DAILY_GROUPS), len(THRESHOLDS), 3), dtype=np.int64)
        amount_stats = np.zeros((len(dates), len(sources), len(WINDOWS), 3))
        location_totals = None
        regions = {'China': land, 'west of 105E': land & (longitude.reshape(land.shape) < 105),
                   'east of 105E': land & (longitude.reshape(land.shape) >= 105)}
        fusion = np.zeros((len(regions), 32, 5))
        late = slice(14, 46)
        for i in range(len(dates)):
            raw, corrected, truth = (read(ds, name, (i, late)) for name in ('forecast', 'corrected', 'truth'))
            ensemble = read(ds, 'forecast_members', (i, late))
            valid = land & np.isfinite(truth) & np.isfinite(raw) & np.isfinite(ensemble).all(axis=-1)
            if not np.isfinite(corrected[valid]).all():
                raise ValueError(f'Corrected rain has missing values on valid cells: {nc_file}, {dates[i]}')
            for field in (valid, raw[valid], truth[valid]):
                digest.update(field.tobytes())
            fields = {}
            if support:
                for name in LOCATION_FIELDS:
                    padded = np.full((32, land.size), np.nan, dtype=np.float32)
                    padded[:, cells] = read(ds, name, i)
                    fields[name] = padded.reshape(truth.shape)
                    if not np.isfinite(fields[name][valid]).all():
                        raise ValueError(f'{name} has missing values on valid cells: {nc_file}, {dates[i]}')
                anchor, proposal = fields['location_anchor'], fields['location_proposal']
                components = (np.abs(corrected-anchor), corrected-anchor,
                              np.abs(proposal-anchor), fields['location_upper_weight'])
                for j, region in enumerate(regions.values()):
                    use = valid & region
                    fusion[j, :, 0] += use.sum(axis=(1, 2))
                    for k, component in enumerate(components, 1):
                        fusion[j, :, k] += np.where(use, component, 0).sum(axis=(1, 2))
            source_names, loc = location_diagnostics(raw, corrected, ensemble, truth, valid,
                                                     latitude, longitude, fields, redistribution)
            location_totals = loc if location_totals is None else location_totals + loc
            evaluated = (raw, corrected, fields['location_anchor']) if redistribution else (raw, corrected)
            for j, field in enumerate(evaluated):
                for w, (a, b) in enumerate(DAILY_GROUPS):
                    section = slice(a-15, b-14)
                    use = valid[section]
                    for q, threshold in enumerate(THRESHOLDS):
                        event_stats[i, j, w, q] = count_events(field[section] >= threshold,
                                                               truth[section] >= threshold, use)
                    if w:
                        complete = use.all(axis=0)
                        error = (field[section, complete].sum(axis=0, dtype=float)
                                 - truth[section, complete].sum(axis=0, dtype=float))
                        amount_stats[i, j, w-1] = np.abs(error).sum(), (error**2).sum(), len(error)
        probability = probability_diagnostics(ds, land, np.array([d[:4] for d in dates]), identity)

    location_rows = []
    for a, b in (*DAILY_GROUPS, *((d, d) for d in range(15, 47))):
        totals = location_totals[a-15:b-14].sum(0)
        for q, threshold in enumerate(THRESHOLDS):
            for j, source in enumerate(source_names):
                h, f, m, num, den, distance, pairs, zero = totals[q, j]
                location_rows.append(dict(**identity, window=label(a,b), threshold_mm_day=threshold,
                                          source=source, hits=int(h), false_alarms=int(f), misses=int(m),
                                          budget=int(h+f), **scores(h,f,m), FSS3=1-num/den if den else None,
                                          mean_peak_distance_km=distance/pairs if pairs else None,
                                          peak_pairs=int(pairs), zero_score_alerts=int(zero)))
    fusion_rows = []
    if support:
        for region, stats in zip(regions, fusion):
            for a, b in (*DAILY_GROUPS, *((d, d) for d in range(15, 47))):
                n, absolute, signed, proposed, upper = stats[a-15:b-14].sum(0)
                if n:
                    fusion_rows.append(dict(**identity, region=region, window=label(a,b), valid_cells=int(n),
                                            correction_gate=gate, mean_abs_fused_change_mm_day=absolute/n,
                                            mean_fused_change_mm_day=signed/n,
                                            mean_abs_proposal_change_mm_day=proposed/n, mean_upper_weight=upper/n))
    return dict(identity=identity, dates=dates, fingerprint=digest.hexdigest(), events=event_stats,
                sources=sources,
                amounts=amount_stats, location=location_rows, fusion=fusion_rows, probability=probability)


def metric_values(counts, error):
    h, f, m = counts
    absolute, squared, n = error
    return dict(hits=int(h), false_alarms=int(f), misses=int(m), **scores(h, f, m),
                weekly_MAE=absolute/n if n else np.nan, weekly_RMSE=np.sqrt(squared/n) if n else np.nan,
                complete_window_cells=int(n))


def bootstrap_indices(dates):
    rng = np.random.default_rng(2026)
    years = np.array([d[:4] for d in dates])
    groups = []
    for year in np.unique(years):
        group = np.array(sorted(np.flatnonzero(years == year), key=dates.__getitem__))
        n = len(group)
        starts = rng.integers(0, n, size=(1000, (n+3)//4, 1))
        groups.append(group[(starts+np.arange(4)) % n].reshape(1000, -1)[:, :n])
    return np.concatenate(groups, axis=1)


def comparison_rows(first, second, first_source, second_source, contrast):
    if first['dates'] != second['dates'] or first['fingerprint'] != second['fingerprint']:
        raise ValueError(f'Paired comparison {contrast} requires identical dates, grids, reference and truth')
    draws = bootstrap_indices(first['dates'])
    rows = []
    for w, (a, b) in enumerate(DAILY_GROUPS):
        for q, threshold in enumerate(THRESHOLDS):
            left = first['events'][:, first_source, w, q]
            right = second['events'][:, second_source, w, q]
            left_amount = first['amounts'][:, first_source, w-1] if w else np.zeros_like(left)
            right_amount = second['amounts'][:, second_source, w-1] if w else np.zeros_like(right)
            point_left = metric_values(left.sum(0), left_amount.sum(0))
            point_right = metric_values(right.sum(0), right_amount.sum(0))
            sims_left = [metric_values(c, e) for c, e in zip(left[draws].sum(1), left_amount[draws].sum(1))]
            sims_right = [metric_values(c, e) for c, e in zip(right[draws].sum(1), right_amount[draws].sum(1))]
            metrics = ['hits', 'TS', 'POD', 'FAR']
            if w and q == 0:
                metrics.extend(('weekly_RMSE', 'weekly_MAE'))
            for metric in metrics:
                delta = np.array([r[metric]-l[metric] for l, r in zip(sims_left, sims_right)])
                finite = delta[np.isfinite(delta)]
                low, high = np.quantile(finite, [.025, .975]) if len(finite) >= 950 else (None, None)
                rows.append(dict(contrast=contrast, from_run=first['identity']['run'],
                                 to_run=second['identity']['run'], window=label(a,b),
                                 threshold_mm_day=None if metric.startswith('weekly') else threshold,
                                 metric=metric, reference=point_left[metric], candidate=point_right[metric],
                                 delta=point_right[metric]-point_left[metric], ci95_low=low, ci95_high=high,
                                 finite_draws=len(finite)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--batch', help='Slurm array job number; default is the latest batch')
    args = parser.parse_args()
    output = args.results/'1'/'rainfall_verification'
    entries = []
    for directory in sorted((d for d in args.results.iterdir() if d.is_dir() and d.name.isdigit()),
                            key=lambda d: int(d.name)):
        manifest = directory/'run.json'
        if manifest.is_file():
            entries.append((directory, json.loads(manifest.read_text(encoding='utf-8'))))
    batches = [meta['location_ablation_batch'] for _, meta in entries if 'location_ablation' in meta]
    batch = args.batch or (batches[-1] if batches else None)
    variants = {}
    for directory, meta in entries:
        variant = meta.get('location_ablation')
        if variant and meta['location_ablation_batch'] == batch and (directory/FILE).is_file():
            variants[variant] = (directory, meta)
        elif directory.name == '1' and not variant and (directory/FILE).is_file():
            name = 'constrained_redistribution' if meta.get('rain_redistribution_enabled') else 'existing_reference'
            variants[name] = (directory, meta)
    if args.batch and args.batch not in batches:
        parser.error(f'No runs found for Slurm array {args.batch}')
    if not variants:
        parser.error(f'No completed validation prediction NetCDF found for run 1 or batch {batch}')
    results = {}
    daily, weekly, paired = [], [], []
    for variant, (directory, meta) in variants.items():
        identity = dict(run=int(directory.name), variant=variant, batch=meta.get('location_ablation_batch'),
                        expected_step=meta.get('training_steps'))
        print(f'[Verification] {variant}: {directory/FILE}', flush=True)
        result = results[variant] = diagnose(directory/FILE, identity)
        event_totals, amount_totals = result['events'].sum(0), result['amounts'].sum(0)
        for j, source in enumerate(result['sources']):
            for w, (a, b) in enumerate(DAILY_GROUPS):
                for q, threshold in enumerate(THRESHOLDS):
                    h, f, m = event_totals[j, w, q]
                    daily.append(dict(**identity, source=source, window=label(a,b), threshold_mm_day=threshold,
                                      hits=h, false_alarms=f, misses=m, **scores(h,f,m)))
                if w:
                    absolute, squared, n = amount_totals[j, w-1]
                    weekly.append(dict(**identity, source=source, window=label(a,b), complete_window_cells=int(n),
                                       MAE=absolute/n if n else None, RMSE=np.sqrt(squared/n) if n else None))
        paired.extend(comparison_rows(result, result, 0, 1, f'{variant} minus EC tp'))
        if variant == 'constrained_redistribution':
            paired.extend(comparison_rows(result, result, 2, 1, 'Redistribution minus legacy amount anchor'))
    contrasts = (('legacy_off', 'legacy_on'), ('separate_off', 'separate_on'),
                 ('legacy_off', 'separate_off'), ('legacy_on', 'separate_on'))
    for first, second in contrasts:
        if first in results and second in results:
            paired.extend(comparison_rows(results[first], results[second], 1, 1, f'{second} minus {first}'))
    output.mkdir(parents=True, exist_ok=True)
    tables = dict(daily_events=daily, weekly_amount=weekly, paired_differences=paired)
    for key in ('location', 'fusion', 'probability'):
        tables[key] = [row for result in results.values() for row in result[key]]
    for name, rows in tables.items():
        path = output/f'{name}.csv'
        if rows:
            write_rows(path, rows)
        elif path.is_file():
            path.unlink()
    metadata = dict(validation='2020-2021 only', batch=batch,
                    runs=[dict(**r['identity'], initializations=len(r['dates']), dates=r['dates'],
                               decoder_diagnostics=bool(r['fusion'])) for r in results.values()],
                    missing_variants=[v for v in LOCATION_ABLATIONS if v not in results] if batch else [],
                    domain='Common finite China land cells; D1 = initialization date',
                    location_budget='Same as EC tp >= threshold per initialization and lead. Ties use a fixed random order; zero-score alerts are counted separately.',
                    location_peak='Great-circle distance between maxima, on days with observed events, positive forecast score and nonzero alert budget.',
                    confidence_interval='Paired 1000 circular moving-block draws of four consecutive initializations within each year; delta = candidate minus reference.',
                    calibration='Fit per window and threshold on each opposite validation year, monotone logistic recalibration for evaluation only. Fixed top 5% ties receive fractional weight.')
    (output/'verification_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'[Complete] rainfall verification: {output}')


if __name__ == '__main__':
    main()
