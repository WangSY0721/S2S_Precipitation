"""Competition-method diagnostics for the available D15--46 forecast horizon.

The official document specifies D15--60 and pentads 3--12. This project only
publishes D1--46, so all weighted aggregates here explicitly use the available
subset. Arrays use (initialization, lead, latitude, longitude).
"""
import argparse
import csv
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np


def lead_weight(day):
    return 5 if day <= 20 else 4 if day <= 30 else 3 if day <= 40 else 2 if day <= 50 else 1


def pentad_weight(pentad):
    return 5 if pentad <= 4 else 4 if pentad <= 6 else 3 if pentad <= 8 else 2 if pentad <= 10 else 1


def threat_score(forecast, truth, threshold, mask):
    hits, false_alarms, misses = event_counts(forecast, truth, threshold, mask)
    denominator = hits + misses + false_alarms
    return float(hits / denominator) if denominator else None


def event_counts(forecast, truth, threshold, mask):
    valid = mask & np.isfinite(forecast) & np.isfinite(truth) & np.isfinite(threshold)
    observed = (truth >= threshold) & valid
    predicted = (forecast >= threshold) & valid
    hits = np.count_nonzero(predicted & observed)
    misses = np.count_nonzero(~predicted & observed)
    false_alarms = np.count_nonzero(predicted & ~observed)
    return int(hits), int(false_alarms), int(misses)


def rain_accuracy(forecast, truth, threshold, mask):
    valid = mask & np.isfinite(forecast) & np.isfinite(truth) & np.isfinite(threshold)
    if not valid.any():
        return None
    return float(np.mean((forecast[valid] >= threshold[valid]) ==
                         (truth[valid] >= threshold[valid])))


def temperature_accuracy(forecast, truth, mask):
    valid = mask & np.isfinite(forecast) & np.isfinite(truth)
    return float(np.mean(np.abs(forecast[valid] - truth[valid]) <= 2.0)) if valid.any() else None


def spatial_ips(forecast_anomaly, truth_anomaly, mask):
    valid = mask & np.isfinite(forecast_anomaly) & np.isfinite(truth_anomaly)
    if np.count_nonzero(valid) < 2:
        return None
    f, t = forecast_anomaly[valid], truth_anomaly[valid]
    if np.std(f) <= 1e-12 or np.std(t) <= 1e-12:
        pcc = 1.0 if np.array_equal(f, t) else 0.0
    else:
        pcc = float(np.corrcoef(f, t)[0, 1])
    agreement = float(np.mean(np.sign(f) == np.sign(t)))
    return {'PCC': pcc, 'AS': agreement,
            'IPS': float(0.5 * (0.5 * (pcc + 1.0) + agreement))}


def weighted_mean(rows, key, weight_key='weight'):
    usable = [(row[key], row[weight_key]) for row in rows if row.get(key) is not None]
    return float(sum(value * weight for value, weight in usable) /
                 sum(weight for _, weight in usable)) if usable else None


def evaluate_daily(precip_raw, precip_corrected, precip_truth, mask,
                   wet_threshold, strong_threshold, temperature_raw=None,
                   temperature_truth=None, valid_months=None):
    """Per-start daily scores as fractions in [0, 1]."""
    n_init, n_leads = precip_truth.shape[:2]
    rows = []
    for i in range(n_init):
        for lead in range(14, min(n_leads, 60)):
            day = lead + 1
            for name, prediction in (('ECMWF', precip_raw), ('corrected', precip_corrected)):
                forecast, truth = prediction[i, lead], precip_truth[i, lead]
                ts1 = threat_score(forecast, truth, wet_threshold, mask)
                local_strong = (strong_threshold[i, lead] if strong_threshold.ndim == 4
                                else strong_threshold[valid_months[i, lead]]
                                if strong_threshold.ndim == 3 else strong_threshold)
                tss = threat_score(forecast, truth, local_strong, mask)
                hits10, false10, misses10 = event_counts(
                    forecast, truth, 10.0, mask)
                denominator10 = hits10 + false10 + misses10
                pc = rain_accuracy(forecast, truth, wet_threshold, mask)
                # Document's prescribed missing-value rule for strong-rain TS.
                composite = None if ts1 is None else ((ts1 + tss) / (1 + tss)
                                                       if tss is not None else ts1)
                row = {'initialization_index': i, 'lead_day': day, 'product': name,
                       'weight': lead_weight(day), 'TS_wet': ts1, 'TS_strong': tss,
                       'TS_composite': composite, 'PC_rain': pc,
                       'TS_10mm': hits10 / denominator10 if denominator10 else None,
                       'hits_10mm': hits10, 'false_alarms_10mm': false10,
                       'misses_10mm': misses10,
                       'TP': (composite + pc) / 2 if composite is not None and pc is not None else None}
                rows.append(row)
            if temperature_raw is not None and temperature_truth is not None:
                rows.append({'initialization_index': i, 'lead_day': day,
                             'product': 'ECMWF_control_temperature', 'weight': lead_weight(day),
                             'PC_temperature': temperature_accuracy(
                                 temperature_raw[i, lead], temperature_truth[i, lead], mask)})
    return rows


def evaluate_pentads(precip_raw, precip_corrected, precip_truth, mask,
                     precip_climatology, temperature_raw=None,
                     temperature_truth=None, temperature_climatology=None,
                     valid_months=None, temperature_months=None):
    """Pentad anomaly percentage for precipitation and anomaly for temperature.

    Climatology arrays must be training-only monthly fields or expanded daily.
    """
    if precip_climatology is None:
        return []
    n_init, n_leads = precip_truth.shape[:2]
    rows = []
    for i in range(n_init):
        for pentad in range(3, min(12, n_leads // 5) + 1):
            sl = slice((pentad - 1) * 5, pentad * 5)
            precip_days = (precip_climatology[valid_months[i, sl]]
                           if precip_climatology.ndim == 3 else precip_climatology[i, sl])
            climatology = precip_days.sum(axis=0)
            observed = precip_truth[i, sl].sum(axis=0)
            denominator = np.where(climatology > 1e-6, climatology, np.nan)
            truth_anomaly = 100 * (observed - climatology) / denominator
            for name, prediction in (('ECMWF', precip_raw), ('corrected', precip_corrected)):
                forecast = prediction[i, sl].sum(axis=0)
                score = spatial_ips(100 * (forecast - climatology) / denominator,
                                    truth_anomaly, mask)
                if score is not None:
                    rows.append({'initialization_index': i, 'pentad': pentad,
                                 'variable': 'precipitation', 'product': name,
                                 'weight': pentad_weight(pentad), **score})
            if (temperature_raw is not None and temperature_truth is not None
                    and temperature_climatology is not None):
                temp_days = (temperature_climatology[temperature_months[i, sl]]
                             if temperature_climatology.ndim == 3
                             else temperature_climatology[i, sl])
                clim = temp_days.mean(axis=0)
                truth_anomaly = temperature_truth[i, sl].mean(axis=0) - clim
                score = spatial_ips(temperature_raw[i, sl].mean(axis=0) - clim,
                                    truth_anomaly, mask)
                if score is not None:
                    rows.append({'initialization_index': i, 'pentad': pentad,
                                 'variable': 'temperature', 'product': 'ECMWF_control',
                                 'weight': pentad_weight(pentad), **score})
    return rows


def read_arrays(path):
    with nc.Dataset(path) as ds:
        def read(name):
            return np.ma.filled(ds[name][:], np.nan).astype(np.float32) if name in ds.variables else None
        arrays = {name: read(name) for name in ('forecast', 'corrected', 'truth',
                  'temperature_forecast', 'temperature_truth', 'land_mask', 'lat', 'lon')}
        arrays['dates'] = [item.decode().strip() if isinstance(item, bytes) else str(item)
                           for item in ds['time'][:]]
        arrays['temperature_dates'] = (
            np.asarray(ds['temperature_valid_date'][:]).astype('U8')
            if 'temperature_valid_date' in ds.variables else None)
        arrays['temperature_comparison_caveat'] = getattr(
            ds, 'temperature_comparison_caveat', None)
        arrays['temperature_truth_missing_date_count'] = int(getattr(
            ds, 'temperature_truth_missing_date_count', 0))
    return arrays


def training_reference(lats, lons, temperature_directory=''):
    """Fit daily monthly climatology and strong-rain threshold from train truth."""
    import config_server as config
    from data.datasets.precipitation import (
        TRUTH_DIR, convert_accumulated_precip_to_mm, get_lat_lon_vars)
    from data.temperature_verification import (
        align_temperature_grid, temperature_truth_index, truth_temperature)

    candidates = sorted(Path(TRUTH_DIR).glob('CRA_truth_*.nc'))
    shape = (12, len(lats), len(lons))
    sums = np.zeros(shape, np.float64)
    squares = np.zeros_like(sums)
    counts = np.zeros_like(sums)
    temp_sums = np.zeros_like(sums)
    temp_counts = np.zeros_like(sums)
    separate = temperature_truth_index(temperature_directory)
    processed = 0
    for path in candidates:
        date = path.stem[-8:]
        if date > str(config.train_end_date):
            continue
        month = int(date[4:6]) - 1
        with nc.Dataset(path) as ds:
            variable = ds['tp']
            field = np.ma.filled(variable[:], np.nan).astype(np.float32)
            while field.ndim > 2:
                if field.shape[0] != 1:
                    raise ValueError(f'{path}: unexpected daily TP dimensions {field.shape}')
                field = field[0]
            field = convert_accumulated_precip_to_mm(
                field, getattr(variable, 'units', ''),
                truth_scale_factor=config.truth_scale_factor)
            src_lats, src_lons, _, _ = get_lat_lon_vars(ds)
            field = align_temperature_grid(field, src_lats, src_lons, lats, lons)
        finite = np.isfinite(field)
        sums[month] += np.where(finite, field, 0)
        squares[month] += np.where(finite, field * field, 0)
        counts[month] += finite
        if date in separate:
            # A present CRA40LAND GRIB must decode successfully; treating a
            # broken daily file as climatological missingness would hide errors.
            temp = truth_temperature(separate[date], lats, lons)
            valid = np.isfinite(temp)
            temp_sums[month] += np.where(valid, temp, 0)
            temp_counts[month] += valid
        else:
            try:
                temp = truth_temperature(str(path), lats, lons)
            except KeyError:
                temp = None
            if temp is not None:
                valid = np.isfinite(temp)
                temp_sums[month] += np.where(valid, temp, 0)
                temp_counts[month] += valid
        processed += 1
        if processed % 500 == 0:
            print(f'[Competition reference] scanned {processed} training days', flush=True)
    mean = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    variance = np.divide(squares, counts, out=np.full_like(sums, np.nan), where=counts > 0) - mean**2
    std = np.sqrt(np.maximum(variance, 0))
    temp_mean = np.divide(temp_sums, temp_counts,
                          out=np.full_like(temp_sums, np.nan), where=temp_counts > 0)
    if not np.isfinite(mean).any():
        raise ValueError('No training-period precipitation truth for climatology')
    print(f'[Competition reference] used {processed} training days; '
          f'temperature available in {int(np.count_nonzero(temp_counts.sum((1, 2))))}/12 months',
          flush=True)
    return (mean.astype(np.float32), temp_mean.astype(np.float32),
            np.maximum(3.0, std).astype(np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('prediction_nc', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-npz', type=Path,
                        help='Training-only daily climatology and strong-rain threshold arrays')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = read_arrays(args.prediction_nc)
    valid_months = np.asarray([
        [(datetime.strptime(date, '%Y%m%d') + timedelta(days=lead)).month - 1
         for lead in range(data['truth'].shape[1])]
        for date in data['dates']], dtype=np.int8)
    temperature_months = None
    if data['temperature_dates'] is not None:
        temperature_months = np.asarray([
            [int(date[4:6]) - 1 for date in row]
            for row in data['temperature_dates']], dtype=np.int8)
    elif data['temperature_truth'] is not None:
        # Older NC files do not prove that the 2t forecast and truth were
        # matched by forecast valid time; suppress misleading temperature scores.
        data['temperature_truth'] = None
    mask = data['land_mask'] > 0.5 if data['land_mask'] is not None else np.ones(data['truth'].shape[-2:], bool)
    shape = mask.shape
    wet = np.ones(shape, np.float32)
    strong = np.full(shape, 3.0, np.float32)
    precip_clim = temp_clim = None
    limitations = ['D15-46 only; the official method extends through D60',
                   'No province 0.5 mm/day mask: wet threshold defaults to 1 mm/day',
                   'No NCC strong-rain threshold grid: threshold defaults to 3 mm/day']
    reference_files = set()
    if args.reference_npz:
        with np.load(args.reference_npz) as reference:
            reference_files = set(reference.files)
            if 'wet_threshold' in reference:
                wet = reference['wet_threshold']
                limitations = [s for s in limitations if 'province' not in s]
            if 'strong_threshold' in reference:
                strong = reference['strong_threshold']
                limitations = [s for s in limitations if 'NCC' not in s]
            if 'precip_climatology' in reference:
                precip_clim = reference['precip_climatology']
            if 'temperature_climatology' in reference:
                temp_clim = reference['temperature_climatology']
    if precip_clim is None:
        from data.temperature_verification import DEFAULT_TEMPERATURE_TRUTH_DIR
        fitted_precip, fitted_temp, fitted_strong = training_reference(
            data['lat'], data['lon'],
            os.environ.get('S2S_TEMPERATURE_TRUTH_DIR', DEFAULT_TEMPERATURE_TRUTH_DIR))
        precip_clim = fitted_precip
        if temp_clim is None:
            temp_clim = fitted_temp
        if not args.reference_npz or 'strong_threshold' not in reference_files:
            strong = fitted_strong
            limitations = [s for s in limitations if 'NCC' not in s]
            limitations.append('Strong-rain threshold estimated from training truth, not NCC supplied grid')
    if temp_clim is not None and not np.isfinite(temp_clim).any():
        temp_clim = None
    if data['temperature_truth'] is None:
        limitations.append('Temperature PC/IPS omitted: matching daily temperature truth unavailable')
    else:
        limitations.append(data['temperature_comparison_caveat'] or
                           'ECMWF 2t temporal statistic differs from CRA daily product')
        if data['temperature_truth_missing_date_count']:
            limitations.append(
                f"Temperature truth missing on {data['temperature_truth_missing_date_count']} "
                'distinct valid dates; their PC/IPS scores are omitted')
    if temp_clim is None:
        limitations.append('Temperature IPS omitted: training-period temperature climatology unavailable')
    daily = evaluate_daily(data['forecast'], data['corrected'], data['truth'], mask,
                           wet, strong, data['temperature_forecast'],
                           data['temperature_truth'], valid_months)
    pentads = evaluate_pentads(data['forecast'], data['corrected'], data['truth'], mask,
                                precip_clim, data['temperature_forecast'],
                                data['temperature_truth'], temp_clim,
                                valid_months, temperature_months)
    for row in daily:
        index, lead = row['initialization_index'], row['lead_day'] - 1
        row['initialization_date'] = data['dates'][index]
        row['valid_date'] = (
            data['temperature_dates'][index, lead]
            if row['product'] == 'ECMWF_control_temperature'
            else (datetime.strptime(data['dates'][index], '%Y%m%d')
                  + timedelta(days=lead)).strftime('%Y%m%d'))
    for row in pentads:
        index, start = row['initialization_index'], (row['pentad'] - 1) * 5
        row['initialization_date'] = data['dates'][index]
        if row['variable'] == 'temperature':
            row['valid_start_date'] = data['temperature_dates'][index, start]
            row['valid_end_date'] = data['temperature_dates'][index, start + 4]
        else:
            initial = datetime.strptime(data['dates'][index], '%Y%m%d')
            row['valid_start_date'] = (initial + timedelta(days=start)).strftime('%Y%m%d')
            row['valid_end_date'] = (initial + timedelta(days=start + 4)).strftime('%Y%m%d')
    for filename, rows in (('competition_daily.csv', daily), ('competition_pentad.csv', pentads)):
        if rows:
            with (args.output_dir / filename).open('w', newline='', encoding='utf-8-sig') as handle:
                writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
                writer.writeheader(); writer.writerows(rows)
    summary = {'coverage': 'D15-46; complete pentads 3-9',
               'date_alignment': ('Precipitation follows project target dates from initialization; '
                                  'temperature follows each ECMWF 2t CF valid time, stored in '
                                  'temperature_valid_date.'),
               'score_units': 'fraction (multiply by 100 for percent)',
               'official_comparable': False, 'limitations': limitations,
               'daily': {}, 'pentad': {}}
    for product in sorted({row['product'] for row in daily}):
        subset = [row for row in daily if row['product'] == product]
        summary['daily'][product] = {key: weighted_mean(subset, key) for key in
                                     ('TS_wet', 'TS_strong', 'TS_composite', 'PC_rain',
                                      'TP', 'PC_temperature', 'TS_10mm')}
        if product in ('ECMWF', 'corrected'):
            counts = {key: sum(row[key] for row in subset) for key in
                      ('hits_10mm', 'false_alarms_10mm', 'misses_10mm')}
            denominator = sum(counts.values())
            summary['daily'][product]['TS_10mm_pooled'] = (
                counts['hits_10mm'] / denominator if denominator else None)
            summary['daily'][product].update(counts)
    for product, variable in sorted({(r['product'], r['variable']) for r in pentads}):
        subset = [r for r in pentads if r['product'] == product and r['variable'] == variable]
        summary['pentad'][f'{variable}/{product}'] = {
            key: weighted_mean(subset, key) for key in ('PCC', 'AS', 'IPS')}
    output = args.output_dir / 'competition_metrics.json'
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
