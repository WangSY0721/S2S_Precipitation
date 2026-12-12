"""Run the fixed July 2023 case through existing weights: python infer_rainstorm_case.py.

No model training, case-data calibration or checkpoint selection is performed.
Anomaly inputs reuse climatology reconstructed from the training period only,
using the same development loader as the normal inference pipeline.
Only the explicitly listed initializations are loaded, independently of the
development loader. Training and validation date policy is not modified.
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_NUMBER = os.environ.get('S2S_CASE_RUN_NUMBER', '1')
if not RUN_NUMBER.isascii() or not RUN_NUMBER.isdecimal() or RUN_NUMBER.startswith('0'):
    raise ValueError('S2S_CASE_RUN_NUMBER must be a positive run number')
RUN_DIR = ROOT / 'results' / RUN_NUMBER
OUTPUT = RUN_DIR / 'rainstorm_process/case_predictions_2023.nc'

# Restore the recorded run environment before importing model configuration.
run_metadata = {}
if (RUN_DIR / 'run.json').is_file():
    run_metadata = json.loads((RUN_DIR / 'run.json').read_text(encoding='utf-8'))
    for name, value in run_metadata.get('effective_environment', {}).items():
        os.environ[name] = str(value)
CHECKPOINT = RUN_DIR / 'models' / run_metadata.get('inference_checkpoint', 'best_candidate.pt')
os.environ['S2S_MODEL_CHECKPOINT'] = str(CHECKPOINT)
os.environ['S2S_RUN_NUMBER'] = RUN_NUMBER

import netCDF4 as nc
import numpy as np
import torch
import config_server as config
from infer_multivar import load_multivar_model
from data.datasets.multivar_precipitation import MultiVariablePrecipitationDataset
from data.load_dataset_multivar import load_multivar_dataset
from data.transposed_collate import precipitation_collate_fn
from plot_rainstorm_process import DEFAULT_INIT_DATES


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f'Trained checkpoint missing: {CHECKPOINT}')
    norm_file = CHECKPOINT.parent / 'normalization_params.npz'
    if not norm_file.is_file():
        raise FileNotFoundError(f'Training normalization required; refusing case fitting: {norm_file}')
    model = load_multivar_model()
    if not model.weekly_allocation_enabled:
        raise ValueError('This script expects the current weekly-allocation model')
    device = next(model.parameters()).device
    print(f'[Case inference] device={device}; checkpoint={CHECKPOINT}', flush=True)
    root = Path(config.data_config['data_path'])
    days = config.forecast_lead_time
    samples = []
    for value in DEFAULT_INIT_DATES:
        init = datetime.strptime(value, '%Y-%m-%d')
        targets = [(init + timedelta(days=i)).strftime('%Y%m%d') for i in range(days)]
        forecast = root / 'ecmwf_tp_daily_noensmean' / f's2s_ecmf_{init:%Y%m%d}_tp_daily.nc'
        truth = [root / 'CRA_truth_nc' / f'CRA_truth_{day}.nc' for day in targets]
        missing = [str(p) for p in [forecast, *truth] if not p.is_file()]
        if missing:
            raise FileNotFoundError('Case requires complete input dates; missing:\n' + '\n'.join(missing))
        samples.append(dict(init_date=init.strftime('%Y%m%d'), target_dates=targets,
                            forecast_file=str(forecast), ensemble_members=[str(forecast)],
                            truth_files=list(map(str, truth))))
    # mode=test never estimates normalization or climatology from the 2023 case.
    dataset = MultiVariablePrecipitationDataset(
        samples, mode='test', train_end_date=config.train_end_date,
        region=config.data_config['region'], lat_range=config.data_config.get('lat_range'),
        lon_range=config.data_config.get('lon_range'),
        use_land_mask=config.data_config.get('use_land_mask', True),
        n_tp_members=config.tp_input_channels, use_anomaly=config.use_anomaly,
        anomaly_scale=config.anomaly_scale,
        anomaly_max_samples_per_group=config.anomaly_max_samples_per_group,
        aux_normalization=config.aux_normalization,
        deterministic_calibration=config.deterministic_calibration,
        climate_indices_enabled=config.climate_indices_enabled,
        climate_index_normalization=config.climate_index_normalization,
        include_indian_ocean=config.model_input_channels in (44, 45))
    dataset.target_schema = config.target_schema
    dataset.evaluation_split = 'case_study'
    if config.use_anomaly:
        # Existing checkpoints do not save climatology arrays. Reconstruct them
        # through the exact same 2004-2019 sample selection and implementation
        # used by normal inference, never from case observations/forecasts.
        print('[Case anomaly] Reconstructing training-only climatology (2004-2019); '
              'this may take time. No model training is performed.', flush=True)
        training, validation = load_multivar_dataset(
            config.data_config, aux_normalization=config.aux_normalization,
            deterministic_calibration=config.deterministic_calibration,
            climate_index_normalization=config.climate_index_normalization,
            evaluation_split='validation')
        for attr in ('forecast_lats_region', 'forecast_lons_region'):
            if not np.array_equal(getattr(training, attr), getattr(dataset, attr)):
                raise ValueError('Training and case grids differ; cannot reuse climatology')
        if not training.clim_forecast or not training.clim_truth:
            raise ValueError('Training climatology is empty; refusing zero-climatology fallback')
        dataset.clim_forecast = training.clim_forecast
        dataset.clim_truth = training.clim_truth
        del training, validation
    with np.load(norm_file) as norms:
        for name in ('forecast_min', 'forecast_max', 'truth_min', 'truth_max'):
            setattr(dataset, name, float(norms[name]))
    if not np.allclose([dataset.forecast_min, dataset.forecast_max],
                       [model.forecast_min.item(), model.forecast_max.item()]):
        raise ValueError('Checkpoint and normalization file disagree')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix('.tmp.nc')
    # Write to a temporary file so failures cannot publish a partial prediction NC.
    with nc.Dataset(temporary, 'w') as out:
        lat, lon = dataset.forecast_lats_region, dataset.forecast_lons_region
        for name, size in [('time', len(dataset)), ('lead_time', days), ('lat', len(lat)), ('lon', len(lon))]:
            out.createDimension(name, size)
        time = out.createVariable('time', str, ('time',))
        time[:] = np.asarray([s['init_date'] for s in dataset.valid_samples], dtype=object)
        out.createVariable('lead_time', 'i4', ('lead_time',))[:] = np.arange(1, days + 1)
        out.createVariable('lat', 'f8', ('lat',))[:] = lat
        out.createVariable('lon', 'f8', ('lon',))[:] = lon
        variables = {}
        for name in ('forecast', 'corrected', 'truth'):
            variables[name] = out.createVariable(name, 'f4', ('time', 'lead_time', 'lat', 'lon'), zlib=True)
            variables[name].units = 'mm/day'
        out.checkpoint = str(CHECKPOINT)
        out.purpose = 'Fixed-weight July 2023 case inference; no fitting or model selection'
        out.evaluation_split = 'case_study'
        out.time_convention = 'initialization date = D1'
        out.normalization_source = str(norm_file)
        out.use_anomaly = int(config.use_anomaly)
        out.climatology_source = ('Training-only 2004-2019; standard development loader'
                                 if config.use_anomaly else 'disabled')
        out.anomaly_scale = config.anomaly_scale
        out.training_end = config.train_end_date
        out.validation_end = config.validation_end_date
        for i in range(len(dataset)):
            batch = precipitation_collate_fn([dataset[i]])
            forecast = batch['forecast'].to(device)
            with torch.no_grad():
                residual = model.sample(
                    forecast, days, baseline_norm=batch['baseline'].to(device),
                    forecast_context=batch['forecast_context'].to(device),
                    raw_ensemble_mm=batch['raw_ensemble'].to(device))
                residual_norm = model.decode_residual_prediction(residual).cpu().numpy()[:, 0, 0]
            corrected_norm = batch['baseline'].numpy()[:, 0, 0] + residual_norm
            corrected = dataset.denormalize(corrected_norm, 'truth')
            # Match infer_global_correction.py. Direct-mm target schemas supply
            # a zero clim_truth tensor; legacy anomaly targets supply the actual
            # truth climatology, so do not unconditionally add it a second time.
            if config.use_anomaly:
                if 'clim_truth' not in batch:
                    raise KeyError('Anomaly inference requires dataset clim_truth')
                corrected += batch['clim_truth'].numpy()[:, 0, 0]
            if not np.isfinite(corrected).all():
                raise ValueError(f'Nonfinite case prediction: {dataset.valid_samples[i]["init_date"]}')
            variables['corrected'][i] = np.maximum(corrected, 0.)
            variables['forecast'][i] = batch['raw_forecast'].numpy()[:, 0, 0]
            variables['truth'][i] = batch['raw_truth'].numpy()[:, 0, 0]
            out.sync()
            print(f'[Case inference] {i + 1}/{len(dataset)} {dataset.valid_samples[i]["init_date"]}', flush=True)
    temporary.replace(OUTPUT)
    print(f'Saved: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
