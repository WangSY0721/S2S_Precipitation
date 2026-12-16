"""Fit D15–42 daily shares for the frozen same-day allocation product."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import config_server as config
from data.rainfall_postprocess import apply_25mm_postprocessing
from data_split_policy import TRAIN_END, TRAIN_START
from modules.gridcell_shares import (
    DRY_PRIOR_MM, LEADS, MAX_LOG_ADJUSTMENT, VERSION, WINDOWS, GridcellShareHead, captured_windows,
)
from modules.lead_adaptive import RISK_WINDOWS
from modules.location_intensity import daily_heavy_event_loss
from modules.rain_redistribution import (
    ALLOCATION_CHECKPOINT_VERSION, TemporalAllocationHead, checkpoint_sha256,
)
from train_daily_event_30mm import LEARNING_RATE, SEED, load_frozen_training_data
from train_temporal_allocation import EVENT_WEIGHT, THRESHOLDS


def load_same_day_training_data(same_day_path):
    base_path, model, loader, china = load_frozen_training_data()
    device = china.device
    dataset = loader.dataset
    if dataset.land_mask is None:
        raise ValueError('Grid-cell share training requires a land mask for the 25 mm repair')
    dataset_land = np.asarray(dataset.land_mask, dtype=np.float32)
    if dataset_land.shape != tuple(china.shape):
        from scipy.ndimage import zoom
        factors = tuple(target / source for target, source in zip(china.shape, dataset_land.shape))
        dataset_land = zoom(dataset_land, factors, order=0)
    land = (dataset_land > .5) & china.cpu().numpy()
    if not land.any():
        raise ValueError('No land in the training verification domain')
    base_digest = checkpoint_sha256(base_path)
    norm_digest = checkpoint_sha256(base_path.with_name('normalization_params.npz'))
    width = model.simple_unet.base_dim
    temporal = torch.load(same_day_path, map_location='cpu')
    source = temporal['training']
    if (temporal['format_version'] != ALLOCATION_CHECKPOINT_VERSION
            or source['base_checkpoint_sha256'] != base_digest
            or source['training_normalization_sha256'] != norm_digest
            or source['decoder_base_dim'] != width):
        raise ValueError('Same-day checkpoint does not match the base weights and normalization')
    same_day = TemporalAllocationHead(width, 'same_day')
    same_day.load_state_dict(temporal['heads']['same_day'], strict=True)
    redistributor = model.rain_redistributor
    redistributor.temporal_allocation_head = same_day.to(device).eval().requires_grad_(False)
    identity = dict(base_checkpoint_sha256=base_digest, training_normalization_sha256=norm_digest,
                    temporal_allocation_checkpoint_sha256=checkpoint_sha256(same_day_path),
                    base_checkpoint_step=int(config.checkpoint_step), decoder_base_dim=width)
    return model, loader, land, identity


@torch.no_grad()
def repaired_training_forecast(model, dataset, batch, land):
    device = next(model.parameters()).device
    redistributor = model.rain_redistributor
    first, last = WINDOWS[0][0], WINDOWS[-1][1]
    windows = []
    redistributor.allocation_fit_windows = windows
    try:
        residuals = model.sample(batch['forecast'].to(device), RISK_WINDOWS[-1][1],
                                 baseline_norm=batch['baseline'], forecast_context=batch['forecast_context'],
                                 raw_ensemble_mm=batch['raw_ensemble'])
    finally:
        redistributor.allocation_fit_windows = None
    windows = captured_windows(windows)
    decoded = model.decode_residual_prediction(residuals[:, 0, 0].cpu()).numpy()
    normalized = batch['baseline'][:, 0, 0].numpy() + decoded
    before = dataset.denormalize(normalized, 'truth')
    if dataset.use_anomaly and 'clim_truth' in batch:
        before = before + batch['clim_truth'][:, 0, 0].numpy()
    before = np.maximum(before[first:last], 0.).astype(np.float32)
    members = batch['raw_ensemble'][first:last, 0].numpy().transpose(0, 2, 3, 1).astype(np.float32)
    raw = batch['raw_forecast'][first:last, 0, 0].numpy()
    anchors = torch.cat([w.rain.anchor[:, 0, 0] for w in windows]).cpu().numpy()
    baseline = apply_25mm_postprocessing(anchors, before, members, land, redistributor.tile_size, WINDOWS)
    forecast_valid = land & np.isfinite(raw) & np.isfinite(members).all(-1)
    return (windows, torch.as_tensor(baseline[:, None, None], device=device),
            torch.as_tensor(forecast_valid[:, None, None], device=device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--same-day', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model, loader, land, identity = load_same_day_training_data(args.same_day)
    device = next(model.parameters()).device

    torch.manual_seed(SEED)
    head = GridcellShareHead(identity['decoder_base_dim']).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
    totals = torch.zeros(2, device=device)
    valid_days = 0
    events = 0
    first, last = WINDOWS[0][0], WINDOWS[-1][1]
    for index, batch in enumerate(loader, start=1):
        windows, baseline, forecast_valid = repaired_training_forecast(model, loader.dataset, batch, land)
        truth = batch['raw_truth'][first:last].to(device)
        optimizer.zero_grad(set_to_none=True)
        for window, (start, stop) in zip(windows, WINDOWS):
            section = slice(start - first, stop - first)
            forecast_mask = forecast_valid[section]
            observed = truth[section]
            valid = forecast_mask.all(dim=0, keepdim=True) & torch.isfinite(observed)
            amount = head(window, baseline[section], forecast_mask)
            amount = torch.where(valid, amount, 0.)
            observed_log = torch.where(valid, observed, 0.).clamp_min(0.).log1p()
            error = F.smooth_l1_loss(amount.log1p(), observed_log, reduction='none')
            daily = (error * valid).sum() / valid.sum().clamp_min(1)
            heavy = daily_heavy_event_loss(amount, observed, valid, thresholds=THRESHOLDS)
            ((daily + EVENT_WEIGHT * heavy) / len(WINDOWS)).backward()
            totals += torch.stack((daily.detach(), heavy.detach()))
            valid_days += int(valid.sum())
            events += int(((observed >= 30.) & valid).sum())
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if index == 1 or index % 25 == 0 or index == len(loader):
            mean = (totals / (index * len(WINDOWS))).tolist()
            print(f'[Grid-cell shares] {index}/{len(loader)} amount={mean[0]:.5f} heavy={mean[1]:.5f}', flush=True)
        del window, windows
    if not events:
        raise RuntimeError('No valid 30 mm events in D15–42 training windows')

    stats = dict(**identity,
                 training_leads_inclusive=list(LEADS), train_start=TRAIN_START, train_end=TRAIN_END,
                 training_initializations=len(loader), training_passes=1, seed=SEED,
                 learning_rate=LEARNING_RATE, valid_grid_days=valid_days, observed_30mm_events=events,
                 thresholds_mm_day=THRESHOLDS, heavy_event_loss_weight=EVENT_WEIGHT,
                 dry_prior_mm=DRY_PRIOR_MM, max_log_adjustment=MAX_LOG_ADJUSTMENT,
                 mean_window_losses=dict(zip(('daily_log_amount', 'daily_heavy_event'), mean)))
    torch.save(dict(format_version=VERSION, training=stats, head=head.cpu().state_dict()), args.output)
    args.output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(f'[Grid-cell shares] Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
