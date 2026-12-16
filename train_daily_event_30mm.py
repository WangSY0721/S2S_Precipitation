"""Fit the daily 30 mm head on reforecasts from a frozen base model."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config_server as config
from data.china_mask import china_mask
from data.transposed_collate import precipitation_collate_fn
from data_split_policy import TRAIN_END, TRAIN_START, partition_development_samples
from infer_multivar import _checkpoint_path, load_multivar_data, load_multivar_model
from modules.lead_adaptive import RISK_WINDOWS
from modules.rain_redistribution import (
    DAILY_EVENT_CHECKPOINT_VERSION, DAILY_EVENT_THRESHOLD_MM, DailyRainEventHead,
    checkpoint_sha256,
)

SEED = 3015
LEARNING_RATE = .001
POSITIVE_WEIGHT = 4.
ROUTED_TS_WEIGHT = .20
WINDOW_REGRET_WEIGHT = .03


def window_losses(logits, routed, off, truth, valid):
    target = (truth >= DAILY_EVENT_THRESHOLD_MM).float() * valid
    # Undo the analytical log-odds shift of positive-weighted BCE so the
    # exported unshifted sigmoid still estimates the exceedance probability.
    bce = F.binary_cross_entropy_with_logits(
        logits + math.log(POSITIVE_WEIGHT), target, reduction='none',
        pos_weight=logits.new_tensor(POSITIVE_WEIGHT))
    classification = (bce * valid).sum() / valid.sum().clamp_min(1)

    predicted = ((routed - DAILY_EVENT_THRESHOLD_MM) / 3.).sigmoid() * valid
    hit, observed, predicted_total = (predicted * target).sum(), target.sum(), predicted.sum()
    soft_ts_loss = torch.where(
        observed > 0, 1 - hit / (observed + predicted_total - hit).clamp_min(1e-6),
        predicted_total / valid.sum().clamp_min(1))

    complete = valid.all(dim=0)
    truth_sum = torch.where(valid, truth, 0.).sum(dim=0)
    routed_error = (routed.sum(dim=0) - truth_sum).abs()
    off_error = (off.sum(dim=0) - truth_sum).abs()
    regret = ((routed_error - off_error).clamp_min(0) * complete).sum() / complete.sum().clamp_min(1)
    return classification, soft_ts_loss, regret


def load_frozen_training_data():
    base_path = Path(_checkpoint_path())
    model = load_multivar_model().eval().requires_grad_(False)
    redistributor = model.rain_redistributor
    leads = RISK_WINDOWS[-1][1]
    if redistributor is None or config.forecast_lead_time != leads or config.tp_input_channels != 11:
        raise ValueError('Frozen allocation training requires the D1–46 model and all 11 EC fields')
    device = next(model.parameters()).device
    dataset, _ = load_multivar_data(config.data_config)
    allowed, validation = partition_development_samples(dataset.valid_samples)
    if not allowed or validation or len(allowed) != len(dataset):
        raise ValueError('Expected training-only initializations and targets from 2004–2019')
    with np.load(base_path.with_name('normalization_params.npz')) as norm:
        dataset.forecast_min, dataset.forecast_max = float(norm['forecast_min']), float(norm['forecast_max'])
    china = torch.as_tensor(china_mask(dataset.forecast_lats_region, dataset.forecast_lons_region),
                            device=device)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(SEED),
                        collate_fn=precipitation_collate_fn)
    return base_path, model, loader, china


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base_path, model, loader, china = load_frozen_training_data()
    redistributor = model.rain_redistributor
    leads = RISK_WINDOWS[-1][1]
    device = china.device
    torch.manual_seed(SEED)
    head = DailyRainEventHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
    totals = torch.zeros(3, device=device)
    grid_days = positive_days = 0
    for index, batch in enumerate(loader, start=1):
        ensemble = batch['raw_ensemble'].to(device)
        truth = batch['raw_truth'].to(device)
        redistributor.daily_event_fit_windows = []
        with torch.no_grad():
            model.sample(batch['forecast'].to(device), leads, baseline_norm=batch['baseline'],
                         forecast_context=batch['forecast_context'], raw_ensemble_mm=ensemble)
        windows = redistributor.daily_event_fit_windows
        redistributor.daily_event_fit_windows = None
        if [(w.start, w.start + len(w.anchor)) for w in windows] != list(RISK_WINDOWS):
            raise RuntimeError('Frozen model did not produce all five redistribution windows')

        optimizer.zero_grad(set_to_none=True)
        for window, (start, stop) in zip(windows, RISK_WINDOWS):
            observed = truth[start:stop]
            valid = ((window.land > .5) & china & torch.isfinite(observed)
                     & torch.isfinite(ensemble[start:stop]).all(dim=2, keepdim=True))
            routed, logits, _ = redistributor.route_daily_event(window, head)
            losses = window_losses(logits, routed, window.off, observed, valid)
            classification, ts, regret = losses
            loss = classification + ROUTED_TS_WEIGHT * ts + WINDOW_REGRET_WEIGHT * regret
            (loss / len(windows)).backward()
            totals += torch.stack([term.detach() for term in losses])
            grid_days += int(valid.sum())
            positive_days += int(((observed >= DAILY_EVENT_THRESHOLD_MM) & valid).sum())
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if index == 1 or index % 25 == 0 or index == len(loader):
            means = (totals / (index * len(windows))).tolist()
            print(f'[Daily 30 mm fit] {index}/{len(loader)} BCE={means[0]:.5f} '
                  f'amount_soft_TS_loss={means[1]:.5f} window_regret={means[2]:.5f}', flush=True)
    if not positive_days:
        raise RuntimeError('Training has no valid daily 30 mm events')

    stats = {
        'base_checkpoint_sha256': checkpoint_sha256(base_path),
        'base_checkpoint_step': int(config.checkpoint_step),
        'train_start': TRAIN_START,
        'train_end': TRAIN_END,
        'training_initializations': len(loader),
        'training_passes': 1,
        'valid_grid_days': grid_days,
        'positive_grid_days': positive_days,
        'threshold_mm_day': DAILY_EVENT_THRESHOLD_MM,
        'seed': SEED,
        'learning_rate': LEARNING_RATE,
        'positive_weight': POSITIVE_WEIGHT,
        'routed_ts_weight': ROUTED_TS_WEIGHT,
        'window_regret_weight': WINDOW_REGRET_WEIGHT,
        'priority_boost_limit': float(1.5 * head.priority_logit.detach().sigmoid()),
        'mean_window_losses': dict(zip(('BCE', 'amount_soft_TS_loss', 'window_regret_mm'), means)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'format_version': DAILY_EVENT_CHECKPOINT_VERSION, 'training': stats,
                'head': {key: value.cpu() for key, value in head.state_dict().items()}},
               args.output)
    args.output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(f'[Daily 30 mm fit] Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
