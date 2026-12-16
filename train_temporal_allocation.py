"""Fit same-day and adjacent-day allocation heads on a shared frozen forecast."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import config_server as config
from data_split_policy import TRAIN_END, TRAIN_START
from modules.lead_adaptive import RISK_WINDOWS
from modules.location_intensity import daily_heavy_event_loss
from modules.rain_redistribution import (
    ALLOCATION_ARMS, ALLOCATION_CHECKPOINT_VERSION, TemporalAllocationHead, checkpoint_sha256,
)
from train_daily_event_30mm import LEARNING_RATE, SEED, WINDOW_REGRET_WEIGHT, load_frozen_training_data

THRESHOLDS = (25., 30., 50.)
EVENT_WEIGHT = .20
LOSS_NAMES = ('daily_log_amount', 'daily_heavy_event', 'weekly_regret_mm')


def allocation_losses(routed, baseline, truth, valid):
    observed = torch.where(valid, truth, 0.).clamp_min(0.)
    amount_error = F.smooth_l1_loss(routed.clamp_min(0.).log1p(), observed.log1p(), reduction='none')
    amount_loss = (amount_error * valid).sum() / valid.sum().clamp_min(1)
    event_loss = daily_heavy_event_loss(routed, truth, valid, thresholds=THRESHOLDS)

    complete = valid.all(dim=0)
    observed_sum = observed.sum(dim=0)
    error = (routed.sum(dim=0) - observed_sum).abs()
    baseline_error = (baseline.sum(dim=0) - observed_sum).abs()
    regret = ((error - baseline_error).clamp_min(0.) * complete).sum() / complete.sum().clamp_min(1)
    return torch.stack((amount_loss, event_loss, regret))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base_path, model, loader, china = load_frozen_training_data()
    redistributor = model.rain_redistributor
    device = china.device
    width = model.simple_unet.base_dim
    heads = {}
    for arm in ALLOCATION_ARMS:
        torch.manual_seed(SEED)
        heads[arm] = TemporalAllocationHead(width, arm).to(device)
    optimizers = {arm: torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
                  for arm, head in heads.items()}
    weights = torch.tensor((1., EVENT_WEIGHT, WINDOW_REGRET_WEIGHT), device=device)
    totals = {arm: torch.zeros_like(weights) for arm in ALLOCATION_ARMS}
    valid_days = torch.zeros((), dtype=torch.long, device=device)
    events = torch.zeros(len(THRESHOLDS), dtype=torch.long, device=device)
    for index, batch in enumerate(loader, start=1):
        ensemble = batch['raw_ensemble'].to(device)
        truth = batch['raw_truth'].to(device)
        windows = []
        redistributor.allocation_fit_windows = windows
        try:
            model.sample(batch['forecast'].to(device), RISK_WINDOWS[-1][1],
                         baseline_norm=batch['baseline'], forecast_context=batch['forecast_context'],
                         raw_ensemble_mm=ensemble)
        finally:
            redistributor.allocation_fit_windows = None
        if [(w.rain.start, w.rain.start + len(w.rain.anchor)) for w in windows] != list(RISK_WINDOWS):
            raise RuntimeError('Frozen model did not produce the expected redistribution windows')

        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        for window, (start, stop) in zip(windows, RISK_WINDOWS):
            observed = truth[start:stop]
            valid = ((window.rain.land > .5) & china & torch.isfinite(observed)
                     & torch.isfinite(ensemble[start:stop]).all(dim=2, keepdim=True))
            for arm, head in heads.items():
                routed, _ = redistributor.route_allocation(window, head)
                losses = allocation_losses(routed, window.rain.off, observed, valid)
                (losses.dot(weights) / len(windows)).backward()
                totals[arm] += losses.detach()
            valid_days += valid.sum()
            events += torch.stack([((observed >= threshold) & valid).sum() for threshold in THRESHOLDS])
        for arm, optimizer in optimizers.items():
            torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if index == 1 or index % 25 == 0 or index == len(loader):
            for arm, total in totals.items():
                means = (total / (index * len(windows))).tolist()
                print(f'[Temporal allocation fit] {index}/{len(loader)} {arm} '
                      f'amount={means[0]:.5f} heavy={means[1]:.5f} weekly_regret={means[2]:.5f}', flush=True)
        # Release captured activations before the next full forecast.
        del window, windows
    event_counts = dict(zip((str(int(lim)) for lim in THRESHOLDS), events.tolist()))
    if not event_counts['30']:
        raise RuntimeError('Training has no valid daily 30 mm events')

    stats = dict(base_checkpoint_sha256=checkpoint_sha256(base_path),
                 training_normalization_sha256=checkpoint_sha256(base_path.with_name('normalization_params.npz')),
                 base_checkpoint_step=int(config.checkpoint_step), train_start=TRAIN_START,
                 train_end=TRAIN_END, training_initializations=len(loader), training_passes=1,
                 decoder_base_dim=width, valid_grid_days=int(valid_days), events_by_threshold=event_counts,
                 seed=SEED, learning_rate=LEARNING_RATE, thresholds_mm_day=THRESHOLDS,
                 loss_weights=dict(zip(LOSS_NAMES, (1., EVENT_WEIGHT, WINDOW_REGRET_WEIGHT))),
                 mean_window_losses={arm: dict(zip(LOSS_NAMES, (total / (len(loader) * len(RISK_WINDOWS))).tolist()))
                                     for arm, total in totals.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format_version=ALLOCATION_CHECKPOINT_VERSION, training=stats,
                    heads={arm: {name: value.cpu() for name, value in head.state_dict().items()}
                           for arm, head in heads.items()}), args.output)
    args.output.with_suffix('.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(f'[Temporal allocation fit] Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
