"""Bounded weekly rain-field adjustment informed by the direct event forecast."""
import torch
from torch import nn

from modules.lead_adaptive import RISK_WINDOWS


class WeeklyRainAdapter(nn.Module):
    def __init__(self, auxiliary_channels, shared_channels, hidden=32,
                 max_adjustment_mm=15.0):
        super().__init__()
        if max_adjustment_mm <= 0:
            raise ValueError('Weekly adjustment bound must be positive')
        self.max_adjustment_mm = float(max_adjustment_mm)
        self.net = nn.Sequential(
            nn.Conv2d(auxiliary_channels + shared_channels + 11, hidden, 3,
                      padding=1),
            nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2),
            nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv2d(hidden, 1, 1),
        )
        # Start at the existing amount forecast, preserving its initial scores.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, amounts, raw_members, auxiliary, thresholds,
                event_probabilities, shared_features=(), land_mask=None):
        if (amounts.shape[:2] != raw_members.shape[:2]
                or amounts.shape[:2] != auxiliary.shape[:2]
                or amounts.shape[2] != 1):
            raise ValueError('Weekly adapter needs aligned daily fields')
        if (amounts.shape[0] != RISK_WINDOWS[-1][1]
                or any(left[1] != right[0]
                       for left, right in zip(RISK_WINDOWS[:-1], RISK_WINDOWS[1:]))):
            raise ValueError('Weekly adapter needs contiguous D15-46 windows')
        if thresholds.shape[:3] != (len(RISK_WINDOWS), amounts.shape[1], 5):
            raise ValueError('Weekly adapter needs five local quantile thresholds')
        if event_probabilities.shape[:3] != thresholds.shape[:3]:
            raise ValueError('Weekly adapter needs aligned event probabilities')
        mask = None
        if land_mask is not None:
            mask = land_mask.to(device=amounts.device, dtype=amounts.dtype)
            if mask.ndim == 2:
                mask = mask[None, None]
            if mask.shape[-2:] != amounts.shape[-2:]:
                raise ValueError('Weekly adapter land mask must match the grid')
        # The strong-event windows start at D15. Preserve D1-14 verbatim so
        # the physical amount output remains aligned with all 46 lead days.
        corrected = [amounts[:RISK_WINDOWS[0][0]]]
        for index, (start, stop) in enumerate(RISK_WINDOWS):
            baseline_days = amounts[start:stop]
            baseline_total = baseline_days.sum(0)
            members = raw_members[start:stop].sum(0).clamp_min(0)
            mean = members.mean(1, keepdim=True)
            spread = members.std(1, keepdim=True, unbiased=False)
            ordered = members.sort(1).values
            threshold = thresholds[index, :, 3:5].clamp_min(0)
            fraction = (members[:, :, None] >= threshold[:, None]).float().mean(1)
            probability = event_probabilities[index, :, 3:5].detach()
            features = torch.cat((
                torch.log1p(mean) / 5, torch.log1p(spread) / 5,
                torch.log1p(ordered[:, 2:3]) / 5,
                torch.log1p(ordered[:, 7:8]) / 5,
                fraction, torch.log1p(threshold) / 5,
                torch.log1p(baseline_total) / 5, probability,
                auxiliary[start:stop].mean(0).detach(),
                *(feature[start:stop].mean(0).detach()
                  for feature in shared_features),
                *(feature[start:stop].amax(0).detach()
                  for feature in shared_features),
            ), dim=1)
            if features.shape[1] != self.net[0].in_channels:
                raise ValueError('Weekly adapter feature count does not match network')
            bound = (4.0 + 0.25 * spread).clamp_max(self.max_adjustment_mm)
            delta = torch.tanh(self.net(features)) * bound
            if mask is not None:
                delta = delta * mask
            target_total = (baseline_total + delta).clamp_min(0)
            # Positive adjustments can create rain where the old field was dry.
            # Negative adjustments preserve the existing daily proportions.
            raw_daily = raw_members[start:stop].mean(2, keepdim=True).clamp_min(0)
            birth_weights = (raw_daily + 0.5) / (
                raw_daily.sum(0, keepdim=True) + 0.5 * (stop-start))
            added = baseline_days + (target_total-baseline_total).clamp_min(0).unsqueeze(0) * birth_weights
            reduced = baseline_days * (
                target_total / baseline_total.clamp_min(1e-6)).unsqueeze(0)
            corrected.append(torch.where((target_total >= baseline_total).unsqueeze(0),
                                         added, reduced))
        return torch.cat(corrected, dim=0)
