"""Permutation-equivariant correction of physical precipitation members."""
import torch
from torch import nn

from modules.lead_adaptive import RISK_WINDOWS


class MemberCorrection(nn.Module):
    def __init__(self, auxiliary_channels=34, hidden=24):
        super().__init__()
        self.auxiliary_channels = auxiliary_channels
        self.net = nn.Sequential(
            nn.Conv2d(5 + auxiliary_channels, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw, amount, atmospheric):
        # raw: lead,batch,member,H,W. Every member uses identical weights.
        t, b, m, h, w = raw.shape
        mean = raw.mean(2, keepdim=True)
        spread = raw.std(2, unbiased=False, keepdim=True)
        if atmospheric.shape != (t, b, self.auxiliary_channels, h, w):
            raise ValueError('Atmospheric channel shape does not match member correction')
        shared = torch.cat((
            torch.log1p(mean), torch.log1p(spread), torch.log1p(amount),
            atmospheric.clamp(-5, 5)), 2)
        individual = torch.stack((torch.log1p(raw),
                                  torch.log1p(raw)-torch.log1p(mean)), 3)
        features = torch.cat((individual, shared.unsqueeze(2).expand(
            t, b, m, 3 + self.auxiliary_channels, h, w)), 3).reshape(
                t*b*m, 5 + self.auxiliary_channels, h, w)
        delta = 0.5 * torch.tanh(self.net(features)).reshape(t, b, m, h, w)
        # The amount branch supplies a shared additive shift; deviations remain
        # tied to each original member. The learned term adjusts their spread.
        corrected = (raw + amount - mean + delta * (1 + spread)).clamp_min(0)
        corrected_mean = corrected.mean(2, keepdim=True)
        # Clipping can increase the member mean when the amount branch predicts
        # less rain than the raw ensemble. Keep the two published products aligned.
        return torch.where(
            corrected_mean > 1e-6,
            corrected * (amount / corrected_mean.clamp_min(1e-6)),
            amount.expand_as(corrected))


def empirical_crps(members, truth):
    """Empirical ensemble CRPS, with members on axis 2."""
    first = (members - truth).abs().mean(2, keepdim=True)
    pair = (members.unsqueeze(3)-members.unsqueeze(2)).abs().mean((2, 3), keepdim=False)
    return first - 0.5 * pair.unsqueeze(2)


def window_probabilities(members, thresholds, bandwidth_mm=1.0,
                         spread_fraction=0.15):
    """Smooth member exceedance for differentiable training and inference."""
    if bandwidth_mm <= 0 or spread_fraction < 0:
        raise ValueError('Member exceedance bandwidth must be positive')
    windows = torch.stack([members[start:stop].sum(0) for start, stop in RISK_WINDOWS])
    spread = windows.std(2, unbiased=False, keepdim=True)
    bandwidth = spread_fraction*spread + bandwidth_mm
    probabilities = torch.sigmoid((windows[:, :, None] - thresholds[:, :, :, None])
                                  / bandwidth[:, :, None]).mean(3)
    return probabilities.clamp(1e-5, 1-1e-5), windows
