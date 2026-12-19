"""Reallocate a fixed grid-cell rain total among the days in each D15–42 window."""
import torch
from torch import nn
from torch.nn import functional as F

from modules.lead_adaptive import RISK_WINDOWS

WINDOWS = tuple((start, stop) for start, stop in RISK_WINDOWS if stop <= 42)
LEADS = (WINDOWS[0][0] + 1, WINDOWS[-1][1])
VERSION = 1
BASELINE_FIELD = 'corrected_before_gridcell_shares'
DRY_PRIOR_MM = .05
MAX_LOG_ADJUSTMENT = 3.
SHARE_FEATURE_CHANNELS = 12 + 8 + 2


class GridcellShareHead(nn.Module):
    def __init__(self, base_dim, conditioning_channels=0):
        super().__init__()
        self.context = nn.Sequential(nn.Conv2d(4 * base_dim, 12, 1), nn.SiLU(),
                                     nn.Conv2d(12, 12, 3, padding=1), nn.SiLU())
        self.adjustment = nn.Sequential(nn.Conv2d(SHARE_FEATURE_CHANNELS + conditioning_channels, 16, 1), nn.SiLU(),
                                        nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.adjustment[-1].weight)
        nn.init.zeros_(self.adjustment[-1].bias)

    def share_features(self, window, rain, total):
        days, _, _, height, width = rain.shape
        start = window.rain.start
        precip, circulation = (feature[start:start + days] for feature in window.decoder_features)
        context = self.context(torch.cat((precip, circulation), dim=2).flatten(0, 1).float())
        context = F.interpolate(context, size=window.padded_hw, mode='bilinear', align_corners=False)
        top, left = window.crop_origin
        context = context[..., top:top + height, left:left + width]

        return torch.cat((context, window.rain_features.flatten(0, 1),
                          rain.log1p().flatten(0, 1) / 4,
                          total.expand_as(rain).log1p().flatten(0, 1) / 4), dim=1)

    def allocate(self, inputs, rain, total, members):
        log_adjustment = MAX_LOG_ADJUSTMENT * self.adjustment(inputs).reshape_as(rain).tanh()
        wet_support = (members >= .1).float().mean(dim=2, keepdim=True)
        # A dry day with ensemble support can receive rain from a wet day in this window.
        prior = torch.where(rain > 0., rain, DRY_PRIOR_MM * wet_support)
        weight = prior * log_adjustment.exp()
        weight_sum = weight.sum(dim=0, keepdim=True)
        shares = weight / torch.where(weight_sum > 0., weight_sum, 1.)
        return total * shares

    def forward(self, window, baseline, forecast_valid):
        complete = forecast_valid.all(dim=0, keepdim=True)
        rain = torch.where(complete, baseline, 0.)
        total = rain.sum(dim=0, keepdim=True)
        features = self.share_features(window, rain, total)
        amount = self.allocate(features, rain, total, window.rain.ensemble)
        return torch.where(complete, amount, baseline)


def load_frozen_share_head(path, identity, device):
    checkpoint = torch.load(path, map_location='cpu')
    training = checkpoint['training']
    if (checkpoint['format_version'] != VERSION or training['training_leads_inclusive'] != list(LEADS)
            or any(training.get(name) != value for name, value in identity.items())):
        raise ValueError('Grid-cell shares checkpoint does not match the frozen same-day model')
    head = GridcellShareHead(identity['decoder_base_dim'])
    head.load_state_dict(checkpoint['head'], strict=True)
    return head.to(device).eval().requires_grad_(False)


def captured_windows(windows):
    selected = [window for window in windows if window.rain.start < WINDOWS[-1][1]]
    if [(w.rain.start, w.rain.start + len(w.rain.anchor)) for w in selected] != list(WINDOWS):
        raise RuntimeError('Expected the four D15–42 decoder-feature windows')
    return selected
