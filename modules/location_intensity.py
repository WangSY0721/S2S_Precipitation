"""Reconstruct daily rain from separate location and conditional amount heads."""
import torch
from torch import nn
from torch.nn import functional as F


class LocationIntensityDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.location = nn.Sequential(
            nn.Conv2d(2 * channels + 8, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 1, 1))
        self.intensity = nn.Sequential(
            nn.Conv2d(channels + 2, 16, 1), nn.SiLU(), nn.Conv2d(16, 3, 1))
        self.week_scale = nn.Conv2d(channels, 1, 1)
        # A fresh model must reproduce the physical anchor used for the
        # validation fallback. The gate itself receives gradients at zero.
        self.correction_gate = nn.Parameter(torch.zeros(()))
        self.diagnostic_windows = None
        nn.init.constant_(self.location[-1].bias, 1.4)
        nn.init.zeros_(self.week_scale.weight)
        nn.init.zeros_(self.week_scale.bias)

    def forward(self, baseline, members, precipitation_features, circulation_features):
        days, batch, fields, height, width = members.shape
        if fields != 11:
            raise ValueError('Location/intensity decoder requires tp followed by 10 members')
        members = members.float().clamp_min(0).flatten(0, 1)
        precip = precipitation_features.flatten(0, 1)
        circulation = circulation_features.flatten(0, 1)

        # Do not average drifting rain centers into one weak rainfall field.
        fractions = torch.cat([(members >= mm).float().mean(1, keepdim=True)
                               for mm in (1, 10, 25, 50)], dim=1)
        nearby = F.avg_pool2d(fractions[:, 1:], 3, stride=1, padding=1,
                              count_include_pad=False)
        weekly = nearby[:, 1:2].reshape(days, batch, 1, height, width)
        consensus = weekly.mean(0, keepdim=True).expand_as(weekly).flatten(0, 1)
        location = self.location(torch.cat((precip, circulation, fractions,
                                            nearby, consensus), dim=1))

        # tp retains its identity; an upper perturbed-member amount can supply
        # an intensity reference even where tp itself is dry.
        tp = members[:, :1]
        upper = members[:, 1:].kthvalue(9, dim=1, keepdim=True).values
        mix, log_scale, extra = self.intensity(torch.cat((
            circulation, torch.log1p(tp) / 4, torch.log1p(upper) / 4), dim=1)).float().chunk(3, 1)
        upper_weight = mix.sigmoid()
        reference = torch.lerp(tp, upper, upper_weight)
        conditional_amount = reference * torch.exp(1.5 * log_scale.tanh()) + F.softplus(extra - 3)
        location_score = location.float().sigmoid()
        daily = (location_score * conditional_amount).reshape(days, batch, 1, height, width)

        # A weekly adjustment rescales the daily proposals together, retaining
        # their distribution across days and conserving the final weekly total.
        scale = torch.exp(self.week_scale(circulation_features.mean(0)).float().tanh())
        proposal = daily * scale.unsqueeze(0)
        prediction = (baseline + self.correction_gate.tanh() * (proposal - baseline)).clamp_min(0)
        if self.diagnostic_windows is not None:
            self.diagnostic_windows.append({
                'location_anchor': baseline.detach(),
                'location_proposal': proposal.detach(),
                'location_score': location_score.detach().reshape_as(baseline),
                'location_upper_weight': upper_weight.detach().reshape_as(baseline),
            })
        return prediction, prediction.sum(0)


def daily_heavy_event_loss(amount, truth, mask, thresholds=(25., 50.)):
    """Soft CSI with a positive-event log loss for useful gradients in missed cores."""
    valid = (mask.expand_as(truth) > 0) & torch.isfinite(truth)
    log_amount = torch.log1p(amount.float().clamp_min(0))
    losses = []
    for threshold in thresholds:
        logits = (log_amount - torch.log1p(log_amount.new_tensor(threshold))) / .25
        forecast = logits.sigmoid() * valid
        event = (truth >= threshold).float() * valid
        observed = event.sum()
        hit = (event * forecast).sum()
        union = forecast.sum() + observed - hit
        false_rain = forecast.sum() / valid.sum().clamp_min(1)
        csi_loss = torch.where(observed > 0, 1 - hit / union.clamp_min(1e-6), false_rain)
        missed_core = (event * F.softplus(-logits)).sum() / observed.clamp_min(1)
        losses.append(csi_loss + .2 * missed_core)
    return torch.stack(losses).mean()
