"""Move a bounded part of legacy rain within each region and forecast window."""
import torch
from torch import nn
from torch.nn import functional as F

from modules.lead_adaptive import RISK_WINDOWS


class RainRedistributor(nn.Module):
    tile_size = 8
    donor_fraction = 0.25
    max_gain_mm_day = 15.0
    upper_weight = 0.50

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.diagnostic_windows = None

    def _redistribute(self, anchor, preference, birth_capacity, mask):
        height, width = anchor.shape[-2:]
        tile = self.tile_size
        pad = (0, (-width) % tile, 0, (-height) % tile)

        def tiles(field):
            return F.pad(field, pad).reshape(*field.shape[:3], (height+pad[3])//tile,
                                            tile, (width+pad[1])//tile, tile)

        dimensions = (0, 4, 6)  # lead days and cells within each tile
        donor = tiles(self.donor_fraction * anchor * mask)
        candidate = tiles(mask * (self.donor_fraction * anchor * preference.exp()
                                 + birth_capacity * preference.clamp_min(0)))
        available = donor.sum(dimensions, keepdim=True)
        demand = candidate.sum(dimensions, keepdim=True)
        ratio = available / torch.where(demand > 0, demand, torch.ones_like(demand))
        proposed = candidate * ratio - donor
        max_gain = proposed.amax(dimensions, keepdim=True)
        adjustment = proposed * (self.max_gain_mm_day /
                                 max_gain.clamp_min(self.max_gain_mm_day))
        return anchor + adjustment.reshape(*anchor.shape[:3], height+pad[3],
                                           width+pad[1])[..., :height, :width]

    def forward(self, amounts, members, land_mask, original_hw):
        if members.shape[2] != 11 or len(amounts) != RISK_WINDOWS[-1][1]:
            raise ValueError('Rain redistribution requires 11 EC fields and D1–46')
        # The base model is trained with its original losses. The daily event
        # objective updates the redistribution head through a detached anchor.
        amounts = amounts.detach().float()
        members = members.detach().float()
        padded_h, padded_w = amounts.shape[-2:]
        h, w = original_hw
        top, left = (padded_h-h)//2, (padded_w-w)//2
        crop = (..., slice(top, top+h), slice(left, left+w))
        land = (land_mask[crop] > .5).to(amounts.dtype)
        output = [amounts[:RISK_WINDOWS[0][0]]]
        for index, (start, stop) in enumerate(RISK_WINDOWS):
            anchor = amounts[start:stop][crop]
            ensemble = members[start:stop][crop]
            tp = ensemble[:, :, :1]
            upper = ensemble[:, :, 1:].kthvalue(9, dim=2, keepdim=True).values
            fractions = torch.stack([(ensemble >= t).float().mean(2)
                                     for t in (10., 25., 50.)], dim=2)
            near = F.avg_pool2d(fractions.flatten(0, 1), 3, stride=1, padding=1,
                                count_include_pad=False).reshape_as(fractions)
            reference = torch.lerp(tp, upper, self.upper_weight)
            proposal = reference + 15*near[:, :, 1:2] + 25*near[:, :, 2:3]
            features = torch.cat((torch.log1p(anchor)/4, torch.log1p(tp)/4,
                                  torch.log1p(upper)/4, torch.log1p(proposal)/4,
                                  near, torch.full_like(anchor, index/(len(RISK_WINDOWS)-1))), dim=2)
            preference = self.net(features.flatten(0, 1)).float().tanh().reshape_as(anchor)
            corrected = self._redistribute(anchor, preference, 0.25*proposal, land)
            padding = (left, padded_w-w-left, top, padded_h-h-top)
            output.append(amounts[start:stop] + F.pad(corrected-anchor, padding))
            if self.diagnostic_windows is not None:
                self.diagnostic_windows.append({
                    'location_anchor': anchor,
                    'location_proposal': proposal,
                    'location_score': proposal * preference.exp(),
                    'location_upper_weight': torch.full_like(anchor, self.upper_weight),
                })
        return torch.cat(output)
