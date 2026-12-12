"""Dual-decoder temporal U-Net for subseasonal precipitation correction.

Precipitation and circulation have independent encoders, temporal blocks and
decoders. They meet only at supervised output heads. Different batch samples
never exchange temporal information.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .simple_unet_backbone import SimpleUNetBackbone, DoubleConv, Down, Up


class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.depthwise = nn.Conv3d(
            channels, channels, (3, 1, 1), padding=(dilation, 0, 0),
            dilation=(dilation, 1, 1), groups=channels)
        self.mix = nn.Conv3d(channels, channels, 1)
        self.activation = nn.SiLU()

    def forward(self, x):
        return x + 0.1 * self.mix(self.activation(self.depthwise(x)))


class MemberSetAttentionPooling(nn.Module):
    """Permutation-invariant, condition-aware pooling of ensemble members."""

    def __init__(self, channels, n_heads):
        super().__init__()
        if channels % n_heads:
            raise ValueError("Member feature channels must be divisible by attention heads")
        self.member_norm = nn.LayerNorm(channels)
        self.query_norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            channels, n_heads, batch_first=True, dropout=0.0)
        self.output = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, channels * 2), nn.SiLU(),
            nn.Linear(channels * 2, channels))

    def forward(self, members, query):
        # Member ordering changes only key/value ordering, not the pooled result.
        normalized_members = self.member_norm(members)
        pooled, weights = self.attention(
            self.query_norm(query), normalized_members, normalized_members,
            need_weights=True, average_attn_weights=True)
        return pooled + self.output(pooled), weights


class TemporalUNetBackbone(SimpleUNetBackbone):
    def __init__(self, *args, temporal_dilations=(1, 2, 4, 8, 16), weekly_enabled=False,
                 split_mean=False, dual_decoder=False, n_tp_members=10,
                 n_auxiliary_channels=29, circulation_residual_max=0.1,
                 confidence_gate_enabled=True, confidence_gate_min=0.05,
                 occurrence_residual_gate_enabled=False, occurrence_gate_power=1.0,
                 member_set_attention_enabled=False, member_attention_heads=4,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.dual_decoder = bool(dual_decoder)
        self.n_tp_members = int(n_tp_members)
        self.n_auxiliary_channels = int(n_auxiliary_channels)
        self.circulation_residual_max = float(circulation_residual_max)
        self.confidence_gate_enabled = bool(confidence_gate_enabled and self.dual_decoder)
        self.confidence_gate_min = float(confidence_gate_min)
        self.occurrence_residual_gate_enabled = bool(
            occurrence_residual_gate_enabled and self.dual_decoder)
        self.occurrence_gate_power = float(occurrence_gate_power)
        self.member_set_attention_enabled = bool(
            member_set_attention_enabled and self.dual_decoder)
        self.member_attention_heads = int(member_attention_heads)
        self.member_attention_weights_live = None
        if self.circulation_residual_max <= 0:
            raise ValueError("Circulation residual maximum must be positive")
        if not 0 <= self.confidence_gate_min < 1:
            raise ValueError("Confidence gate minimum must be in [0, 1)")
        if self.occurrence_gate_power <= 0:
            raise ValueError("Occurrence gate power must be positive")
        channels = self.base_dim * 8
        if self.dual_decoder:
            if self.n_tp_members not in (10, 11) or self.n_auxiliary_channels not in (29, 32, 34):
                raise ValueError(
                    "Dual decoder requires 10 or 11 TP + 29 atmospheric channels, "
                    "optionally followed by 3 or 5 climate-index channels")
            d = self.base_dim
            member_dim = max(8, d // 2)
            self.member_encoder = DoubleConv(1, member_dim)
            if self.member_set_attention_enabled:
                self.member_set_attention = MemberSetAttentionPooling(
                    member_dim, self.member_attention_heads)
                # Lead time plus fixed grid coordinates condition the pooling query.
                self.member_query = nn.Conv2d(3, member_dim, 1)
            fusion_statistics = 3 if self.member_set_attention_enabled else 2
            self.precipitation_fusion = DoubleConv(member_dim * fusion_statistics + 1, d)
            self.circulation_inc = DoubleConv(self.n_auxiliary_channels, d)
            self.circulation_down1 = Down(d, d * 2)
            self.circulation_down2 = Down(d * 2, d * 4)
            self.circulation_down3 = Down(d * 4, d * 8)
            self.circulation_down4 = Down(d * 8, d * 8)
            self.circulation_up1 = Up(d * 8, d * 8)
            self.circulation_up2 = Up(d * 8, d * 4)
            self.circulation_up3 = Up(d * 4, d * 2)
            self.circulation_up4 = Up(d * 2, d)
            self.circulation_temporal = nn.Sequential(*[
                TemporalBlock(channels, dilation) for dilation in temporal_dilations])
            # The circulation decoder learns a broad background correction and
            # event occurrence. Local detail remains the precipitation decoder's job.
            self.circulation_residual_head = nn.Conv2d(d, 1, 1)
            nn.init.zeros_(self.circulation_residual_head.weight)
            nn.init.zeros_(self.circulation_residual_head.bias)
            self.circulation_event_head = nn.Conv2d(d, 3, 1)
            nn.init.zeros_(self.circulation_event_head.weight)
            nn.init.zeros_(self.circulation_event_head.bias)
            self.circulation_to_mean = nn.Conv2d(d, d, 1)
            nn.init.normal_(self.circulation_to_mean.weight, mean=0.0, std=0.005)
            nn.init.zeros_(self.circulation_to_mean.bias)
            # The gate is conditioned on both precipitation and circulation.  It
            # learns when a proposed correction is safer than the ensemble mean.
            self.confidence_head = nn.Conv2d(d * 2, 1, 1)
            nn.init.zeros_(self.confidence_head.weight)
            nn.init.zeros_(self.confidence_head.bias)
            # The inherited flat stem is unused in dual mode.
            self.inc = nn.Identity()

        self.temporal = nn.Sequential(*[
            TemporalBlock(channels, dilation) for dilation in temporal_dilations])
        self.event_head = nn.Conv2d(self.base_dim, 3, 1)
        nn.init.zeros_(self.event_head.weight)
        nn.init.zeros_(self.event_head.bias)
        self.split_mean = bool(split_mean)
        if self.split_mean:
            self.mean_head = nn.Conv2d(self.base_dim, 1, 1)
            nn.init.zeros_(self.mean_head.weight)
            nn.init.zeros_(self.mean_head.bias)
        self.weekly_enabled = bool(weekly_enabled)
        if self.weekly_enabled:
            self.weekly = nn.Sequential(TemporalBlock(channels, 1), TemporalBlock(channels, 2))
            self.weekly_fusion = nn.Conv3d(channels * 2, channels, 1)

    def _dual_encode(self, frames):
        t, b, c, h, w = frames.shape
        expected = self.n_tp_members + self.n_auxiliary_channels + 1
        if c != expected:
            raise ValueError(f"Dual decoder expects {expected} channels including lead encoding, got {c}")
        members = frames[:, :, :self.n_tp_members]
        auxiliary = frames[:, :, self.n_tp_members:-1]
        lead = frames[:, :, -1:]
        encoded = self.member_encoder(members.reshape(t * b * self.n_tp_members, 1, h, w))
        member_channels = encoded.shape[1]
        encoded = encoded.reshape(t * b, self.n_tp_members, member_channels, h, w)
        ensemble_features = [encoded.mean(1), encoded.std(1, unbiased=False)]
        if self.member_set_attention_enabled:
            lead_map = lead.reshape(t * b, 1, h, w)
            y = torch.linspace(-1, 1, h, device=frames.device, dtype=frames.dtype)
            x = torch.linspace(-1, 1, w, device=frames.device, dtype=frames.dtype)
            y = y.view(1, 1, h, 1).expand(t * b, 1, h, w)
            x = x.view(1, 1, 1, w).expand(t * b, 1, h, w)
            query_map = self.member_query(torch.cat((lead_map, y, x), dim=1))
            member_tokens = encoded.permute(0, 3, 4, 1, 2).reshape(
                t * b * h * w, self.n_tp_members, member_channels)
            query_tokens = query_map.permute(0, 2, 3, 1).reshape(
                t * b * h * w, 1, member_channels)
            attended, attention_weights = self.member_set_attention(
                member_tokens, query_tokens)
            ensemble_features.append(attended[:, 0].reshape(
                t * b, h, w, member_channels).permute(0, 3, 1, 2))
            self.member_attention_weights_live = attention_weights.detach()
        else:
            self.member_attention_weights_live = None
        p1 = self.precipitation_fusion(torch.cat(
            (*ensemble_features, lead.reshape(t * b, 1, h, w)), dim=1))
        p2, p3 = self.down1(p1), None
        p3 = self.down2(p2)
        p4 = self.down3(p3)
        p5 = self.down4(p4)

        c1 = self.circulation_inc(auxiliary.reshape(t * b, self.n_auxiliary_channels, h, w))
        c2 = self.circulation_down1(c1)
        c3 = self.circulation_down2(c2)
        c4 = self.circulation_down3(c3)
        c5 = self.circulation_down4(c4)
        return (p1, p2, p3, p4, p5), (c1, c2, c3, c4, c5)

    @staticmethod
    def _as_sequence(x, leads, batch):
        channels, height, width = x.shape[1:]
        return x.reshape(leads, batch, channels, height, width).permute(1, 2, 0, 3, 4)

    @staticmethod
    def _as_frames(x):
        batch, channels, leads, height, width = x.shape
        return x.permute(2, 0, 1, 3, 4).reshape(leads * batch, channels, height, width)

    def _daily_temporal(self, sequence):
        daily = self.temporal(sequence)
        if self.weekly_enabled:
            groups = [sequence[:, :, start:start + 7]
                      for start in range(0, sequence.shape[2], 7)]
            pooled = torch.stack([group.mean(dim=2) for group in groups], dim=2)
            weekly = self.weekly(pooled)
            expanded = torch.cat([
                weekly[:, :, index:index + 1].expand(-1, -1, group.shape[2], -1, -1)
                for index, group in enumerate(groups)], dim=2)
            daily = daily + 0.1 * self.weekly_fusion(torch.cat((daily, expanded), dim=1))
        return daily

    @staticmethod
    def _ordered_event_logits(raw_logits):
        first = raw_logits[:, :1]
        return torch.cat((first, first - torch.cumsum(
            F.softplus(raw_logits[:, 1:]), dim=1)), dim=1)

    def forward_sequence(self, frames, land_mask=None):
        t, b, c, h, w = frames.shape
        circulation_decoded = None
        if self.dual_decoder:
            precipitation, circulation = self._dual_encode(frames)
            p1, p2, p3, p4, p5 = precipitation
            c1, c2, c3, c4, c5 = circulation
            p5 = self._as_frames(self._daily_temporal(self._as_sequence(p5, t, b)))
            c5 = self._as_frames(self.circulation_temporal(self._as_sequence(c5, t, b)))
            decoded = self.up4(self.up3(self.up2(self.up1(p5, p4), p3), p2), p1)
            circulation_decoded = self.circulation_up4(self.circulation_up3(
                self.circulation_up2(self.circulation_up1(c5, c4), c3), c2), c1)
        else:
            x1 = self.inc(frames.reshape(t * b, c, h, w))
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)
            x5 = self.down4(x4)
            x5 = self._as_frames(self._daily_temporal(self._as_sequence(x5, t, b)))
            decoded = self.up4(self.up3(self.up2(self.up1(x5, x4), x3), x2), x1)

        local_residual, gates = (self.pimd(decoded) if self.pimd is not None
                                 else (self.outc(decoded), None))
        mean_features = decoded
        if circulation_decoded is not None:
            background = self.circulation_residual_max * torch.tanh(
                self.circulation_residual_head(circulation_decoded))
            background = F.avg_pool2d(background, kernel_size=7, stride=1, padding=3)
            residual = local_residual + background
            mean_features = decoded + 0.1 * self.circulation_to_mean(circulation_decoded)
            raw_logits = self.event_head(decoded) + self.circulation_event_head(circulation_decoded)
        else:
            background = torch.zeros_like(local_residual)
            residual = local_residual
            raw_logits = self.event_head(decoded)

        if self.split_mean:
            if land_mask is None:
                raise ValueError("Mean/spatial decomposition requires a fixed domain mask")
            mask = land_mask.expand(b, 1, h, w).repeat(t, 1, 1, 1)
            mass = mask.sum((-2, -1), keepdim=True).clamp_min(1)
            local_mean = (local_residual * mask).sum((-2, -1), keepdim=True) / mass
            background_mean = (background * mask).sum((-2, -1), keepdim=True) / mass
            local_residual = local_residual - local_mean
            background = background - background_mean
            pooled = (mean_features * mask).sum((-2, -1), keepdim=True) / mass
            mean_residual = self.mean_head(pooled)
            residual = local_residual + background + mean_residual
        else:
            mean_residual = torch.zeros_like(local_residual[..., :1, :1])

        logits = self._ordered_event_logits(raw_logits)
        ungated_residual = residual
        if self.occurrence_residual_gate_enabled:
            # The calibrated 0.1-mm occurrence probability suppresses only
            # rain-adding corrections.  Rain-removing corrections must remain
            # available because the ensemble already has too many wet pixels.
            occurrence_gate = logits[:, :1].sigmoid().pow(self.occurrence_gate_power)
            residual = residual.clamp_max(0) + residual.clamp_min(0) * occurrence_gate
        else:
            occurrence_gate = torch.ones_like(residual)
        self.occurrence_gate_live = occurrence_gate.reshape(t, b, 1, h, w)
        self.confidence_proposal_live = residual.reshape(t, b, -1, h, w)
        if self.confidence_gate_enabled:
            confidence_logits = self.confidence_head(
                torch.cat((decoded, circulation_decoded), dim=1))
            confidence = self.confidence_gate_min + (1.0 - self.confidence_gate_min) * \
                torch.sigmoid(confidence_logits)
            residual = confidence * residual
        else:
            confidence_logits = torch.zeros_like(residual)
            confidence = torch.ones_like(residual)
        self.ungated_residual_live = ungated_residual.reshape(t, b, -1, h, w)
        self.confidence_logits_live = confidence_logits.reshape(t, b, 1, h, w)
        self.confidence_gate_live = confidence.reshape(t, b, 1, h, w)

        self.decoder_components_live = (
            local_residual.reshape(t, b, -1, h, w),
            background.reshape(t, b, -1, h, w),
            mean_residual.reshape(t, b, -1, 1, 1))
        local_magnitude = local_residual.detach().abs().mean()
        circulation_magnitude = background.detach().abs().mean()
        if self.member_attention_weights_live is None:
            member_attention_entropy = residual.new_tensor(1.0)
        else:
            attention = self.member_attention_weights_live.detach().float().clamp_min(1e-8)
            member_attention_entropy = (-(attention * attention.log()).sum(-1).mean()
                                        / torch.log(attention.new_tensor(self.n_tp_members)))
        self.last_decoder_components = {
            "precipitation_abs_mean": local_magnitude,
            "circulation_abs_mean": circulation_magnitude,
            "circulation_fraction": circulation_magnitude /
                (local_magnitude + circulation_magnitude).clamp_min(1e-8),
            "confidence_mean": confidence.detach().mean(),
            "occurrence_gate_mean": occurrence_gate.detach().mean(),
            "member_attention_entropy": member_attention_entropy,
        }

        return (residual.reshape(t, b, -1, h, w),
                gates.reshape(t, b, -1, h, w) if gates is not None else None,
                logits.reshape(t, b, 3, h, w))
