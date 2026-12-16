"""Physical weekly-amount / daily-allocation decoder (forecast-only inputs)."""
import torch
from torch import nn
from .temporal_unet import TemporalUNetBackbone
from .location_intensity import LocationIntensityDecoder
from .lead_adaptive import (
    CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES, RISK_CATEGORY_COUNT,
    RISK_QUANTILES, RISK_WINDOWS, category_probabilities_to_exceedance,
    ensemble_category_probabilities, exceedance_to_category_probabilities)


def positive_amount(value, epsilon=1e-4):
    """C1 positive continuation with nonzero gradients below zero (mm/day).

    Identity above epsilon; at zero adds only epsilon/2, far below event thresholds.
    The rational tail avoids exponential underflow for negative proposals.
    """
    return torch.where(value >= epsilon, value,
                       epsilon ** 2 / (2 * epsilon - value).clamp_min(epsilon))


def allocate_week(base, amount_change, daily_change, smooth=False,
                  support_preserving=False, event_log_weight=None,
                  event_birth_score=None, support_shrink=None,
                  tail_log_weight=None):
    """Preserve predicted weekly mean exactly, including partial/dry weeks.

    All tensors are in mm/day. Zero changes reproduce the ensemble baseline
    exactly in legacy mode, within 0.001 mm/day in smooth mode.
    No observations or post-hoc threshold choices enter this operation.
    """
    base = base.float().clamp_min(0)
    positive = positive_amount if smooth else lambda x: x.clamp_min(0)
    mean = positive(base.mean(0) + amount_change.float())
    if smooth:
        # Reweight the baseline temporal distribution instead of adding rain to
        # every day. Centering makes a common weekly shift a no-op. Keep the
        # ensemble support exactly: the ensemble is already too wet, and the old
        # nonnegative quadratic "birth" term turned every learned allocation
        # signal into drizzle on baseline-dry days.
        log_weight = daily_change.float() - daily_change.float().mean(0, keepdim=True)
        if event_log_weight is not None:
            if event_log_weight.shape != base.shape:
                raise ValueError('Event allocation weight must align with the physical baseline')
            event_log_weight = event_log_weight.float()
            event_log_weight = event_log_weight - event_log_weight.mean(0, keepdim=True)
            log_weight = (log_weight + event_log_weight).clamp(-6.0, 6.0)
        if tail_log_weight is not None:
            if tail_log_weight.shape != base.shape:
                raise ValueError('Tail allocation weight must align with the physical baseline')
            tail_log_weight = tail_log_weight.float()
            tail_log_weight = tail_log_weight - tail_log_weight.mean(0, keepdim=True)
            log_weight = (log_weight + tail_log_weight).clamp(-6.0, 6.0)
        scores = base * torch.exp(log_weight)
        if support_shrink is not None:
            if support_shrink.shape != base.shape:
                raise ValueError('Support shrinkage must align with the physical baseline')
            # Multiplicative weights cannot remove drizzle from an everywhere-wet
            # ensemble. Forecast-only hurdle evidence may subtract a bounded
            # amount; normalization below redistributes the removed weekly mass.
            scores = (scores - support_shrink.float().clamp_min(0)).clamp_min(0)
        if not support_preserving:
            # Reproduce pre-1510351 checkpoints, whose metadata predates the
            # support-preserving allocation version.
            scores = scores + 0.02 * log_weight.square()
        if event_birth_score is not None:
            if event_birth_score.shape != base.shape:
                raise ValueError('Event birth score must align with the physical baseline')
            # Unlike the old quadratic term, this is zero unless the calibrated
            # event head predicts rain and the ensemble has little event support.
            scores = scores + event_birth_score.float().clamp_min(0)
    else:
        scores = positive(base + daily_change.float())
    mass = scores.sum(0, keepdim=True)
    base_mass = base.sum(0, keepdim=True)
    baseline_fractions = torch.where(
        base_mass > 0, base / base_mass.clamp_min(1e-12),
        torch.full_like(base, 1.0 / len(base)))
    # If hurdle shrinkage removes a whole week, retain the original temporal
    # distribution instead of manufacturing seven equal drizzle days.
    fractions = torch.where(mass > 0, scores / mass.clamp_min(1e-12), baseline_fractions)
    return len(base) * mean.unsqueeze(0) * fractions, mean


class WeeklyAllocationBackbone(TemporalUNetBackbone):
    def __init__(self, *args, conditioned=False, reweighting=False,
                 support_preserving=False,
                 event_conditioned_allocation=False,
                 occurrence_log_weight_scale=2.0,
                 heavy_log_weight_scale=0.75,
                 event_birth_score_max_mm=0.15,
                 hurdle_tail_allocation=False,
                 support_shrink_max_mm=0.5,
                  tail_concentration_scale=1.0,
                  lead_correction_gating=False,
                  lead_correction_days=(1, 10, 20, 30, 46),
                  lead_correction_strengths=(0.35, 0.40, 0.65, 0.85, 1.0),
                 weekly_bias_anchor=False, regional_mean_change_limit_mm=0.03,
                 lead_adaptive=False,
                 member_correction=False,
                 direct_event_amount_features=False,
                 separate_location_intensity=False,
                 risk_backbone_gradient_scale=0.05,
                 risk_rank_preserving_calibration=False,
                 risk_window_specific_calibration=False,
                 risk_rank_residual_enabled=False,
                 risk_rank_residual_max=0.0,
                 risk_calibration_window_shrinkage_weight=0.05,
                 statistical_probability_calibration=False,
                 risk_minimum_gate=0.35,
                 risk_spatial_residual_max=0.50,
                 risk_minimum_spread_ratio=0.30,
                 risk_kernel_dressing=False,
                 risk_kernel_bandwidth_fraction=0.15,
                 risk_kernel_min_bandwidth_mm=0.5,
                 ordinal_distribution=False,
                 dynamical_distribution=False,
                 conditional_amount_max_adjustment_mm=8.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.conditioned = conditioned
        self.reweighting = reweighting
        self.support_preserving = support_preserving
        self.event_conditioned_allocation = bool(event_conditioned_allocation)
        self.occurrence_log_weight_scale = float(occurrence_log_weight_scale)
        self.heavy_log_weight_scale = float(heavy_log_weight_scale)
        self.event_birth_score_max_mm = float(event_birth_score_max_mm)
        self.hurdle_tail_allocation = bool(hurdle_tail_allocation)
        self.support_shrink_max_mm = float(support_shrink_max_mm)
        self.tail_concentration_scale = float(tail_concentration_scale)
        self.lead_correction_gating = bool(lead_correction_gating)
        self.lead_correction_days = tuple(int(value) for value in lead_correction_days)
        self.lead_correction_strengths = tuple(float(value) for value in lead_correction_strengths)
        if (len(self.lead_correction_days) != len(self.lead_correction_strengths)
                or len(self.lead_correction_days) < 2
                or tuple(sorted(self.lead_correction_days)) != self.lead_correction_days
                or self.lead_correction_days[0] != 1
                or min(self.lead_correction_strengths) < 0
                or max(self.lead_correction_strengths) > 1):
            raise ValueError('Invalid lead-correction control points')
        if self.event_conditioned_allocation and not (conditioned and reweighting):
            raise ValueError('Event-conditioned allocation requires conditioned reweighting')
        if min(self.occurrence_log_weight_scale, self.heavy_log_weight_scale,
               self.event_birth_score_max_mm, self.support_shrink_max_mm,
               self.tail_concentration_scale) < 0:
            raise ValueError('Event allocation scales must be nonnegative')
        if self.hurdle_tail_allocation and not self.event_conditioned_allocation:
            raise ValueError('Hurdle-tail allocation requires event-conditioned allocation')
        self.weekly_bias_anchor = weekly_bias_anchor
        self.regional_mean_change_limit_mm = float(regional_mean_change_limit_mm)
        self.lead_adaptive = bool(lead_adaptive)
        self.member_correction = bool(member_correction)
        self.direct_event_amount_features = bool(direct_event_amount_features)
        self.risk_backbone_gradient_scale = float(risk_backbone_gradient_scale)
        self.risk_rank_preserving_calibration = bool(
            risk_rank_preserving_calibration)
        self.risk_window_specific_calibration = bool(
            risk_window_specific_calibration)
        self.risk_rank_residual_enabled = bool(risk_rank_residual_enabled)
        self.risk_rank_residual_max = float(risk_rank_residual_max)
        if self.risk_rank_residual_max < 0:
            raise ValueError('Rank-residual bound must be nonnegative')
        self.risk_calibration_window_shrinkage_weight = float(
            risk_calibration_window_shrinkage_weight)
        self.statistical_probability_calibration = bool(
            statistical_probability_calibration)
        self.risk_minimum_gate = float(risk_minimum_gate)
        self.risk_spatial_residual_max = float(risk_spatial_residual_max)
        self.risk_minimum_spread_ratio = float(risk_minimum_spread_ratio)
        self.risk_kernel_dressing = bool(risk_kernel_dressing)
        self.risk_kernel_bandwidth_fraction = float(risk_kernel_bandwidth_fraction)
        self.risk_kernel_min_bandwidth_mm = float(risk_kernel_min_bandwidth_mm)
        self.ordinal_distribution = bool(ordinal_distribution)
        self.dynamical_distribution = bool(dynamical_distribution)
        if self.dynamical_distribution and not self.ordinal_distribution:
            raise ValueError('Dynamical distribution requires ordinal categories')
        if self.statistical_probability_calibration and (
                self.ordinal_distribution or self.dynamical_distribution
                or self.risk_rank_preserving_calibration):
            raise ValueError(
                'Statistical probability calibration is an independent risk path')
        self.conditional_amount_max_adjustment_mm = float(
            conditional_amount_max_adjustment_mm)
        if not 0 <= self.risk_backbone_gradient_scale <= 1:
            raise ValueError('Risk-backbone gradient scale must be in [0,1]')
        if not 0 <= self.risk_minimum_gate < 1:
            raise ValueError('Risk minimum gate must be in [0,1)')
        if (self.risk_window_specific_calibration
                and not self.risk_rank_preserving_calibration):
            raise ValueError('Window-specific calibration requires rank preservation')
        if self.risk_calibration_window_shrinkage_weight < 0:
            raise ValueError('Window calibration shrinkage weight must be nonnegative')
        if self.risk_spatial_residual_max <= 0:
            raise ValueError('Risk spatial-residual bound must be positive')
        if not 0 < self.risk_minimum_spread_ratio <= 1:
            raise ValueError('Risk minimum spread ratio must be in (0,1]')
        if min(self.risk_kernel_bandwidth_fraction,
               self.risk_kernel_min_bandwidth_mm) <= 0:
            raise ValueError('Risk kernel bandwidth controls must be positive')
        if self.conditional_amount_max_adjustment_mm <= 0:
            raise ValueError('Conditional-amount adjustment must be positive')
        if self.weekly_bias_anchor and self.regional_mean_change_limit_mm <= 0:
            raise ValueError('Regional weekly-mean change limit must be positive')
        if not self.dual_decoder:
            raise ValueError('Weekly allocation requires the dual decoder')
        # These legacy heads are not part of the new physical output path.
        for name in ('pimd', 'outc', 'mean_head', 'circulation_residual_head',
                     'circulation_to_mean', 'confidence_head'):
            module = getattr(self, name, None)
            if module is not None:
                module.requires_grad_(False)
        d = self.base_dim
        self.location_intensity = (LocationIntensityDecoder(d)
                                   if separate_location_intensity else None)
        self.week_amount = nn.Sequential(nn.Conv2d(
            (4 if self.member_correction else 2)*d + 2
            + (4 if self.direct_event_amount_features else 0), d, 1), nn.SiLU(),
                                         nn.Conv2d(d, 1, 1))
        self.day_allocation = nn.Conv2d(d + 1, 1, 1)
        if self.member_correction:
            self.window_distribution_head = None
            self.window_risk_head = None
        elif self.statistical_probability_calibration:
            self.window_distribution_head = None
            self.window_risk_head = None
            self.register_buffer(
                'risk_statistical_slope',
                torch.ones(len(RISK_WINDOWS), len(RISK_QUANTILES)))
            self.register_buffer(
                'risk_statistical_intercept',
                torch.zeros(len(RISK_WINDOWS), len(RISK_QUANTILES)))
            self.register_buffer('risk_statistical_raw_blend', torch.tensor(1.0))
            self.register_buffer('risk_statistical_calibration_fitted', torch.tensor(False))
        elif self.ordinal_distribution:
            input_channels = 2*d + 24 if self.dynamical_distribution else 24
            self.window_distribution_head = nn.Sequential(
                nn.Conv2d(input_channels, d, 3, padding=1), nn.SiLU(),
                nn.Conv2d(d, d, 3, padding=2, dilation=2), nn.SiLU(),
                nn.Conv2d(d, 2*RISK_CATEGORY_COUNT + 1, 1))
            self.window_risk_head = None
            if self.dynamical_distribution:
                # Use a numerical, rank-preserving calibration as the primary
                # probability path.  v6 initialized a shared sigmoid gate at
                # 0.99, where its derivative was almost zero; the calibrator
                # consequently stayed near identity while the spatial neural
                # residual saturated.  Each lead window now gets a positive
                # slope and each threshold gets an intercept.  Slopes start at
                # exactly one with a healthy gradient and are bounded only for
                # numerical stability.
                self.risk_calibration_max_slope = 1.5
                initial_fraction = ((1.0-self.risk_minimum_gate)
                                    / (self.risk_calibration_max_slope
                                       - self.risk_minimum_gate))
                initial_logit = torch.logit(torch.tensor(initial_fraction))
                self.risk_calibration_slope_logit = nn.Parameter(
                    torch.full((len(RISK_WINDOWS),), initial_logit.item()))
                self.risk_calibration_shift = nn.Parameter(torch.zeros(
                    len(RISK_WINDOWS), len(RISK_QUANTILES)))
        elif self.risk_rank_preserving_calibration:
            # A positive-slope affine calibration of the ensemble logit
            # preserves within-window ranking and its ROC AUC.  The window-v5
            # path adds shrunk window deviations around this shared transform;
            # nonnegative threshold gaps retain ordered exceedance probabilities.
            self.window_risk_head = None
            # Start only slightly above the floor.  The proper probability
            # scores may increase this gate, but can no longer collapse all
            # ensemble information back to a spatially uniform climatology.
            self.risk_calibration_gate_logit = nn.Parameter(
                torch.tensor(-2.4849067))  # learned fraction starts near 0.077
            self.risk_calibration_shift = nn.Parameter(torch.tensor(0.0))
            # A near-zero ordered gap is still required initially, but -6 made
            # its sigmoid derivative too small to learn threshold-specific
            # calibration.  -3 keeps the probabilities ordered while leaving
            # a useful gradient for P67/P90 offsets.
            self.risk_calibration_gap_logits = nn.Parameter(
                torch.full((len(RISK_QUANTILES)-1,), -3.0))
            if self.risk_window_specific_calibration:
                self.risk_calibration_gate_window_delta = nn.Parameter(
                    torch.zeros(len(RISK_WINDOWS)))
                self.risk_calibration_shift_window_delta = nn.Parameter(
                    torch.zeros(len(RISK_WINDOWS)))
                self.risk_calibration_gap_window_delta = nn.Parameter(
                    torch.zeros(len(RISK_WINDOWS), len(RISK_QUANTILES)-1))
            if self.risk_rank_residual_enabled:
                # Physical ensemble features only; identity initialization
                # leaves the established calibration and amount path intact.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(20260929)
                    self.window_probability_rank_head = nn.Sequential(
                        # 2 baseline + 4 member statistics + 5 thresholds
                        # + 5 ensemble probabilities + 5 margins + 2 lead descriptors.
                        nn.Conv2d(23, 24, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(24, len(RISK_QUANTILES), 1))
                nn.init.zeros_(self.window_probability_rank_head[-1].weight)
                nn.init.zeros_(self.window_probability_rank_head[-1].bias)
            else:
                self.window_probability_rank_head = None
        else:
            # Legacy spatial calibrator retained only for checkpoint replay.
            self.window_risk_head = nn.Sequential(
                nn.Conv2d(2*d + 23, d, 3, padding=1), nn.SiLU(),
                nn.Conv2d(d, d, 3, padding=2, dilation=2), nn.SiLU(),
                nn.Conv2d(d, 2*len(RISK_QUANTILES), 1))
        if conditioned:
            # Five calendar/grid channels plus eight physical ensemble statistics.
            self.context_encoder = nn.Sequential(nn.Conv2d(13, d, 1), nn.SiLU(),
                                                 nn.Conv2d(d, 4*d, 1))
            self.day_allocation = nn.Conv2d(2*d + 1, 1, 1)
        nn.init.zeros_(self.week_amount[-1].weight)
        nn.init.zeros_(self.week_amount[-1].bias)
        nn.init.zeros_(self.day_allocation.weight)
        nn.init.zeros_(self.day_allocation.bias)
        if self.ordinal_distribution:
            nn.init.zeros_(self.window_distribution_head[-1].weight)
            nn.init.zeros_(self.window_distribution_head[-1].bias)
            if self.dynamical_distribution:
                # The output after the category logits controls the residual
                # scale.  Start near zero instead of v6's 50% of the maximum,
                # so numerical calibration is learned before spatial changes.
                with torch.no_grad():
                    self.window_distribution_head[-1].bias[
                        RISK_CATEGORY_COUNT] = -2.1972246
        if self.window_risk_head is not None:
            # The first two channels are bounded logit residuals; the final two
            # gate the ensemble departure from climatology.
            nn.init.zeros_(self.window_risk_head[-1].weight)
            with torch.no_grad():
                self.window_risk_head[-1].bias.copy_(
                    torch.tensor([0.0] * len(RISK_QUANTILES)
                                 + [-1.3862944] * len(RISK_QUANTILES)))
        if not self.lead_adaptive and self.window_risk_head is not None:
            self.window_risk_head.requires_grad_(False)
        # Saved in checkpoints so validation can publish a safe ensemble-prior
        # fallback without relying on runtime-only flags.
        if self.dynamical_distribution or self.statistical_probability_calibration:
            self.register_buffer('risk_use_ensemble_fallback', torch.tensor(False))

    @staticmethod
    def _masked_spatial_std(probability, valid):
        """Pooled window/initialization/grid spread for each threshold."""
        dimensions = (0, 1, 3, 4)
        mass = valid.sum(dimensions).clamp_min(1)
        mean = (probability * valid).sum(dimensions) / mass
        variance = (((probability - mean.view(1, 1, -1, 1, 1)).square()
                     * valid).sum(dimensions) / mass)
        return variance.clamp_min(0).sqrt()

    def _enforce_probability_spread(self, calibrated, empirical, threshold,
                                    land_mask):
        """Project probabilities onto a hard ensemble-spread floor.

        A single smallest empirical-ensemble blend is shared by every window,
        initialization and threshold.  Spread is computed over exactly the
        pooled window/initialization/grid population used by validation.
        """
        valid = (threshold > .1).to(calibrated.dtype)
        if land_mask is not None:
            mask = land_mask.to(device=calibrated.device,
                                dtype=calibrated.dtype)
            if mask.ndim == 2:
                mask = mask[None, None]
            while mask.ndim < calibrated.ndim:
                mask = mask.unsqueeze(0)
            valid = valid * mask.expand_as(valid)
        empirical_std = self._masked_spatial_std(empirical, valid)
        target = self.risk_minimum_spread_ratio * empirical_std
        usable = empirical_std > 1e-5
        low = calibrated.new_zeros(())
        high = calibrated.new_ones(())
        with torch.no_grad():
            for _ in range(12):
                middle = .5 * (low + high)
                candidate = ((1-middle) * calibrated
                             + middle * empirical)
                candidate_std = self._masked_spatial_std(candidate, valid)
                satisfies = ((candidate_std >= target-1e-7)
                             | ~usable).all()
                high = torch.where(satisfies, middle, high)
                low = torch.where(satisfies, low, middle)
        weight = high.detach()
        projected = ((1-weight) * calibrated + weight * empirical).clamp(
            .001, .999)
        return projected, weight

    def forward_physical(self, frames, baseline_mm, context=None, land_mask=None,
                         ensemble_mm=None, risk_thresholds=None, capture_allocation_features=False):
        t, b, _, h, w = frames.shape
        if baseline_mm.shape != (t, b, 1, h, w):
            raise ValueError('Physical baseline must align with forecast leads/batch/grid')
        p, c = self._dual_encode(frames)
        p1, p2, p3, p4, p5 = p
        c1, c2, c3, c4, c5 = c
        p5 = self._as_frames(self._daily_temporal(self._as_sequence(p5, t, b)))
        c5 = self._as_frames(self.circulation_temporal(self._as_sequence(c5, t, b)))
        p_mid = self.up3(self.up2(self.up1(p5, p4), p3), p2)
        pd = self.up4(p_mid, p1)
        c_mid = self.circulation_up3(self.circulation_up2(self.circulation_up1(c5, c4), c3), c2)
        cd = self.circulation_up4(c_mid, c1)
        self.allocation_features_live = (
            tuple(feature.detach().reshape(t, b, *feature.shape[1:]) for feature in (p_mid, c_mid))
            if capture_allocation_features else None)
        del p_mid, c_mid
        if self.conditioned:
            if context is None or context.shape != (t, b, 13, h, w):
                raise ValueError('Conditioned model requires aligned forecast calendar/grid context')
            features = context.reshape(t*b, 13, h, w)
            pg, pb, cg, cb = self.context_encoder(features.to(pd.dtype)).chunk(4, 1)
            pd = pd * (1 + .25 * torch.tanh(pg)) + .25 * torch.tanh(pb)
            cd = cd * (1 + .25 * torch.tanh(cg)) + .25 * torch.tanh(cb)
        logits = self._ordered_event_logits(self.event_head(pd) + self.circulation_event_head(cd))
        logits = logits.reshape(t, b, 3, h, w)
        base = baseline_mm.float().clamp_min(0)
        legacy_steps = min(t, RISK_WINDOWS[0][0]) if self.location_intensity is not None else t
        legacy_frames = legacy_steps * b
        day_features = ([pd[:legacy_frames], cd[:legacy_frames]] if self.conditioned
                        else [pd[:legacy_frames]])
        day_features.append(torch.log1p(base[:legacy_steps].flatten(0, 1)).to(pd.dtype))
        # In conditioned mode this is a bounded log weight, not an additive
        # rainfall amount. It cannot cheaply smear a wet day over six dry days.
        daily = ((4.0 if self.reweighting else 2.0)
                 * torch.tanh(self.day_allocation(torch.cat(day_features, 1))))
        daily = daily.reshape(legacy_steps, b, 1, h, w)
        lead_strength_values = []
        for lead in range(1, t + 1):
            if not self.lead_correction_gating:
                lead_strength_values.append(1.0)
                continue
            if lead >= self.lead_correction_days[-1]:
                lead_strength_values.append(self.lead_correction_strengths[-1])
                continue
            for index in range(len(self.lead_correction_days) - 1):
                left_day, right_day = self.lead_correction_days[index:index + 2]
                if left_day <= lead <= right_day:
                    fraction = (lead - left_day) / max(right_day - left_day, 1)
                    left = self.lead_correction_strengths[index]
                    right = self.lead_correction_strengths[index + 1]
                    lead_strength_values.append(left + fraction * (right - left))
                    break
        lead_strength = base.new_tensor(lead_strength_values).view(t, 1, 1, 1, 1)
        daily = daily * lead_strength[:legacy_steps]
        pd, cd = pd.reshape(t, b, -1, h, w), cd.reshape(t, b, -1, h, w)
        # Expose the two conditioned temporal features to the independent
        # weekly event head. Its caller detaches them to protect amount learning.
        self.weekly_event_features_live = (pd, cd)
        if self.lead_adaptive and not self.member_correction:
            if (ensemble_mm is None or ensemble_mm.ndim != 5
                    or ensemble_mm.shape[:2] != (t, b)
                    or ensemble_mm.shape[2] not in (10, 11)
                    or ensemble_mm.shape[3:] != (h, w)):
                raise ValueError(
                    'Lead-adaptive risk needs 10 or 11 physical EC fields '
                    'aligned with leads, batch and grid')
            expected = (len(RISK_WINDOWS), b, len(RISK_QUANTILES), h, w)
            if risk_thresholds is None or risk_thresholds.shape != expected:
                raise ValueError('Lead-adaptive risk thresholds must align with windows/batch/grid')
            climate_probability = ensemble_mm.new_tensor(
                CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES).view(
                    1, len(RISK_QUANTILES), 1, 1)
            climate_logit = torch.logit(climate_probability)
            risk_logits = []
            probability_rank_residuals = []
            ensemble_probabilities, kernel_probabilities = [], []
            ensemble_gates = []
            spatial_residual_scales = []
            category_probabilities, ensemble_category_priors = [], []
            conditional_amounts, distribution_expectations = [], []
            gradient_scale = self.risk_backbone_gradient_scale
            risk_pd = pd.detach() + gradient_scale * (pd-pd.detach())
            risk_cd = cd.detach() + gradient_scale * (cd-cd.detach())
            for window_index, (start, stop) in enumerate(RISK_WINDOWS):
                if stop > t:
                    raise ValueError('Lead-adaptive risk windows require all 46 leads')
                window_base = base[start:stop]
                member_total = ensemble_mm[start:stop].sum(0).float()
                member_mean = member_total.mean(1, keepdim=True)
                member_std = member_total.std(1, unbiased=False, keepdim=True)
                member_q90 = torch.quantile(member_total, .9, dim=1, keepdim=True)
                member_max = member_total.max(1, keepdim=True).values
                threshold = risk_thresholds[window_index].float()
                category_prior = ensemble_category_probabilities(
                    member_total, threshold)
                exceedance_count = (member_total[:, None] >= threshold[:, :, None]).sum(2)
                # Beta-prior smoothing avoids infinite logits for 0/10 and
                # 10/10 members while retaining the ensemble's spatial ranking.
                empirical_probability = (
                    (exceedance_count + 2*climate_probability)
                    / (member_total.shape[1] + 2)).clamp(.01, .99)
                if self.risk_kernel_dressing:
                    bandwidth = torch.maximum(
                        self.risk_kernel_bandwidth_fraction * member_std,
                        member_std.new_full(member_std.shape,
                                            self.risk_kernel_min_bandwidth_mm))
                    soft_count = torch.sigmoid(
                        (member_total[:, None] - threshold[:, :, None])
                        / bandwidth[:, None]).sum(2)
                    ensemble_probability = (
                        (soft_count + 2*climate_probability)
                        / (member_total.shape[1] + 2)).clamp(.01, .99)
                    ordered_kernel = [ensemble_probability[:, 0]]
                    for q_index in range(1, len(RISK_QUANTILES)):
                        ordered_kernel.append(torch.minimum(
                            ensemble_probability[:, q_index],
                            ordered_kernel[-1]))
                    ensemble_probability = torch.stack(ordered_kernel, dim=1)
                else:
                    ensemble_probability = empirical_probability
                ensemble_logit = torch.logit(ensemble_probability)
                if self.statistical_probability_calibration:
                    slope = self.risk_statistical_slope[
                        window_index].float().view(1, len(RISK_QUANTILES), 1, 1)
                    intercept = self.risk_statistical_intercept[
                        window_index].float().view(1, len(RISK_QUANTILES), 1, 1)
                    calibrated_probability = torch.sigmoid(
                        intercept + slope*ensemble_logit)
                    calibrated_probability = torch.cummin(
                        calibrated_probability, dim=1).values
                    raw_blend = self.risk_statistical_raw_blend.float().clamp(0, 1)
                    calibrated_probability = (
                        (1-raw_blend)*calibrated_probability
                        + raw_blend*empirical_probability).clamp(.001, .999)
                    if bool(self.risk_use_ensemble_fallback.item()):
                        calibrated_probability = empirical_probability
                    category_probability = exceedance_to_category_probabilities(
                        calibrated_probability)
                    category_probabilities.append(category_probability)
                    ensemble_category_priors.append(category_prior)
                    gate = slope.expand_as(ensemble_probability)
                elif self.ordinal_distribution:
                    baseline_stats = torch.cat((
                        torch.log1p(window_base.mean(0)),
                        torch.log1p(window_base.std(0, unbiased=False))), 1)
                    threshold_margin = torch.tanh(
                        (member_mean-threshold) / (member_std+1.0))
                    descriptor = member_total.new_empty((b, 2, h, w))
                    descriptor[:, 0].fill_((start+stop) / (2.0*46.0))
                    descriptor[:, 1].fill_((stop-start) / 7.0)
                    physical_features = torch.cat((
                        baseline_stats,
                        torch.log1p(torch.cat((member_mean, member_std,
                                              member_q90, member_max), 1)),
                        torch.log1p(threshold), category_prior,
                        threshold_margin, descriptor), 1)
                    if self.dynamical_distribution:
                        dynamical_features = torch.cat((
                            risk_pd[start:stop].mean(0),
                            risk_cd[start:stop].mean(0)), 1)
                        raw_distribution = self.window_distribution_head(torch.cat((
                            dynamical_features, physical_features.to(pd.dtype)), 1)).float()

                        # Window-specific positive slopes and threshold-specific
                        # intercepts retain the stable v3/v4 numerical
                        # calibration idea without forcing all nine products to
                        # share one nearly frozen scalar.  The cumulative
                        # minimum is inactive at initialization and guarantees
                        # physically ordered exceedance probabilities if the
                        # learned intercepts would otherwise cross.
                        learned_fraction = torch.sigmoid(
                            self.risk_calibration_slope_logit[
                                window_index].float())
                        calibration_gate = (
                            self.risk_minimum_gate
                            + (self.risk_calibration_max_slope
                               - self.risk_minimum_gate)*learned_fraction)
                        calibration_shift = 1.5 * torch.tanh(
                            self.risk_calibration_shift[
                                window_index].float()).view(
                                    1, len(RISK_QUANTILES), 1, 1)
                        safe_probability = torch.sigmoid(
                            climate_logit
                            + calibration_gate*(ensemble_logit-climate_logit)
                            + calibration_shift)
                        safe_probability = torch.cummin(
                            safe_probability, dim=1).values
                        safe_category = exceedance_to_category_probabilities(
                            safe_probability).clamp_min(1e-6)
                        safe_category = safe_category/safe_category.sum(1, keepdim=True)
                        corrections = torch.tanh(
                            raw_distribution[:, :RISK_CATEGORY_COUNT])
                        residual_scale = (self.risk_spatial_residual_max
                                          * torch.sigmoid(raw_distribution[
                                              :, RISK_CATEGORY_COUNT:RISK_CATEGORY_COUNT+1]))
                        category_probability = torch.softmax(
                            safe_category.log() + residual_scale*corrections, dim=1)
                        if bool(self.risk_use_ensemble_fallback.item()):
                            category_probability = category_prior
                        gate = (torch.ones_like(ensemble_probability)
                                * calibration_gate)
                        spatial_residual_scales.append(residual_scale)
                    else:
                        # v5 checkpoint replay: physical-only category residual.
                        raw_distribution = self.window_distribution_head(
                            physical_features.to(pd.dtype)).float()
                        corrections = 2.0 * torch.tanh(
                            raw_distribution[:, :RISK_CATEGORY_COUNT])
                        gate_scalar = (.20 + .80*torch.sigmoid(raw_distribution[
                            :, RISK_CATEGORY_COUNT:RISK_CATEGORY_COUNT+1]))
                        category_probability = torch.softmax(
                            category_prior.log() + gate_scalar*corrections, dim=1)
                        gate = gate_scalar.expand_as(ensemble_probability)
                    calibrated_probability = category_probabilities_to_exceedance(
                        category_probability)
                    member_labels = (member_total[:, :, None] >= threshold[:, None]).sum(2)
                    representatives = []
                    for category_index in range(RISK_CATEGORY_COUNT):
                        chosen = member_labels == category_index
                        chosen_count = chosen.sum(1, keepdim=True)
                        chosen_mean = ((member_total*chosen).sum(1, keepdim=True)
                                       / chosen_count.clamp_min(1))
                        representatives.append(torch.where(
                            chosen_count > 0, chosen_mean, member_mean))
                    representatives = torch.cat(representatives, 1)
                    amount_delta = self.conditional_amount_max_adjustment_mm * torch.tanh(
                        raw_distribution[:, RISK_CATEGORY_COUNT+1:])
                    if (self.dynamical_distribution
                            and bool(self.risk_use_ensemble_fallback.item())):
                        amount_delta = torch.zeros_like(amount_delta)
                    lower = torch.cat((threshold.new_zeros((b, 1, h, w)),
                                       threshold), 1)
                    top_upper = torch.maximum(
                        member_max + self.conditional_amount_max_adjustment_mm,
                        threshold[:, -1:]
                        + self.conditional_amount_max_adjustment_mm)
                    upper = torch.cat((threshold, top_upper), 1)
                    conditional_amount = torch.maximum(
                        lower, torch.minimum(representatives + amount_delta, upper))
                    # Conditional-category amounts are a separate numerical
                    # component.  Their observation loss must train the amount
                    # representatives, not pull probability mass between
                    # categories and undo probability calibration.
                    distribution_expectation = (
                        category_probability.detach()*conditional_amount
                    ).sum(1, keepdim=True)
                    category_probabilities.append(category_probability)
                    ensemble_category_priors.append(category_prior)
                    conditional_amounts.append(conditional_amount)
                    distribution_expectations.append(distribution_expectation)
                elif self.risk_rank_preserving_calibration:
                    gate_logit = self.risk_calibration_gate_logit.float()
                    shift_value = self.risk_calibration_shift.float()
                    gap_logits = self.risk_calibration_gap_logits.float()
                    if self.risk_window_specific_calibration:
                        gate_logit = (gate_logit
                                      + self.risk_calibration_gate_window_delta[
                                          window_index].float())
                        shift_value = (shift_value
                                       + self.risk_calibration_shift_window_delta[
                                           window_index].float())
                        gap_logits = (gap_logits
                                      + self.risk_calibration_gap_window_delta[
                                          window_index].float())
                    learned_gate = torch.sigmoid(gate_logit)
                    gate_scalar = (self.risk_minimum_gate
                                   + (1-self.risk_minimum_gate)*learned_gate)
                    common_shift = 1.5 * torch.tanh(shift_value)
                    calibrated_logit = (climate_logit
                                        + gate_scalar*(ensemble_logit-climate_logit)
                                        + common_shift)
                    gaps = 0.75 * torch.sigmoid(
                        gap_logits)
                    cumulative_gaps = torch.cat((gaps.new_zeros(1), gaps.cumsum(0)))
                    calibrated_logit = calibrated_logit - cumulative_gaps.view(
                        1, len(RISK_QUANTILES), 1, 1)
                    if self.window_probability_rank_head is not None:
                        baseline_stats = torch.cat((
                            torch.log1p(window_base.mean(0)),
                            torch.log1p(window_base.std(0, unbiased=False))), 1)
                        threshold_margin = torch.tanh(
                            (member_mean-threshold)/(member_std+1.0))
                        descriptor = member_total.new_empty((b, 2, h, w))
                        descriptor[:, 0].fill_((start+stop)/(2.0*46.0))
                        descriptor[:, 1].fill_((stop-start)/7.0)
                        rank_features = torch.cat((
                            baseline_stats,
                            torch.log1p(torch.cat((member_mean, member_std,
                                                  member_q90, member_max), 1)),
                            torch.log1p(threshold), ensemble_probability,
                            threshold_margin, descriptor), 1)
                        rank_residual = (self.risk_rank_residual_max
                                         * torch.tanh(
                            self.window_probability_rank_head(
                                rank_features.to(pd.dtype)).float()))
                        calibrated_logit = calibrated_logit + rank_residual
                        probability_rank_residuals.append(rank_residual)
                    calibrated_probability = calibrated_logit.sigmoid().clamp(.001, .999)
                    gate = torch.ones_like(ensemble_probability) * gate_scalar
                else:
                    baseline_stats = torch.cat((
                        torch.log1p(window_base.mean(0)),
                        torch.log1p(window_base.std(0, unbiased=False))), 1)
                    threshold_margin = torch.tanh(
                        (member_mean-threshold) / (member_std+1.0))
                    descriptor = member_total.new_empty((b, 2, h, w))
                    descriptor[:, 0].fill_((start+stop) / (2.0*46.0))
                    descriptor[:, 1].fill_((stop-start) / 7.0)
                    physical_features = torch.cat((
                        baseline_stats,
                        torch.log1p(torch.cat((member_mean, member_std,
                                              member_q90, member_max), 1)),
                        torch.log1p(threshold), ensemble_probability,
                        threshold_margin, descriptor), 1)
                    features = torch.cat((risk_pd[start:stop].mean(0),
                                          risk_cd[start:stop].mean(0),
                                          physical_features.to(pd.dtype)), 1)
                    raw_risk = self.window_risk_head(features)
                    q_count = len(RISK_QUANTILES)
                    residual = 1.5 * torch.tanh(raw_risk[:, :q_count].float())
                    gate = torch.sigmoid(raw_risk[:, q_count:].float())
                    calibrated_logit = (climate_logit
                                        + gate*(ensemble_logit-climate_logit)
                                        + residual)
                    calibrated_probability = calibrated_logit.sigmoid()
                    # Cumulative minimum keeps exceedance probabilities ordered.
                    ordered = [calibrated_probability[:, 0]]
                    for q_index in range(1, len(RISK_QUANTILES)):
                        ordered.append(torch.minimum(calibrated_probability[:, q_index],
                                                     ordered[-1]))
                    calibrated_probability = torch.stack(ordered, dim=1).clamp(.001, .999)
                risk_logits.append(calibrated_probability)
                ensemble_probabilities.append(empirical_probability)
                kernel_probabilities.append(ensemble_probability)
                ensemble_gates.append(gate)
            calibrated_windows = torch.stack(risk_logits)
            empirical_windows = torch.stack(ensemble_probabilities)
            # Keep the calibrated probabilities before the minimum-spread
            # projection so validation can attribute any sharpness change to
            # calibration versus the safety projection.
            pre_projection_windows = calibrated_windows
            calibrated_windows, spread_projection = self._enforce_probability_spread(
                calibrated_windows, empirical_windows,
                risk_thresholds.float(), land_mask)
            if self.ordinal_distribution:
                category_stack = torch.stack(category_probabilities)
                prior_stack = torch.stack(ensemble_category_priors)
                category_stack = ((1-spread_projection)*category_stack
                                  + spread_projection*prior_stack)
                category_stack = category_stack/category_stack.sum(
                    2, keepdim=True).clamp_min(1e-8)
                calibrated_windows = category_probabilities_to_exceedance(
                    category_stack)
                category_probabilities = list(category_stack.unbind(0))
                conditional_stack = torch.stack(conditional_amounts)
                distribution_expectations = list((
                    category_stack*conditional_stack).sum(2, keepdim=True).unbind(0))
            elif self.statistical_probability_calibration:
                category_stack = exceedance_to_category_probabilities(
                    calibrated_windows)
                category_probabilities = list(category_stack.unbind(0))
            self.window_risk_logits_live = torch.logit(calibrated_windows)
            self.window_pre_projection_probabilities_live = pre_projection_windows
            self.window_ensemble_probabilities_live = empirical_windows
            self.window_kernel_probabilities_live = torch.stack(kernel_probabilities)
            self.window_ensemble_gates_live = torch.stack(ensemble_gates)
            self.window_spatial_residual_scales_live = (
                torch.stack(spatial_residual_scales)
                if spatial_residual_scales else None)
            self.window_spread_projection_weight_live = spread_projection
            self.window_probability_rank_residual_live = (
                torch.stack(probability_rank_residuals)
                if probability_rank_residuals else None)
            self.window_category_probabilities_live = (
                torch.stack(category_probabilities) if category_probabilities else None)
            self.window_ensemble_category_probabilities_live = (
                torch.stack(ensemble_category_priors) if ensemble_category_priors else None)
            self.window_conditional_amounts_live = (
                torch.stack(conditional_amounts) if conditional_amounts else None)
            self.window_distribution_expectation_live = (
                torch.stack(distribution_expectations) if distribution_expectations else None)
        else:
            self.window_risk_logits_live = None
            self.window_pre_projection_probabilities_live = None
            self.window_ensemble_probabilities_live = None
            self.window_kernel_probabilities_live = None
            self.window_ensemble_gates_live = None
            self.window_spatial_residual_scales_live = None
            self.window_spread_projection_weight_live = None
            self.window_probability_rank_residual_live = None
            self.window_category_probabilities_live = None
            self.window_ensemble_category_probabilities_live = None
            self.window_conditional_amounts_live = None
            self.window_distribution_expectation_live = None
        event_log_weight = event_birth_score = None
        support_shrink = tail_log_weight = None
        if self.event_conditioned_allocation:
            legacy_logits = logits[:legacy_steps]
            legacy_strength = lead_strength[:legacy_steps]
            legacy_base = base[:legacy_steps]
            # The first ordered logit is the calibrated >=0.1-mm occurrence
            # logit. The third starts at -2*softplus(0); subtract that exact
            # initialization so a zero-initialized network reproduces baseline.
            occurrence_signal = self.occurrence_log_weight_scale * torch.tanh(
                legacy_logits[:, :, :1].float() / 2.0) * legacy_strength
            heavy_signal = self.heavy_log_weight_scale * torch.tanh(
                (legacy_logits[:, :, 2:3].float() + 1.3862943611198906) / 2.0) * legacy_strength
            event_log_weight = occurrence_signal + (0.0 if self.hurdle_tail_allocation else heavy_signal)
            member_wet_fraction = context[:legacy_steps, :, 10:11].float().clamp(0, 1)
            birth_confidence = torch.relu(torch.tanh(legacy_logits[:, :, :1].float() / 2.0)).square()
            event_birth_score = (self.event_birth_score_max_mm * birth_confidence
                                  * (1.0-member_wet_fraction).square()
                                  * (legacy_base < 0.1).float() * legacy_strength)
            if self.hurdle_tail_allocation:
                # Neutral at initialization. Negative occurrence evidence can
                # remove weak ensemble rain and create exact dry support.
                dry_evidence = torch.relu(-torch.tanh(legacy_logits[:, :, :1].float() / 2.0))
                support_shrink = self.support_shrink_max_mm * dry_evidence * legacy_strength
                # Positive movement of the ordered 5-mm head from its neutral
                # initialization concentrates mass at existing strong locations.
                heavy_evidence = torch.relu(torch.tanh(
                    (legacy_logits[:, :, 2:3].float() + 1.3862943611198906) / 2.0))
                intensity_evidence = (torch.log1p(legacy_base) / torch.log(
                    base.new_tensor(6.0))).clamp(0, 2)
                tail_log_weight = (self.tail_concentration_scale * heavy_evidence
                                   * intensity_evidence * legacy_strength)
        if self.weekly_bias_anchor:
            if land_mask is None or land_mask.shape[-2:] != (h, w):
                raise ValueError('Weekly bias anchor requires the fixed aligned land mask')
            mask = land_mask.to(device=base.device, dtype=base.dtype)
            if mask.ndim == 2:
                mask = mask[None, None]
            if mask.ndim != 4 or mask.shape[1] != 1:
                raise ValueError('Weekly bias-anchor mask must be (batch,1,height,width) compatible')
            mask = mask.expand(b, 1, h, w)
            land_mass = mask.sum((-2, -1), keepdim=True).clamp_min(1)
        predictions, means, requested_regional_changes = [], [], []
        allocation_windows = tuple((start, min(start + 7, t))
                                   for start in range(0, t, 7))
        for start, stop in allocation_windows:
            week = base[start:stop]
            if self.location_intensity is not None and start >= RISK_WINDOWS[0][0]:
                prediction, total = self.location_intensity(
                    week, ensemble_mm[start:stop], pd[start:stop], cd[start:stop])
                if land_mask is not None:
                    location_mask = land_mask.to(device=base.device, dtype=torch.bool)
                    if location_mask.ndim == 2:
                        location_mask = location_mask[None, None]
                    elif location_mask.ndim == 3:
                        location_mask = location_mask[:, None]
                    prediction = torch.where(location_mask, prediction, week)
                    total = torch.where(location_mask, total, week.sum(0))
                predictions.append(prediction)
                means.append(total / (stop - start))
                continue
            stats = torch.cat((torch.log1p(week.mean(0)),
                               torch.log1p(week.std(0, unbiased=False))), 1)
            pooled = [pd[start:stop].mean(0), cd[start:stop].mean(0)]
            if self.member_correction:
                pooled.extend((pd[start:stop].amax(0),
                               cd[start:stop].amax(0)))
            if self.direct_event_amount_features:
                if ensemble_mm is None:
                    raise ValueError('Raw member statistics require physical ensemble')
                member_total = ensemble_mm[start:stop].sum(0).clamp_min(0)
                pooled.extend((
                    torch.log1p(member_total.std(1, keepdim=True,
                                                 unbiased=False)) / 5,
                    torch.log1p(member_total.sort(1).values[:, 8:9]) / 5,
                    torch.log1p(ensemble_mm[start:stop].amax(0).mean(
                        1, keepdim=True)) / 3,
                    torch.log1p(member_total.amax(1, keepdim=True)) / 5,
                ))
            features = torch.cat((*pooled, stats.to(pd.dtype)), 1)
            amount_change = ((1.5 if self.reweighting else 5.0)
                              * torch.tanh(self.week_amount(features))
                              * lead_strength[start:stop].mean())
            if self.weekly_bias_anchor:
                base_week_mean = week.mean(0)
                raw_regional_change = (amount_change * mask).sum(
                    (-2, -1), keepdim=True) / land_mass
                # Learn spatial anomalies freely, but permit only a small,
                # explicit correction to the already well-calibrated regional mean.
                spatial_change = amount_change - raw_regional_change
                # clamp_min is intentional here: a zero raw head must preserve
                # every intermittent baseline value exactly before rescaling.
                candidate = (base_week_mean + spatial_change).clamp_min(0)
                candidate_regional_mean = (candidate * mask).sum(
                    (-2, -1), keepdim=True) / land_mass
                baseline_regional_mean = (base_week_mean * mask).sum(
                    (-2, -1), keepdim=True) / land_mass
                requested_change = self.regional_mean_change_limit_mm * torch.tanh(
                    raw_regional_change / self.regional_mean_change_limit_mm)
                target_regional_mean = (
                    baseline_regional_mean + requested_change).clamp_min(0)
                scale = target_regional_mean / candidate_regional_mean.clamp_min(1e-8)
                corrected_mean = torch.where(mask > 0.5, candidate * scale, base_week_mean)
                amount_change = corrected_mean - base_week_mean
                requested_regional_changes.append(requested_change)
            prediction, mean = allocate_week(week, amount_change, daily[start:stop],
                                             smooth=self.reweighting,
                                             support_preserving=self.support_preserving,
                                             event_log_weight=(event_log_weight[start:stop]
                                                               if event_log_weight is not None else None),
                                             event_birth_score=(event_birth_score[start:stop]
                                                                if event_birth_score is not None else None),
                                             support_shrink=(support_shrink[start:stop]
                                                             if support_shrink is not None else None),
                                             tail_log_weight=(tail_log_weight[start:stop]
                                                              if tail_log_weight is not None else None))
            predictions.append(prediction)
            means.append(mean)
        self.weekly_means_live = torch.stack(means)
        if requested_regional_changes:
            self.weekly_requested_regional_change_live = torch.stack(requested_regional_changes)
        amounts = torch.cat(predictions)
        self.last_decoder_components = {
            'weekly_consistency_max_mm': (torch.stack(
                [amounts[start:stop].detach().mean(0) for start, stop in allocation_windows])
                - self.weekly_means_live.detach()).abs().max(),
            'weekly_change_abs_mm': (self.weekly_means_live.detach() - torch.stack(
                [base[start:stop].mean(0) for start, stop in allocation_windows])).abs().mean(),
            'daily_log_weight_abs': daily.detach().abs().mean(),
            'daily_log_weight_mean': daily.detach().mean(),
            'daily_log_weight_positive_fraction': (daily.detach() > 0).float().mean(),
            'daily_log_weight_saturation_fraction': (
                daily.detach().abs() > (3.8 if self.reweighting else 1.9)).float().mean(),
            'weekly_change_mean_mm': (self.weekly_means_live.detach() - torch.stack(
                [base[start:stop].mean(0) for start, stop in allocation_windows])).mean(),
            'weekly_change_saturation_fraction': ((self.weekly_means_live.detach() - torch.stack(
                [base[start:stop].mean(0) for start, stop in allocation_windows])).abs()
                 > (1.45 if self.reweighting else 4.8)).float().mean(),
            'lead_correction_strength_mean': lead_strength.detach().mean(),
            'lead_correction_strength_d1': lead_strength[0].detach().mean(),
            'lead_correction_strength_d46': lead_strength[-1].detach().mean(),
        }
        if event_log_weight is not None:
            self.last_decoder_components.update({
                'event_log_weight_abs': event_log_weight.detach().abs().mean(),
                'event_log_weight_saturation_fraction': (
                    event_log_weight.detach().abs() > 2.5).float().mean(),
                'event_birth_score_mean_mm': event_birth_score.detach().mean(),
                'event_birth_active_fraction': (
                    event_birth_score.detach() > 1e-6).float().mean(),
                'event_occurrence_probability_mean': logits[:, :, :1].detach().sigmoid().mean(),
                'event_heavy_probability_mean': logits[:, :, 2:3].detach().sigmoid().mean(),
            })
        if support_shrink is not None:
            self.last_decoder_components.update({
                'support_shrink_mean_mm': support_shrink.detach().mean(),
                'support_shrink_active_fraction': (
                    support_shrink.detach() > 1e-6).float().mean(),
                'tail_log_weight_abs': tail_log_weight.detach().abs().mean(),
                'tail_log_weight_active_fraction': (
                    tail_log_weight.detach() > 1e-6).float().mean(),
            })
        if requested_regional_changes:
            requested = self.weekly_requested_regional_change_live.detach()
            base_week_means = torch.stack(
                [base[start:stop].mean(0) for start, stop in
                 allocation_windows[:len(requested_regional_changes)]])
            anchored_week_means = self.weekly_means_live[:len(requested_regional_changes)].detach()
            actual_land_change = (((anchored_week_means - base_week_means)
                                   * mask.unsqueeze(0)).sum((-2, -1), keepdim=True)
                                  / land_mass.unsqueeze(0))
            self.last_decoder_components.update({
                'weekly_regional_change_mean_mm': requested.mean(),
                'weekly_regional_change_abs_mm': requested.abs().mean(),
                'weekly_regional_change_saturation_fraction': (
                    requested.abs() > .95*self.regional_mean_change_limit_mm).float().mean(),
                'weekly_land_change_mean_mm': actual_land_change.mean(),
                'weekly_land_change_max_abs_mm': actual_land_change.abs().max(),
            })
        self.daily_log_weight_live = daily
        return amounts, logits
