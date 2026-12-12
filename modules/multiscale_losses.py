"""Masked physical-output objectives; all scales are in mm/day."""
import torch
import torch.nn.functional as F


def spatial_mask(reference, land_mask):
    if land_mask is None:
        return torch.ones_like(reference)
    mask = land_mask.to(reference.device, dtype=torch.float32)
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if mask.shape[-2:] != reference.shape[-2:]:
        mask = F.interpolate(mask, size=reference.shape[-2:], mode="nearest")
    return mask.expand_as(reference)


def soft_csi_loss(prediction_mm, truth_mm, land_mask):
    # Positive event thresholds: raw negative residual-corrected amounts are dry,
    # just as after output clipping. Use pre-clamp amounts for recoverable gradients.
    prediction_mm, truth_mm = prediction_mm.float(), truth_mm.float()
    mask = spatial_mask(prediction_mm, land_mask)
    scores = []
    for threshold, width in ((0.1, 0.05), (1., .25), (5., 1.)):
        probability = torch.sigmoid((prediction_mm - threshold) / width)
        observed = (truth_mm >= threshold).float()
        hit = (mask * probability * observed).sum()
        miss = (mask * (1-probability) * observed).sum()
        false_alarm = (mask * probability * (1-observed)).sum()
        scores.append((hit + 1e-6) / (hit + miss + false_alarm + 1e-6))
    score = torch.stack(scores).mean()
    return 1-score, score


def weekly_mean_loss(prediction, truth, land_mask, scale_mm=5.):
    if prediction.shape != truth.shape or prediction.ndim != 5:
        raise ValueError("Weekly loss expects matching (lead,batch,1,height,width)")
    if scale_mm <= 0:
        raise ValueError("Weekly loss scale must be positive")
    mask = spatial_mask(prediction[0], land_mask)
    total = prediction.new_zeros((), dtype=torch.float32)
    for start in range(0, len(prediction), 7):
        stop = min(start + 7, len(prediction))
        difference = (prediction[start:stop].float().mean(0) - truth[start:stop].float().mean(0)) / scale_mm
        # Weight partial final week by its actual number of days.
        total = total + (stop-start) * (difference.square()*mask).sum() / mask.sum().clamp_min(1)
    return total / len(prediction)


def weekly_structure_losses(prediction, truth, land_mask):
    """Threshold/tail objectives on the exact weekly fields used at evaluation.

    The regression objective alone rewards smoothing. These bounded auxiliary
    terms preserve heavy-rain events and neighbourhood structure without adding
    a new prediction head or using validation/test information.
    """
    if prediction.shape != truth.shape or prediction.ndim != 5:
        raise ValueError("Weekly structure losses expect matching (lead,batch,1,height,width)")
    weekly_prediction, weekly_truth = [], []
    for start in range(0, len(prediction), 7):
        stop = min(start + 7, len(prediction))
        weekly_prediction.append(prediction[start:stop].float().mean(0))
        weekly_truth.append(truth[start:stop].float().mean(0))
    prediction_w = torch.stack(weekly_prediction)
    truth_w = torch.stack(weekly_truth)
    mask = spatial_mask(prediction_w[0], land_mask).unsqueeze(0).expand_as(prediction_w)

    # Weekly CSI@5: the remaining threshold metric below the ensemble baseline.
    probability = torch.sigmoid((prediction_w - 5.0) / 0.75)
    observed = (truth_w >= 5.0).float()
    hit = (mask * probability * observed).sum()
    miss = (mask * (1.0 - probability) * observed).sum()
    false_alarm = (mask * probability * (1.0 - observed)).sum()
    csi5 = (hit + 1e-6) / (hit + miss + false_alarm + 1e-6)

    # Legacy weekly-mean wet-area FSS. The member-correction experiment uses
    # accumulation_fss_loss with local, training-fitted P90 thresholds instead.
    wet_probability = torch.sigmoid((prediction_w - 1.0) / 0.20)
    wet_truth = (truth_w >= 1.0).float()
    nweek, batch, _, height, width = prediction_w.shape
    flat_mask = mask.reshape(nweek * batch, 1, height, width)
    flat_prediction = (wet_probability * mask).reshape(nweek * batch, 1, height, width)
    flat_truth = (wet_truth * mask).reshape(nweek * batch, 1, height, width)
    fss_scores = []
    for window in (3, 9):
        denominator = F.avg_pool2d(flat_mask, window, stride=1, padding=window//2)
        predicted_fraction = F.avg_pool2d(
            flat_prediction, window, stride=1, padding=window//2) / denominator.clamp_min(1e-8)
        observed_fraction = F.avg_pool2d(
            flat_truth, window, stride=1, padding=window//2) / denominator.clamp_min(1e-8)
        numerator = (flat_mask * (predicted_fraction-observed_fraction).square()).sum()
        normalizer = (flat_mask * (predicted_fraction.square()+observed_fraction.square())).sum()
        fss_scores.append(1.0 - numerator / normalizer.clamp_min(1e-8))
    fss = torch.stack(fss_scores).mean()

    # Prevent the p95/heavy tail from being traded for a smoother low-RMSE field.
    heavy = (truth_w >= 5.0).float() * mask
    tail_error = F.smooth_l1_loss(prediction_w / 5.0, truth_w / 5.0, reduction='none')
    tail = (tail_error * heavy).sum() / heavy.sum().clamp_min(1)
    return 1.0-csi5, 1.0-fss, tail, csi5, fss


def accumulation_fss_loss(prediction_windows, truth_windows, land_mask,
                          strong_thresholds=None):
    """Differentiable FSS on the cumulative windows used by validation.

    Inputs are (window, batch, channel, latitude, longitude) accumulations.
    The member-correction experiment supplies the training-fitted local P90
    field for each window; older checkpoints keep the 1 mm diagnostic.
    """
    if (prediction_windows.shape != truth_windows.shape
            or prediction_windows.ndim != 5):
        raise ValueError(
            "Accumulation FSS expects matching (window,batch,channel,H,W) fields")
    prediction = prediction_windows.float()
    truth = truth_windows.float()
    mask = spatial_mask(prediction[0], land_mask).unsqueeze(0).expand_as(prediction)
    if strong_thresholds is not None:
        thresholds = strong_thresholds.to(device=prediction.device,
                                          dtype=prediction.dtype)
        if thresholds.shape != prediction.shape:
            raise ValueError('Strong-event threshold field must match cumulative fields')
        mask = mask * (thresholds > .1)
        softness = 3.0
    else:
        thresholds = 1.0
        softness = .20
    predicted_event = torch.sigmoid((prediction - thresholds) / softness) * mask
    observed_event = (truth >= thresholds).float() * mask
    n_fields = prediction.shape[0] * prediction.shape[1] * prediction.shape[2]
    height, width = prediction.shape[-2:]
    flat_mask = mask.reshape(n_fields, 1, height, width)
    flat_prediction = predicted_event.reshape(n_fields, 1, height, width)
    flat_observed = observed_event.reshape(n_fields, 1, height, width)
    scores = []
    for neighborhood in (3, 9):
        denominator = F.avg_pool2d(
            flat_mask, neighborhood, stride=1, padding=neighborhood//2)
        predicted_fraction = F.avg_pool2d(
            flat_prediction, neighborhood, stride=1,
            padding=neighborhood//2) / denominator.clamp_min(1e-8)
        observed_fraction = F.avg_pool2d(
            flat_observed, neighborhood, stride=1,
            padding=neighborhood//2) / denominator.clamp_min(1e-8)
        numerator = (flat_mask * (predicted_fraction-observed_fraction).square()).sum()
        normalizer = (flat_mask * (predicted_fraction.square()
                                    + observed_fraction.square())).sum()
        scores.append(1.0 - numerator/normalizer.clamp_min(1e-8))
    mean_score = torch.stack(scores).mean()
    return 1.0-mean_score, scores[0], scores[1]


def multiquantile_strong_event_losses(prediction_windows, truth_windows,
                                      thresholds, land_mask,
                                      quantile_weights=(1., 1., 2., 2.)):
    """Soft local CSI and neighbourhood FSS for P67/P80/P90/P95.

    The truth events stay binary. The amount output alone receives these
    gradients; event probabilities keep their proper-score objective.
    """
    if prediction_windows.shape != truth_windows.shape or prediction_windows.ndim != 5:
        raise ValueError('Strong-event losses need matching weekly amounts')
    if (thresholds.ndim != 5
            or thresholds.shape[:2] != prediction_windows.shape[:2]
            or thresholds.shape[2] != 4
            or thresholds.shape[-2:] != prediction_windows.shape[-2:]):
        raise ValueError('Strong-event losses need four local threshold fields')
    weights = prediction_windows.new_tensor(quantile_weights, dtype=torch.float32)
    if weights.shape != (4,) or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Strong-event quantile weights must be nonnegative')
    mask = spatial_mask(prediction_windows[0], land_mask).unsqueeze(0)
    csi_losses, fss_losses, fss3_scores, fss9_scores = [], [], [], []
    for local_index in range(4):
        threshold = thresholds[:, :, local_index:local_index+1].float()
        valid = mask * (threshold > .1).float()
        softness = (threshold * .08).clamp(2., 8.)
        forecast_event = torch.sigmoid(
            (prediction_windows.float() - threshold) / softness)
        observed_event = (truth_windows.float() >= threshold).float()
        hit = (valid * forecast_event * observed_event).sum()
        miss = (valid * (1-forecast_event) * observed_event).sum()
        false_alarm = (valid * forecast_event * (1-observed_event)).sum()
        # An event-free minibatch still penalizes false alarms.
        event_count = (valid * observed_event).sum()
        csi_loss = torch.where(
            event_count > 0,
            1 - hit / (hit + miss + false_alarm).clamp_min(1e-8),
            false_alarm / valid.sum().clamp_min(1))
        fss_loss, score3, score9 = accumulation_fss_loss(
            prediction_windows, truth_windows, land_mask,
            strong_thresholds=threshold)
        csi_losses.append(csi_loss)
        fss_losses.append(fss_loss)
        fss3_scores.append(score3)
        fss9_scores.append(score9)
    weights = weights / weights.sum()
    return tuple((torch.stack(terms) * weights).sum() for terms in (
        csi_losses, fss_losses, fss3_scores, fss9_scores))


def lead_weighted_tp_loss(prediction_days, truth_days, land_mask,
                          threshold_mm_day=1.0, temperature=5.0,
                          lead_weights=None):
    """Differentiable daily TP for the supplied NA/NB/NC/ND formula.

    The lead index j runs over days, not latitudes. TS_S is the weighted
    mean TS across the evaluated leads of one initialization. PC is accuracy.
    The observation event stays hard; only the forecast threshold is softened.
    """
    if prediction_days.shape != truth_days.shape or prediction_days.ndim != 5:
        raise ValueError('TP needs matching (lead,batch,1,lat,lon) fields')
    nlead, _, channels, _, _ = prediction_days.shape
    if channels != 1 or temperature <= 0 or threshold_mm_day <= 0:
        raise ValueError('TP needs one channel and positive threshold/temperature')
    weights = (prediction_days.new_ones(nlead) if lead_weights is None
               else prediction_days.new_tensor(lead_weights))
    if weights.numel() != nlead or torch.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('TP lead weights must be nonnegative and match leads')
    forecast_event = torch.sigmoid(
        temperature*(prediction_days.float()-threshold_mm_day))
    observed_event = (truth_days.float() >= threshold_mm_day).float()
    mask = spatial_mask(prediction_days[0], land_mask).unsqueeze(0).expand_as(
        prediction_days).float()
    spatial_axes = (2, 3, 4)
    na = (forecast_event*observed_event*mask).sum(spatial_axes)
    nb = ((1-forecast_event)*observed_event*mask).sum(spatial_axes)
    nc = (forecast_event*(1-observed_event)*mask).sum(spatial_axes)
    nd = ((1-forecast_event)*(1-observed_event)*mask).sum(spatial_axes)
    valid = ((na+nb+nc+nd) > 0).float()
    weighted_valid = weights[:, None]*valid
    ts = na/(na+nb+nc).clamp_min(1e-8)
    pc = (na+nd)/(na+nb+nc+nd).clamp_min(1e-8)
    ts_s = (ts*weighted_valid).sum(0, keepdim=True) / (
        weighted_valid.sum(0, keepdim=True).clamp_min(1e-8))
    ts_syn = (ts+ts_s)/(1+ts_s)
    per_case = (((ts_syn+pc)*0.5*weighted_valid).sum(0)
                / weighted_valid.sum(0).clamp_min(1e-8))
    case_valid = (weighted_valid.sum(0) > 0).float()
    score = (per_case*case_valid).sum()/case_valid.sum().clamp_min(1)
    return 1-score, score.detach()


def strong_accumulation_amount_loss(prediction_windows, truth_windows,
                                    strong_thresholds, land_mask, window_weights,
                                    window_days):
    """Conditional amount error for observed local P90/P95 weekly events."""
    if prediction_windows.shape != truth_windows.shape or prediction_windows.ndim != 5:
        raise ValueError('Strong amount loss needs matching cumulative fields')
    if (strong_thresholds.ndim != 5
            or strong_thresholds.shape[:2] != prediction_windows.shape[:2]
            or strong_thresholds.shape[2] != 2
            or strong_thresholds.shape[-2:] != prediction_windows.shape[-2:]):
        raise ValueError('Strong amount loss needs two P90/P95 threshold fields')
    if (len(window_weights) != prediction_windows.shape[0]
            or len(window_days) != prediction_windows.shape[0]
            or min(window_days) <= 0):
        raise ValueError('Strong amount window settings do not match windows')
    weights = prediction_windows.new_tensor(window_weights, dtype=torch.float32)
    mask = spatial_mask(prediction_windows[0], land_mask).unsqueeze(0)
    threshold_valid = (strong_thresholds > .1).float()
    event = (truth_windows >= strong_thresholds).float() * threshold_valid * mask
    days = prediction_windows.new_tensor(
        window_days, dtype=torch.float32).view(-1, 1, 1, 1, 1)
    error = F.smooth_l1_loss(prediction_windows.float()/days,
                            truth_windows.float()/days,
                            reduction='none', beta=.2)
    event_count = event.sum((2, 3, 4))
    per_case = (error*event).sum((2, 3, 4))/event_count.clamp_min(1)
    available = (event_count > 0).float()
    per_window = (per_case*available).sum(1)/available.sum(1).clamp_min(1)
    return (per_window*weights).sum()/weights.sum()
