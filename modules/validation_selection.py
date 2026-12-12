"""Select ordinary weights against raw deterministic ECMWF without test-set access."""
from data_split_policy import split_metadata
import json
import numpy as np
import torch
import torch.nn.functional as F
import config_server as project_config
from .lead_adaptive import (
    CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES,
    CLIMATOLOGICAL_CATEGORY_PROBABILITIES, RISK_CATEGORY_COUNT, RISK_QUANTILES,
    RISK_WINDOW_LABELS, RISK_WINDOWS, seasonal_bin, select_thresholds)


def _fit_positive_logistic(raw_probability, observed, valid):
    """Fit intercept + positive logit slope from pooled training cells.

    The fit is deliberately tiny and deterministic: the ten-member ensemble
    produces only eleven distinct probabilities, so Newton updates operate on
    aggregated bins rather than millions of duplicated grid cells.
    """
    use = np.asarray(valid, dtype=bool)
    raw = np.asarray(raw_probability, dtype=np.float64)[use]
    target = np.asarray(observed, dtype=np.float64)[use]
    if raw.size < 32 or target.min() == target.max():
        return 1.0, 0.0
    x = np.log(np.clip(raw, 1e-6, 1-1e-6) /
               np.clip(1-raw, 1e-6, 1-1e-6))
    unique, inverse = np.unique(x, return_inverse=True)
    total = np.bincount(inverse).astype(np.float64)
    positive = np.bincount(inverse, weights=target).astype(np.float64)
    beta = np.asarray((0.0, 1.0), dtype=np.float64)  # intercept, slope

    def objective(value):
        z = value[0] + value[1]*unique
        return float(np.sum(total*np.logaddexp(0.0, z)-positive*z)
                     + 1e-3*(value[0]**2+(value[1]-1.0)**2))

    for _ in range(40):
        z = np.clip(beta[0]+beta[1]*unique, -30, 30)
        probability = 1/(1+np.exp(-z))
        gradient = np.asarray((
            np.sum(total*probability-positive) + 2e-3*beta[0],
            np.sum((total*probability-positive)*unique)
            + 2e-3*(beta[1]-1.0)))
        weight = total*probability*(1-probability)
        hessian = np.asarray((
            (np.sum(weight)+2e-3, np.sum(weight*unique)),
            (np.sum(weight*unique), np.sum(weight*unique*unique)+2e-3)))
        try:
            direction = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        before = objective(beta)
        step = 1.0
        accepted = False
        while step >= 1/1024:
            proposal = beta-step*direction
            proposal[0] = np.clip(proposal[0], -8.0, 8.0)
            proposal[1] = np.clip(proposal[1], .05, 5.0)
            if objective(proposal) <= before:
                beta = proposal
                accepted = True
                break
            step *= .5
        if not accepted or np.max(np.abs(step*direction)) < 1e-7:
            break
    return float(beta[1]), float(beta[0])


def _apply_statistical_calibration(raw_probability, slope, intercept,
                                   raw_blend=0.0):
    raw = np.clip(np.asarray(raw_probability, dtype=np.float64), 1e-6, 1-1e-6)
    calibrated = 1/(1+np.exp(-np.clip(
        np.asarray(intercept)[None, :, :, None, None]
        + np.asarray(slope)[None, :, :, None, None]
        * np.log(raw/(1-raw)), -30, 30)))
    calibrated = np.minimum.accumulate(calibrated, axis=2)
    return np.clip((1-raw_blend)*calibrated + raw_blend*raw, .001, .999)


def metric_rows(prediction, truth, mask, strong_threshold=None):
    """Sufficient statistics per lead. No values outside land enter FSS."""
    p, y = prediction[:, mask].astype(np.float64), truth[:, mask].astype(np.float64)
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite validation values on land')
    e = p-y
    rows = np.zeros((len(p), 27 if strong_threshold is not None else 18),
                    dtype=np.float64)
    rows[:, 0] = p.shape[1]
    rows[:, 1:4] = np.stack([np.abs(e).sum(1), (e*e).sum(1), e.sum(1)], axis=1)
    strong_mask = (mask & np.isfinite(strong_threshold) & (strong_threshold > .1)
                   if strong_threshold is not None else None)
    if strong_mask is not None and not strong_mask.any():
        raise ValueError('No valid local strong-event thresholds in validation region')
    for j, threshold in enumerate((0.1, 5.0)):
        a, b = p >= threshold, y >= threshold
        rows[:, 4+3*j:7+3*j] = np.stack([(a & b).sum(1), (a & ~b).sum(1), (~a & b).sum(1)], axis=1)
    for j, window in enumerate((3, 9)):
        def fraction(field, threshold=1.0, event_mask=mask):
            wet = torch.from_numpy(((field >= threshold) * event_mask).astype(np.float32))[:, None]
            weights = torch.from_numpy(event_mask.astype(np.float32))[None, None]
            denominator = F.avg_pool2d(weights, window, stride=1, padding=window//2)
            return (F.avg_pool2d(wet, window, stride=1, padding=window//2) /
                    denominator.clamp_min(1e-8))[:, 0].numpy()[:, event_mask]
        pf, yf = fraction(prediction), fraction(truth)
        rows[:, 10+2*j] = np.square(pf-yf).sum(1)
        rows[:, 11+2*j] = (pf*pf+yf*yf).sum(1)
        if strong_threshold is not None:
            strong_pf = fraction(prediction, strong_threshold, strong_mask)
            strong_yf = fraction(truth, strong_threshold, strong_mask)
            rows[:, 21+2*j] = np.square(strong_pf-strong_yf).sum(1)
            rows[:, 22+2*j] = (strong_pf*strong_pf+strong_yf*strong_yf).sum(1)
    pa, ya = p-p.mean(1, keepdims=True), y-y.mean(1, keepdims=True)
    denom = np.sqrt(np.square(pa).sum(1)*np.square(ya).sum(1))
    rows[:, 14] = np.divide((pa*ya).sum(1), denom, out=np.zeros(len(p)), where=denom>1e-10)
    rows[:, 15] = 1
    rows[:, 16] = (p >= 0.1).sum(1)
    rows[:, 17] = (y >= 0.1).sum(1)
    if strong_threshold is not None:
        a = (prediction >= strong_threshold)[:, strong_mask]
        b = (truth >= strong_threshold)[:, strong_mask]
        rows[:, 18:21] = np.stack([
            (a & b).sum(1), (a & ~b).sum(1), (~a & b).sum(1)], axis=1)
        rows[:, 25] = (float(np.asarray(strong_threshold)[strong_mask].sum())
                       if np.ndim(strong_threshold)
                       else float(strong_threshold) * strong_mask.sum())
        rows[:, 26] = strong_mask.sum()
    return rows


def summarize_rows(rows):
    s = rows.sum(axis=0)
    if s[0] <= 0:
        raise ValueError('Empty validation region')
    out = dict(MAE=s[1]/s[0], RMSE=np.sqrt(s[2]/s[0]), bias=s[3]/s[0],
               ACC=s[14]/s[15], wet_fraction=s[16]/s[0],
               observed_wet_fraction=s[17]/s[0])
    for j, threshold in enumerate((0.1, 5.0)):
        tp, fp, fn = s[4+3*j:7+3*j]
        out[f'CSI@{threshold}'] = tp/(tp+fp+fn) if tp+fp+fn else 1.0
        out[f'hits@{threshold}'] = int(tp)
        out[f'false_alarms@{threshold}'] = int(fp)
        out[f'misses@{threshold}'] = int(fn)
        out[f'POD@{threshold}'] = tp/(tp+fn) if tp+fn else None
        out[f'FAR@{threshold}'] = fp/(tp+fp) if tp+fp else None
    for j, w in enumerate((3, 9)):
        num, den = s[10+2*j:12+2*j]
        out[f'FSS@{w}'] = 1-num/den if den else 1.0
    if rows.shape[1] == 27:
        # Per-sample sufficient statistics are added across validation cases.
        threshold = float(s[25] / s[26])
        tp, fp, fn = s[18:21]
        out['strong_threshold_mean_mm'] = threshold
        out['CSI@strong'] = tp/(tp+fp+fn) if tp+fp+fn else 1.0
        for j, w in enumerate((3, 9)):
            num, den = s[21+2*j:23+2*j]
            out[f'FSS_strong@{w}'] = 1-num/den if den else 1.0
    return out


def candidate_score(candidate, baseline, minimum_probability_spread=0.65):
    """Balanced daily/subseasonal score with a worst-band Pareto penalty."""
    if 'd15_42_probability' in candidate:
        return adaptive_candidate_score(
            candidate, baseline, minimum_probability_spread)
    reasons = []
    for band in candidate:
        c, b = candidate[band], baseline[band]
        for key in ('MAE', 'RMSE'):
            if c[key] > b[key] + 1e-6:
                reasons.append(f'{band}/{key} worse than raw ECMWF')
        for key in ('CSI@0.1', 'CSI@5.0', 'FSS@3', 'FSS@9', 'ACC'):
            if c[key] < b[key] - 1e-6:
                reasons.append(f'{band}/{key} worse than raw ECMWF')
        if wet_fraction_error(c) > wet_fraction_error(b) + 0.02:
            reasons.append(
                f'{band}/wet coverage error exceeds ECMWF by more than 2 pp')
        if abs(c['bias']) > abs(b['bias']) + 0.05:
            reasons.append(f'{band}/bias exceeds baseline + 0.05 mm')
    def skill(c, b):
        return ((1-c['MAE']/max(b['MAE'], 1e-8))
                + (1-c['RMSE']/max(b['RMSE'], 1e-8))
                + sum(c[k]-b[k] for k in ('CSI@0.1', 'CSI@5.0',
                                          'FSS@3', 'FSS@9', 'ACC'))) / 7
    weights = {'day1_13': .25, 'day14_46': .25, 'all': .15, 'week15_42': .35}
    available = {band: skill(candidate[band], baseline[band])
                 for band in weights if band in candidate and band in baseline}
    if not available:
        raise ValueError('No common daily/subseasonal validation bands')
    weight_sum = sum(weights[band] for band in available)
    balanced_mean = sum(weights[band]*value for band, value in available.items()) / weight_sum
    # A high score in one band cannot fully hide degradation in another.
    score = .65*balanced_mean + .35*min(available.values())
    return float(score), reasons


def wet_fraction_error(metrics):
    """Absolute error in accumulated wet-area fraction against observations."""
    observed = metrics.get('observed_wet_fraction')
    if observed is None:
        return 0.0
    return abs(float(metrics['wet_fraction'])-float(observed))


def weekly_primary_brier_skill(candidate, baseline):
    """Reward P90/P95 skill in every complete week and guard the worst week."""
    window_skills, reasons = [], []
    for window_label in RISK_WINDOW_LABELS[:4]:
        window_key = f'{window_label.lower().replace("-", "_")}_probability'
        current_window = candidate[window_key]
        raw_window = baseline[window_key]
        gains = []
        for label in ('P90', 'P95'):
            key = f'Brier@{label}'
            raw_brier = raw_window[key]
            current_brier = current_window[key]
            gains.append(1-current_brier/max(raw_brier, 1e-8))
            if current_brier > raw_brier*1.03:
                reasons.append(
                    f'{window_key}/{key} worse than ECMWF ensemble by >3%')
        window_skills.append(float(np.mean(gains)))
    return min(window_skills), reasons


def adaptive_candidate_score(candidate, baseline,
                             minimum_probability_spread=0.65):
    """Select on the unified D15--46 products, with member-event priority."""
    reasons, skills = [], []
    member_primary = (project_config.probability_schema in
                      ('subseasonal_member_correction_v1',
                       'subseasonal_direct_event_v1'))
    amount_bands = tuple(f'{label.lower().replace("-", "_")}_amount'
                         for label in RISK_WINDOW_LABELS)
    for band in amount_bands:
        current, raw = candidate[band], baseline[band]
        error_skill = np.mean([
            1-current[key]/max(raw[key], 1e-8) for key in ('MAE', 'RMSE')])
        correlation_skill = current['ACC']-raw['ACC']
        event_skill = np.mean([
            current[key]-raw[key]
            for key in ('CSI@0.1', 'CSI@5.0', 'FSS@3', 'FSS@9')])
        if 'CSI@strong' in current:
            strong_skill = np.mean([
                current[key]-raw[key]
                for key in ('CSI@strong', 'FSS_strong@3', 'FSS_strong@9')])
            event_skill = .25*event_skill + .75*strong_skill
        skills.append((.15*error_skill + .15*correlation_skill + .70*event_skill)
                      if member_primary else
                      (.60*error_skill + .15*correlation_skill + .25*event_skill))
        tolerance = (1.10 if member_primary else
                     (1.02 if band == 'd43_46_amount' else 1.005))
        if current['RMSE'] > raw['RMSE']*tolerance:
            reasons.append(f'{band}/RMSE exceeds its allowed tolerance')
        if abs(current['bias']) > abs(raw['bias']) + .5:
            reasons.append(f'{band}/bias exceeds physical tolerance')
        if current['wet_fraction'] >= .999 and raw['wet_fraction'] < .995:
            reasons.append(f'{band}/wet_fraction collapsed to an all-wet field')
        if wet_fraction_error(current) > wet_fraction_error(raw) + .02:
            reasons.append(
                f'{band}/wet coverage error exceeds ECMWF by more than 2 pp')
        for key, tolerance in (('CSI@0.1', .03 if member_primary else .005),
                               ('CSI@5.0', .03 if member_primary else .005),
                               ('FSS@3', .04 if member_primary else .002),
                               ('FSS@9', .04 if member_primary else .002)):
            if current[key] < raw[key]-tolerance:
                reasons.append(f'{band}/{key} loses event skill beyond tolerance')
        for key, tolerance in (('CSI@strong', .01 if member_primary else .005),
                               ('FSS_strong@3', .02 if member_primary else .002),
                               ('FSS_strong@9', .02 if member_primary else .002)):
            if key in current and current[key] < raw[key]-tolerance:
                reasons.append(f'{band}/{key} loses strong-rain skill')
    current = candidate['d15_42_probability']
    raw = baseline['d15_42_probability']
    band_skills = []
    for quantile in RISK_QUANTILES:
        label = f'P{int(round(100*quantile))}'
        key = f'Brier@{label}'
        brier_skill = 1-current[key]/max(raw[key], 1e-8)
        auc_key = f'ROC_AUC@{label}'
        current_auc = current.get(auc_key)
        raw_auc = raw.get(auc_key)
        auc_reference = max(raw_auc if raw_auc is not None else .5, .5)
        auc_skill = ((current_auc-auc_reference)
                     if current_auc is not None else -.5)
        band_skills.append(.65*brier_skill + .35*auc_skill)
        primary_quantile = quantile >= .90
        brier_tolerance = 1.005 if (primary_quantile or not member_primary) else 1.05
        if current[key] > raw[key]*brier_tolerance:
            reasons.append(
                f'd15_42_probability/{key} worse than ECMWF ensemble by '
                f'>{100*(brier_tolerance-1):g}%')
        bss_key = f'BSS_sample_climatology@{label}'
        if (primary_quantile or not member_primary) and (
                current.get(bss_key) is None or current[bss_key] <= 0):
            reasons.append(f'd15_42_probability/{bss_key} must be positive')
        auc_tolerance = .002 if (primary_quantile or not member_primary) else .03
        if current_auc is None or current_auc < max(.505, auc_reference-auc_tolerance):
            reasons.append(f'd15_42_probability/{auc_key} lacks event discrimination')
        raw_spread = raw.get(f'ProbabilityStd@{label}', 0.0)
        current_spread = current.get(f'ProbabilityStd@{label}', 0.0)
        if raw_spread > 0 and current_spread < minimum_probability_spread*raw_spread:
            reasons.append(
                f'd15_42_probability/ProbabilityStd@{label} collapsed below '
                f'{minimum_probability_spread:.0%} of ECMWF')
    probability_skill = float(np.average(
        band_skills, weights=project_config.risk_quantile_loss_weights))
    if member_primary:
        worst_window_skill, window_reasons = weekly_primary_brier_skill(
            candidate, baseline)
        reasons.extend(window_reasons)
        # A gain pooled across four weeks must not hide a failed week.
        probability_skill = .75*probability_skill + .25*worst_window_skill
    if 'MulticlassLogScore' in current:
        category_skill = 1-current['MulticlassLogScore']/max(
            raw['MulticlassLogScore'], 1e-8)
        probability_skill = .8*probability_skill + .2*category_skill
        if current['MulticlassLogScore'] > raw['MulticlassLogScore']*1.005:
            reasons.append(
                'd15_42_probability/MulticlassLogScore worse than ensemble prior')
    skills.append(probability_skill)
    weights = np.asarray((.105, .105, .105, .105, .03, .55)
                         if member_primary else
                         (.175, .175, .175, .175, .05, .25))
    score = (.85*float(np.dot(weights, skills)) + .15*float(min(skills))
             if member_primary else
             .75*float(np.dot(weights, skills)) + .25*float(min(skills)))
    if score <= 0:
        reasons.append('balanced lead-adaptive score is not positive')
    return score, reasons


def adaptive_branch_scores(candidate, baseline,
                           minimum_probability_spread=0.65):
    """Score deterministic amounts and probability calibration independently.

    These branch scores retain separate diagnostics.  A dynamical probability
    head is nevertheless promoted only through an eligible joint checkpoint,
    because it consumes the shared decoder feature basis.
    """
    amount_skills, amount_reasons = [], []
    member_primary = (project_config.probability_schema in
                      ('subseasonal_member_correction_v1',
                       'subseasonal_direct_event_v1'))
    amount_bands = tuple(f'{label.lower().replace("-", "_")}_amount'
                         for label in RISK_WINDOW_LABELS)
    for band in amount_bands:
        current, raw = candidate[band], baseline[band]
        error_skill = np.mean([
            1-current[key]/max(raw[key], 1e-8) for key in ('MAE', 'RMSE')])
        event_skill = np.mean([
            current[key]-raw[key]
            for key in ('CSI@0.1', 'CSI@5.0', 'FSS@3', 'FSS@9')])
        if 'CSI@strong' in current:
            strong_skill = np.mean([
                current[key]-raw[key]
                for key in ('CSI@strong', 'FSS_strong@3', 'FSS_strong@9')])
            event_skill = .25*event_skill + .75*strong_skill
        amount_skills.append(
            (.15*error_skill + .15*(current['ACC']-raw['ACC']) + .70*event_skill)
            if member_primary else
            (.60*error_skill + .15*(current['ACC']-raw['ACC']) + .25*event_skill))
        bias_tolerance = 1.0 if band == 'd43_46_amount' else .5
        if abs(current['bias']) > abs(raw['bias']) + bias_tolerance:
            amount_reasons.append(f'{band}/bias exceeds branch tolerance')
        if current['wet_fraction'] >= .999 and raw['wet_fraction'] < .995:
            amount_reasons.append(
                f'{band}/wet_fraction collapsed to an all-wet field')
        if wet_fraction_error(current) > wet_fraction_error(raw) + .02:
            amount_reasons.append(
                f'{band}/wet coverage error exceeds ECMWF by more than 2 pp')
        if band != 'd43_46_amount' and not member_primary:
            for key, tolerance in (('CSI@5.0', .005), ('FSS@3', .002),
                                   ('FSS@9', .002)):
                if current[key] < raw[key]-tolerance:
                    amount_reasons.append(f'{band}/{key} loses branch skill')
        for key, tolerance in (('CSI@strong', .01 if member_primary else .005),
                               ('FSS_strong@3', .02 if member_primary else .002),
                               ('FSS_strong@9', .02 if member_primary else .002)):
            if key in current and current[key] < raw[key]-tolerance:
                amount_reasons.append(f'{band}/{key} loses strong-rain branch skill')
    amount_weights = np.asarray((4/17, 4/17, 4/17, 4/17, 1/17))
    amount_score = (.80*float(np.dot(amount_weights, amount_skills))
                    + .20*float(min(amount_skills[:4])))

    probability = candidate['d15_42_probability']
    raw_probability = baseline['d15_42_probability']
    proper, raw_gain, reliability_gain, auc_gain, spread_shortfall = [], [], [], [], []
    probability_reasons = []
    for quantile in RISK_QUANTILES:
        label = f'P{int(round(100*quantile))}'
        brier = probability[f'Brier@{label}']
        raw_brier = raw_probability[f'Brier@{label}']
        bss = probability[f'BSS_sample_climatology@{label}']
        proper.append(0.0 if bss is None else bss)
        raw_gain.append(1-brier/max(raw_brier, 1e-8))
        reliability_gain.append(
            raw_probability.get(f'ReliabilityMAE@{label}', 0.0)
            - probability.get(f'ReliabilityMAE@{label}', 0.0))
        raw_spread = raw_probability.get(f'ProbabilityStd@{label}', 0.0)
        spread_ratio = (probability.get(f'ProbabilityStd@{label}', 0.0)
                        / max(raw_spread, 1e-8))
        spread_shortfall.append(max(0.0, .30-spread_ratio))
        primary_quantile = quantile >= .90
        if (primary_quantile or not member_primary) and (bss is None or bss <= 0):
            probability_reasons.append(
                f'd15_42_probability/BSS_sample_climatology@{label} must be positive')
        brier_tolerance = 1.005 if (primary_quantile or not member_primary) else 1.05
        if brier > raw_brier*brier_tolerance:
            probability_reasons.append(
                f'd15_42_probability/Brier@{label} worse than ensemble by '
                f'>{100*(brier_tolerance-1):g}%')
        current_auc = probability.get(f'ROC_AUC@{label}')
        raw_auc = raw_probability.get(f'ROC_AUC@{label}')
        auc_gain.append((current_auc-raw_auc)
                        if current_auc is not None and raw_auc is not None else -.5)
        auc_floor = max(.505, (raw_auc if raw_auc is not None else .5)
                        - (.002 if (primary_quantile or not member_primary) else .03))
        if current_auc is None or current_auc < auc_floor:
            probability_reasons.append(
                f'd15_42_probability/ROC_AUC@{label} lacks discrimination')
        if raw_spread > 0 and spread_ratio < minimum_probability_spread:
            probability_reasons.append(
                f'd15_42_probability/ProbabilityStd@{label} below '
                f'{minimum_probability_spread:.0%}')
    q_weights = project_config.risk_quantile_loss_weights
    probability_score = (
        .35*float(np.average(proper, weights=q_weights))
        + .30*float(np.average(raw_gain, weights=q_weights))
        + .15*float(np.average(reliability_gain, weights=q_weights))
        + .20*float(np.average(auc_gain, weights=q_weights))
        - .20*float(np.average(spread_shortfall, weights=q_weights)))
    if member_primary:
        worst_window_skill, window_reasons = weekly_primary_brier_skill(
            candidate, baseline)
        probability_reasons.extend(window_reasons)
        probability_score = .75*probability_score + .25*worst_window_skill
    if 'MulticlassLogScore' in probability:
        category_gain = 1-probability['MulticlassLogScore']/max(
            raw_probability['MulticlassLogScore'], 1e-8)
        probability_score = .8*probability_score + .2*category_gain
        if probability['MulticlassLogScore'] > raw_probability['MulticlassLogScore']*1.005:
            probability_reasons.append(
                'd15_42_probability/MulticlassLogScore worse than ensemble prior')
    return (float(amount_score), amount_reasons,
            float(probability_score), probability_reasons)


def risk_summary(probability, observed, valid, mask, climatology,
                 category_probability=None):
    output, brier_terms, climate_terms = {}, [], []
    sample_brier_terms, sample_climate_terms = [], []
    for q_index, quantile in enumerate(RISK_QUANTILES):
        label = f'P{int(round(100*quantile))}'
        use = valid[:, q_index, :, :][:, mask]
        p = probability[:, q_index, :, :][:, mask][use].astype(np.float64)
        y = observed[:, q_index, :, :][:, mask][use].astype(np.float64)
        if not p.size:
            raise ValueError(f'No valid climatological cells for {label}')
        brier = np.square(p-y).mean()
        observed_frequency = y.mean()
        clim_brier = np.square(float(climatology[q_index])-y).mean()
        sample_clim_brier = np.square(observed_frequency-y).mean()
        brier_terms.append(brier)
        climate_terms.append(clim_brier)
        if sample_clim_brier > 0:
            sample_brier_terms.append(brier)
            sample_climate_terms.append(sample_clim_brier)
        positive, negative = y.sum(), len(y)-y.sum()
        if positive and negative:
            order = np.argsort(p, kind='mergesort')
            sorted_p = p[order]
            ranks = np.empty(len(p), dtype=np.float64)
            left = 0
            while left < len(p):
                right = left+1
                while right < len(p) and sorted_p[right] == sorted_p[left]:
                    right += 1
                ranks[order[left:right]] = .5*(left+1+right)
                left = right
            auc = ((ranks[y.astype(bool)].sum()-positive*(positive+1)/2)
                   / (positive*negative))
        else:
            auc = None
        resolution = 0.0
        for left in np.linspace(0, .9, 10):
            selected = (p >= left) & (p < left+.1 if left < .9 else p <= 1)
            if selected.any():
                resolution += selected.mean()*(y[selected].mean()-observed_frequency)**2
        output[f'Brier@{label}'] = float(brier)
        output[f'BSS_nominal_climatology@{label}'] = float(
            1-brier/max(clim_brier, 1e-8))
        output[f'BSS_sample_climatology@{label}'] = (
            float(1-brier/sample_clim_brier) if sample_clim_brier > 0 else None)
        output[f'NominalClimatologyProbability@{label}'] = float(
            climatology[q_index])
        output[f'ObservedFrequency@{label}'] = float(observed_frequency)
        # Ten equal probability bins provide an interpretable calibration error.
        calibration = []
        for left in np.linspace(0, .9, 10):
            selected = (p >= left) & (p < left+.1 if left < .9 else p <= 1)
            if selected.any():
                calibration.append(abs(p[selected].mean()-y[selected].mean()))
        output[f'ReliabilityMAE@{label}'] = float(np.mean(calibration)) if calibration else 0.0
        output[f'ROC_AUC@{label}'] = float(auc) if auc is not None else None
        pooled_std = float(np.std(p))
        spatial_stds = []
        for sample_index in range(probability.shape[0]):
            sample_use = valid[sample_index, q_index][mask]
            sample_probability = probability[sample_index, q_index][mask][sample_use]
            if sample_probability.size:
                spatial_stds.append(float(np.std(sample_probability)))
        # ProbabilityStd remains the guard metric for file compatibility, but
        # is now explicitly the pooled window/initialization/grid definition.
        output[f'ProbabilityStd@{label}'] = pooled_std
        output[f'PooledProbabilityStd@{label}'] = pooled_std
        output[f'MeanInitializationSpatialStd@{label}'] = float(
            np.mean(spatial_stds)) if spatial_stds else 0.0
        output[f'BrierResolution@{label}'] = float(resolution)
    output['Mean_threshold_Brier'] = float(np.mean(brier_terms))
    output['Mean_threshold_Brier_skill_vs_nominal_climatology'] = float(
        1-np.mean(brier_terms)/max(np.mean(climate_terms), 1e-8))
    sample_reference = float(np.mean(sample_climate_terms)) if sample_climate_terms else 0.
    output['Mean_threshold_Brier_skill_vs_sample_climatology'] = (
        float(1-np.mean(sample_brier_terms)/sample_reference)
        if sample_reference > 0 else None)
    if category_probability is not None:
        category_target = observed.sum(1).astype(np.int64)
        category_valid = valid[:, 0]
        use = category_valid[:, mask]
        target = category_target[:, mask][use]
        categories = np.moveaxis(category_probability, 1, -1)[:, mask][use]
        output['MulticlassLogScore'] = float(
            -np.log(np.clip(categories[np.arange(len(target)), target], 1e-8, 1)).mean())
    return output


class ValidationSelector:
    def __init__(self, trainer):
        self.trainer = trainer
        self.dataset = trainer.val_dataset
        if getattr(self.dataset, 'evaluation_split', None) != 'validation':
            raise ValueError('Checkpoint selection requires validation, never test data')
        import config_server as config
        self.config = config
        self.indices = np.linspace(0, len(self.dataset)-1, min(config.validation_samples, len(self.dataset)), dtype=int).tolist()
        self.samples = []
        for i in self.indices:
            s = self.dataset[i]
            # Store only evaluation inputs; no gradient or updates on validation data.
            self.samples.append(s)
        self.best_score = 0.0
        self.best_candidate_score = None
        self.best_amount_score = None
        self.best_amount_raw_score = None
        self.best_probability_score = None
        self.best_amount_step = None
        self.best_amount_raw_step = None
        self.best_probability_step = None
        self.best_amount_eligible = False
        self.best_probability_eligible = False
        self.best_path = trainer.results_folder / 'best_validation.pt'
        self.history = []
        # The fallback must really reproduce the frozen physical anchor, not random weights.
        core = trainer.model.module
        self.member_schema = bool(getattr(core, 'member_correction_enabled', False)
                                  or getattr(core, 'direct_event_enabled', False))
        if (getattr(core, 'lead_adaptive_enabled', False)
                and self.member_schema != bool(
                    getattr(config, 'member_correction_enabled', False)
                    or getattr(config, 'direct_event_enabled', False))):
            raise ValueError('Validation member schema disagrees with the attached model')
        # Some regression checks deliberately construct the legacy model while
        # importing the server configuration (which may enable the adaptive
        # experiment globally).  Validation must follow the model attached to
        # this trainer, not a process-wide configuration switch.  In a real
        # lead-adaptive run both flags are true; legacy checks and checkpoints
        # continue to use the legacy metric path.
        self.lead_adaptive_enabled = bool(
            getattr(config, 'lead_adaptive_enabled', False)
            and getattr(core, 'lead_adaptive_enabled', False)
        )
        self.check_initial_baseline(core, self.samples[0])
        self.baseline = self.evaluate(None)
        self.save(0, False, self.baseline, kind='physical_anchor_fallback', score=0.0)
        print('[Validation] near-identity fallback saved (tolerance 0.001 mm/day); no learned improvement claimed', flush=True)

    @staticmethod
    @torch.no_grad()
    def check_initial_baseline(core, sample):
        device = next(core.parameters()).device
        was_training = core.training
        core.eval()
        try:
            forecast = sample['forecast'].unsqueeze(1).to(device)
            context = sample.get('forecast_context')
            residual = core.sample(forecast, len(forecast),
                                   baseline_norm=sample['baseline'].unsqueeze(1).to(device),
                                   forecast_context=context.unsqueeze(1) if context is not None else None,
                                   raw_ensemble_mm=(sample['raw_ensemble'].unsqueeze(1).to(device)
                                                    if 'raw_ensemble' in sample else None))
            correction = core.decode_residual_prediction(residual) * (core.forecast_max-core.forecast_min) * .5
            if not torch.isfinite(correction).all() or correction.abs().max().item() > 1e-3:
                raise ValueError('Initial validation model must match its physical anchor within 0.001 mm/day')
        finally:
            core.train(was_training)

    @staticmethod
    def bands(rows):
        return {'day1_13': summarize_rows(rows[:13]), 'day14_46': summarize_rows(rows[13:46]),
                'all': summarize_rows(rows)}

    @torch.no_grad()
    def evaluate(self, model):
        if getattr(self, 'lead_adaptive_enabled', False):
            return self.evaluate_adaptive(model)
        total = None
        weekly_total = None
        diagnostics = []
        decoder_diagnostics = []
        was_training = model.training if model is not None else False
        if model is not None:
            model.eval()
            model.collect_event_diagnostics = True
        try:
            for sample in self.samples:
                truth = sample['raw_truth'][:, 0].numpy()
                # Candidate selection is relative to the operational deterministic
                # ECMWF forecast (red curve), not to the unused ensemble mean.
                base = sample['raw_forecast'][:, 0].numpy()
                if model is None:
                    prediction = base
                else:
                    device = next(model.parameters()).device
                    r = model.sample(sample['forecast'].unsqueeze(1).to(device), len(truth),
                                     baseline_norm=sample['baseline'].unsqueeze(1).to(device),
                                     forecast_context=(sample['forecast_context'].unsqueeze(1)
                                                       if 'forecast_context' in sample else None))[:, 0, 0]
                    decoded = model.decode_residual_prediction(r).cpu().numpy()*model.residual_blend_weight
                    prediction = np.maximum(self.dataset.denormalize(sample['baseline'][:, 0].numpy()+decoded, 'truth'), 0)
                    components = getattr(model.simple_unet, 'last_decoder_components', None)
                    if components is not None:
                        decoder_diagnostics.append({
                            **{key: float(value.cpu()) for key, value in components.items()},
                            'init_date': sample['init_date']})
                lm = sample['land_mask'].float()
                mask = F.interpolate(lm.reshape(1,1,*lm.shape[-2:]), size=truth.shape[-2:], mode='nearest')[0,0].numpy()>0.5
                rows = metric_rows(prediction, truth, mask)
                total = rows if total is None else total+rows
                # Four complete subseasonal weeks; never include the final 4-day window.
                wp = np.stack([prediction[i:i+7].mean(0) for i in (14, 21, 28, 35)])
                wy = np.stack([truth[i:i+7].mean(0) for i in (14, 21, 28, 35)])
                wr = metric_rows(wp, wy, mask)
                weekly_total = wr if weekly_total is None else weekly_total+wr
                if model is not None:
                    encoded = r.cpu().numpy()
                    mean = encoded[:, mask].mean(1)[:, None, None]
                    spatial = encoded-mean
                    baseline_norm = sample['baseline'][:, 0].numpy()
                    scale = model.positive_residual_clip_value * model.residual_blend_weight
                    statistical_anchor = sample.get('raw_baseline', sample['raw_forecast'])[:, 0].numpy()
                    stages = {'raw_ecmwf': base, 'statistical_anchor': statistical_anchor, 'truth': truth,
                              'mean_only': self.dataset.denormalize(baseline_norm+mean*scale, 'truth'),
                              'mean_and_spatial_unclipped': self.dataset.denormalize(baseline_norm+(mean+spatial)*scale, 'truth'),
                              'residual_clipped': self.dataset.denormalize(baseline_norm+decoded, 'truth'),
                              'final': prediction}
                    diagnostics.append({name: {'mean_mm': float(field[:, mask].mean()),
                                               'wet_fraction': float((field[:, mask]>=0.1).mean()),
                                               'heavy_fraction': float((field[:, mask]>=5).mean()),
                                               'p95_mm': float(np.quantile(field[:, mask], .95))}
                                        for name, field in stages.items()})
                    probabilities = getattr(model, 'diagnostic_event_probabilities', None)
                    if probabilities is not None:
                        event_report = {}
                        for channel, threshold in enumerate((0.1, 1.0, 5.0)):
                            p = probabilities[:, 0, channel][:, mask]
                            observed = truth[:, mask] >= threshold
                            event_report[f'brier@{threshold}'] = float(np.square(p-observed).mean())
                            event_report[f'pod_at_probability_0.5@{threshold}'] = (
                                float(((p>=.5)&observed).sum()/observed.sum()) if observed.sum() else None)
                        print('[Auxiliary event head; 0.5 probability is diagnostic only] '+json.dumps(event_report), flush=True)
        finally:
            if model is not None:
                model.collect_event_diagnostics = False
                model.diagnostic_event_probabilities = None
                model.train(was_training)
        result = self.bands(total)
        result['week15_42'] = summarize_rows(weekly_total)
        if diagnostics:
            self.current_diagnostics = diagnostics
            print('[Rainfall stages, mean across validation initializations] '+json.dumps({
                name: {key: float(np.mean([d[name][key] for d in diagnostics]))
                       for key in diagnostics[0][name]} for name in diagnostics[0]}), flush=True)
        if decoder_diagnostics:
            self.current_decoder_diagnostics = decoder_diagnostics
            keys = tuple(key for key in decoder_diagnostics[0] if key != 'init_date')
            print('[Dual-decoder components] '+json.dumps({
                key: float(np.mean([d[key] for d in decoder_diagnostics]))
                for key in keys}), flush=True)
        return result

    @torch.no_grad()
    def evaluate_adaptive(self, model):
        amount_rows = [None for _ in RISK_WINDOWS]
        daily_thresholds = (10, 25, 50)
        daily_counts = np.zeros((len(RISK_WINDOWS), len(daily_thresholds), 3), dtype=np.int64)
        local_improvement_samples = [[] for _ in RISK_WINDOWS]
        probabilities, category_probabilities, events_all, valid_all = [], [], [], []
        pre_projection_probabilities, ensemble_probabilities = [], []
        spread_projection_weights = []
        was_training = model.training if model is not None else False
        if model is not None:
            model.eval()
        try:
            for sample in self.samples:
                truth = sample['raw_truth'][:, 0].numpy()
                raw = sample['raw_forecast'][:, 0].numpy()
                members = sample['raw_ensemble'].numpy()
                lm = sample['land_mask'].float()
                mask = F.interpolate(lm.reshape(1, 1, *lm.shape[-2:]),
                                     size=truth.shape[-2:], mode='nearest')[0, 0].numpy() > .5
                category_probability = None
                if model is None:
                    prediction = raw
                    # Thresholds are held by the selected model; for the initial
                    # fallback use the trainer model, whose buffers were fitted
                    # exclusively on training years.
                    threshold_model = self.trainer.model.module
                    device = next(threshold_model.parameters()).device
                    threshold_model.sample(
                        sample['forecast'].unsqueeze(1).to(device), len(truth),
                        baseline_norm=sample['baseline'].unsqueeze(1).to(device),
                        forecast_context=sample['forecast_context'].unsqueeze(1).to(device),
                        raw_ensemble_mm=sample['raw_ensemble'].unsqueeze(1).to(device))
                    thresholds = threshold_model.diagnostic_window_thresholds[:, 0]
                    probability = None
                else:
                    device = next(model.parameters()).device
                    residual = model.sample(
                        sample['forecast'].unsqueeze(1).to(device), len(truth),
                        baseline_norm=sample['baseline'].unsqueeze(1).to(device),
                        forecast_context=sample['forecast_context'].unsqueeze(1).to(device),
                        raw_ensemble_mm=sample['raw_ensemble'].unsqueeze(1).to(device))
                    decoded = model.decode_residual_prediction(residual[:, 0, 0]).cpu().numpy()
                    prediction = np.maximum(self.dataset.denormalize(
                        sample['baseline'][:, 0].numpy()+decoded, 'truth'), 0)
                    thresholds = model.diagnostic_window_thresholds[:, 0]
                    probability = model.diagnostic_window_probabilities[:, 0]
                    pre_projection_probabilities.append(
                        model.diagnostic_window_pre_projection_probabilities[:, 0])
                    ensemble_probabilities.append(
                        model.diagnostic_window_ensemble_probabilities[:, 0])
                    spread_projection_weights.append(float(
                        model.simple_unet.window_spread_projection_weight_live.cpu()))
                    category_probability = getattr(
                        model, 'diagnostic_window_category_probabilities', None)
                    if category_probability is not None:
                        category_probability = category_probability[:, 0]

                pred_windows = np.stack([prediction[s:e].sum(0) for s, e in RISK_WINDOWS])
                truth_windows = np.stack([truth[s:e].sum(0) for s, e in RISK_WINDOWS])
                for window_index in range(len(RISK_WINDOWS)):
                    start, stop = RISK_WINDOWS[window_index]
                    daily_prediction = prediction[start:stop, mask]
                    daily_truth = truth[start:stop, mask]
                    common = np.isfinite(daily_prediction) & np.isfinite(daily_truth)
                    for q, threshold in enumerate(daily_thresholds):
                        forecast_event = daily_prediction >= threshold
                        observed_event = daily_truth >= threshold
                        daily_counts[window_index, q] += (
                            np.count_nonzero(common & forecast_event & observed_event),
                            np.count_nonzero(common & forecast_event & ~observed_event),
                            np.count_nonzero(common & ~forecast_event & observed_event))
                    rows = metric_rows(
                        pred_windows[window_index:window_index+1],
                        truth_windows[window_index:window_index+1], mask,
                        strong_threshold=(thresholds[
                            window_index, RISK_QUANTILES.index(.90)]
                                          if self.member_schema else None))
                    amount_rows[window_index] = (
                        rows if amount_rows[window_index] is None
                        else amount_rows[window_index] + rows)
                events = truth_windows[:, None] >= thresholds
                valid = thresholds > .1
                if probability is None or (category_probability is None and model is None):
                    member_windows = np.stack([
                        members[s:e].sum(0) for s, e in RISK_WINDOWS])
                    member_category = (member_windows[:, :, None] >= thresholds[:, None]).sum(2)
                    climate_category = np.asarray(
                        CLIMATOLOGICAL_CATEGORY_PROBABILITIES, dtype=np.float32)
                    category_probability = np.stack([
                        (member_category == category).sum(1)
                        for category in range(RISK_CATEGORY_COUNT)], axis=1).astype(np.float32)
                    category_probability = (
                        category_probability + 2*climate_category[None, :, None, None]
                    ) / (member_windows.shape[1]+2)
                    if probability is None:
                        if self.member_schema:
                            from modules.member_correction import window_probabilities
                            probability = window_probabilities(
                                torch.from_numpy(members[:, None]).float(),
                                torch.from_numpy(thresholds[:, None]).float(),
                                bandwidth_mm=self.config.member_probability_bandwidth_mm,
                                spread_fraction=self.config.member_probability_spread_fraction,
                            )[0][:, 0].numpy()
                        else:
                            probability = np.stack([
                                category_probability[:, q + 1:].sum(1)
                                for q in range(len(RISK_QUANTILES))], axis=1)
                    if model is None:
                        pre_projection_probabilities.append(probability)
                        ensemble_probabilities.append(probability)
                for window_index, (start, stop) in enumerate(RISK_WINDOWS):
                    days = float(stop-start)
                    observed_window = truth[start:stop].sum(0)
                    raw_window = raw[start:stop].sum(0)
                    model_window = prediction[start:stop].sum(0)
                    local_gain = (
                        np.abs(raw_window-observed_window)
                        - np.abs(model_window-observed_window)) / days
                    local_improvement_samples[window_index].append(
                        local_gain[mask].astype(np.float32))
                probabilities.append(probability)
                if category_probability is not None:
                    category_probabilities.append(category_probability)
                events_all.append(events)
                valid_all.append(valid)
        finally:
            if model is not None:
                model.train(was_training)
        result = {
            f'{label.lower().replace("-", "_")}_amount': summarize_rows(rows)
            for label, rows in zip(RISK_WINDOW_LABELS, amount_rows)}
        def ratio(a, b):
            return a / b if b else None

        daily_report = {}
        for window, counts in zip((*RISK_WINDOW_LABELS, 'D15-46'),
                                  (*daily_counts, daily_counts.sum(0))):
            daily_report[window] = {}
            for threshold, (hits, false_alarms, misses) in zip(daily_thresholds, counts):
                h, f, m = int(hits), int(false_alarms), int(misses)
                daily_report[window][str(threshold)] = dict(
                    hits=h, false_alarms=f, misses=m, TS=ratio(h, h + f + m),
                    POD=ratio(h, h + m), FAR=ratio(f, h + f), BIAS=ratio(h + f, h + m))
        result['daily_threshold_events'] = daily_report
        local_report = {}
        for window_index, window_label in enumerate(RISK_WINDOW_LABELS):
            values = np.concatenate(local_improvement_samples[window_index])
            local_report[window_label] = {
                'mean_MAE_improvement_mm_day': float(values.mean()),
                'grid_sample_fraction_improved': float(np.mean(values > 0)),
                'grid_sample_fraction_regressed_over_0p25mm_day': float(
                    np.mean(values < -0.25)),
                'p10_improvement_mm_day': float(np.quantile(values, .10)),
                'p90_improvement_mm_day': float(np.quantile(values, .90)),
            }
        result['local_amount_improvement_diagnostics'] = local_report
        print('[Local amount improvement by window; positive means better than raw ensemble] '
              + json.dumps(local_report, sort_keys=True), flush=True)
        result['d15_42_probability'] = risk_summary(
            np.concatenate([values[:4] for values in probabilities]),
            np.concatenate([values[:4] for values in events_all]),
            np.concatenate([values[:4] for values in valid_all]), mask,
            CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES,
            (np.concatenate([values[:4] for values in category_probabilities])
             if len(category_probabilities) == len(probabilities) else None))
        if self.member_schema:
            for window_index, window_label in enumerate(RISK_WINDOW_LABELS[:4]):
                key = f'{window_label.lower().replace("-", "_")}_probability'
                result[key] = risk_summary(
                    np.concatenate([values[window_index:window_index+1]
                                    for values in probabilities]),
                    np.concatenate([values[window_index:window_index+1]
                                    for values in events_all]),
                    np.concatenate([values[window_index:window_index+1]
                                    for values in valid_all]), mask,
                    CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES)
        if pre_projection_probabilities and ensemble_probabilities:
            stage_arrays = {
                'ensemble_prior': np.concatenate(ensemble_probabilities),
                'calibrated_pre_spread_projection': np.concatenate(
                    pre_projection_probabilities),
                'final_post_spread_projection': np.concatenate(probabilities),
            }
            stage_diagnostics = {}
            pooled_events = np.concatenate(events_all)
            pooled_valid = np.concatenate(valid_all)
            for stage_name, stage_probability in stage_arrays.items():
                stage_diagnostics[stage_name] = {}
                for window_index, window_label in enumerate(RISK_WINDOW_LABELS):
                    stage_diagnostics[stage_name][window_label] = risk_summary(
                        stage_probability[window_index::len(RISK_WINDOWS)],
                        pooled_events[window_index::len(RISK_WINDOWS)],
                        pooled_valid[window_index::len(RISK_WINDOWS)],
                        mask, CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES)
            stage_diagnostics['spread_projection'] = {
                'ensemble_blend_weight_mean': float(
                    np.mean(spread_projection_weights))
                    if spread_projection_weights else 0.0}
            result['probability_stage_diagnostics'] = stage_diagnostics
            print('[Probability stage diagnostics: window × threshold] '
                  + json.dumps(stage_diagnostics, sort_keys=True), flush=True)
        return result

    def save(self, step, promoted, metrics, kind, score, reasons=None, filename='best_validation.pt'):
        model = self.trainer.model.module
        data = {'step': step, 'model': model.state_dict(),
                'normalization': {'type': model.norm_type, 'groups': model.norm_groups},
                'target_schema': self.config.target_schema, 'evaluation_weights': 'model',
                'probability_schema': getattr(
                    self.config, 'probability_schema', None),
                'data_split': split_metadata(),
                'training_objective': {
                    'bias_loss_weight': self.config.bias_loss_weight,
                    'bias_loss_scale_mm': self.config.bias_loss_scale_mm,
                    'subseasonal_bias_loss_weight': getattr(
                        self.config, 'subseasonal_bias_loss_weight', 0.0),
                    'subseasonal_bias_loss_scale_mm': getattr(
                        self.config, 'subseasonal_bias_loss_scale_mm', 5.0),
                    'subseasonal_local_regret_weight': getattr(
                        self.config, 'subseasonal_local_regret_weight', 0.0),
                    'subseasonal_local_regret_margin_mm_day': getattr(
                        self.config, 'subseasonal_local_regret_margin_mm_day', .25),
                    'subseasonal_occurrence_loss_weight': getattr(
                        self.config, 'subseasonal_occurrence_loss_weight', 0.0),
                    'subseasonal_wet_fraction_loss_weight': getattr(
                        self.config, 'subseasonal_wet_fraction_loss_weight', 0.0),
                    'subseasonal_wet_amount_loss_weight': getattr(
                        self.config, 'subseasonal_wet_amount_loss_weight', 0.0),
                    'subseasonal_strong_amount_loss_weight': getattr(
                        self.config, 'subseasonal_strong_amount_loss_weight', 0.0),
                    'subseasonal_fss_loss_weight': getattr(
                        self.config, 'subseasonal_fss_loss_weight', 0.0),
                    'risk_spread_loss_weight': getattr(
                        self.config, 'risk_spread_loss_weight', 0.0),
                    'risk_bss_loss_weight': getattr(
                        self.config, 'risk_bss_loss_weight', 0.0),
                    'risk_bss_loss_definition':
                        'P80_per_window_climatology_0.20_clipped_at_minus_1',
                    'risk_minimum_spread_ratio': getattr(
                        self.config, 'risk_minimum_spread_ratio', None),
                    'risk_window_specific_calibration': getattr(
                        self.config, 'risk_window_specific_calibration', False),
                    'risk_rank_residual_enabled': getattr(
                        self.config, 'risk_rank_residual_enabled', False),
                    'risk_rank_residual_max': getattr(
                        self.config, 'risk_rank_residual_max', 0.0),
                    'risk_calibration_window_shrinkage_weight': getattr(
                        self.config,
                        'risk_calibration_window_shrinkage_weight', 0.0),
                    'risk_spread_skill_temperature': getattr(
                        self.config, 'risk_spread_skill_temperature', None),
                    'risk_kernel_dressing': getattr(
                        self.config, 'risk_kernel_dressing', False),
                    'risk_kernel_bandwidth_fraction': getattr(
                        self.config, 'risk_kernel_bandwidth_fraction', None),
                    'risk_kernel_min_bandwidth_mm': getattr(
                        self.config, 'risk_kernel_min_bandwidth_mm', None),
                    'amount_bias_calibration_enabled': getattr(
                        self.config, 'amount_bias_calibration_enabled', False),
                    'amount_bias_calibration_samples': getattr(
                        self.config, 'amount_bias_calibration_samples', None)},
                'selection': {'kind': kind, 'learned_improvement': promoted, 'score': score,
                              'strict_rejection_reasons': reasons or [],
                              'validation_indices': self.indices, 'metrics': metrics, 'baseline': self.baseline}}
        dataset = getattr(self.trainer, "dataset", None)
        branch_kinds = {
            'best_amount_raw_branch', 'best_amount_branch',
            'best_probability_branch'}
        branch_reasons = list(reasons or [])
        data['selection']['candidate_guard_reasons'] = (
            branch_reasons if kind in branch_kinds
            else getattr(self, 'current_guard_reasons', []))
        data['selection']['candidate_eligible'] = (
            kind != 'physical_anchor_fallback'
            and not data['selection']['candidate_guard_reasons'])
        if hasattr(model, "architecture_metadata"):
            data["architecture"] = model.architecture_metadata()
        if hasattr(dataset, "input_metadata"):
            data["input_schema"] = dataset.input_metadata()
        else:
            data["input_schema"] = {"channels": 10, "tp_members": 10}
        torch.save(data, self.trainer.results_folder / filename)

    @torch.no_grad()
    def fit_training_amount_bias(self, model):
        """Fit seasonal regional-mean corrections on training samples only."""
        dataset = self.trainer.dataset
        if dataset is None or dataset is self.dataset:
            raise ValueError('Amount bias calibration requires the training dataset')
        if getattr(dataset, 'evaluation_split', 'train') != 'train':
            raise ValueError('Amount bias calibration must never use validation/test data')
        count = min(int(getattr(
            self.config, 'amount_bias_calibration_samples', 72)), len(dataset))
        indices = np.linspace(0, len(dataset)-1, count, dtype=int)
        seasonal = [[[] for _ in RISK_WINDOWS] for _ in range(12)]
        global_bias = [[] for _ in RISK_WINDOWS]
        model.clear_amount_bias_correction()
        was_training = model.training
        model.eval()
        try:
            for number, index in enumerate(indices, 1):
                sample = dataset[int(index)]
                truth = sample['raw_truth'][:, 0].numpy()
                device = next(model.parameters()).device
                residual = model.sample(
                    sample['forecast'].unsqueeze(1).to(device), len(truth),
                    baseline_norm=sample['baseline'].unsqueeze(1).to(device),
                    forecast_context=sample['forecast_context'].unsqueeze(1).to(device),
                    raw_ensemble_mm=sample['raw_ensemble'].unsqueeze(1).to(device))
                decoded = model.decode_residual_prediction(
                    residual[:, 0, 0]).cpu().numpy()
                prediction = np.maximum(dataset.denormalize(
                    sample['baseline'][:, 0].numpy()+decoded, 'truth'), 0)
                lm = sample['land_mask'].float()
                mask = F.interpolate(
                    lm.reshape(1, 1, *lm.shape[-2:]),
                    size=truth.shape[-2:], mode='nearest')[0, 0].numpy() > .5
                pred_windows = np.stack([
                    prediction[start:stop].sum(0)
                    for start, stop in RISK_WINDOWS])
                truth_windows = np.stack([
                    truth[start:stop].sum(0)
                    for start, stop in RISK_WINDOWS])
                dates = sample['target_dates']
                for window_index, (start, stop) in enumerate(RISK_WINDOWS):
                    bias = float((pred_windows[window_index]
                                  - truth_windows[window_index])[mask].mean())
                    centre = dates[(start+stop-1)//2]
                    phase = seasonal_bin(centre)
                    seasonal[phase][window_index].append(bias)
                    global_bias[window_index].append(bias)
                if number % 24 == 0 or number == count:
                    print('[Amount bias calibration] '
                          f'{number}/{count} training initializations', flush=True)
        finally:
            model.train(was_training)
        correction = np.zeros((12, len(RISK_WINDOWS)), dtype=np.float32)
        raw_bias = np.zeros_like(correction)
        for phase in range(12):
            for window_index in range(len(RISK_WINDOWS)):
                values = seasonal[phase][window_index]
                if len(values) < 4:
                    values = global_bias[window_index]
                raw_bias[phase, window_index] = float(np.mean(values))
                correction[phase, window_index] = -raw_bias[phase, window_index]
        limit = float(getattr(
            self.config, 'amount_bias_calibration_max_abs_mm', 4.0))
        correction = np.clip(correction, -limit, limit)
        model.set_amount_bias_correction(correction)
        report = {
            'training_samples': int(count),
            'raw_model_minus_truth_bias_mm': raw_bias.tolist(),
            'applied_correction_mm': correction.tolist(),
            'max_abs_correction_mm': limit,
        }
        print('[Amount bias calibration] '+json.dumps(report), flush=True)
        return report

    @torch.no_grad()
    def fit_training_probability_calibration(self, model):
        """Fit a frozen monotone ensemble calibrator with year-blocked OOF.

        Only training years are read here.  OOF predictions select how strongly
        to shrink the fitted mapping back toward the raw ensemble, while the
        untouched validation years retain final publication authority.
        """
        dataset = self.trainer.dataset
        if dataset is None or dataset is self.dataset:
            raise ValueError('Probability calibration requires the training dataset')
        if getattr(dataset, 'evaluation_split', 'train') != 'train':
            raise ValueError('Probability calibration must never use validation/test data')
        requested = int(getattr(
            self.config, 'risk_statistical_calibration_samples', 240))
        count = len(dataset) if requested <= 0 else min(requested, len(dataset))
        if count < 12:
            raise ValueError('Probability calibration requires at least 12 training samples')
        indices = np.unique(np.linspace(0, len(dataset)-1, count, dtype=int))
        raw_all, event_all, valid_all, years = [], [], [], []
        climate = np.asarray(
            CLIMATOLOGICAL_EXCEEDANCE_PROBABILITIES,
            dtype=np.float32).reshape(1, len(RISK_QUANTILES), 1, 1)
        device = next(model.parameters()).device
        for number, index in enumerate(indices, 1):
            sample = dataset[int(index)]
            truth = sample['raw_truth'][:, 0].numpy()
            members = sample['raw_ensemble'].numpy()
            context = sample['forecast_context'].unsqueeze(1).to(device)
            thresholds = select_thresholds(
                model.risk_thresholds, context)[:, 0].cpu().numpy()
            member_windows = np.stack([
                members[start:stop].sum(0) for start, stop in RISK_WINDOWS])
            truth_windows = np.stack([
                truth[start:stop].sum(0) for start, stop in RISK_WINDOWS])
            exceedance_count = (
                member_windows[:, :, None] >= thresholds[:, None]).sum(1)
            raw = ((exceedance_count + 2*climate)
                   / (member_windows.shape[1]+2)).astype(np.float32)
            event = truth_windows[:, None] >= thresholds
            lm = sample['land_mask'].float()
            land = F.interpolate(
                lm.reshape(1, 1, *lm.shape[-2:]), size=truth.shape[-2:],
                mode='nearest')[0, 0].numpy() > .5
            valid = (thresholds > .1) & land[None, None]
            raw_all.append(raw)
            event_all.append(event)
            valid_all.append(valid)
            years.append(int(str(sample['init_date'])[:4]))
            if number % 24 == 0 or number == len(indices):
                print('[Statistical probability calibration] '
                      f'{number}/{len(indices)} training initializations', flush=True)
        raw_all = np.stack(raw_all)
        event_all = np.stack(event_all)
        valid_all = np.stack(valid_all)
        years = np.asarray(years)
        unique_years = np.unique(years)
        if len(unique_years) < 3:
            raise ValueError('Year-blocked probability calibration needs >=3 training years')

        oof = np.empty_like(raw_all, dtype=np.float64)
        fold_parameters = []
        year_folds = np.array_split(unique_years, min(5, len(unique_years)))
        for held_years in year_folds:
            held = np.isin(years, held_years)
            train = ~held
            slope = np.ones((len(RISK_WINDOWS), len(RISK_QUANTILES)))
            intercept = np.zeros_like(slope)
            for window_index in range(len(RISK_WINDOWS)):
                for q_index in range(len(RISK_QUANTILES)):
                    slope[window_index, q_index], intercept[window_index, q_index] = (
                        _fit_positive_logistic(
                            raw_all[train, window_index, q_index],
                            event_all[train, window_index, q_index],
                            valid_all[train, window_index, q_index]))
            oof[held] = _apply_statistical_calibration(
                raw_all[held], slope, intercept)
            fold_parameters.append({
                'held_out_years': [int(year) for year in held_years],
                'samples': int(held.sum()),
                'slope': slope.tolist(),
                'intercept': intercept.tolist()})

        minimum_spread = float(getattr(
            self.config, 'risk_statistical_minimum_spread_ratio', .70))
        candidates = []
        for raw_blend in np.linspace(0, 1, 21):
            prediction = (1-raw_blend)*oof + raw_blend*raw_all
            brier, bss, spread = [], [], []
            for q_index in range(len(RISK_QUANTILES)):
                use = valid_all[:, :, q_index]
                p = prediction[:, :, q_index][use]
                r = raw_all[:, :, q_index][use]
                y = event_all[:, :, q_index][use]
                score = float(np.square(p-y).mean())
                climate_score = float(np.square(
                    climate[0, q_index, 0, 0]-y).mean())
                brier.append(score)
                bss.append(1-score/max(climate_score, 1e-12))
                spread.append(float(p.std()/max(r.std(), 1e-12)))
            candidates.append({
                'raw_blend': float(raw_blend), 'mean_brier': float(np.mean(brier)),
                'brier': brier, 'bss_climatology': bss,
                'spread_ratio': spread,
                'spread_eligible': min(spread) >= minimum_spread,
                'all_bss_positive': min(bss) > 0})
        eligible = [item for item in candidates
                    if item['spread_eligible'] and item['all_bss_positive']]
        if not eligible:
            eligible = [item for item in candidates if item['spread_eligible']]
        selected = min(eligible, key=lambda item: item['mean_brier'])

        slope = np.ones((len(RISK_WINDOWS), len(RISK_QUANTILES)))
        intercept = np.zeros_like(slope)
        for window_index in range(len(RISK_WINDOWS)):
            for q_index in range(len(RISK_QUANTILES)):
                slope[window_index, q_index], intercept[window_index, q_index] = (
                    _fit_positive_logistic(
                        raw_all[:, window_index, q_index],
                        event_all[:, window_index, q_index],
                        valid_all[:, window_index, q_index]))
        backbone = model.simple_unet
        backbone.risk_statistical_slope.copy_(torch.as_tensor(
            slope, device=backbone.risk_statistical_slope.device,
            dtype=backbone.risk_statistical_slope.dtype))
        backbone.risk_statistical_intercept.copy_(torch.as_tensor(
            intercept, device=backbone.risk_statistical_intercept.device,
            dtype=backbone.risk_statistical_intercept.dtype))
        backbone.risk_statistical_raw_blend.fill_(selected['raw_blend'])
        backbone.risk_statistical_calibration_fitted.fill_(True)
        backbone.risk_use_ensemble_fallback.fill_(False)
        report = {
            'training_samples': int(len(indices)),
            'training_years': [int(year) for year in unique_years],
            'cross_validation': 'five-fold blocked training years',
            'minimum_spread_ratio': minimum_spread,
            'selected_oof_metrics': selected,
            'final_slope': slope.tolist(),
            'final_intercept': intercept.tolist(),
            'fold_parameters': fold_parameters,
        }
        print('[Statistical probability calibration] '+json.dumps(report), flush=True)
        return report

    @torch.no_grad()
    def finalize_hybrid(self):
        """Finalize the amount model with a validated probability component.

        Legacy monotone calibrators remain independently composable because
        they consume no learned backbone features.  The v6 dynamical head does
        not have that property and is therefore never transplanted.  The v8
        statistical calibrator is fitted only after amount selection and never
        consumes validation observations.
        """
        if self.member_schema:
            # Members, amount and probabilities share one network. They must
            # be selected as one checkpoint, never spliced across steps.
            return
        if not (self.lead_adaptive_enabled and (
                getattr(self.config, 'risk_rank_preserving_calibration', False)
                or getattr(self.config, 'ordinal_distribution_enabled', False)
                or getattr(self.config,
                           'statistical_probability_calibration_enabled', False))):
            return
        amount_path = self.trainer.results_folder / 'best_amount.pt'
        amount_raw_path = self.trainer.results_folder / 'best_amount_raw.pt'
        probability_path = self.trainer.results_folder / 'best_probability.pt'
        if not amount_path.exists():
            raise FileNotFoundError('Final selection requires best_amount.pt')
        if (getattr(self.config, 'dynamical_distribution_enabled', False)
                and self.best_candidate_eligible):
            # The dynamical probability residual consumes shared decoder
            # features.  A head from another step cannot be transplanted onto
            # an amount checkpoint without changing its learned feature basis.
            print('[Final selection] retained eligible joint checkpoint; '
                  'dynamical risk heads are not independently transplanted',
                  flush=True)
            return
        if (not getattr(self.config, 'dynamical_distribution_enabled', False)
                and not getattr(
                    self.config, 'statistical_probability_calibration_enabled', False)
                and not probability_path.exists()):
            raise FileNotFoundError(
                'Legacy hybrid selection requires best_probability.pt')
        amount = torch.load(amount_path, map_location='cpu')
        probability = (torch.load(probability_path, map_location='cpu')
                       if probability_path.exists() else None)
        amount_source_kind = 'eligible_training_checkpoint'
        amount_source_score = self.best_amount_score
        amount_source_eligible = self.best_amount_eligible
        amount_repair_attempt = None
        amount_repair_applied = None
        model = self.trainer.model.module
        if (getattr(self.config, 'amount_bias_calibration_enabled', False)
                and amount_raw_path.exists()):
            raw_amount = torch.load(amount_raw_path, map_location='cpu')
            model.load_state_dict(raw_amount['model'], strict=True)
            amount_repair_attempt = self.fit_training_amount_bias(model)
            repaired_metrics = self.evaluate(model)
            (repaired_score, repaired_reasons,
             _, _) = adaptive_branch_scores(
                 repaired_metrics, self.baseline,
                 float(getattr(self.config, 'risk_minimum_spread_ratio', .65)))
            repaired_selection = {
                'kind': 'training_bias_repaired_amount_branch',
                'learned_improvement': not repaired_reasons,
                'score': repaired_score,
                'strict_rejection_reasons': repaired_reasons,
                'candidate_guard_reasons': repaired_reasons,
                'candidate_eligible': not repaired_reasons,
                'validation_indices': self.indices,
                'metrics': repaired_metrics,
                'baseline': self.baseline,
                'raw_amount_source_step': int(raw_amount['step']),
                'raw_amount_source_score': float(self.best_amount_raw_score),
                'training_bias_calibration': amount_repair_attempt,
            }
            repaired = dict(raw_amount)
            repaired['model'] = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()}
            repaired['selection'] = repaired_selection
            if hasattr(model, 'architecture_metadata'):
                repaired['architecture'] = model.architecture_metadata()
            torch.save(repaired, self.trainer.results_folder /
                       'best_amount_repaired.pt')
            if (not repaired_reasons
                    and (not amount_source_eligible
                         or repaired_score > amount_source_score + 1e-5)):
                amount = repaired
                amount_source_kind = 'training_bias_repaired_checkpoint'
                amount_source_score = repaired_score
                amount_source_eligible = True
                amount_repair_applied = amount_repair_attempt
        state = dict(amount['model'])
        if getattr(self.config, 'statistical_probability_calibration_enabled', False):
            model.load_state_dict(state, strict=True)
            calibration = self.fit_training_probability_calibration(model)
            calibrated_metrics = self.evaluate(model)
            (_, _, probability_score,
                 probability_reasons) = adaptive_branch_scores(
                calibrated_metrics, self.baseline,
                float(getattr(self.config, 'risk_minimum_spread_ratio', .65)))
            calibrated_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()}
            if probability_reasons:
                model.simple_unet.risk_use_ensemble_fallback.fill_(True)
                metrics = self.evaluate(model)
                probability_source_kind = 'raw_ensemble_probability_fallback'
                probability_source_eligible = False
            else:
                metrics = calibrated_metrics
                probability_source_kind = (
                    'training_only_year_blocked_monotone_logistic')
                probability_source_eligible = True
            minimum_spread = float(getattr(
                self.config, 'risk_minimum_spread_ratio', .65))
            score, reasons = candidate_score(
                metrics, self.baseline, minimum_spread)
            self.current_guard_reasons = list(reasons)
            state = {key: value.detach().cpu().clone()
                     for key, value in model.state_dict().items()}
            selection = {
                'kind': 'hybrid_statistical_probability_selection',
                'learned_improvement': not reasons and score > 1e-5,
                'score': score,
                'strict_rejection_reasons': reasons,
                'candidate_guard_reasons': reasons,
                'candidate_eligible': not reasons,
                'validation_indices': self.indices,
                'metrics': metrics,
                'baseline': self.baseline,
                'amount_source_step': int(amount['step']),
                'amount_source_kind': amount_source_kind,
                'amount_branch_score': float(amount_source_score),
                'amount_source_eligible': amount_source_eligible,
                'amount_training_bias_calibration_attempt': amount_repair_attempt,
                'amount_training_bias_calibration_applied': amount_repair_applied,
                'probability_source_kind': probability_source_kind,
                'probability_source_eligible': probability_source_eligible,
                'calibrated_probability_branch_score': float(probability_score),
                'calibrated_probability_rejection_reasons': probability_reasons,
                'training_probability_calibration': calibration,
                'unpublished_calibrated_state_available': bool(
                    probability_reasons),
            }
            payload = dict(amount)
            payload['model'] = state
            payload['step'] = int(amount['step'])
            payload['selection'] = selection
            payload['architecture'] = model.architecture_metadata()
            torch.save(payload, self.trainer.results_folder / 'best_candidate.pt')
            torch.save(payload, self.trainer.results_folder / 'best_hybrid.pt')
            if probability_reasons:
                rejected = dict(payload)
                rejected['model'] = calibrated_state
                rejected['selection'] = dict(selection)
                rejected['selection']['kind'] = 'rejected_statistical_calibration'
                rejected['selection']['metrics'] = calibrated_metrics
                rejected['selection']['strict_rejection_reasons'] = probability_reasons
                rejected['selection']['candidate_guard_reasons'] = probability_reasons
                rejected['selection']['candidate_eligible'] = False
                rejected['selection']['probability_source_kind'] = (
                    'rejected_training_only_year_blocked_monotone_logistic')
                torch.save(rejected, self.trainer.results_folder /
                           'rejected_statistical_calibration.pt')
            self.best_candidate_score = score
            self.best_candidate_eligible = not reasons
            report_path = self.trainer.results_folder / 'validation_selection.json'
            if report_path.exists():
                report = json.loads(report_path.read_text(encoding='utf-8'))
                report['hybrid_selection'] = selection
                report['best_candidate_score'] = score
                report['best_candidate_eligible'] = not reasons
                report_path.write_text(
                    json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            print('[Statistical hybrid selection] '
                  + json.dumps(selection), flush=True)
            return
        if getattr(self.config, 'dynamical_distribution_enabled', False):
            model.load_state_dict(state, strict=True)
            model.simple_unet.risk_use_ensemble_fallback.fill_(True)
            state = {key: value.detach().cpu().clone()
                     for key, value in model.state_dict().items()}
            metrics = self.evaluate(model)
            minimum_spread = float(getattr(
                self.config, 'risk_minimum_spread_ratio', .65))
            score, reasons = candidate_score(
                metrics, self.baseline, minimum_spread)
            self.current_guard_reasons = list(reasons)
            selection = {
                'kind': 'safe_amount_plus_ensemble_probability_fallback',
                'learned_improvement': not reasons and score > 1e-5,
                'score': score,
                'strict_rejection_reasons': reasons,
                'candidate_guard_reasons': reasons,
                'candidate_eligible': not reasons,
                'validation_indices': self.indices,
                'metrics': metrics,
                'baseline': self.baseline,
                'amount_source_step': int(amount['step']),
                'amount_source_kind': amount_source_kind,
                'amount_branch_score': float(amount_source_score),
                'amount_source_eligible': amount_source_eligible,
                'amount_training_bias_calibration_attempt': amount_repair_attempt,
                'amount_training_bias_calibration_applied': amount_repair_applied,
                'probability_source_kind': 'raw_ensemble_category_prior',
                'probability_source_step': None,
                'probability_source_eligible': False,
                'fallback_reason': (
                    'No jointly eligible dynamical-distribution checkpoint; '
                    'cross-checkpoint feature-head transplantation is invalid'),
            }
            payload = dict(amount)
            payload['model'] = state
            payload['step'] = int(amount['step'])
            payload['selection'] = selection
            payload['architecture'] = model.architecture_metadata()
            torch.save(payload, self.trainer.results_folder / 'best_candidate.pt')
            torch.save(payload, self.trainer.results_folder / 'best_hybrid.pt')
            self.best_candidate_score = score
            self.best_candidate_eligible = not reasons
            report_path = self.trainer.results_folder / 'validation_selection.json'
            if report_path.exists():
                report = json.loads(report_path.read_text(encoding='utf-8'))
                report['hybrid_selection'] = selection
                report['best_candidate_score'] = score
                report['best_candidate_eligible'] = not reasons
                report_path.write_text(
                    json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            print('[Final fallback] '+json.dumps(selection), flush=True)
            return
        probability_keys = [key for key in state if (
            'simple_unet.risk_calibration_' in key
            or 'simple_unet.window_probability_rank_head.' in key
            or 'simple_unet.window_distribution_head.' in key)]
        if not probability_keys:
            raise ValueError('No independent risk-calibration parameters found')
        for key in probability_keys:
            state[key] = probability['model'][key]
        model.load_state_dict(state, strict=True)
        metrics = self.evaluate(model)
        minimum_spread = float(getattr(
            self.config, 'risk_minimum_spread_ratio', .65))
        score, reasons = candidate_score(
            metrics, self.baseline, minimum_spread)
        self.current_guard_reasons = list(reasons)
        selection = {
            'kind': 'hybrid_branch_selection',
            'learned_improvement': not reasons and score > 1e-5,
            'score': score,
            'strict_rejection_reasons': reasons,
            'candidate_guard_reasons': reasons,
            'candidate_eligible': not reasons,
            'validation_indices': self.indices,
            'metrics': metrics,
            'baseline': self.baseline,
            'amount_source_step': int(amount['step']),
            'amount_source_kind': amount_source_kind,
            'amount_branch_score': float(amount_source_score),
            'amount_source_eligible': amount_source_eligible,
            'amount_training_bias_calibration_attempt': amount_repair_attempt,
            'amount_training_bias_calibration_applied': amount_repair_applied,
            'probability_source_step': int(probability['step']),
            'probability_branch_score': float(self.best_probability_score),
            'probability_source_eligible': self.best_probability_eligible,
            'probability_parameter_keys': probability_keys,
        }
        if getattr(self.config, 'risk_window_specific_calibration', False):
            core = model.simple_unet
            window_gate_logit = (
                core.risk_calibration_gate_logit.detach()
                + core.risk_calibration_gate_window_delta.detach())
            window_shift_logit = (
                core.risk_calibration_shift.detach()
                + core.risk_calibration_shift_window_delta.detach())
            window_gap_logits = (
                core.risk_calibration_gap_logits.detach()
                + core.risk_calibration_gap_window_delta.detach())
            effective_gate = (
                self.config.risk_minimum_gate
                + (1-self.config.risk_minimum_gate)*window_gate_logit.sigmoid())
            ordered_gaps = 0.75*window_gap_logits.sigmoid()
            selection['probability_calibration_parameters'] = {
                'windows': [f'{start+1}-{stop}' for start, stop in RISK_WINDOWS],
                'effective_gate': effective_gate.cpu().tolist(),
                'bounded_shift': (1.5*torch.tanh(window_shift_logit)).cpu().tolist(),
                'ordered_logit_gaps': ordered_gaps.cpu().tolist(),
                'window_shrinkage_weight': float(
                    self.config.risk_calibration_window_shrinkage_weight),
            }
        if getattr(self.config, 'risk_rank_residual_enabled', False):
            rank_residual_live = getattr(
                model.simple_unet, 'window_probability_rank_residual_live', None)
            selection['probability_rank_residual'] = {
                'enabled': True,
                'max_abs_logit': float(
                    self.config.risk_rank_residual_max),
                'initialized_at_zero': True,
                'validation_abs_mean': (
                    float(rank_residual_live.detach().abs().mean().cpu())
                    if rank_residual_live is not None else None),
                'validation_abs_max': (
                    float(rank_residual_live.detach().abs().max().cpu())
                    if rank_residual_live is not None else None),
            }
        payload = dict(amount)
        payload['model'] = state
        payload['step'] = int(amount['step'])
        payload['selection'] = selection
        torch.save(payload, self.trainer.results_folder / 'best_candidate.pt')
        torch.save(payload, self.trainer.results_folder / 'best_hybrid.pt')
        self.best_candidate_score = score
        self.best_candidate_eligible = not reasons
        report_path = self.trainer.results_folder / 'validation_selection.json'
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding='utf-8'))
            report['hybrid_selection'] = selection
            report['best_candidate_score'] = score
            report['best_candidate_eligible'] = not reasons
            report_path.write_text(
                json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print('[Hybrid selection] '+json.dumps(selection), flush=True)

    def check(self, step):
        metrics = self.evaluate(self.trainer.model.module)
        diagnostic = {
            'step': int(step),
            'available_metric_groups': list(metrics.keys()),
            'amount_windows': {},
            'probability': {},
        }
        for key in (f'{label.lower().replace("-", "_")}_amount'
                    for label in RISK_WINDOW_LABELS):
            if key not in metrics or key not in self.baseline:
                continue
            current, baseline = metrics[key], self.baseline[key]
            diagnostic['amount_windows'][key] = {
                'MAE_skill_pct': 100*(1-current['MAE']/max(baseline['MAE'], 1e-8)),
                'RMSE_skill_pct': 100*(1-current['RMSE']/max(baseline['RMSE'], 1e-8)),
                'CSI5_delta': current['CSI@5.0']-baseline['CSI@5.0'],
                'FSS3_delta': current['FSS@3']-baseline['FSS@3'],
                'bias_delta_mm': current['bias']-baseline['bias'],
            }
        current_p = metrics.get('d15_42_probability', {})
        baseline_p = self.baseline.get('d15_42_probability', {})
        if current_p and baseline_p:
            for quantile in RISK_QUANTILES:
                q = f'P{round(100*quantile)}'
                if f'BSS_nominal_climatology@{q}' not in current_p:
                    continue
                diagnostic['probability'][q] = {
                    'BSS_nominal_climatology': current_p.get(
                        f'BSS_nominal_climatology@{q}'),
                    'Brier_skill_vs_ensemble': 1-current_p.get(f'Brier@{q}', 0)
                        / max(baseline_p.get(f'Brier@{q}', 0), 1e-8),
                    'AUC_delta_vs_ensemble': current_p.get(f'ROC_AUC@{q}', 0)
                        - baseline_p.get(f'ROC_AUC@{q}', 0),
                    'resolution': current_p.get(f'BrierResolution@{q}'),
                    'reliability_MAE': current_p.get(f'ReliabilityMAE@{q}'),
                    'spread_ratio_vs_ensemble': current_p.get(f'ProbabilityStd@{q}', 0)
                        / max(baseline_p.get(f'ProbabilityStd@{q}', 0), 1e-8),
                }
        print('[Validation module effects] '+json.dumps(
            diagnostic, sort_keys=True), flush=True)
        minimum_spread = float(getattr(
            self.config, 'risk_minimum_spread_ratio', .65))
        score, reasons = candidate_score(
            metrics, self.baseline, minimum_spread)
        guard_reasons = []
        if getattr(self, 'lead_adaptive_enabled', False):
            # The adaptive score already applies segment-specific guards. Do
            # not feed probability metrics through the legacy daily-rain guard.
            guard_reasons = list(reasons)
        elif getattr(self.config, 'candidate_guard_enabled', False):
            for band in metrics:
                current, base = metrics[band], self.baseline[band]
                if abs(current['bias']) > abs(base['bias']) + self.config.candidate_bias_tolerance_mm:
                    guard_reasons.append(f"{band}/bias")
                for error in ('MAE', 'RMSE'):
                    if current[error] > base[error] * (1+self.config.candidate_error_relative_tolerance):
                        guard_reasons.append(f"{band}/{error}")
                for threshold in ('0.1', '5.0'):
                    if (base['POD@'+threshold] is not None and
                        (current['POD@'+threshold] is None or current['POD@'+threshold] < base['POD@'+threshold] - self.config.candidate_pod_tolerance)):
                        guard_reasons.append(f"{band}/POD@{threshold}")
                    if current['CSI@'+threshold] < base['CSI@'+threshold] - self.config.candidate_csi_tolerance:
                        guard_reasons.append(f"{band}/CSI@{threshold}")
                for skill_name in ('ACC', 'FSS@3', 'FSS@9'):
                    if current[skill_name] < base[skill_name] - self.config.candidate_skill_tolerance:
                        guard_reasons.append(f"{band}/{skill_name}")
        eligible = not guard_reasons
        self.current_guard_reasons = guard_reasons
        amount_score = probability_score = None
        amount_reasons = probability_reasons = []
        amount_selected = probability_selected = False
        if getattr(self, 'lead_adaptive_enabled', False):
            minimum_spread = float(getattr(
                self.config, 'risk_minimum_spread_ratio', .65))
            (amount_score, amount_reasons,
             probability_score, probability_reasons) = adaptive_branch_scores(
                metrics, self.baseline, minimum_spread)
            amount_raw_selected = (
                self.best_amount_raw_score is None
                or amount_score > self.best_amount_raw_score + 1e-5)
            if amount_raw_selected:
                self.best_amount_raw_score = amount_score
                self.best_amount_raw_step = step
                self.save(step, not amount_reasons, metrics,
                          kind='best_amount_raw_branch', score=amount_score,
                          reasons=amount_reasons,
                          filename='best_amount_raw.pt')
            amount_eligible = not amount_reasons
            amount_selected = (
                (amount_eligible and not self.best_amount_eligible)
                or (amount_eligible == self.best_amount_eligible
                    and (self.best_amount_score is None
                         or amount_score > self.best_amount_score + 1e-5)))
            if amount_selected:
                self.best_amount_score = amount_score
                self.best_amount_step = step
                self.best_amount_eligible = amount_eligible
                self.save(step, amount_eligible, metrics,
                          kind='best_amount_branch', score=amount_score,
                          reasons=amount_reasons, filename='best_amount.pt')
            probability_eligible = not probability_reasons
            probability_selected = (
                (probability_eligible and not self.best_probability_eligible)
                or (probability_eligible == self.best_probability_eligible
                    and (self.best_probability_score is None
                         or probability_score > self.best_probability_score + 1e-5)))
            if probability_selected:
                self.best_probability_score = probability_score
                self.best_probability_step = step
                self.best_probability_eligible = probability_eligible
                self.save(step, probability_eligible, metrics,
                          kind='best_probability_branch', score=probability_score,
                          reasons=probability_reasons,
                          filename='best_probability.pt')
        # Save actual weights BEFORE any strict selection or final restoration.
        strict_passed = not reasons and score > 1e-5
        self.save(step, strict_passed, metrics, kind='last_trained', score=score,
                  reasons=reasons, filename='last_trained.pt')
        had_eligible = getattr(self, 'best_candidate_eligible', False)
        candidate_selected = ((eligible and not had_eligible) or
                              (eligible == had_eligible and
                               (self.best_candidate_score is None or score > self.best_candidate_score + 1e-5)))
        if candidate_selected:
            self.best_candidate_score = score
            self.best_candidate_eligible = eligible
            self.save(step, strict_passed, metrics, kind='research_candidate', score=score,
                      reasons=reasons, filename='best_candidate.pt')
        promoted = not reasons and score > self.best_score + 1e-5
        if promoted:
            self.best_score = score
            self.save(step, True, metrics, kind='strict_passed', score=score)
        record = {'step': step, 'score': score, 'promoted': promoted,
                  'candidate_selected': candidate_selected, 'candidate_eligible': eligible,
                  'amount_branch_score': amount_score,
                  'amount_raw_branch_selected': (
                      amount_raw_selected
                      if getattr(self, 'lead_adaptive_enabled', False) else False),
                  'probability_branch_score': probability_score,
                  'amount_branch_selected': amount_selected,
                  'probability_branch_selected': probability_selected,
                  'guard_reasons': guard_reasons, 'reasons': reasons, 'metrics': metrics,
                  'rainfall_stages_by_init': getattr(self, 'current_diagnostics', []),
                  'decoder_components_by_init': getattr(self, 'current_decoder_diagnostics', [])}
        self.history.append(record)
        with (self.trainer.results_folder/'validation_selection.json').open('w', encoding='utf-8') as f:
            json.dump({'input_channels': getattr(self.config, 'model_input_channels', 10),
                       'weekly_allocation_enabled': getattr(self.config, 'weekly_allocation_enabled', False),
                       'lead_adaptive_enabled': getattr(
                           self, 'lead_adaptive_enabled', False),
                       'risk_windows': [list(window) for window in RISK_WINDOWS],
                       'risk_quantiles': list(RISK_QUANTILES),
                       'validation_samples': getattr(
                           self.config, 'validation_samples', None),
                       'risk_rank_preserving_calibration': getattr(
                           self.config, 'risk_rank_preserving_calibration', False),
                       'probability_schema': getattr(
                           self.config, 'probability_schema', None),
                       'risk_window_specific_calibration': getattr(
                           self.config, 'risk_window_specific_calibration', False),
                       'risk_calibration_window_shrinkage_weight': getattr(
                           self.config,
                           'risk_calibration_window_shrinkage_weight', 0.0),
                       'subseasonal_wet_fraction_loss_weight': getattr(
                           self.config, 'subseasonal_wet_fraction_loss_weight', 0.0),
                       'subseasonal_wet_amount_loss_weight': getattr(
                           self.config, 'subseasonal_wet_amount_loss_weight', 0.0),
                       'subseasonal_strong_amount_loss_weight': getattr(
                           self.config, 'subseasonal_strong_amount_loss_weight', 0.0),
                       'subseasonal_fss_loss_weight': getattr(
                           self.config, 'subseasonal_fss_loss_weight', 0.0),
                       'wet_coverage_error_tolerance_fraction': 0.02,
                       'ordinal_distribution_enabled': getattr(
                           self.config, 'ordinal_distribution_enabled', False),
                       'dynamical_distribution_enabled': getattr(
                           self.config, 'dynamical_distribution_enabled', False),
                       'risk_rank_loss_weight': getattr(
                           self.config, 'risk_rank_loss_weight', None),
                       'risk_quantile_loss_weights': list(getattr(
                           self.config, 'risk_quantile_loss_weights', (1,)*len(RISK_QUANTILES))),
                       'risk_backbone_gradient_scale': getattr(
                           self.config, 'risk_backbone_gradient_scale', None),
                       'daily_auxiliary_loss_weight': getattr(
                           self.config, 'daily_auxiliary_loss_weight', None),
                       'subseasonal_amount_loss_weight': getattr(
                           self.config, 'subseasonal_amount_loss_weight', None),
                       'subseasonal_bias_loss_weight': getattr(
                           self.config, 'subseasonal_bias_loss_weight', 0.0),
                       'subseasonal_bias_loss_scale_mm': getattr(
                           self.config, 'subseasonal_bias_loss_scale_mm', None),
                       'subseasonal_local_regret_weight': getattr(
                           self.config, 'subseasonal_local_regret_weight', 0.0),
                       'subseasonal_local_regret_margin_mm_day': getattr(
                           self.config, 'subseasonal_local_regret_margin_mm_day', .25),
                       'subseasonal_occurrence_loss_weight': getattr(
                           self.config, 'subseasonal_occurrence_loss_weight', 0.0),
                       'subseasonal_probability_loss_weight': getattr(
                           self.config, 'subseasonal_probability_loss_weight', None),
                       'subseasonal_intensity_loss_weight': getattr(
                           self.config, 'subseasonal_intensity_loss_weight', None),
                       'risk_log_loss_weight': getattr(
                           self.config, 'risk_log_loss_weight', None),
                       'risk_bss_loss_weight': getattr(
                           self.config, 'risk_bss_loss_weight', 0.0),
                       'risk_bss_loss_definition':
                           'P80_per_window_climatology_0.20_clipped_at_minus_1',
                       'risk_minimum_gate': getattr(
                           self.config, 'risk_minimum_gate', None),
                       'risk_spatial_residual_max': getattr(
                           self.config, 'risk_spatial_residual_max', None),
                       'risk_spread_loss_weight': getattr(
                           self.config, 'risk_spread_loss_weight', 0.0),
                       'risk_minimum_spread_ratio': getattr(
                           self.config, 'risk_minimum_spread_ratio', None),
                       'risk_spread_skill_temperature': getattr(
                           self.config, 'risk_spread_skill_temperature', None),
                       'risk_kernel_dressing': getattr(
                           self.config, 'risk_kernel_dressing', False),
                       'risk_kernel_bandwidth_fraction': getattr(
                           self.config, 'risk_kernel_bandwidth_fraction', None),
                       'risk_kernel_min_bandwidth_mm': getattr(
                           self.config, 'risk_kernel_min_bandwidth_mm', None),
                       'risk_multiclass_log_loss_weight': getattr(
                           self.config, 'risk_multiclass_log_loss_weight', None),
                       'conditional_amount_observation_weight': getattr(
                           self.config, 'conditional_amount_observation_weight', None),
                       'amount_bias_calibration_enabled': getattr(
                           self.config, 'amount_bias_calibration_enabled', False),
                       'amount_bias_calibration_samples': getattr(
                           self.config, 'amount_bias_calibration_samples', None),
                       'amount_bias_calibration_max_abs_mm': getattr(
                           self.config, 'amount_bias_calibration_max_abs_mm', None),
                       'weekly_conditioning_enabled': getattr(self.config, 'weekly_conditioning_enabled', False),
                       'allocation_reweighting_enabled': getattr(
                           self.config, 'allocation_reweighting_enabled', False),
                       'allocation_support_preserving_enabled': getattr(
                           self.config, 'allocation_support_preserving_enabled', False),
                       'event_conditioned_allocation_enabled': getattr(
                           self.config, 'event_conditioned_allocation_enabled', False),
                       'occurrence_log_weight_scale': getattr(
                           self.config, 'occurrence_log_weight_scale', None),
                       'heavy_log_weight_scale': getattr(
                           self.config, 'heavy_log_weight_scale', None),
                       'event_birth_score_max_mm': getattr(
                           self.config, 'event_birth_score_max_mm', None),
                       'hurdle_tail_allocation_enabled': getattr(
                           self.config, 'hurdle_tail_allocation_enabled', False),
                       'support_shrink_max_mm': getattr(
                           self.config, 'support_shrink_max_mm', None),
                       'tail_concentration_scale': getattr(
                           self.config, 'tail_concentration_scale', None),
                       'support_fraction_loss_weight': getattr(
                           self.config, 'support_fraction_loss_weight', 0.0),
                       'daily_tail_mass_loss_weight': getattr(
                           self.config, 'daily_tail_mass_loss_weight', 0.0),
                       'weekly_bias_anchor_enabled': getattr(
                           self.config, 'weekly_bias_anchor_enabled', False),
                       'regional_mean_change_limit_mm': getattr(
                           self.config, 'regional_mean_change_limit_mm', None),
                       'allocation_stability_loss_weight': getattr(
                           self.config, 'allocation_stability_loss_weight', 0.0),
                       'weekly_objective_enabled': getattr(self.config, 'weekly_objective_enabled', False),
                       'temporal_enabled': getattr(self.config, 'temporal_enabled', False),
                       'dual_decoder': getattr(self.config, 'dual_decoder', False),
                       'weekly_enabled': getattr(self.config, 'weekly_enabled', False),
                       'physical_event_objective': getattr(self.config, 'physical_event_objective', 'tp'),
                       'weekly_loss_weight': getattr(self.config, 'weekly_loss_weight', 0.0),
                       'weekly_csi5_loss_weight': getattr(
                           self.config, 'weekly_csi5_loss_weight', 0.0),
                       'weekly_fss_loss_weight': getattr(
                           self.config, 'weekly_fss_loss_weight', 0.0),
                       'weekly_tail_loss_weight': getattr(
                           self.config, 'weekly_tail_loss_weight', 0.0),
                       'event_loss_weight': getattr(self.config, 'event_loss_weight', 0.0),
                       'circulation_residual_max': getattr(
                           self.config, 'circulation_residual_max', None),
                       'decomposition_loss_weight': getattr(
                           self.config, 'decomposition_loss_weight', None),
                       'confidence_gate_enabled': getattr(
                           self.config, 'confidence_gate_enabled', False),
                       'confidence_gate_min': getattr(self.config, 'confidence_gate_min', None),
                       'confidence_loss_weight': getattr(
                           self.config, 'confidence_loss_weight', None),
                       'confidence_oracle_temperature': getattr(
                           self.config, 'confidence_oracle_temperature', None),
                       'confidence_oracle_margin': getattr(
                           self.config, 'confidence_oracle_margin', None),
                       'occurrence_residual_gate_enabled': getattr(
                           self.config, 'occurrence_residual_gate_enabled', False),
                       'occurrence_gate_power': getattr(
                           self.config, 'occurrence_gate_power', None),
                       'occurrence_loss_weight': getattr(
                           self.config, 'occurrence_loss_weight', None),
                       'dry_amount_loss_weight': getattr(
                           self.config, 'dry_amount_loss_weight', None),
                       'wet_intensity_loss_weight': getattr(
                           self.config, 'wet_intensity_loss_weight', None),
                       'heavy_wet_multiplier': getattr(
                           self.config, 'heavy_wet_multiplier', None),
                       'false_alarm_weight': getattr(self.config, 'false_alarm_weight', None),
                       'member_set_attention_enabled': getattr(
                           self.config, 'member_set_attention_enabled', False),
                       'member_attention_heads': getattr(
                           self.config, 'member_attention_heads', None),
                       'baseline_regret_loss_weight': getattr(
                           self.config, 'baseline_regret_loss_weight', None),
                       'baseline_regret_margin': getattr(
                           self.config, 'baseline_regret_margin', None),
                       'baseline_regret_temperature': getattr(
                           self.config, 'baseline_regret_temperature', None),
                       'baseline': self.baseline, 'history': self.history, 'best_score': self.best_score,
                       'best_candidate_score': self.best_candidate_score,
                       'best_candidate_eligible': getattr(self, 'best_candidate_eligible', False),
                       'best_amount_score': getattr(self, 'best_amount_score', None),
                       'best_amount_step': getattr(self, 'best_amount_step', None),
                       'best_amount_raw_score': getattr(
                           self, 'best_amount_raw_score', None),
                       'best_amount_raw_step': getattr(
                           self, 'best_amount_raw_step', None),
                       'best_amount_eligible': getattr(self, 'best_amount_eligible', False),
                       'best_probability_score': getattr(self, 'best_probability_score', None),
                       'best_probability_step': getattr(self, 'best_probability_step', None),
                       'best_probability_eligible': getattr(
                           self, 'best_probability_eligible', False),
                       'candidate_policy': {'bias_tolerance_mm': getattr(self.config, 'candidate_bias_tolerance_mm', None),
                                            'pod_tolerance': getattr(self.config, 'candidate_pod_tolerance', None),
                                            'csi_tolerance': getattr(self.config, 'candidate_csi_tolerance', None),
                                            'skill_tolerance': getattr(self.config, 'candidate_skill_tolerance', None),
                                            'error_relative_tolerance': getattr(
                                                self.config, 'candidate_error_relative_tolerance', None),
                                            'wet_coverage_error_tolerance_fraction': 0.02},
                       'note': 'Fixed validation subset only; test generalization not guaranteed.'}, f, indent=2, allow_nan=False)
        print('[Validation] '+json.dumps(record), flush=True)
