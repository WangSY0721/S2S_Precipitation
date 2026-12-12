"""Dependency-light regression test for balanced daily/weekly selection."""
import ast
from pathlib import Path
import config_server as project_config


class _Array(list):
    pass


class _NP:
    """Tiny subset used by the extracted scoring function; keeps this check dependency-free."""
    @staticmethod
    def mean(values):
        values = list(values)
        return sum(values) / len(values)

    @staticmethod
    def average(values, weights=None):
        values = list(values)
        if weights is None:
            return _NP.mean(values)
        weights = list(weights)
        if len(values) != len(weights) or not weights or sum(weights) <= 0:
            raise ValueError('Weighted mean needs matching positive weights')
        return sum(value*weight for value, weight in zip(values, weights)) / sum(weights)

    @staticmethod
    def asarray(values):
        return _Array(values)

    @staticmethod
    def dot(left, right):
        return sum(a*b for a, b in zip(left, right))


def main():
    source = Path(__file__).parent / 'modules' / 'validation_selection.py'
    source_text = source.read_text(encoding='utf-8')
    tree = ast.parse(source_text)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'candidate_score')
    adaptive_function = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == 'adaptive_candidate_score')
    branch_function = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == 'adaptive_branch_scores')
    wet_fraction_function = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == 'wet_fraction_error')
    weekly_brier_function = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == 'weekly_primary_brier_skill')
    risk_source = (Path(__file__).parent / 'modules' / 'lead_adaptive.py').read_text(encoding='utf-8')
    risk_tree = ast.parse(risk_source)
    quantile_assignment = next(node for node in risk_tree.body
                               if isinstance(node, ast.Assign)
                               and any(isinstance(target, ast.Name) and target.id == 'RISK_QUANTILES'
                                       for target in node.targets))
    RISK_QUANTILES = ast.literal_eval(quantile_assignment.value)
    window_assignment = next(node for node in risk_tree.body
                             if isinstance(node, ast.Assign)
                             and any(isinstance(target, ast.Name) and target.id == 'RISK_WINDOW_LABELS'
                                     for target in node.targets))
    RISK_WINDOW_LABELS = ast.literal_eval(window_assignment.value)
    labels = [f'P{round(100 * q)}' for q in RISK_QUANTILES]
    scope = {'np': _NP, 'project_config': project_config,
             'RISK_QUANTILES': RISK_QUANTILES,
             'RISK_WINDOW_LABELS': RISK_WINDOW_LABELS}
    exec(compile(ast.Module(
        body=[wet_fraction_function, weekly_brier_function, function, adaptive_function,
              branch_function], type_ignores=[]),
                 str(source), 'exec'), scope)
    score = scope['candidate_score']
    row = dict(MAE=2., RMSE=5., bias=0., ACC=.4,
               **{'CSI@0.1': .5, 'CSI@5.0': .3, 'FSS@3': .6, 'FSS@9': .8})
    baseline = {k: dict(row) for k in ('day1_13', 'day14_46', 'all', 'week15_42')}
    candidate = {k: dict(v) for k, v in baseline.items()}
    candidate['day14_46']['MAE'] = 1.
    daily_score = score(candidate, baseline)[0]
    assert daily_score > 0., 'Daily improvement must contribute to balanced selection'

    candidate = {k: dict(v) for k, v in baseline.items()}
    candidate['week15_42']['MAE'] = 1.8
    weekly_score = score(candidate, baseline)[0]
    assert weekly_score > 0., 'Subseasonal improvement must contribute to balanced selection'

    balanced = {k: dict(v, MAE=1.9) for k, v in baseline.items()}
    polarized = {k: dict(v, MAE=1.5) for k, v in baseline.items()}
    polarized['day1_13']['MAE'] = 2.5
    assert score(polarized, baseline)[0] < score(balanced, baseline)[0], (
        'A large gain in several bands must not hide serious degradation in one band')

    candidate = {k: dict(v) for k, v in baseline.items()}
    candidate['day1_13']['CSI@5.0'] = .2
    assert any('day1_13/CSI@5.0' in r for r in score(candidate, baseline)[1])
    candidate['week15_42']['CSI@5.0'] = .2
    assert any('week15_42/CSI@5.0' in r for r in score(candidate, baseline)[1])

    amount = {'MAE': 2., 'RMSE': 4., 'bias': 0., 'ACC': .50,
              'wet_fraction': .90,
              'CSI@0.1': .70, 'CSI@5.0': .45, 'FSS@3': .85, 'FSS@9': .93}
    probability = {}
    for label in labels:
        brier = .09 if label == 'P90' else .22
        probability.update({f'Brier@{label}': brier,
                            f'BSS_nominal_climatology@{label}': .01,
                            f'BSS_sample_climatology@{label}': .01,
                            f'ROC_AUC@{label}': .55})
    adaptive_baseline = {
        **{f'{label.lower().replace("-", "_")}_amount': dict(amount)
           for label in RISK_WINDOW_LABELS},
        'd15_42_probability': probability}
    adaptive_candidate = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in adaptive_baseline.items()}
    for label in labels:
        adaptive_candidate['d15_42_probability'].update({
            f'Brier@{label}': .085 if label == 'P90' else .21,
            f'BSS_nominal_climatology@{label}': .02,
            f'BSS_sample_climatology@{label}': .02,
            f'ROC_AUC@{label}': .57 if label == 'P90' else .58,
            f'ProbabilityStd@{label}': .04})
        adaptive_baseline['d15_42_probability'][f'ProbabilityStd@{label}'] = .10
    for window_label in RISK_WINDOW_LABELS[:4]:
        window_key = f'{window_label.lower().replace("-", "_")}_probability'
        adaptive_baseline[window_key] = {'Brier@P90': .09, 'Brier@P95': .10}
        adaptive_candidate[window_key] = {'Brier@P90': .085, 'Brier@P95': .095}
    branch_scores = scope['adaptive_branch_scores']
    adaptive_score, adaptive_reasons = score(
        adaptive_candidate, adaptive_baseline, .30)
    assert adaptive_score > 0 and not any(
        'd15_42_probability' in reason for reason in adaptive_reasons), (
        'A calibrated and discriminating D15-46 probability improvement must be rewarded')
    # The member schema has no learned category head. A raw-only category
    # score must not silently enter or veto its probability selection.
    adaptive_baseline['d15_42_probability']['MulticlassLogScore'] = .50
    member_score, member_reasons = score(
        adaptive_candidate, adaptive_baseline, .30)
    assert member_score == adaptive_score
    assert not any('MulticlassLogScore' in reason for reason in member_reasons)
    adaptive_baseline['d15_42_probability'].pop('MulticlassLogScore')
    _, _, _, v4_spread_reasons = branch_scores(
        adaptive_candidate, adaptive_baseline, .30)
    _, _, _, strict_spread_reasons = branch_scores(
        adaptive_candidate, adaptive_baseline)
    assert not any('ProbabilityStd' in reason for reason in v4_spread_reasons)
    assert any('ProbabilityStd' in reason for reason in strict_spread_reasons), (
        'v4 uses a 30% spread floor while the statistical branch keeps its stricter default')

    collapsed = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in adaptive_baseline.items()}
    for label in labels:
        collapsed['d15_42_probability'].update({
            f'Brier@{label}': .085 if label == 'P90' else .21,
            f'BSS_nominal_climatology@{label}': .02,
            f'ROC_AUC@{label}': .50})
    assert any('lacks event discrimination' in reason
               for reason in score(collapsed, adaptive_baseline, .30)[1]), (
        'Climatology-like probabilities must not pass only through Brier score')
    degraded_primary = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in adaptive_baseline.items()}
    degraded_primary['d15_21_amount']['CSI@0.1'] = .65
    assert any('d15_21_amount/CSI@0.1' in reason
               for reason in score(degraded_primary, adaptive_baseline, .30)[1]), (
        'Probability improvement must not hide a large wet-area collapse')
    strong_baseline = {key: dict(value) for key, value in adaptive_baseline.items()}
    strong_candidate = {key: dict(value) for key, value in adaptive_candidate.items()}
    for band in (f'{label.lower().replace("-", "_")}_amount'
                 for label in RISK_WINDOW_LABELS):
        for metrics in (strong_baseline[band], strong_candidate[band]):
            metrics.update({'CSI@strong': .30, 'FSS_strong@3': .40,
                            'FSS_strong@9': .50})
    strong_candidate['d15_21_amount']['CSI@strong'] = .25
    assert any('d15_21_amount/CSI@strong' in reason
               for reason in score(strong_candidate, strong_baseline, .30)[1]), (
        'Strong-rain degradation must reject a checkpoint even if weak-rain metrics improve')
    no_climate_skill = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in adaptive_candidate.items()}
    no_climate_skill['d15_42_probability']['BSS_sample_climatology@P90'] = 0.
    assert any('BSS_sample_climatology@P90' in reason
               for reason in score(no_climate_skill, adaptive_baseline, .30)[1]), (
        'Risk probabilities must beat climatology as well as raw ensemble Brier')
    # The new primary objective permits a modest amount RMSE tradeoff, while
    # still rejecting a large one or a regression at the target P95 event.
    amount_tradeoff = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in adaptive_candidate.items()}
    amount_tradeoff['d15_21_amount']['RMSE'] = 4.2
    assert not any('d15_21_amount/RMSE' in reason
                   for reason in score(amount_tradeoff, adaptive_baseline, .30)[1])
    amount_tradeoff['d15_21_amount']['RMSE'] = 4.5
    assert any('d15_21_amount/RMSE' in reason
               for reason in score(amount_tradeoff, adaptive_baseline, .30)[1])
    p95_regression = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in adaptive_candidate.items()}
    p95_regression['d15_42_probability']['Brier@P95'] = .23
    assert any('Brier@P95' in reason
               for reason in score(p95_regression, adaptive_baseline, .30)[1])
    weekly_regression = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in adaptive_candidate.items()}
    weekly_regression['d36_42_probability']['Brier@P95'] = .11
    assert any('d36_42_probability/Brier@P95' in reason
               for reason in score(weekly_regression, adaptive_baseline, .30)[1]), (
        'Pooled probability gains must not conceal a failed forecast week')
    amount_score, _, probability_score, _ = branch_scores(
        adaptive_candidate, adaptive_baseline)
    probability_degraded = {
        key: dict(value) for key, value in adaptive_candidate.items()}
    # The direct-event schema scores P90/P95; lower quantiles have zero
    # selection weight. Change a primary event to exercise this invariant.
    primary_label = labels[-1]
    probability_degraded['d15_42_probability'][f'BSS_sample_climatology@{primary_label}'] = -.02
    probability_degraded['d15_42_probability'][f'Brier@{primary_label}'] = .23
    amount_same, _, probability_worse, _ = branch_scores(
        probability_degraded, adaptive_baseline)
    assert amount_same == amount_score and probability_worse < probability_score, (
        'Probability selection must not change deterministic branch ranking')
    amount_degraded = {
        key: dict(value) for key, value in adaptive_candidate.items()}
    amount_degraded['d15_21_amount']['MAE'] = 2.5
    amount_worse, _, probability_same, _ = branch_scores(
        amount_degraded, adaptive_baseline)
    assert amount_worse < amount_score and probability_same == probability_score, (
        'Amount selection must not change probability branch ranking')
    calibration_method = next(
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == 'fit_training_amount_bias')
    calibration_source = ast.get_source_segment(source_text, calibration_method)
    assert 'self.trainer.dataset' in calibration_source, (
        'Amount calibration must be fitted from the training dataset')
    assert "evaluation_split', 'train'" in calibration_source, (
        'Amount calibration must reject validation/test datasets')
    assert 'self.dataset' not in calibration_source.replace(
        'dataset is self.dataset', ''), (
        'Amount calibration must not read validation samples')
    probability_calibration_method = next(
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == 'fit_training_probability_calibration')
    probability_calibration_source = ast.get_source_segment(
        source_text, probability_calibration_method)
    assert 'self.trainer.dataset' in probability_calibration_source
    assert "evaluation_split', 'train'" in probability_calibration_source
    assert 'five-fold blocked training years' in probability_calibration_source
    assert 'risk_statistical_minimum_spread_ratio' in probability_calibration_source
    config_source = (Path(__file__).parent / 'config_server.py').read_text(encoding='utf-8')
    assert '"S2S_AMOUNT_BIAS_CALIBRATION", "0"' in config_source, (
        'The non-transferable v4 seasonal-constant amount repair must default off')
    assert 'PooledProbabilityStd' in source_text and 'MeanInitializationSpatialStd' in source_text, (
        'Validation must distinguish pooled guard spread from per-initialization spatial spread')
    assert 'safe_amount_plus_ensemble_probability_fallback' in source_text, (
        'Rejected dynamical probabilities must publish an explicit ensemble-prior fallback')
    assert "dynamical_distribution_enabled" in source_text, (
        'Shared-feature probability heads must not be transplanted across checkpoints')
    assert 'minimum_probability_spread' in source_text, (
        'Probability-spread validation must follow the active calibration schema')
    assert 'collapsed to an all-wet field' in source_text, (
        'Amount selection must reject the all-wet degeneration observed in v7')
    print('VALIDATION POLICY CHECK PASSED: five windows, local strong-event '
          'guards, sample-climatology BSS, spread and discrimination checks')


if __name__ == '__main__':
    main()
