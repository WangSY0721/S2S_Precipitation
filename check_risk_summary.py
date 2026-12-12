"""Regression check for distinct nominal and observed-frequency Brier baselines."""
import ast
from pathlib import Path

import numpy as np


def main():
    source = Path(__file__).parent / 'modules' / 'validation_selection.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == 'risk_summary')
    scope = {'np': np, 'RISK_QUANTILES': (.67, .80, .85, .90, .95)}
    exec(compile(ast.Module(body=[function], type_ignores=[]),
                 str(source), 'exec'), scope)
    probability = np.full((4, 5, 1, 1), .25, dtype=np.float32)
    observed = np.zeros_like(probability)
    observed[2] = 1
    valid = np.ones_like(probability, dtype=bool)
    result = scope['risk_summary'](
        probability, observed, valid, np.ones((1, 1), dtype=bool),
        (.33, .20, .15, .10, .05))
    assert abs(result['ObservedFrequency@P95']-.25) < 1e-8
    assert abs(result['BSS_sample_climatology@P95']) < 1e-8
    assert result['BSS_nominal_climatology@P95'] > 0
    assert 'Mean_threshold_Brier' in result and 'RPS' not in result
    degenerate = scope['risk_summary'](
        probability, np.zeros_like(observed), valid,
        np.ones((1, 1), dtype=bool), (.33, .20, .15, .10, .05))
    assert degenerate['BSS_sample_climatology@P95'] is None
    mixed = observed.copy()
    mixed[:, 0] = 0
    mixed_summary = scope['risk_summary'](
        probability, mixed, valid, np.ones((1, 1), dtype=bool),
        (.33, .20, .15, .10, .05))
    assert abs(mixed_summary[
        'Mean_threshold_Brier_skill_vs_sample_climatology']) < 1e-8
    plot_source = Path(__file__).parent / 'plot_lead_adaptive_metrics.py'
    plot_tree = ast.parse(plot_source.read_text(encoding='utf-8'))
    plot_functions = [node for node in plot_tree.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name in ('risk_metrics', 'event_metrics',
                                        '_amount_stat_components')]
    plot_scope = {'np': np}
    exec(compile(ast.Module(body=plot_functions, type_ignores=[]),
                 str(plot_source), 'exec'), plot_scope)
    plot_risk = plot_scope['risk_metrics'](
        probability[:, 4], observed[:, 4], valid[:, 4],
        np.ones((1, 1), dtype=bool), .05)
    assert abs(plot_risk['BSS_sample_climatology']) < 1e-8
    assert plot_risk['BSS_nominal_climatology'] > 0
    plot_degenerate = plot_scope['risk_metrics'](
        probability[:, 4], np.zeros_like(observed[:, 4]), valid[:, 4],
        np.ones((1, 1), dtype=bool), .05)
    assert np.isnan(plot_degenerate['BSS_sample_climatology'])
    field = np.array([[[20., 0.]]])
    threshold = np.array([[[10., 15.]]])
    score = plot_scope['event_metrics'](
        field, field, threshold, np.array([[[True, False]]]))
    assert score == 1.0
    plot_scope['fss_components'] = lambda *args, **kwargs: (
        np.zeros(1), np.ones(1))
    components = plot_scope['_amount_stat_components'](
        field, field, np.array([[True, True]]), threshold)
    assert components['TP'][0] == 1 and components['FP'][0] == 0
    print('Risk-summary reference checks passed')


if __name__ == '__main__':
    main()
