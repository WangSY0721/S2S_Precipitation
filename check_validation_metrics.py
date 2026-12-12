"""Check local-P90 amount metrics and cross-case sufficient statistics."""
import ast
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    source = Path(__file__).parent / 'modules' / 'validation_selection.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef)
                 and node.name in ('metric_rows', 'summarize_rows')]
    scope = {'np': np, 'torch': torch, 'F': F}
    exec(compile(ast.Module(body=functions, type_ignores=[]),
                 str(source), 'exec'), scope)
    truth = np.zeros((1, 3, 3), dtype=np.float32)
    truth[0, 1, 1] = 20.
    local_p90 = np.full((3, 3), 30., dtype=np.float32)
    local_p90[1, 1] = 15.
    local_p90[0, 0] = 0.
    mask = np.ones((3, 3), dtype=bool)
    matched = scope['metric_rows'](truth, truth, mask, local_p90)
    missed = scope['metric_rows'](np.zeros_like(truth), truth, mask, local_p90)
    assert scope['summarize_rows'](matched)['CSI@strong'] == 1.
    assert scope['summarize_rows'](missed)['CSI@strong'] == 0.
    assert scope['summarize_rows'](matched)['FSS_strong@3'] > (
        scope['summarize_rows'](missed)['FSS_strong@3'])
    doubled = scope['summarize_rows'](matched+matched)
    assert abs(doubled['strong_threshold_mean_mm']-
               scope['summarize_rows'](matched)['strong_threshold_mean_mm']) < 1e-6
    print('Validation local-P90 metric checks passed')


if __name__ == '__main__':
    main()
