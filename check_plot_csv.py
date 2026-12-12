"""Regression check for mixed four-day and seven-day metric columns."""
import csv
import ast
from tempfile import TemporaryDirectory
from pathlib import Path


def main():
    source = Path(__file__).with_name('plot_lead_adaptive_metrics.py')
    tree = ast.parse(source.read_text(encoding='utf-8'))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == 'write_rows')
    scope = {'csv': csv}
    exec(compile(ast.Module(body=[function], type_ignores=[]),
                 str(source), 'exec'), scope)
    write_rows = scope['write_rows']
    rows = [
        {'window': 'D15-21', 'CSI@25': .2, 'FSS@25': .3},
        {'window': 'D43-46', 'CSI@15': .4, 'FSS@15': .5},
    ]
    with TemporaryDirectory(dir=Path.cwd()) as folder:
        path = Path(folder) / 'metrics.csv'
        write_rows(path, rows)
        with path.open(newline='', encoding='utf-8') as handle:
            observed = list(csv.DictReader(handle))
    assert set(observed[0]) == {'window', 'CSI@25', 'FSS@25', 'CSI@15', 'FSS@15'}
    assert observed[0]['CSI@15'] == ''
    assert observed[1]['CSI@15'] == '0.4'
    print('Mixed-window CSV checks passed')


if __name__ == '__main__':
    main()
