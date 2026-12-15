"""Local checks: explicit run allocation and exactly two primary plotting curves."""
import ast
import os
from pathlib import Path
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_pipeline import PIPELINE_STAGES, allocate_run


def main():
    assert PIPELINE_STAGES == ("all", "model", "train", "infer", "plot")
    root = Path(__file__).resolve().parent
    model_launcher = (root / "submit_model.sh").read_text(encoding="utf-8-sig")
    infer_launcher = (root / "submit_infer.sh").read_text(encoding="utf-8-sig")
    plot_launcher = (root / "submit_plot.sh").read_text(encoding="utf-8-sig")
    assert "--stage model --daily-event-30mm --probability-swap-30mm" in model_launcher
    assert '--stage infer --run "$1" --daily-event-30mm --probability-swap-30mm' in model_launcher
    assert 'run="$1"\nshift\n' in infer_launcher, "Inference must consume the run number first"
    assert '--stage infer --run "$run" "$@"' in infer_launcher, "Inference must forward the run and remaining options"
    assert '--stage plot --run "$1"' in plot_launcher
    assert "#SBATCH --gpus=1" in plot_launcher
    assert "--stage infer" not in plot_launcher and "--stage model" not in plot_launcher
    with tempfile.TemporaryDirectory() as directory:
        results = Path(directory)
        assert allocate_run(results).name == "1"
        assert allocate_run(results).name == "2"
        (results / "2" / "keep.txt").write_text("preserved")
        assert allocate_run(results).name == "3"
        assert (results / "2" / "keep.txt").read_text() == "preserved"
        source = ast.parse(Path(__file__).with_name("plot_metrics_by_lead_time.py").read_text(encoding="utf-8-sig"))
        weekly_node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "weekly_means")
        weekly_scope = {"np": np}
        exec(compile(ast.Module(body=[weekly_node], type_ignores=[]), "<weeks>", "exec"), weekly_scope)
        amounts = np.arange(1., 47.).reshape(1, 46, 1, 1)
        weeks = weekly_scope["weekly_means"](amounts)
        np.testing.assert_allclose(weeks.ravel(), [4., 11., 18., 25., 32., 39., 44.5])
        assert weekly_scope["weekly_means"](np.ones((2, 4, 2, 3))).shape == (2, 1, 2, 3)
        node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "plot_metrics")
        scope = dict(plt=plt, np=np, os=os)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<plot>", "exec"), scope)
        data = {"lead_times": np.arange(1, 47)}
        for suffix in ("_f", "_c"):
            for key in ("rmse", "mae", "acc", "tp"):
                data[key + suffix] = np.linspace(.5, 1., 46)
            data["csi" + suffix] = {x: np.linspace(.5, .2, 46) for x in (.1, 5.)}
            data["fss" + suffix] = {x: np.linspace(.8, .6, 46) for x in (3, 9)}
        close = plt.close
        plt.close = lambda *args: None
        try:
            scope["plot_metrics"](data, str(results / "two.png"), "corrected model")
            fig = plt.gcf()
            assert len(fig.axes) == 8 and len(fig.legends) == 1
            assert all(len(ax.lines) == 2 and ax.get_legend() is None for ax in fig.axes)
            assert [line.get_color() for line in fig.axes[0].lines] == ["#D03030", "#2060C0"]
        finally:
            plt.close = close
            plt.close("all")
    print("PIPELINE CHECK PASSED: distinct runs, preserved files, eight two-line panels, shared legend")


if __name__ == "__main__":
    main()
