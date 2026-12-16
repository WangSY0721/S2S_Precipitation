"""Dependency-free preflight for development dates and sealed-test access."""
import ast
from pathlib import Path
from types import SimpleNamespace
from data_split_policy import (
    TRAIN_START, TRAIN_END, VALIDATION_END, partition_development_samples,
    require_development_split, warm_season_samples)


def sample(start, end=None):
    return {"init_date": start, "target_dates": [start] * 45 + [end or start]}


def main():
    train = sample("20040501", "20040615")
    validation = sample("20200501", "20200615")
    validation_last = sample("20210801", "20210915")
    sealed = sample("20220501", "20220615")
    cases = [train, validation, validation_last, sealed,
             sample("20030501"), sample("20191220", "20200203"),
             sample("20211220", "20220203"), sample("20230501"),
             sample("20240501")]
    assert partition_development_samples(cases) == ([train], [validation, validation_last])
    require_development_split("validation")
    for split in ("test", "holdout", "unknown"):
        try:
            require_development_split(split)
        except ValueError:
            pass
        else:
            raise AssertionError("Sealed test access must fail")

    # Run the actual loader function with constructor spies, without importing
    # torch/NetCDF. No constructor may ever receive sealed samples.
    source = Path(__file__).with_name("data") / "load_dataset_multivar.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "load_multivar_dataset")
    calls = []
    class Dataset:
        def __init__(self, samples, mode, **kwargs):
            assert samples == ([train] if mode == "train" else [validation, validation_last])
            calls.append(mode)
            self.valid_samples = samples
            self.forecast_min, self.forecast_max = 0., 100.
            self.truth_min, self.truth_max = 0., 100.
        def __len__(self):
            return len(self.valid_samples)
        def get_deterministic_calibration(self):
            return None
    def build(**kwargs):
        assert kwargs == {"start_date": TRAIN_START, "end_date": VALIDATION_END}
        return cases
    namespace = dict(config=SimpleNamespace(
        train_end_date=TRAIN_END, validation_end_date=VALIDATION_END,
        model_input_channels=11), build_valid_samples=build,
        PrecipitationDataset=Dataset, TRAIN_START=TRAIN_START,
        TRAIN_END=TRAIN_END, VALIDATION_END=VALIDATION_END,
        require_development_split=require_development_split,
        partition_development_samples=partition_development_samples,
        warm_season_samples=warm_season_samples)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    loader = namespace["load_multivar_dataset"]
    training, evaluation = loader({"data_path": None})
    assert training.evaluation_split == "train"
    assert evaluation.evaluation_split == "validation"
    assert calls == ["train", "test"]  # Internal dataset mode, not date policy.
    calls.clear()
    try:
        loader({"data_path": None}, evaluation_split="test")
    except ValueError:
        pass
    else:
        raise AssertionError("Loader must reject test access")
    assert not calls
    print("Split checks passed: boundaries, constructor isolation, default validation, sealed-test rejection")


if __name__ == "__main__":
    main()
