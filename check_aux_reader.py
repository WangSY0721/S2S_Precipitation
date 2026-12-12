"""Dependency-light tests for the actual auxiliary reader (NumPy only).

Extract the dataset class with AST to avoid importing unavailable CUDA/NetCDF
dependencies locally. Fake NetCDF arrays exercise real slicing/orientation code.
"""
import ast
import glob
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    source = ast.parse((root / "data/datasets/multivar_precipitation.py").read_text(encoding="utf-8-sig"))
    base_source = ast.parse((root / "data/datasets/precipitation.py").read_text(encoding="utf-8-sig"))
    selected = [n for n in source.body if isinstance(n, (ast.ClassDef, ast.Assign))]
    crop = next(n for n in base_source.body if isinstance(n, ast.FunctionDef) and n.name == "compute_region_indices")
    ns = dict(np=np, os=os, glob=glob, DATA_ROOT="fake-data-root",
              PrecipitationDataset=object, nullcontext=nullcontext)
    exec(compile(ast.Module(body=[crop] + selected, type_ignores=[]), "<actual-reader>", "exec"), ns)
    cls = ns["MultiVariablePrecipitationDataset"]
    cls.forecast_lead_time = 2
    ds = object.__new__(cls)
    ds.region = "china"
    ds.forecast_lats_region = np.array([10., 20.])
    ds.forecast_lons_region = np.array([100., 110.])
    ds._find_aux_file = lambda *args: "fake.nc"
    lats, lons = np.array([30., 20., 10., 0.]), np.array([90., 100., 110., 120.])
    ns["get_lat_lon_vars"] = lambda f: (lats, lons, "latitude", "longitude")

    class Variable:
        dimensions = ("time", "level", "latitude", "longitude")
        shape = (3, 3, 4, 4)
        def __getitem__(self, slices):
            # Must subset BEFORE materialization, not read the full global array.
            assert slices[0] == slice(0, 2)
            assert slices[2:] == (slice(1, 3), slice(1, 3))
            return np.arange(144, dtype=np.float32).reshape(self.shape)[slices]

    f = SimpleNamespace(variables={"gh": Variable(), "level": np.array([100000., 85000., 50000.])})
    actual = ds._read_field("20000101", "gh", 850, opened=f)
    expected = np.arange(144, dtype=np.float32).reshape(3, 3, 4, 4)[:2, 1, 1:3, 1:3][:, ::-1]
    np.testing.assert_array_equal(actual, expected)
    try:
        ds._read_field("20000101", "gh", 700, opened=f)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing pressure level must fail")
    stats = {"names": ds.aux_names, "min": np.zeros(29), "max": np.ones(29)}
    ds.set_aux_normalization(stats)
    metadata = ds.input_metadata()
    assert metadata["channels"] == 39
    assert len(metadata["aux_normalization"]["names"]) == 29
    # This AST-only mock has no precipitation parent. The real inherited
    # dataset supplies the frozen deterministic calibration here.
    assert metadata["deterministic_calibration"] is None
    stats["max"][0] = np.nan
    try:
        ds.set_aux_normalization(stats)
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite normalization must fail")
    # Verify grouping: eight files, 29 channels, in the original RVD order.
    opened = []
    class Dataset:
        def __init__(self, path, mode):
            opened.append(path)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    ns["nc"] = SimpleNamespace(Dataset=Dataset)
    specs = ns["FEATURE_SPECS"]
    ds._read_field = lambda date, var, level, handle: np.full((2, 2, 2), specs.index((var, level)))
    result = ds._read_auxiliary("20000101")
    assert len(opened) == 8 and result.shape == (2, 29, 2, 2)
    np.testing.assert_array_equal(result[0, :, 0, 0], np.arange(29))
    print("AUX READER CHECK PASSED: crop, orientation, levels, schema, finite stats, 8-file grouping")


if __name__ == "__main__":
    main()
