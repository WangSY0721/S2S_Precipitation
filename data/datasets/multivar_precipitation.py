"""TP + 多气象变量辅助数据集。

在严格时间外推切分的基础上，将 2t 控制成员及 MSL、GH、q、sp、u、v、w
拼接到已经归一化的 10 个 TP 集合成员通道之后。辅助变量归一化统计量只由
训练集计算，测试和推理必须复用；ttr 明确不参与本实验。
"""
from contextlib import nullcontext
import glob
import os

import netCDF4 as nc
import numpy as np
import torch

from .precipitation import DATA_ROOT, PrecipitationDataset, compute_region_indices, get_lat_lon_vars
from data.climate_indices import (
    CLIMATE_INDEX_NAMES, LEGACY_CLIMATE_INDEX_NAMES, ClimateIndexReader)


DEFAULT_AUX_DIRS = {
    "2t": os.path.join(DATA_ROOT, "ecmwf_2t_nc"),
    "msl": os.path.join(DATA_ROOT, "ecmwf_msl_nc"),
    "gh": os.path.join(DATA_ROOT, "ecmwf_gh_nc"),
    "q": os.path.join(DATA_ROOT, "ecmwf_q_nc"),
    "sp": os.path.join(DATA_ROOT, "ecmwf_sp_nc"),
    "u": os.path.join(DATA_ROOT, "ecmwf_u_nc"),
    "v": os.path.join(DATA_ROOT, "ecmwf_v_nc"),
    "w": os.path.join(DATA_ROOT, "ecmwf_w_nc"),
}

# (变量名, 气压层)。None 表示单层/地表变量。ttr 有意不在此列表中。
FEATURE_SPECS = (
    ("2t", None), ("msl", None),
    ("gh", 850), ("gh", 700), ("gh", 500),
    ("q", 1000), ("q", 925), ("q", 850), ("q", 700), ("q", 500),
    ("sp", None),
    ("u", 1000), ("u", 925), ("u", 850), ("u", 700), ("u", 500), ("u", 300),
    ("v", 1000), ("v", 925), ("v", 850), ("v", 700), ("v", 500), ("v", 300),
    ("w", 1000), ("w", 925), ("w", 850), ("w", 700), ("w", 500), ("w", 300),
)

# 文件名沿用 FEATURE_SPECS 的变量名；这里仅兼容 NC 内 2t 的常见别名 t2m。
VARIABLE_ALIASES = {"2t": ("2t", "t2m")}


class MultiVariablePrecipitationDataset(PrecipitationDataset):
    """Append 29 atmospheric channels and optional initialization-time indices."""

    aux_names = tuple(variable if level is None else f"{variable}{level}" for variable, level in FEATURE_SPECS)

    def __init__(self, *args, aux_dirs=None, aux_normalization=None,
                 climate_indices_enabled=False, climate_index_normalization=None,
                 enso_index_path=None, mjo_index_dir=None, oisst_index_path=None,
                 include_indian_ocean=False, **kwargs):
        self._is_train = kwargs.get("mode", "train") == "train"
        super().__init__(*args, **kwargs)
        self.aux_dirs = dict(DEFAULT_AUX_DIRS)
        if aux_dirs:
            self.aux_dirs.update(aux_dirs)
        self.aux_normalization = None
        if aux_normalization is not None:
            self.set_aux_normalization(aux_normalization)
        elif self._is_train:
            self.aux_normalization = self._compute_aux_normalization()
        self.climate_indices_enabled = bool(climate_indices_enabled)
        self.climate_index_names = (CLIMATE_INDEX_NAMES if include_indian_ocean
                                    else LEGACY_CLIMATE_INDEX_NAMES)
        self.climate_index_normalization = None
        self.climate_index_reader = None
        if self.climate_indices_enabled:
            self.climate_index_reader = ClimateIndexReader(
                enso_path=enso_index_path, mjo_dir=mjo_index_dir,
                oisst_path=oisst_index_path,
                include_indian_ocean=include_indian_ocean)
            if climate_index_normalization is not None:
                self.set_climate_index_normalization(climate_index_normalization)
            elif self._is_train:
                self.climate_index_normalization = self._compute_climate_index_normalization()

    def _find_aux_file(self, init_date, variable):
        directory = self.aux_dirs[variable]
        exact = os.path.join(directory, f"s2s_ecmf_{init_date}_{variable}.nc")
        if os.path.isfile(exact):
            return exact
        # 只读取各变量的首个/控制成员文件；gh_1 等额外成员不作为辅助输入。
        candidates = []
        for path in glob.glob(os.path.join(directory, f"*{init_date}*{variable}*.nc")):
            if os.path.splitext(os.path.basename(path))[0].endswith(f"_{variable}"):
                candidates.append(path)
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected one deterministic {variable} file for {init_date} in {directory}; "
                f"found {len(candidates)}: {candidates}"
            )
        return candidates[0]

    @staticmethod
    def _axis(dimensions, candidates):
        for i, name in enumerate(dimensions):
            if name.lower() in candidates:
                return i
        return None

    def _crop_and_orient(self, data, lats, lons):
        """裁剪到 TP 网格，并严格验证经纬度完全对齐。"""
        target_lats = np.asarray(self.forecast_lats_region)
        target_lons = np.asarray(self.forecast_lons_region)
        lats, lons = np.asarray(lats), np.asarray(lons)
        if self.region == "china":
            indices = compute_region_indices(
                lats, lons, (float(target_lats.min()), float(target_lats.max())),
                (float(target_lons.min()), float(target_lons.max())),
            )
            if any(v is None for v in indices):
                raise ValueError("Unable to crop auxiliary field to the TP China domain")
            a, b, c, d = indices
            data, lats, lons = data[:, a:b, c:d], lats[a:b], lons[c:d]
        if data.shape[-2:] != (len(target_lats), len(target_lons)):
            raise ValueError(
                f"Auxiliary grid {data.shape[-2:]} does not match TP grid "
                f"{(len(target_lats), len(target_lons))}; regridding is not implicit."
            )
        if np.allclose(lats[::-1], target_lats):
            data, lats = data[:, ::-1, :], lats[::-1]
        if np.allclose(lons[::-1], target_lons):
            data, lons = data[:, :, ::-1], lons[::-1]
        if not (np.allclose(lats, target_lats) and np.allclose(lons, target_lons)):
            raise ValueError("Auxiliary latitude/longitude coordinates are not aligned with TP coordinates")
        return data

    def _read_field(self, init_date, variable, level_hpa=None, opened=None):
        path = self._find_aux_file(init_date, variable)
        with (nc.Dataset(path, "r") if opened is None else nullcontext(opened)) as f:
            data_variable = next((name for name in VARIABLE_ALIASES.get(variable, (variable,)) if name in f.variables), None)
            if data_variable is None:
                raise KeyError(f"{path} has no deterministic variable '{variable}' (available: {list(f.variables)})")
            var = f.variables[data_variable]
            dims = tuple(var.dimensions)
            lats, lons, lat_name, lon_name = get_lat_lon_vars(f)
            if lats is None or lons is None:
                raise KeyError(f"{path} has no latitude/longitude coordinate variables")
            time_axis = self._axis(dims, {"time", "forecast_day", "step", "lead_time"})
            lat_axis = dims.index(lat_name) if lat_name in dims else self._axis(dims, {"lat", "latitude"})
            lon_axis = dims.index(lon_name) if lon_name in dims else self._axis(dims, {"lon", "longitude"})
            if time_axis is None or lat_axis is None or lon_axis is None:
                raise ValueError(f"Cannot identify time/lat/lon axes for {variable} in {path}: {dims}")

            slices = [slice(None)] * len(dims)
            slices[time_axis] = slice(0, self.forecast_lead_time)
            if var.shape[time_axis] < self.forecast_lead_time:
                raise ValueError(f"{path}: insufficient lead times")
            if self.region == "china":
                a, b, c, d = compute_region_indices(
                    lats, lons,
                    (float(np.min(self.forecast_lats_region)), float(np.max(self.forecast_lats_region))),
                    (float(np.min(self.forecast_lons_region)), float(np.max(self.forecast_lons_region))))
                if any(v is None for v in (a, b, c, d)):
                    raise ValueError(f"{path}: cannot crop to TP grid")
                slices[lat_axis], slices[lon_axis] = slice(a, b), slice(c, d)
                lats, lons = lats[a:b], lons[c:d]
            if level_hpa is not None:
                level_axis = self._axis(dims, {"plev", "level", "isobaricinpa", "isobaricinhpa", "pressure", "pressure_level"})
                if level_axis is None:
                    raise ValueError(f"GH file {path} has no pressure-level axis: {dims}")
                levels = np.asarray(f.variables[dims[level_axis]][:], dtype=np.float64)
                levels_hpa = levels / 100.0 if np.nanmax(np.abs(levels)) > 2000 else levels
                selected = int(np.argmin(np.abs(levels_hpa - level_hpa)))
                if abs(levels_hpa[selected] - level_hpa) > 1.0:
                    raise ValueError(f"GH pressure level {level_hpa} hPa not found in {levels_hpa.tolist()}")
                slices[level_axis] = selected
                dims = tuple(d for i, d in enumerate(dims) if i != level_axis)
                time_axis = self._axis(dims, {"time", "forecast_day", "step", "lead_time"})
                lat_axis = dims.index(lat_name) if lat_name in dims else self._axis(dims, {"lat", "latitude"})
                lon_axis = dims.index(lon_name) if lon_name in dims else self._axis(dims, {"lon", "longitude"})

            data = np.ma.filled(var[tuple(slices)], np.nan).astype(np.float32)
            data = np.moveaxis(data, (time_axis, lat_axis, lon_axis), (0, 1, 2))
            # 2t / MSL / sp 等单层变量常保留一个 height 或 realization=1 维。
            # 该维没有物理上的额外输入信息，可以安全压缩；若是长度大于 1 的
            # 未识别维度（例如集合成员），必须拒绝，不能静默混入通道。
            if data.ndim > 3:
                extra_shape = data.shape[3:]
                if all(size == 1 for size in extra_shape):
                    data = np.squeeze(data, axis=tuple(range(3, data.ndim)))
                else:
                    raise ValueError(
                        f"Unexpected non-singleton dimensions {extra_shape} for {variable} in {path}; "
                        "deterministic auxiliary input must be (time, lat, lon) after level selection"
                    )
            if data.ndim != 3:
                raise ValueError(f"Expected (time, lat, lon) for {variable}, got {data.shape} from {path}")
            data = self._crop_and_orient(data, lats, lons)
            if data.shape[0] < self.forecast_lead_time:
                raise ValueError(f"{path} has only {data.shape[0]} lead times, need {self.forecast_lead_time}")
            return data[:self.forecast_lead_time]

    @property
    def forecast_lead_time(self):
        from .precipitation import FORECAST_LEAD_TIME
        return FORECAST_LEAD_TIME

    def _read_auxiliary(self, init_date):
        fields = {}
        for variable in dict.fromkeys(v for v, _ in FEATURE_SPECS):
            with nc.Dataset(self._find_aux_file(init_date, variable), "r") as opened:
                for name, level in FEATURE_SPECS:
                    if name == variable:
                        fields[(name, level)] = self._read_field(init_date, name, level, opened)
        return np.stack([fields[spec] for spec in FEATURE_SPECS], axis=1)

    def _compute_aux_normalization(self):
        n_aux = len(self.aux_names)
        mins = np.full(n_aux, np.inf, dtype=np.float64)
        maxs = np.full(n_aux, -np.inf, dtype=np.float64)
        print(f"[多变量归一化] 只使用严格训练集计算 {n_aux} 个辅助通道 min/max...")
        for i, sample in enumerate(self.valid_samples):
            fields = self._read_auxiliary(sample["init_date"])
            finite = np.isfinite(fields)
            mins = np.minimum(mins, np.where(finite, fields, np.inf).min(axis=(0, 2, 3)))
            maxs = np.maximum(maxs, np.where(finite, fields, -np.inf).max(axis=(0, 2, 3)))
            if (i + 1) % 100 == 0 or i + 1 == len(self.valid_samples):
                print(f"  auxiliary normalization: {i + 1}/{len(self.valid_samples)}")
        if not (np.all(np.isfinite(mins)) and np.all(np.isfinite(maxs)) and np.all(maxs > mins)):
            raise ValueError(f"Invalid auxiliary min/max: min={mins}, max={maxs}")
        return {"names": np.asarray(self.aux_names), "min": mins.astype(np.float32), "max": maxs.astype(np.float32)}

    def set_aux_normalization(self, stats):
        names = tuple(str(v) for v in np.asarray(stats["names"]).tolist())
        mins, maxs = np.asarray(stats["min"], dtype=np.float32), np.asarray(stats["max"], dtype=np.float32)
        expected_shape = (len(self.aux_names),)
        if names != self.aux_names or mins.shape != expected_shape or maxs.shape != expected_shape or not np.all(np.isfinite(mins)) or not np.all(np.isfinite(maxs)) or np.any(maxs <= mins):
            raise ValueError("Invalid auxiliary normalization statistics")
        self.aux_normalization = {"names": np.asarray(self.aux_names), "min": mins, "max": maxs}

    def input_metadata(self):
        stats = self.get_aux_normalization()
        climate_enabled = bool(getattr(self, "climate_indices_enabled", False))
        # Dependency-light AST checks instantiate this class with ``object`` as
        # its temporary base. In the real dataset the inherited method is
        # present; keep the reader/schema check useful without inventing a
        # calibration for its deliberately incomplete mock object.
        calibration_metadata = getattr(
            self, "deterministic_calibration_metadata", None)
        metadata = {"channels": getattr(self, "n_tp_members", 10) + len(self.aux_names) +
                    (len(self.climate_index_names) if climate_enabled else 0),
                "tp_members": getattr(self, "n_tp_members", 10),
                "tp_variable_names": (["tp"] if getattr(self, "n_tp_members", 10) == 11 else []) +
                                     [f"tp_{i}" for i in range(2, 12)],
                "aux_normalization": {k: np.asarray(v).tolist() for k, v in stats.items()},
                "deterministic_calibration": (
                    calibration_metadata() if callable(calibration_metadata) else None)}
        if climate_enabled:
            climate = self.get_climate_index_normalization()
            metadata["climate_indices"] = {
                "enabled": True,
                "names": list(self.climate_index_names),
                "mean": np.asarray(climate["mean"]).tolist(),
                "std": np.asarray(climate["std"]).tolist(),
                "sampling": "latest dated record strictly before initialization; constant over leads",
                "oisst_file": (self.climate_index_reader.oisst_path
                                if len(self.climate_index_names) == 5 else None),
                "oisst_week_policy": ("all rows, including incomplete weeks; time strictly "
                                      "before initialization"
                                      if len(self.climate_index_names) == 5 else None),
            }
        else:
            metadata["climate_indices"] = {"enabled": False}
        return metadata

    def _compute_climate_index_normalization(self):
        values = np.asarray([
            self.climate_index_reader.values_before(sample["init_date"])
            for sample in self.valid_samples
        ], dtype=np.float64)
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        if (values.shape[1:] != (len(self.climate_index_names),)
                or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std))
                or np.any(std <= 1e-6)):
            raise ValueError(
                f"Invalid training-only climate-index statistics: mean={mean}, std={std}")
        return {"names": np.asarray(self.climate_index_names),
                "mean": mean.astype(np.float32), "std": std.astype(np.float32)}

    def set_climate_index_normalization(self, stats):
        names = tuple(str(value) for value in np.asarray(stats["names"]).tolist())
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        expected = (len(self.climate_index_names),)
        if (names != self.climate_index_names or mean.shape != expected
                or std.shape != expected or not np.all(np.isfinite(mean))
                or not np.all(np.isfinite(std)) or np.any(std <= 1e-6)):
            raise ValueError("Invalid climate-index normalization metadata")
        self.climate_index_normalization = {
            "names": np.asarray(self.climate_index_names), "mean": mean, "std": std}

    def get_climate_index_normalization(self):
        if self.climate_index_normalization is None:
            raise RuntimeError("Climate-index normalization has not been assigned")
        return self.climate_index_normalization

    def get_aux_normalization(self):
        if self.aux_normalization is None:
            raise RuntimeError("Auxiliary normalization has not been assigned")
        return self.aux_normalization

    def __getitem__(self, idx):
        result = super().__getitem__(idx)
        fields = self._read_auxiliary(result["init_date"])
        if not getattr(self, "_input_reported", False):
            missing = 1.0 - np.isfinite(fields).mean(axis=(0, 2, 3))
            print(f"[Input] TP={self.n_tp_members}; auxiliary=29; leads={fields.shape[0]}; "
                  f"missing fractions={dict(zip(self.aux_names, missing.tolist()))}")
            self._input_reported = True
        stats = self.get_aux_normalization()
        mins, maxs = stats["min"][None, :, None, None], stats["max"][None, :, None, None]
        # Missing pressure-level values (e.g. below ground) use the training
        # range midpoint, i.e. zero after normalization. Never estimate on test.
        fields = np.where(np.isfinite(fields), fields, (mins + maxs) / 2.0)
        fields = np.clip(fields, mins, maxs)
        fields = 2.0 * (fields - mins) / (maxs - mins + 1e-8) - 1.0
        result["forecast"] = torch.cat((result["forecast"], torch.from_numpy(fields.astype(np.float32))), dim=1)
        if self.climate_indices_enabled:
            index_values = np.asarray(
                self.climate_index_reader.values_before(result["init_date"]),
                dtype=np.float32)
            climate = self.get_climate_index_normalization()
            normalized = (index_values - climate["mean"]) / climate["std"]
            normalized = np.clip(normalized, -5.0, 5.0)
            t, _, h, w = result["forecast"].shape
            climate_fields = np.broadcast_to(
                normalized[None, :, None, None], (t, len(self.climate_index_names), h, w)
            ).copy()
            result["forecast"] = torch.cat((
                result["forecast"], torch.from_numpy(climate_fields)), dim=1)
        return result
