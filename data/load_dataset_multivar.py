"""严格时间切分的 TP + 大气辅助场 + 可选气候指数加载器。"""
import os
import torch.distributed as dist

import config_server as config
from .datasets.precipitation import PrecipitationDataset, build_valid_samples
from .datasets.multivar_precipitation import MultiVariablePrecipitationDataset
from data.climate_indices import ClimateIndexReader
from data_split_policy import (
    TRAIN_START, TRAIN_END, VALIDATION_END, require_development_split,
    partition_development_samples)


def load_multivar_dataset(data_config, aux_normalization=None,
                          deterministic_calibration=None,
                          climate_index_normalization=None,
                          evaluation_split="validation"):
    # Reject sealed-test requests before indexing or opening any data.
    require_development_split(evaluation_split)
    if (config.train_end_date, config.validation_end_date) != (TRAIN_END, VALIDATION_END):
        raise ValueError("Configured split conflicts with the sealed development policy")
    data_path = data_config["data_path"]
    if data_path is not None:
        assert os.path.exists(data_path), f"Data path {data_path} not found."
    valid_samples = build_valid_samples(start_date=TRAIN_START, end_date=VALIDATION_END)
    # All five target windows must verify entirely within May--September.
    # This keeps every loss, threshold and score on the same warm-season domain.
    valid_samples = [sample for sample in valid_samples
                     if sample["init_date"][4:6] in ("05", "06", "07", "08", "09")
                     and sample["target_dates"][14][4:6] >= "05"
                     and sample["target_dates"][45][4:6] <= "09"
                     and sample["target_dates"][14][:4] == sample["target_dates"][45][:4]]
    if not valid_samples:
        raise ValueError("No complete May--September D15--46 forecast samples")
    train_samples, validation_samples = partition_development_samples(valid_samples)
    valid_samples = train_samples + validation_samples
    channels = getattr(config, "model_input_channels", 39)
    if channels in (42, 43, 44, 45):
        # A forecast can use only index observations dated before initialization.
        # Exclude boundary samples without any prior MJO/ENSO record (e.g.
        # 2004-01-01 when the MJO archive begins on 2004-01-01) consistently
        # from training and evaluation rather than leaking same-day values.
        climate_reader = ClimateIndexReader(include_indian_ocean=channels in (44, 45))
        retained_samples = []
        unavailable_dates = []
        for sample in valid_samples:
            if climate_reader.has_values_before(sample["init_date"]):
                retained_samples.append(sample)
            else:
                unavailable_dates.append(sample["init_date"])
        if unavailable_dates:
            print(
                f"[Climate indices] excluded {len(unavailable_dates)} sample(s) "
                "without prior climate-index data: "
                f"{unavailable_dates[:10]}"
            )
        valid_samples = retained_samples
        if not valid_samples:
            raise ValueError("No forecast samples have prior climate-index records")
    # Partition before constructors: initialization can read grids and statistics.
    train_samples, validation_samples = partition_development_samples(valid_samples)
    if not train_samples or not validation_samples:
        raise ValueError("Empty training (2004-2019) or validation (2020-2021) split")
    common = dict(
        n_tp_members=11 if channels in (11, 40, 43, 45) else 10,
        region=data_config.get("region", "global"),
        lat_range=data_config.get("lat_range"), lon_range=data_config.get("lon_range"),
        use_land_mask=data_config.get("use_land_mask", True),
        train_end_date=TRAIN_END, use_july_only=False,
        use_anomaly=getattr(config, "use_anomaly", False),
        anomaly_scale=getattr(config, "anomaly_scale", "month"),
        anomaly_max_samples_per_group=getattr(config, "anomaly_max_samples_per_group", 15),
    )
    if channels not in (10, 11, 39, 40, 42, 43, 44, 45):
        raise ValueError(f"Unsupported input channels: {channels}")
    if channels in (39, 40, 42, 43, 44, 45):
        climate_indices_enabled = channels in (42, 43, 44, 45)
        # Rank zero computes training-only statistics; other ranks reuse them.
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        if distributed and rank != 0:
            payload = [None]
            dist.broadcast_object_list(payload, src=0)
            aux_normalization = payload[0]["aux_normalization"]
            deterministic_calibration = payload[0]["deterministic_calibration"]
            climate_index_normalization = payload[0].get(
                "climate_index_normalization", climate_index_normalization)
        train = MultiVariablePrecipitationDataset(
            train_samples, mode="train", aux_normalization=aux_normalization,
            deterministic_calibration=deterministic_calibration,
            climate_indices_enabled=climate_indices_enabled,
            include_indian_ocean=channels in (44, 45),
            climate_index_normalization=climate_index_normalization, **common)
        if distributed and rank == 0:
            dist.broadcast_object_list([{
                "aux_normalization": train.get_aux_normalization(),
                "deterministic_calibration": train.get_deterministic_calibration(),
                "climate_index_normalization": (
                    train.get_climate_index_normalization()
                    if climate_indices_enabled else None),
            }], src=0)
        val = MultiVariablePrecipitationDataset(
            validation_samples, mode="test",
            aux_normalization=train.get_aux_normalization(),
            deterministic_calibration=train.get_deterministic_calibration(),
            climate_indices_enabled=climate_indices_enabled,
            include_indian_ocean=channels in (44, 45),
            climate_index_normalization=(
                train.get_climate_index_normalization()
                if climate_indices_enabled else None), **common)
    else:
        train = PrecipitationDataset(
            train_samples, mode="train",
            deterministic_calibration=deterministic_calibration, **common)
        val = PrecipitationDataset(
            validation_samples, mode="test",
            deterministic_calibration=train.get_deterministic_calibration(), **common)
    train.evaluation_split = "train"
    val.evaluation_split = "validation"
    print(f"[Split] train=2004-2019 ({len(train)} samples); "
          f"validation=2020-2021 ({len(val)} samples); 2022-2023 test SEALED")
    for dataset in (train, val):
        dataset.target_schema = getattr(config, "target_schema", "legacy_anomaly")
    val.forecast_min, val.forecast_max = train.forecast_min, train.forecast_max
    val.truth_min, val.truth_max = train.truth_min, train.truth_max
    if getattr(config, "use_anomaly", False):
        val.clim_forecast, val.clim_truth = train.clim_forecast, train.clim_truth
    return train, val
