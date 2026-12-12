import torch


def precipitation_collate_fn(batch):
    """
    自定义collate函数，用于处理气象数据
    数据格式: (batch_size, 46, lat, lon)
    """
    # 提取数值数据
    forecasts = torch.stack([item["forecast"] for item in batch])
    truths = torch.stack([item["truth"] for item in batch])
    baselines = torch.stack([item["baseline"] for item in batch]) if "baseline" in batch[0] else None
    raw_baselines = torch.stack([item["raw_baseline"] for item in batch]) if "raw_baseline" in batch[0] else None

    # 提取原始forecast和truth（未经归一化）
    raw_forecasts = torch.stack([item["raw_forecast"] for item in batch])
    raw_truths = torch.stack([item["raw_truth"] for item in batch])

    # 提取原始10个集合成员（未经归一化，用于CRPS计算）
    raw_ensembles = None
    if "raw_ensemble" in batch[0]:
        raw_ensembles = torch.stack([item["raw_ensemble"] for item in batch])
        raw_ensembles = raw_ensembles.transpose(0, 1)  # (T, B, 10, H, W)

    # 距平模式：提取clim_truth（用于推理时加回真值气候态）
    clim_truths = None
    if "clim_truth" in batch[0]:
        clim_truths = torch.stack([item["clim_truth"] for item in batch])
        clim_truths = clim_truths.transpose(0, 1)  # (T, B, 1, H, W)

    # 转置为 (46, batch_size, lat, lon) 格式，与原始代码格式一致
    forecasts = forecasts.transpose(0, 1)
    raw_forecasts = raw_forecasts.transpose(0, 1)
    truths = truths.transpose(0, 1)
    if baselines is not None:
        baselines = baselines.transpose(0, 1)
    if raw_baselines is not None:
        raw_baselines = raw_baselines.transpose(0, 1)
    raw_truths = raw_truths.transpose(0, 1)

    # 字符串元数据保留列表形式
    init_dates = [item["init_date"] for item in batch]
    target_dates_list = [item["target_dates"] for item in batch]

    result = {
        "forecast": forecasts,
        "raw_forecast": raw_forecasts,
        "truth": truths,
        "raw_truth": raw_truths,
        "init_date": init_dates,
        "target_dates": target_dates_list
    }

    if raw_ensembles is not None:
        result["raw_ensemble"] = raw_ensembles

    if baselines is not None:
        result["baseline"] = baselines
    if raw_baselines is not None:
        result["raw_baseline"] = raw_baselines
    if 'forecast_context' in batch[0]:
        result['forecast_context'] = torch.stack(
            [item['forecast_context'] for item in batch], dim=1)

    if clim_truths is not None:
        result["clim_truth"] = clim_truths
    
    # 传递陆地掩码（如果存在）
    if "land_mask" in batch[0]:
        land_masks = torch.stack([item["land_mask"] for item in batch])  # (B, H, W) or (B, 1, H, W)
        # land_mask 不需要transpose（空间维度不随时间变化），但要确保维度一致
        result["land_mask"] = land_masks
    
    return result
