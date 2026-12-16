"""Fixed development dates and an explicit independent 2022–2023 period."""
TRAIN_START = "20040101"
TRAIN_END = "20191231"
VALIDATION_START = "20200101"
VALIDATION_END = "20211231"
HOLDOUT_START = "20220101"
HOLDOUT_END = "20231231"
HOLDOUT_SPLIT = "holdout_2022_2023"


def require_development_split(evaluation_split):
    if evaluation_split != "validation":
        raise ValueError(
            "The development loader accepts only validation (2020-2021). "
            "Use the explicit independent evaluation for 2022-2023.")


def partition_development_samples(samples):
    """Keep initialization and every target inside one permitted period."""
    train, validation = [], []
    for sample in samples:
        dates = [sample["init_date"], *sample["target_dates"]]
        first, last = min(dates), max(dates)
        if TRAIN_START <= first and last <= TRAIN_END:
            train.append(sample)
        elif VALIDATION_START <= first and last <= VALIDATION_END:
            validation.append(sample)
    return train, validation


def warm_season_samples(samples):
    """Keep May–September initializations with all D15–46 targets in that season."""
    return [sample for sample in samples
            if sample["init_date"][4:6] in ("05", "06", "07", "08", "09")
            and sample["target_dates"][14][4:6] >= "05"
            and sample["target_dates"][45][4:6] <= "09"
            and sample["target_dates"][14][:4] == sample["target_dates"][45][:4]]


def split_metadata():
    return {"train_start": TRAIN_START, "train_end": TRAIN_END,
            "validation_start": VALIDATION_START, "validation_end": VALIDATION_END,
            "evaluation_split": "validation", "holdout_start": HOLDOUT_START,
            "holdout_end": HOLDOUT_END, "holdout_sealed": True}
