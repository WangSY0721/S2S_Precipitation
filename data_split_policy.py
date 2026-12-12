"""Development-only date policy; independent 2022-2023 test data stay sealed."""
TRAIN_START = "20040101"
TRAIN_END = "20191231"
VALIDATION_START = "20200101"
VALIDATION_END = "20211231"
HOLDOUT_START = "20220101"
HOLDOUT_END = "20231231"


def require_development_split(evaluation_split):
    if evaluation_split != "validation":
        raise ValueError(
            "Only validation (2020-2021) is enabled. Independent test data "
            "2022-2023 are sealed and must not be used during development.")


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


def split_metadata():
    return {"train_start": TRAIN_START, "train_end": TRAIN_END,
            "validation_start": VALIDATION_START, "validation_end": VALIDATION_END,
            "evaluation_split": "validation", "holdout_start": HOLDOUT_START,
            "holdout_end": HOLDOUT_END, "holdout_sealed": True}
