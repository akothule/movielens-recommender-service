"""Strict time-based train/validation/test split for observed ratings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from movielens_recommender.data.constants import (
    DEV_START_TS,
    LIKE_THRESHOLD,
    TEST_SPLIT,
    TEST_START_TS,
    TRAIN_SPLIT,
    VAL_SPLIT,
    VAL_START_TS,
)

RATING_DTYPES = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int64",
}


def load_ratings(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=RATING_DTYPES)


def add_label(ratings: pd.DataFrame, threshold: float = LIKE_THRESHOLD) -> pd.DataFrame:
    labeled = ratings.copy()
    labeled["liked"] = (labeled["rating"] >= threshold).astype("int8")
    return labeled


def filter_window(ratings: pd.DataFrame, start_ts: int = DEV_START_TS) -> pd.DataFrame:
    return ratings.loc[ratings["timestamp"] >= start_ts].copy()


def assign_time_split(
    ratings: pd.DataFrame,
    val_start_ts: int = VAL_START_TS,
    test_start_ts: int = TEST_START_TS,
) -> pd.DataFrame:
    if val_start_ts >= test_start_ts:
        raise ValueError("val_start_ts must be strictly earlier than test_start_ts")

    split = ratings.copy()
    split["split"] = TRAIN_SPLIT
    split.loc[split["timestamp"] >= val_start_ts, "split"] = VAL_SPLIT
    split.loc[split["timestamp"] >= test_start_ts, "split"] = TEST_SPLIT
    return split.sort_values(["timestamp", "userId", "movieId"], kind="mergesort")


def assert_no_time_leakage(split: pd.DataFrame) -> None:
    parts = {
        name: split.loc[split["split"] == name, "timestamp"]
        for name in (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT)
    }
    for name, timestamps in parts.items():
        if timestamps.empty:
            raise AssertionError(f"{name} split is empty")

    train_max = int(parts[TRAIN_SPLIT].max())
    val_min = int(parts[VAL_SPLIT].min())
    val_max = int(parts[VAL_SPLIT].max())
    test_min = int(parts[TEST_SPLIT].min())
    if not train_max < val_min:
        raise AssertionError(
            f"train max timestamp {train_max} is not strictly before val min {val_min}"
        )
    if not val_max < test_min:
        raise AssertionError(
            f"val max timestamp {val_max} is not strictly before test min {test_min}"
        )


def build_dev_split(
    ratings: pd.DataFrame,
    start_ts: int = DEV_START_TS,
    val_start_ts: int = VAL_START_TS,
    test_start_ts: int = TEST_START_TS,
) -> pd.DataFrame:
    windowed = filter_window(ratings, start_ts=start_ts)
    labeled = add_label(windowed)
    split = assign_time_split(labeled, val_start_ts=val_start_ts, test_start_ts=test_start_ts)
    assert_no_time_leakage(split)
    return split


def split_summary(split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT):
        part = split.loc[split["split"] == name]
        rows.append(
            {
                "split": name,
                "n_ratings": int(len(part)),
                "n_users": int(part["userId"].nunique()),
                "n_movies": int(part["movieId"].nunique()),
                "like_rate": float(part["liked"].mean()),
                "min_timestamp": int(part["timestamp"].min()),
                "max_timestamp": int(part["timestamp"].max()),
                "min_time": pd.to_datetime(part["timestamp"].min(), unit="s", utc=True),
                "max_time": pd.to_datetime(part["timestamp"].max(), unit="s", utc=True),
            }
        )
    return pd.DataFrame(rows)
