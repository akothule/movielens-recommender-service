import pandas as pd
import pytest

from movielens_recommender.data.constants import TEST_SPLIT, TRAIN_SPLIT, VAL_SPLIT
from movielens_recommender.data.split import (
    add_label,
    assert_no_time_leakage,
    assign_time_split,
    build_dev_split,
    filter_window,
)


def _ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "userId": [1, 1, 2, 2, 3, 3],
            "movieId": [10, 11, 10, 12, 11, 13],
            "rating": [5.0, 3.5, 4.0, 2.0, 4.5, 3.0],
            "timestamp": [100, 150, 200, 250, 300, 350],
        }
    )


def test_like_label_uses_four_star_threshold() -> None:
    labeled = add_label(_ratings())
    assert labeled["liked"].tolist() == [1, 0, 1, 0, 1, 0]


def test_window_filter_keeps_rows_on_or_after_start() -> None:
    windowed = filter_window(_ratings(), start_ts=200)
    assert windowed["timestamp"].tolist() == [200, 250, 300, 350]


def test_time_split_assigns_cutoff_rows_to_later_split() -> None:
    split = assign_time_split(_ratings(), val_start_ts=200, test_start_ts=300)
    assert split.loc[split["timestamp"] < 200, "split"].eq(TRAIN_SPLIT).all()
    assert split.loc[split["timestamp"] == 200, "split"].eq(VAL_SPLIT).all()
    assert split.loc[split["timestamp"] == 300, "split"].eq(TEST_SPLIT).all()


def test_build_dev_split_has_no_timestamp_overlap() -> None:
    split = build_dev_split(_ratings(), start_ts=100, val_start_ts=200, test_start_ts=300)
    assert_no_time_leakage(split)
    train_max = split.loc[split["split"] == TRAIN_SPLIT, "timestamp"].max()
    val_min = split.loc[split["split"] == VAL_SPLIT, "timestamp"].min()
    val_max = split.loc[split["split"] == VAL_SPLIT, "timestamp"].max()
    test_min = split.loc[split["split"] == TEST_SPLIT, "timestamp"].min()
    assert train_max < val_min
    assert val_max < test_min


def test_assert_no_time_leakage_rejects_overlap() -> None:
    leaked = _ratings().assign(
        split=[TRAIN_SPLIT, TRAIN_SPLIT, VAL_SPLIT, VAL_SPLIT, TEST_SPLIT, TEST_SPLIT]
    )
    leaked.loc[1, "timestamp"] = 200
    with pytest.raises(AssertionError, match="train max timestamp"):
        assert_no_time_leakage(leaked)
