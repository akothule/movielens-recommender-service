"""Build the frozen development train/val/test split and write it to data/processed."""

from __future__ import annotations

import argparse
from pathlib import Path

from movielens_recommender.data.constants import (
    DEV_START_TS,
    TEST_SPLIT,
    TEST_START_TS,
    TRAIN_SPLIT,
    VAL_SPLIT,
    VAL_START_TS,
)
from movielens_recommender.data.split import build_dev_split, load_ratings, split_summary


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=root / "data" / "raw" / "ratings.csv")
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "processed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings(args.ratings)
    split = build_dev_split(ratings)
    summary = split_summary(split)

    print(f"development window start timestamp: {DEV_START_TS}")
    print(f"val start timestamp: {VAL_START_TS}")
    print(f"test start timestamp: {TEST_START_TS}")
    print(summary.to_string(index=False))

    for name in (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT):
        part = split.loc[split["split"] == name].drop(columns=["split"])
        out_path = args.out_dir / f"dev_{name}.csv"
        part.to_csv(out_path, index=False)
        print(f"wrote {len(part):,} rows to {out_path}")

    summary_path = args.out_dir / "dev_split_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
