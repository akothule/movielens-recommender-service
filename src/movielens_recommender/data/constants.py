"""Frozen Day 6 dataset windows and split cutoffs.

MovieLens 25M ends at 2019-11-21 09:15:03 UTC (timestamp 1574327703).
Windows are measured backward from that last rating.
"""

LIKE_THRESHOLD = 4.0

DATA_END_TS = 1_574_327_703  # 2019-11-21 09:15:03 UTC

# Development sample: last 3 years, 4,372,217 ratings.
DEV_START_TS = 1_479_719_703  # 2016-11-21 09:15:03 UTC

# Candidate final training window: last 5 years, 7,655,562 ratings.
FINAL_START_TS = 1_416_561_303  # 2014-11-21 09:15:03 UTC

# Time cutoffs on the development sample: 70% train / 15% val / 15% test.
# A row with timestamp == cutoff belongs to the later split.
VAL_START_TS = 1_544_333_764  # 2018-12-09 05:36:04 UTC
TEST_START_TS = 1_557_692_866  # 2019-05-12 20:27:46 UTC

TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
TEST_SPLIT = "test"
