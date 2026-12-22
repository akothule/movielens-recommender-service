# MovieLens Recommender Service

Leakage-free binary classifier that predicts whether a user will like a movie (`rating >= 4.0`), served as a FastAPI service.

## 1. System Architecture
<!-- Add architecture diagram here -->

## 2. Dataset & Split Strategy
- Dataset: MovieLens 25M (`ratings.csv` + `movies.csv`). Raw files stay in `data/raw/` and are gitignored. Tags, `links.csv`, and the tag genome are out of scope for v1.
- Development sample: last 3 years of ratings, timestamp `>= 1479719703` (2016-11-21 09:15:03 UTC), 4,372,217 ratings. Frozen in `src/movielens_recommender/data/constants.py`.
- Candidate final training window: last 5 years, timestamp `>= 1416561303` (2014-11-21 09:15:03 UTC), 7,655,562 ratings.
- Label: `liked = 1` if `rating >= 4.0`, else `0`.
- Split logic: sort the development sample by `timestamp` and cut by time so train, validation, and test occupy successive periods with no shared timestamps. Frozen cutoffs: validation starts at `1544333764` (2018-12-09 05:36:04 UTC); test starts at `1557692866` (2019-05-12 20:27:46 UTC). A row on a cutoff belongs to the later split. Outputs live in gitignored `data/processed/`.

## 3. Baseline vs. Final Results

| Model / Iteration | Primary Metric | Secondary Metric | p95 Latency | Notes |
|---|---|---|---|---|
| Naive Heuristic | | | | |
| Baseline | | | | |
| Final System | | | | |

## 4. Error Analysis & Failure Modes
- Worst-performing slices:
- Mitigations:

## 5. Quickstart
```bash
pip install -e ".[dev]"
pytest