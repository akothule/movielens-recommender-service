"""Exploratory analysis for MovieLens 25M ratings and genres.

Reads data/raw, prints summary statistics, and writes plots to artifacts/eda.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LIKE_THRESHOLD = 4.0
RATING_DTYPES = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int64",
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_ratings(path: Path) -> pd.DataFrame:
    ratings = pd.read_csv(path, dtype=RATING_DTYPES)
    ratings["rated_at"] = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    ratings["liked"] = (ratings["rating"] >= LIKE_THRESHOLD).astype("int8")
    return ratings


def load_movies(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def print_section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def summarize_ratings(ratings: pd.DataFrame) -> None:
    print_section("Ratings overview")
    print(f"rows: {len(ratings):,}")
    print(f"users: {ratings['userId'].nunique():,}")
    print(f"movies: {ratings['movieId'].nunique():,}")
    print(f"time range: {ratings['rated_at'].min()} -> {ratings['rated_at'].max()}")
    print(f"like rate (rating >= {LIKE_THRESHOLD}): {ratings['liked'].mean():.4f}")
    print("rating value counts:")
    print(ratings["rating"].value_counts().sort_index().to_string())


def summarize_activity(ratings: pd.DataFrame) -> None:
    user_counts = ratings.groupby("userId", sort=False).size()
    movie_counts = ratings.groupby("movieId", sort=False).size()
    print_section("User activity (ratings per user)")
    print(user_counts.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_string())
    print_section("Item activity (ratings per movie)")
    print(movie_counts.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_string())
    print(f"movies with < 5 ratings: {(movie_counts < 5).sum():,}")
    print(f"movies with < 20 ratings: {(movie_counts < 20).sum():,}")


def summarize_time(ratings: pd.DataFrame) -> None:
    yearly = (
        ratings.assign(year=ratings["rated_at"].dt.year)
        .groupby("year", sort=True)
        .agg(
            n_ratings=("rating", "size"),
            like_rate=("liked", "mean"),
            n_users=("userId", "nunique"),
        )
    )
    print_section("Ratings by year")
    print(yearly.to_string())

    max_ts = ratings["rated_at"].max()
    print_section("Recent windows ending at last rating")
    for years in (2, 3, 5):
        start = max_ts - pd.DateOffset(years=years)
        window = ratings[ratings["rated_at"] >= start]
        print(
            f"last {years} years (>= {start.date()}): "
            f"{len(window):,} ratings, {window['userId'].nunique():,} users, "
            f"{window['movieId'].nunique():,} movies, like rate {window['liked'].mean():.4f}"
        )


def summarize_genres(ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
    print_section("Genre coverage")
    print(f"movies in catalog: {len(movies):,}")
    print(f"movies with at least one rating: {ratings['movieId'].nunique():,}")
    no_genres = movies["genres"].eq("(no genres listed)")
    print(f"movies with '(no genres listed)': {int(no_genres.sum()):,}")

    exploded = movies.assign(genre=movies["genres"].str.split("|")).explode("genre")
    genre_movie_counts = exploded.groupby("genre").size().sort_values(ascending=False)
    print("movies per genre:")
    print(genre_movie_counts.to_string())

    rated = ratings.merge(movies[["movieId", "genres"]], on="movieId", how="left")
    missing_catalog = rated["genres"].isna().sum()
    print(f"ratings whose movieId is missing from movies.csv: {int(missing_catalog):,}")
    rated_exploded = rated.assign(genre=rated["genres"].fillna("(missing)").str.split("|")).explode(
        "genre"
    )
    genre_rating_counts = rated_exploded.groupby("genre").size().sort_values(ascending=False)
    print("ratings per genre (multi-genre movies counted in each genre):")
    print(genre_rating_counts.to_string())


def plot_ratings_over_time(ratings: pd.DataFrame, out_dir: Path) -> None:
    monthly = ratings.set_index("rated_at").resample("ME").size()
    fig, ax = plt.subplots(figsize=(10, 4))
    monthly.plot(ax=ax)
    ax.set_title("MovieLens 25M ratings per month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Ratings")
    fig.tight_layout()
    fig.savefig(out_dir / "ratings_over_time.png", dpi=120)
    plt.close(fig)


def plot_rating_distribution(ratings: pd.DataFrame, out_dir: Path) -> None:
    counts = ratings["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax)
    like_idx = counts.index.get_loc(LIKE_THRESHOLD)
    ax.axvline(like_idx - 0.5, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"Rating distribution (like threshold {LIKE_THRESHOLD})")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(out_dir / "rating_distribution.png", dpi=120)
    plt.close(fig)


def plot_activity(ratings: pd.DataFrame, out_dir: Path) -> None:
    user_counts = ratings.groupby("userId", sort=False).size()
    movie_counts = ratings.groupby("movieId", sort=False).size()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(user_counts, bins=50, log=True)
    axes[0].set_title("Ratings per user")
    axes[0].set_xlabel("Ratings")
    axes[0].set_ylabel("Users (log)")
    axes[1].hist(movie_counts, bins=50, log=True)
    axes[1].set_title("Ratings per movie")
    axes[1].set_xlabel("Ratings")
    axes[1].set_ylabel("Movies (log)")
    fig.tight_layout()
    fig.savefig(out_dir / "user_item_activity.png", dpi=120)
    plt.close(fig)


def plot_genres(movies: pd.DataFrame, out_dir: Path) -> None:
    exploded = movies.assign(genre=movies["genres"].str.split("|")).explode("genre")
    counts = exploded.groupby("genre").size().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    counts.plot(kind="barh", ax=ax)
    ax.set_title("Movies per genre")
    ax.set_xlabel("Movies")
    fig.tight_layout()
    fig.savefig(out_dir / "genre_coverage.png", dpi=120)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=root / "data" / "raw" / "ratings.csv")
    parser.add_argument("--movies", type=Path, default=root / "data" / "raw" / "movies.csv")
    parser.add_argument("--out-dir", type=Path, default=root / "artifacts" / "eda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading ratings from {args.ratings}")
    ratings = load_ratings(args.ratings)
    movies = load_movies(args.movies)

    summarize_ratings(ratings)
    summarize_time(ratings)
    summarize_activity(ratings)
    summarize_genres(ratings, movies)

    plot_ratings_over_time(ratings, args.out_dir)
    plot_rating_distribution(ratings, args.out_dir)
    plot_activity(ratings, args.out_dir)
    plot_genres(movies, args.out_dir)
    print_section("Plots")
    print(f"wrote plots to {args.out_dir}")


if __name__ == "__main__":
    main()
