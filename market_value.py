"""Point-in-time features and a later-season benchmark for market valuations."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

TRAIN_START = pd.Timestamp("2014-07-01")
TEST_START = pd.Timestamp("2025-07-01")
TEST_END = pd.Timestamp("2026-07-01")
KEYS = ["player_id", "date"]
VALUE = "market_value_in_eur"
STATS = ["appearances", "minutes_played", "goals", "assists"]
WINDOWS = (90, 365)
HISTORY = ["log_current_value", "prior_log_change", "days_since_prior"]
FORM = [f"{stat}_{window}d" for window in WINDOWS for stat in STATS]
BASELINE = "Last known valuation"
HISTORY_MODEL = "Valuation history model"
FORM_MODEL = "History + match performance"


def load_snapshot(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two source tables directly from the ZIP."""
    with ZipFile(path) as archive:
        with archive.open("player_valuations.csv") as csv:
            valuations = pd.read_csv(csv, usecols=[*KEYS, VALUE], parse_dates=["date"])
        with archive.open("appearances.csv") as csv:
            appearances = pd.read_csv(
                csv,
                usecols=["appearance_id", *KEYS, *STATS[1:]],
                parse_dates=["date"],
            )
    if valuations.duplicated(KEYS).any():
        raise ValueError("Expected one valuation per player and date")
    if appearances["appearance_id"].duplicated().any():
        raise ValueError("Expected unique appearance IDs")
    if valuations[[*KEYS, VALUE]].isna().any().any():
        raise ValueError("Missing player, date, or valuation in the source")
    if appearances[[*KEYS, *STATS[1:]]].isna().any().any():
        raise ValueError("Missing player, date, or match statistic in the source")
    return valuations, appearances


def forecast_rows(valuations: pd.DataFrame) -> pd.DataFrame:
    """Make a forecast at each valuation date for the next actual positive update."""
    rows = valuations.sort_values(KEYS).reset_index(drop=True).copy()
    history = rows.groupby("player_id", sort=False)
    rows["target_date"] = history["date"].shift(-1)
    rows["target_value"] = history[VALUE].shift(-1)
    previous_value = history[VALUE].shift(1).where(lambda values: values > 0)
    current_value = rows[VALUE].where(rows[VALUE] > 0)
    rows["log_current_value"] = np.log1p(current_value)
    rows["prior_log_change"] = rows["log_current_value"] - np.log1p(previous_value)
    rows["days_since_prior"] = (rows["date"] - history["date"].shift(1)).dt.days

    # July-to-June cohorts apply the same forecast/target eligibility to train and test.
    origin_season = rows["date"].dt.year - (rows["date"].dt.month < 7)
    target_season = rows["target_date"].dt.year - (rows["target_date"].dt.month < 7)
    eligible = (
        current_value.notna()
        & (rows["target_value"] > 0)
        & (rows["date"] >= TRAIN_START)
        & (origin_season == target_season)
    )
    return rows.loc[eligible].reset_index(drop=True)


def with_match_form(rows: pd.DataFrame, appearances: pd.DataFrame) -> pd.DataFrame:
    """Count covered matches in [forecast_date - window, forecast_date)."""
    daily = (
        appearances.assign(appearances=1)
        .groupby(KEYS, sort=True)[STATS]
        .sum()
        .reset_index()
    )
    daily[STATS] = daily.groupby("player_id", sort=False)[STATS].cumsum()
    daily = daily.sort_values("date")

    def totals_at(dates: pd.Series) -> np.ndarray:
        cutoffs = rows[["player_id"]].assign(cutoff=dates, row_id=np.arange(len(rows)))
        totals = pd.merge_asof(
            cutoffs.sort_values("cutoff"),
            daily,
            left_on="cutoff",
            right_on="date",
            by="player_id",
            allow_exact_matches=False,
        )
        return totals.sort_values("row_id")[STATS].fillna(0).to_numpy()

    features = rows.copy()
    at_forecast = totals_at(rows["date"])
    for window in WINDOWS:
        at_start = totals_at(rows["date"] - pd.Timedelta(days=window))
        features[[f"{stat}_{window}d" for stat in STATS]] = at_forecast - at_start
    return features


def split_seasons(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep training outcomes before the test season and test forecasts inside it."""
    train = rows.loc[rows["target_date"] < TEST_START].copy()
    test = rows.loc[(rows["date"] >= TEST_START) & (rows["target_date"] < TEST_END)].copy()
    if train.empty or test.empty:
        raise ValueError("The snapshot must cover both training and the 2025–26 holdout.")
    return train, test


def predict(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.DataFrame({BASELINE: test[VALUE]}, index=test.index)
    log_change = np.log1p(train["target_value"]) - train["log_current_value"]
    for name, columns in ((HISTORY_MODEL, HISTORY), (FORM_MODEL, [*HISTORY, *FORM])):
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.08,
            max_iter=150,
            max_leaf_nodes=23,
            min_samples_leaf=100,
            early_stopping=False,
            random_state=42,
        )
        # Bound OpenMP parallelism for reproducible notebook and CI runs.
        with threadpool_limits(limits=4, user_api="openmp"):
            model.fit(train[columns], log_change)
            change = model.predict(test[columns])
        predictions[name] = np.expm1(test["log_current_value"] + change).clip(lower=0)
    return predictions


def score(actual: pd.Series, predictions: pd.DataFrame) -> pd.DataFrame:
    errors = predictions.sub(actual, axis="index").abs()
    mae = errors.mean()
    return pd.DataFrame(
        {
            "MAE (€)": mae,
            "Median absolute error (€)": errors.median(),
            "RMSE (€)": np.sqrt(errors.pow(2).mean()),
            "MAE improvement vs baseline (%)": (1 - mae / mae.loc[BASELINE]) * 100,
        }
    )
