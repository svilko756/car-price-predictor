"""Stage 2: feature engineering."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.utils.validation import check_is_fitted

from src.config import RANDOM_STATE, REFERENCE_YEAR

TARGET = "price"
INPUT_FEATURES = ["mileage", "make", "model", "fuel", "gear", "hp", "year"]

# Fixed market positioning, not derived from prices in the data.
BRAND_TIERS: dict[str, set[str]] = {
    "budget": {
        "Dacia", "Lada", "Chevrolet", "Daihatsu", "Suzuki", "Mitsubishi", "SsangYong", "KGM",
        "Lancia", "Daewoo", "Rover", "Dongfeng", "BAW", "Chery", "MG", "DR", "EVO",
    },
    "mainstream": {
        "Volkswagen", "Opel", "Ford", "Skoda", "Renault", "Seat", "Hyundai", "Fiat",
        "Toyota", "Peugeot", "Kia", "Smart", "Citroen", "Nissan", "Mazda", "Honda",
        "Subaru", "Mini", "Jeep", "Abarth", "Alfa Romeo", "Chrysler", "Dodge", "Isuzu",
        "Cupra", "Saab", "BYD", "Leapmotor",
    },
    "premium": {
        "Audi", "BMW", "Mercedes-Benz", "Volvo", "Lexus", "Jaguar", "Land Rover",
        "Infiniti", "Acura", "Genesis", "DS", "Cadillac", "Lincoln", "GMC", "Hummer",
        "Tesla", "Polestar", "Alpina", "Zeekr", "Avatr", "Xiaomi", "Xpeng",
    },
    # Luxury and sports cars depreciate differently (some even hold value).
    "luxury": {
        "Porsche", "Maserati", "Bentley", "Ferrari", "Lamborghini", "McLaren",
        "Rolls-Royce", "Maybach", "Aston Martin",
    },
}
MAKE_TO_TIER = {make: tier for tier, makes in BRAND_TIERS.items() for make in makes}
DEFAULT_TIER = "mainstream"

ELECTRIFIED_FUELS = {"Electric", "Hybrid", "Plug-in Hybrid"}

# Model names alone are ambiguous: "500" or "Unknown" exist under several makes.
MAKE_MODEL_SEP = " | "

NEW_FEATURES = [
    "car_age", "km_per_year", "log_mileage", "log_hp",
    "brand_tier", "is_electrified", "make_model",
]
# Trees are invariant to monotonic transforms; the linear model needs logs.
# km_per_year stays out of the tree model: it mixes age and mileage, so it could undo
# the monotonic constraints (an older car with the same mileage has a lower km_per_year).
NUMERIC_FEATURES_TREE = ["car_age", "mileage", "hp"]
NUMERIC_FEATURES_LINEAR = ["car_age", "km_per_year", "log_mileage", "log_hp"]
FLAG_FEATURES = ["is_electrified"]
ONEHOT_FEATURES = ["fuel", "gear", "brand_tier"]
TARGET_ENCODED_FEATURES = ["make", "make_model"]


def car_age(year: pd.Series) -> pd.Series:
    """Age in whole years at scrape time: REFERENCE_YEAR - year, never negative."""
    return (REFERENCE_YEAR - year).clip(lower=0)


def km_per_year(mileage: pd.Series, age: pd.Series) -> pd.Series:
    """Age is floored at 1, so cars from the reference year never divide by zero."""
    return mileage / age.clip(lower=1)


def brand_tier(make: pd.Series) -> pd.Series:
    """budget / mainstream / premium / luxury from the fixed BRAND_TIERS table."""
    return make.map(MAKE_TO_TIER).fillna(DEFAULT_TIER).astype("str")


def is_electrified(fuel: pd.Series) -> pd.Series:
    """1.0 for electric and hybrid cars, 0.0 otherwise, NaN if fuel is unknown."""
    return fuel.isin(ELECTRIFIED_FUELS).astype("float64").where(fuel.notna())


def make_model(make: pd.Series, model: pd.Series) -> pd.Series:
    """Unambiguous model key, e.g. "Volkswagen | Golf"."""
    return make.astype("str") + MAKE_MODEL_SEP + model.astype("str")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with all row-level features added."""
    out = df.copy()
    out["car_age"] = car_age(out["year"])
    out["km_per_year"] = km_per_year(out["mileage"], out["car_age"])
    # log1p: pre-registered cars have 0 km.
    out["log_mileage"] = np.log1p(out["mileage"])
    out["log_hp"] = np.log(out["hp"])  # hp >= 30 after cleaning, so no log(0)
    out["brand_tier"] = brand_tier(out["make"])
    out["is_electrified"] = is_electrified(out["fuel"])
    out["make_model"] = make_model(out["make"], out["model"])
    return out


class GroupImputer(BaseEstimator, TransformerMixin):
    """Fill missing values from statistics of increasingly broad groups."""

    def __init__(
        self,
        columns: Sequence[str] = ("hp", "fuel", "gear"),
        group_levels: Sequence[Sequence[str]] = (("make", "model"), ("make",)),
        min_group_size: int = 1,
    ):
        self.columns = columns
        self.group_levels = group_levels
        self.min_group_size = min_group_size

    @staticmethod
    def _key(X: pd.DataFrame, level: Sequence[str]) -> pd.Series:
        key = X[level[0]].astype("str")
        for col in level[1:]:
            key = key + "\x1f" + X[col].astype("str")
        return key

    @staticmethod
    def _statistic(values: pd.Series, numeric: bool):
        if numeric:
            return values.median()
        counts = values.value_counts().sort_index()  # alphabetical, then first max
        return counts.idxmax()

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.lookups_: dict[str, list[pd.Series]] = {}
        self.global_: dict[str, object] = {}
        self.numeric_: dict[str, bool] = {}

        for col in self.columns:
            numeric = pd.api.types.is_numeric_dtype(X[col])
            self.numeric_[col] = numeric
            observed = X[X[col].notna()]
            if observed.empty:
                raise ValueError(f"GroupImputer: column {col!r} has no observed values")
            self.global_[col] = self._statistic(observed[col], numeric)
            level_lookups = []
            for level in self.group_levels:
                grouped = observed[col].groupby(self._key(observed, level))
                sizes = grouped.size()
                stats = grouped.agg(lambda v: self._statistic(v, numeric))
                level_lookups.append(stats[sizes >= self.min_group_size])
            self.lookups_[col] = level_lookups
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "lookups_")
        # Restore training column order: the encoders pick columns by position, so a reordered
        # frame would silently feed e.g. year into hp.
        X = X[list(self.feature_names_in_)].copy()
        for col in self.columns:
            if not self.numeric_[col]:
                # A text column that is all-NaN in this batch (e.g. one app request) arrives as float.
                X[col] = X[col].astype("str")
            for level, lookup in zip(self.group_levels, self.lookups_[col]):
                missing = X[col].isna()
                if not missing.any():
                    break
                fill = self._key(X.loc[missing], level).map(lookup)
                X.loc[missing, col] = fill
            X[col] = X[col].fillna(self.global_[col])
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Pipeline wrapper around the stateless ``add_features``."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        return add_features(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        new = [f for f in NEW_FEATURES if f not in self.feature_names_in_]
        return np.asarray([*self.feature_names_in_, *new], dtype=object)


def build_preprocessor(kind: str = "tree") -> Pipeline:
    """Unfitted preprocessing pipeline: impute -> features -> encode."""
    if kind not in {"tree", "linear"}:
        raise ValueError(f"kind must be 'tree' or 'linear', got {kind!r}")

    if kind == "tree":
        numeric = ("numeric", "passthrough", NUMERIC_FEATURES_TREE)
    else:
        numeric = ("numeric", StandardScaler(), NUMERIC_FEATURES_LINEAR)

    encoders = ColumnTransformer(
        transformers=[
            numeric,
            ("flags", "passthrough", FLAG_FEATURES),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONEHOT_FEATURES),
            (
                "target",
                TargetEncoder(
                    target_type="continuous",
                    cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                ),
                TARGET_ENCODED_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("impute", GroupImputer()),
            ("features", FeatureBuilder()),
            ("encode", encoders),
        ]
    ).set_output(transform="pandas")
