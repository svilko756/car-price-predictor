"""Stage 2: feature engineering.

The module has two layers, split by whether a step *learns* anything from data:

1. Row-level features (``add_features``): every new column is computed from the
   same row's values plus fixed constants (reference year, a hand-written brand-tier
   table). No statistics over other rows are involved, so it is safe to run on the
   full dataset, and it gives identical results for training rows, test rows and a
   single car typed into the Streamlit app.

2. Learned transformers (``GroupImputer``, and the encoders/scaler assembled in
   ``build_preprocessor``): these compute statistics (group medians, modes, target
   means, means/stds). They are scikit-learn estimators and must ONLY be fitted inside
   a Pipeline on ``X_train`` (Step 3). Nothing in this module fits them at import time
   or on the full CSV.

Pipeline order used in Step 3::

    GroupImputer        fill hp / fuel / gear from train-only group statistics
    -> FeatureBuilder   add_features() (stateless)
    -> ColumnTransformer
         numeric        passthrough (trees) or StandardScaler (linear)
         flags          passthrough
         low-cardinal.  OneHotEncoder(handle_unknown="ignore")
         high-cardinal. TargetEncoder (internally cross-fitted)
    -> model

Imputation runs *before* feature building so derived features (``log_hp``,
``is_electrified``) are computed from complete values.
"""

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
# The raw columns a caller (train.py, the Streamlit app) must provide; everything else
# is derived inside the pipeline.
INPUT_FEATURES = ["mileage", "make", "model", "fuel", "gear", "offerType", "hp", "year"]

# --------------------------------------------------------------------------------------
# Brand tiers: a fixed domain mapping (market positioning), NOT derived from prices in
# the data. Names follow the dataset's spelling, which truncates some brands
# ("Land" = Land Rover, "Aston" = Aston Martin, "Alfa" = Alfa Romeo).
# --------------------------------------------------------------------------------------
BRAND_TIERS: dict[str, set[str]] = {
    "budget": {
        "Dacia", "Lada", "Chevrolet", "Daihatsu", "Suzuki", "Mitsubishi", "SsangYong",
        "Lancia", "Brilliance", "Baic", "DFSK",
    },
    "mainstream": {
        "Volkswagen", "Opel", "Ford", "Skoda", "Renault", "SEAT", "Hyundai", "Fiat",
        "Toyota", "Peugeot", "Kia", "smart", "Citroen", "Nissan", "Mazda", "Honda",
        "Subaru", "MINI", "Jeep", "Abarth", "Alfa", "Alfa Romeo", "Chrysler", "Dodge",
        "Isuzu", "Iveco", "Cupra", "RAM",
    },
    "premium": {
        "Audi", "BMW", "Mercedes-Benz", "Volvo", "Lexus", "Jaguar", "Land", "Land Rover",
        "Infiniti", "DS", "Cadillac", "Tesla", "Polestar", "Alpina", "Alpine", "FISKER",
    },
    # Luxury and sports-car makers: a different depreciation regime (some even hold
    # value), so they get their own tier instead of being lumped in with "premium".
    "luxury": {
        "Porsche", "Maserati", "Bentley", "Ferrari", "Lamborghini", "McLaren",
        "Rolls-Royce", "Maybach", "Aston", "Aston Martin", "Morgan", "Corvette", "9ff",
    },
}
MAKE_TO_TIER = {make: tier for tier, makes in BRAND_TIERS.items() for make in makes}
# Makes not in the table (none in the current data) fall back to the largest tier.
DEFAULT_TIER = "mainstream"

ELECTRIFIED_FUELS = {"Electric", "Hybrid-Petrol", "Hybrid-Diesel"}
NEARLY_NEW_OFFER_TYPES = {"Pre-registered", "Demonstration", "Employee's car"}

# Joins make and model into one key. Model names alone are ambiguous: 10 of them
# appear under more than one make (e.g. "Unknown").
MAKE_MODEL_SEP = " | "

# --------------------------------------------------------------------------------------
# Feature groups consumed by build_preprocessor() / Step 3
# --------------------------------------------------------------------------------------
NEW_FEATURES = [
    "car_age", "km_per_year", "log_mileage", "log_hp",
    "brand_tier", "is_electrified", "is_nearly_new", "make_model",
]
# Trees are invariant to monotonic transforms, so they get raw hp/mileage (easier to
# read in SHAP plots). The linear model gets logs, because log-price is closer to
# linear in log(hp) and log(mileage).
#
# km_per_year is deliberately left out of the tree model: XGBoost has monotonic
# constraints on car_age and mileage (see train.py), and km_per_year is derived from
# both, so it could push the price back the "wrong" way (an older car with the same
# mileage has a lower km_per_year). Without it, the constraints are a hard guarantee:
# price never rises with age or mileage. It added only ~1% (mean |SHAP|) anyway.
NUMERIC_FEATURES_TREE = ["car_age", "mileage", "hp"]
NUMERIC_FEATURES_LINEAR = ["car_age", "km_per_year", "log_mileage", "log_hp"]
FLAG_FEATURES = ["is_electrified", "is_nearly_new"]
ONEHOT_FEATURES = ["fuel", "gear", "offerType", "brand_tier"]
TARGET_ENCODED_FEATURES = ["make", "make_model"]  # 60+ makes, ~850 make/model pairs


# ======================================================================================
# 1. Row-level features (stateless, leakage-free)
# ======================================================================================
def car_age(year: pd.Series) -> pd.Series:
    """Age in whole years at scrape time: REFERENCE_YEAR - year, never negative.

    REFERENCE_YEAR is 2021, the newest registration year in the data and the year the
    listings were collected. Measuring against today's date would add the same constant
    to every car in training, but a different, ever-growing one in the app, so
    predictions would drift with the calendar.
    """
    return (REFERENCE_YEAR - year).clip(lower=0)


def km_per_year(mileage: pd.Series, age: pd.Series) -> pd.Series:
    """Average annual mileage. Age is floored at 1, so cars from the reference year
    (age 0) are treated as one year old and never cause a division by zero."""
    return mileage / age.clip(lower=1)


def brand_tier(make: pd.Series) -> pd.Series:
    """budget / mainstream / premium / luxury from the fixed BRAND_TIERS table."""
    return make.map(MAKE_TO_TIER).fillna(DEFAULT_TIER).astype("str")


def is_electrified(fuel: pd.Series) -> pd.Series:
    """1.0 for electric and hybrid cars, 0.0 otherwise, NaN if fuel is unknown.

    Float rather than int so that missing fuel stays missing instead of silently
    becoming "not electrified". In the pipeline fuel is imputed first, so it is never
    NaN there.
    """
    return fuel.isin(ELECTRIFIED_FUELS).astype("float64").where(fuel.notna())


def is_nearly_new(offer_type: pd.Series) -> pd.Series:
    """1 for pre-registered, demonstration and employee cars, which are typically
    under a year old with very low mileage and price close to new."""
    return offer_type.isin(NEARLY_NEW_OFFER_TYPES).astype("int64")


def make_model(make: pd.Series, model: pd.Series) -> pd.Series:
    """Unambiguous model key, e.g. "Volkswagen | Golf"."""
    return make.astype("str") + MAKE_MODEL_SEP + model.astype("str")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with all row-level features added.

    Missing ``hp`` / ``fuel`` propagate as NaN into ``log_hp`` / ``is_electrified``
    rather than being guessed here.
    """
    out = df.copy()
    out["car_age"] = car_age(out["year"])
    out["km_per_year"] = km_per_year(out["mileage"], out["car_age"])
    # log1p handles mileage == 0 (pre-registered cars).
    out["log_mileage"] = np.log1p(out["mileage"])
    out["log_hp"] = np.log(out["hp"])  # hp >= 30 after cleaning, so no log(0)
    out["brand_tier"] = brand_tier(out["make"])
    out["is_electrified"] = is_electrified(out["fuel"])
    out["is_nearly_new"] = is_nearly_new(out["offerType"])
    out["make_model"] = make_model(out["make"], out["model"])
    return out


# ======================================================================================
# 2. Learned transformers (fit on X_train ONLY, inside a Pipeline)
# ======================================================================================
class GroupImputer(BaseEstimator, TransformerMixin):
    """Fill missing values from statistics of increasingly broad groups.

    For each column in ``columns``, a missing value is filled with the statistic of
    the first group level that has one, e.g. the median ``hp`` of the same
    (make, model), else the same make, else the whole training set. Numeric columns
    use the median, other columns the most frequent value (ties broken
    alphabetically, so results are deterministic).

    Every statistic is learned in ``fit`` and stored, so ``transform`` on test data or
    a single app request only *reads* training-set values. Groups never seen during
    fit fall through to the next level, so unseen models or makes are handled.

    Parameters
    ----------
    columns : columns to impute.
    group_levels : group keys from most to least specific. The global statistic is
        always used as the last resort.
    min_group_size : a group needs at least this many non-missing training values for
        its statistic to be trusted; smaller groups fall through to the next level.
    """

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
        """One string key per row for a group level (works for 1 or more columns)."""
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
        X = X.copy()
        for col in self.columns:
            if not self.numeric_[col]:
                # A text column that is all-NaN in this batch (e.g. a single app request)
                # arrives as float; cast it so text fill values can be written.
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
    """Pipeline wrapper around the stateless ``add_features``. ``fit`` learns nothing;
    it only records column names so the pipeline can report feature names."""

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
    """Unfitted preprocessing pipeline: impute -> features -> encode.

    ``kind="tree"`` keeps raw numeric scales (for XGBoost). ``kind="linear"`` uses log
    features and standard scaling (for Ridge). Nothing is fitted here; call
    ``.fit(X_train, y_train)`` in Step 3, usually as part of a model Pipeline.

    TargetEncoder fits with internal K-fold cross-fitting in ``fit_transform``, so a
    training row's own price never feeds its own encoding; at predict time it uses the
    means learned from the whole training split.
    """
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
