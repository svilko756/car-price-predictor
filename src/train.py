"""Stage 3: train, evaluate and explain the price models.

What this script does
---------------------
1. Loads the cleaned CSV and splits it 80/20 (random_state=42), stratified by price
   decile so both splits cover cheap and expensive cars in the same proportions.
2. Builds two end-to-end pipelines from ``src.features.build_preprocessor``:
       Ridge    : impute -> features -> one-hot / target-encode -> scale -> RidgeCV
       XGBoost  : impute -> features -> one-hot / target-encode -> XGBRegressor
   Every learned step (group imputer, encoders, scaler, model) lives inside the
   pipeline, so it is fitted on X_train only. The test set is touched once, at the end.
3. Compares the models with 5-fold cross-validation on the training set (this is what
   picks the "best" model; choosing on test scores would leak), then reports MAE,
   RMSE and R2 on the untouched test set, in euros.
4. Explains the XGBoost model with SHAP and saves the plots to images/.
5. Saves the selected pipeline plus metadata for the Streamlit app.

Why a log1p target
------------------
Price is extremely right-skewed (skew 12.5; median EUR 11k, max EUR 200k). Trained
on raw euros, the squared-error loss is dominated by a few expensive cars, and errors
are multiplicative in reality (EUR 1,000 off matters more on a EUR 5k car than on a
EUR 80k one). ``log1p(price)`` has skew 0.6 and turns those relative errors into
roughly constant ones. ``TransformedTargetRegressor`` applies log1p before fitting and
expm1 after predicting, so every reported metric is in plain euros.
(expm1 of a predicted log-mean estimates the median price, slightly below the mean.
That is a reasonable target for a "fair price" estimate.)

Usage
-----
    python -m src.train                  # full run (about a minute)
    python -m src.train --skip-cv        # skip cross-validation; select XGBoost
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from matplotlib.ticker import FuncFormatter
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import (
    ACTUAL_VS_PREDICTED_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    REFERENCE_YEAR,
    SHAP_SUMMARY_PATH,
)
from src.features import INPUT_FEATURES, TARGET, build_preprocessor

TEST_SIZE = 0.20
CV_FOLDS = 5
SHAP_SAMPLE_SIZE = 2_000

# Monotonic constraints: the predicted price may never rise when the car gets older
# or its mileage goes up, all else equal (-1 = non-increasing). Without them, the
# unconstrained model wobbled the "wrong" way between neighbouring years/mileages,
# which looks broken in the app's sliders. Measured by 5-fold CV on the training split:
#   no constraints                      MAE EUR 1,739
#   age + mileage (chosen)              MAE EUR 1,809  (+4%)
#   age + mileage + hp                  MAE EUR 1,950  (+12%)
# hp is left unconstrained: adding it cost three times as much accuracy, and its
# remaining wobbles mostly occur far outside a model's real hp range (the app warns).
MONOTONE_CONSTRAINTS = {"car_age": -1, "mileage": -1}

# XGBoost settings: many shallow-ish trees with a small learning rate, row and column
# subsampling and mild regularisation. A solid default for ~35k rows and 25 features;
# it does not overfit noticeably (CV and test scores agree), so no search is run.
XGB_PARAMS = dict(
    monotone_constraints=MONOTONE_CONSTRAINTS,
    n_estimators=1_200,
    learning_rate=0.03,
    max_depth=7,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
# Ridge chooses its own regularisation strength by efficient leave-one-out CV on the
# training data.
RIDGE_ALPHAS = np.logspace(-3, 3, 25)

# Chart styling (static PNG, light surface).
INK, INK_MUTED, GRID, SERIES = "#191919", "#666666", "#efefef", "#257de0"


# ======================================================================== data
def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(PROCESSED_DATA_PATH)
    return df[INPUT_FEATURES], df[TARGET]


def split(X: pd.DataFrame, y: pd.Series):
    """80/20 split, stratified on price deciles (uses y only to balance the split)."""
    price_decile = pd.qcut(y, q=10, labels=False, duplicates="drop")
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=price_decile
    )


# ======================================================================== models
def _log_target(pipeline: Pipeline) -> TransformedTargetRegressor:
    """Fit on log1p(price), predict in euros."""
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


def build_models() -> dict[str, TransformedTargetRegressor]:
    ridge = Pipeline([("pre", build_preprocessor("linear")), ("model", RidgeCV(alphas=RIDGE_ALPHAS))])
    xgb = Pipeline([("pre", build_preprocessor("tree")), ("model", XGBRegressor(**XGB_PARAMS))])
    return {"Ridge": _log_target(ridge), "XGBoost": _log_target(xgb)}


# ======================================================================== evaluation
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """All metrics in euros (or %), on the original price scale."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(100 * ape.mean()),
        "MedAPE_%": float(100 * np.median(ape)),
    }


def cross_validate_model(model, X_train, y_train) -> dict[str, float]:
    """5-fold CV on the training split only; every fold refits the whole pipeline."""
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model, X_train, y_train, cv=cv,
        scoring={"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"},
    )
    return {
        "MAE_mean": float(-scores["test_MAE"].mean()),
        "MAE_std": float(scores["test_MAE"].std()),
        "RMSE_mean": float(-scores["test_RMSE"].mean()),
        "R2_mean": float(scores["test_R2"].mean()),
    }


def mae_by_price_band(y_true, y_pred) -> dict[str, float]:
    bands = pd.cut(y_true, [0, 10_000, 30_000, np.inf], labels=["<10k", "10k-30k", ">30k"])
    err = (pd.Series(y_pred, index=y_true.index) - y_true).abs()
    return {str(k): float(v) for k, v in err.groupby(bands, observed=True).mean().items()}


def format_table(results: dict[str, dict], cv: dict[str, dict]) -> str:
    header = f"{'Model':<10}{'MAE (EUR)':>11}{'RMSE (EUR)':>12}{'R2':>8}{'MAPE':>8}{'MedAPE':>8}"
    if cv:
        header += f"{'CV MAE (EUR)':>20}"
    lines = ["", "TEST SET (n={:,})".format(results["_n_test"]), header, "-" * len(header)]
    for name, m in results.items():
        if name.startswith("_"):
            continue
        row = (f"{name:<10}{m['MAE']:>11,.0f}{m['RMSE']:>12,.0f}{m['R2']:>8.3f}"
               f"{m['MAPE_%']:>7.1f}%{m['MedAPE_%']:>7.1f}%")
        if name in cv:
            row += f"{cv[name]['MAE_mean']:>13,.0f} ± {cv[name]['MAE_std']:<4,.0f}"
        lines.append(row)
    return "\n".join(lines)


# ======================================================================== SHAP
PRETTY_NAMES = {
    "car_age": "Car age (years)",
    "km_per_year": "Km per year",
    "mileage": "Mileage (km)",
    "hp": "Horsepower",
    "is_electrified": "Electric / hybrid",
    "is_nearly_new": "Nearly new (pre-reg., demo, employee)",
    "make": "Make (target-encoded)",
    "make_model": "Make + model (target-encoded)",
}
PRETTY_PREFIXES = {"fuel_": "Fuel: ", "gear_": "Gearbox: ", "offerType_": "Offer: ", "brand_tier_": "Tier: "}


def pretty_name(col: str) -> str:
    if col in PRETTY_NAMES:
        return PRETTY_NAMES[col]
    for prefix, label in PRETTY_PREFIXES.items():
        if col.startswith(prefix):
            return label + col.removeprefix(prefix)
    return col


def explain(model: TransformedTargetRegressor, X_test: pd.DataFrame) -> tuple[shap.Explanation, pd.DataFrame]:
    """SHAP values for a random sample of the test set, in log-price units."""
    pipeline = model.regressor_  # fitted on train only
    preprocess, booster = pipeline.named_steps["pre"], pipeline.named_steps["model"]
    sample = X_test.sample(min(SHAP_SAMPLE_SIZE, len(X_test)), random_state=RANDOM_STATE)
    X_enc = preprocess.transform(sample)
    raw = shap.TreeExplainer(booster)(X_enc)
    explanation = shap.Explanation(
        values=raw.values, base_values=raw.base_values, data=raw.data,
        feature_names=[pretty_name(c) for c in X_enc.columns],
    )
    mean_abs = np.abs(raw.values).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": X_enc.columns, "label": explanation.feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    # A SHAP value of s in log space multiplies the price by exp(s).
    importance["approx_price_effect_%"] = 100 * (np.exp(importance["mean_abs_shap"]) - 1)
    return explanation, importance


def plot_shap_summary(explanation: shap.Explanation, path) -> None:
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=15, show=False, plot_size=(10, 7.5))
    ax = plt.gca()
    ax.set_xlabel("SHAP value: impact on log(price)   (+0.10 ≈ +10.5% price)", color=INK)
    ax.set_title("What drives the XGBoost price prediction (test sample, n={:,})".format(len(explanation.values)),
                 color=INK, fontsize=13, loc="left", pad=12)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close("all")


def plot_actual_vs_predicted(y_true: pd.Series, y_pred: np.ndarray, metrics: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=200)
    values = np.concatenate([np.asarray(y_true, float), np.asarray(y_pred, float)])
    lo, hi = values.min() * 0.85, values.max() * 1.15
    ax.plot([lo, hi], [lo, hi], color=INK_MUTED, lw=1, zorder=1, label="Perfect prediction")
    ax.scatter(y_true, y_pred, s=8, alpha=0.25, color=SERIES, edgecolors="none", zorder=2,
               label="Test car")
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
    euro = FuncFormatter(lambda v, _: f"€{v / 1000:,.0f}k" if v >= 1000 else f"€{v:,.0f}")
    ax.xaxis.set_major_formatter(euro)
    ax.yaxis.set_major_formatter(euro)
    ax.set_xlabel("Actual price (log scale)", color=INK)
    ax.set_ylabel("Predicted price (log scale)", color=INK)
    ax.set_title(f"XGBoost: actual vs. predicted price (test set, n={len(y_true):,})",
                 color=INK, fontsize=12, loc="left", pad=10)
    ax.grid(True, which="major", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED)
    ax.text(0.04, 0.96,
            f"MAE   €{metrics['MAE']:,.0f}\nRMSE  €{metrics['RMSE']:,.0f}\nR²    {metrics['R2']:.3f}",
            transform=ax.transAxes, va="top", ha="left", family="monospace", fontsize=10, color=INK,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=GRID))
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ======================================================================== app metadata
def build_metadata(X_train: pd.DataFrame, y_train: pd.Series, model_name: str, test_metrics: dict,
                   cv_metrics: dict, interval: dict, importance: pd.DataFrame) -> dict:
    """Everything the Streamlit app needs for inputs, defaults and caveats.

    Computed from the TRAINING split only, so it describes what the model has seen.
    """
    train = X_train.assign(price=y_train)
    makes: dict[str, dict] = {}
    for (make, model), g in train.groupby(["make", "model"]):
        entry = makes.setdefault(make, {"models": {}})
        entry["models"][model] = {
            "n_listings": int(len(g)),
            "hp_median": float(g["hp"].median()) if g["hp"].notna().any() else None,
            "hp_min": float(g["hp"].min()) if g["hp"].notna().any() else None,
            "hp_max": float(g["hp"].max()) if g["hp"].notna().any() else None,
            "fuel_mode": g["fuel"].mode().iloc[0] if g["fuel"].notna().any() else None,
            "gear_mode": g["gear"].mode().iloc[0] if g["gear"].notna().any() else None,
            "year_min": int(g["year"].min()),
            "year_max": int(g["year"].max()),
        }
    for make, entry in makes.items():
        entry["n_listings"] = sum(m["n_listings"] for m in entry["models"].values())

    def rng(col):
        return {"min": float(train[col].min()), "max": float(train[col].max()),
                "median": float(train[col].median()), "p99": float(train[col].quantile(0.99))}

    return {
        "model_name": model_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_year": REFERENCE_YEAR,
        "n_train": int(len(X_train)),
        "input_features": INPUT_FEATURES,
        "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "shap": shap.__version__},
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        # Multiply a prediction by these to get an 80% range (from test-set residuals).
        "prediction_interval_80": interval,
        "options": {
            "fuel": sorted(train["fuel"].dropna().unique().tolist()),
            "gear": sorted(train["gear"].dropna().unique().tolist()),
            "offerType": sorted(train["offerType"].unique().tolist()),
        },
        "ranges": {col: rng(col) for col in ("year", "mileage", "hp", "price")},
        "top_features": importance.head(10)[["feature", "label", "mean_abs_shap"]].to_dict("records"),
        "makes": dict(sorted(makes.items())),
    }


# ======================================================================== main
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the car price models.")
    parser.add_argument("--skip-cv", action="store_true", help="skip CV; select XGBoost directly")
    args = parser.parse_args(argv)
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    log(f"Loaded {len(X):,} rows -> train {len(X_train):,} / test {len(X_test):,}")

    models = build_models()

    cv_metrics: dict[str, dict] = {}
    if not args.skip_cv:
        for name, model in models.items():
            log(f"{CV_FOLDS}-fold CV on train: {name} ...")
            cv_metrics[name] = cross_validate_model(model, X_train, y_train)
        best_name = min(cv_metrics, key=lambda n: cv_metrics[n]["MAE_mean"])
        log(f"Selected by CV MAE: {best_name}")
    else:
        best_name = "XGBoost"

    test_metrics: dict = {"_n_test": len(X_test)}
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        log(f"Fitting {name} on the full training split ...")
        model.fit(X_train, y_train)
        predictions[name] = model.predict(X_test)  # first and only use of the test set
        test_metrics[name] = regression_metrics(y_test, predictions[name])
        test_metrics[name]["MAE_by_price_band"] = mae_by_price_band(y_test, predictions[name])

    alpha = models["Ridge"].regressor_.named_steps["model"].alpha_
    log(f"Ridge chose alpha = {alpha:.3g}")

    best = models[best_name]
    ratio = y_test.to_numpy() / predictions[best_name]
    interval = {"low_multiplier": float(np.quantile(ratio, 0.10)),
                "high_multiplier": float(np.quantile(ratio, 0.90))}

    log("Computing SHAP values for XGBoost ...")
    explanation, importance = explain(models["XGBoost"], X_test)

    SHAP_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    plot_shap_summary(explanation, SHAP_SUMMARY_PATH)
    plot_actual_vs_predicted(y_test, predictions["XGBoost"], test_metrics["XGBoost"], ACTUAL_VS_PREDICTED_PATH)
    log(f"Saved plots -> {SHAP_SUMMARY_PATH.parent}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH, compress=3)
    public_test = {k: v for k, v in test_metrics.items() if not k.startswith("_")}
    metadata = build_metadata(X_train, y_train, best_name, public_test[best_name],
                              cv_metrics.get(best_name, {}), interval, importance)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(
        {"n_train": len(X_train), "n_test": len(X_test), "selected_model": best_name,
         "ridge_alpha": float(alpha), "xgb_params": XGB_PARAMS, "cv": cv_metrics, "test": public_test,
         "shap_importance": importance.to_dict("records")}, indent=2))
    log(f"Saved {best_name} pipeline -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

    print(format_table(test_metrics, cv_metrics))
    print("\nMAE by price band (EUR):")
    for name in models:
        bands = test_metrics[name]["MAE_by_price_band"]
        print(f"  {name:<10}" + "  ".join(f"{k}: {v:>7,.0f}" for k, v in bands.items()))
    print(f"\n80% of test cars sell within x{interval['low_multiplier']:.2f} to "
          f"x{interval['high_multiplier']:.2f} of the {best_name} prediction")
    print("\nTop 10 features by mean |SHAP| (XGBoost, log-price units):")
    for i, r in importance.head(10).iterrows():
        print(f"  {i + 1:>2}. {r['label']:<40} {r['mean_abs_shap']:.3f}  (≈ ±{r['approx_price_effect_%']:.1f}% price)")


if __name__ == "__main__":
    main()
