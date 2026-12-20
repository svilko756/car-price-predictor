"""Stage 1: structural cleaning of the raw AutoScout24 listings.

Design principle (data-leakage prevention)
------------------------------------------
Every rule in this module is *stateless*: it decides about a row using only that
row's own values and fixed, hand-chosen thresholds. Nothing here is learned from the
data distribution (no medians, means, modes or quantiles), so running it on the full
dataset before the train/test split cannot leak information from test rows into
training.

Consequently, missing values in ``hp``, ``fuel`` and ``gear`` are deliberately left as
``NaN``. They are imputed later, inside the sklearn pipeline, from statistics fitted on
the training split only (median ``hp`` per make/model, etc.).

The one exception is the canonical spelling chosen for case variants of a label
(e.g. "Punto EVO" -> "Punto Evo"), which picks the most frequent spelling. That uses
no target or numeric information and only affects how a category is written.

Usage
-----
    python -m src.cleaning                       # default paths from src/config.py
    python -m src.cleaning --input X.csv --output Y.csv
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLEANING_REPORT_PATH, PROCESSED_DATA_PATH, RAW_DATA_PATH, REFERENCE_YEAR

# --------------------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------------------
TEXT_COLUMNS = ["make", "model", "fuel", "gear", "offerType"]
NUMERIC_COLUMNS = ["mileage", "price", "hp", "year"]
EXPECTED_COLUMNS = ["mileage", "make", "model", "fuel", "gear", "offerType", "price", "hp", "year"]

# --------------------------------------------------------------------------------------
# Label normalisation (fixed domain mappings, not learned from frequencies)
# --------------------------------------------------------------------------------------
MISSING_FUEL_TOKEN = "-/- (Fuel)"  # AutoScout24's placeholder for "not specified"
FUEL_MAP = {
    "Electric/Gasoline": "Hybrid-Petrol",
    "Electric/Diesel": "Hybrid-Diesel",
    # A handful of rows each; too few to learn from as separate categories.
    "Ethanol": "Other",
    "Hydrogen": "Other",
    "Others": "Other",
}
# Only 56 rows; semi-automatics (automated manuals, DCT-like) price like automatics.
GEAR_MAP = {"Semi-automatic": "Automatic"}
# No information about the model: a constant label keeps the row usable. It is a fixed
# value, not a statistic, so it is leakage-free.
UNKNOWN_MODEL = "Unknown"

# --------------------------------------------------------------------------------------
# Scope: what counts as a "used passenger car" for this model
# --------------------------------------------------------------------------------------
# Listings that are not passenger cars at all (trailers, caravans, trucks) or have no
# identifiable manufacturer ("Others").
NON_CAR_MAKES = {"Trailer-Anhänger", "Caravans-Wohnm", "Trucks-Lkw", "DAF", "Others"}
# Quadricycles (EU class L6e/L7e "microcars") and three-wheelers: legally not passenger
# cars, 5-20 hp, driven without a full licence, a separate market with its own pricing.
QUADRICYCLE_MAKES = {"Aixam", "Ligier", "Microcar", "Estrima", "Tazzari", "Zhidou", "Piaggio"}
QUADRICYCLE_MODELS = {("Renault", "Twizy")}
# Only 13 rows of brand-new cars: too few to learn a separate price level from.
EXCLUDED_OFFER_TYPES = {"New"}

# --------------------------------------------------------------------------------------
# Outlier thresholds (real-world plausibility, chosen by hand, documented)
# --------------------------------------------------------------------------------------
# Price: the cheapest roadworthy listings on German marketplaces start around EUR 1,000;
# anything lower is usually a parts car, a placeholder or a deposit. Above EUR 200,000
# the data is a few dozen hypercars (Ferrari, Maybach, Lamborghini) with almost no
# comparable listings, so the model would just memorise them. The project is explicitly
# scoped to the mainstream market.
MIN_PRICE = 1_000
MAX_PRICE = 200_000

# Year: no registration can be newer than the scrape year. The lower bound is a sanity
# guard; the dataset itself only covers 2011-2021.
MIN_YEAR = 1990
MAX_YEAR = REFERENCE_YEAR

# Mileage: long-haul diesels can reach 500,000 km, but values above that are dominated by
# placeholders such as 999,999 and 1,111,111.
MAX_MILEAGE = 500_000
# A heavily used taxi or sales-rep car covers 50-60k km per year. Beyond that the
# mileage or year is almost certainly mistyped. Age is floored at 1 so that cars from the
# reference year are treated as one year old (no division by zero).
MAX_KM_PER_YEAR = 60_000
# A car sold as "Used" that is 3+ years old with < 1,000 km is almost always an entry
# error (mileage typed in thousands, or a placeholder). Pre-registered, demonstration
# and employee cars legitimately have near-zero mileage, so they are not affected.
USED_MIN_AGE_FOR_MILEAGE_CHECK = 3
USED_MIN_PLAUSIBLE_MILEAGE = 1_000

# Horsepower: after quadricycles are removed, the weakest real passenger cars in the
# data have just over 40 hp (small EVs such as the electric smart forTwo or Fiat
# Fiorino). Values below 30 are entry errors (1 hp Megane, 5 hp Kona).
# These rows are kept and hp is set to NaN, because price, make, model and year are
# still valid; the training pipeline imputes hp after the split.
MIN_PLAUSIBLE_HP = 30
MAX_PLAUSIBLE_HP = 1_000  # guard only; the strongest car in the data has 850 hp


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
@dataclass
class RuleResult:
    rule: str
    rows_dropped: int
    rows_remaining: int


@dataclass
class CleaningReport:
    rows_before: int = 0
    rows_after: int = 0
    drop_rules: list[RuleResult] = field(default_factory=list)
    values_set_to_nan: dict[str, int] = field(default_factory=dict)
    labels_relabelled: dict[str, int] = field(default_factory=dict)
    missing_after: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def load_raw(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and check that it has the expected columns."""
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    return df[EXPECTED_COLUMNS]


# --------------------------------------------------------------------------------------
# Standardisation (changes values, never drops rows)
# --------------------------------------------------------------------------------------
def _unify_case_variants(s: pd.Series) -> pd.Series:
    """Map every case/spacing variant of a label to its most frequent spelling.

    Title-casing would break brand names ("BMW" -> "Bmw", "smart" -> "Smart"), so
    instead variants that differ only by case are grouped and the dominant spelling
    wins, e.g. {"Punto Evo": 81, "Punto EVO": 1} -> "Punto Evo".
    """
    key = s.str.lower()
    canonical = s.groupby(key).agg(lambda spellings: spellings.value_counts().idxmax())
    return key.map(canonical).astype("str")  # stays str even if every value is NaN


def standardize_text(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Trim and normalise text columns, map labels to a consistent vocabulary."""
    df = df.copy()
    for col in TEXT_COLUMNS:
        # Cast to pandas' string dtype first (keeps NaN as missing), so a column that is
        # entirely empty and was read as float still works. Then trim and collapse
        # internal runs of whitespace; empty strings become NaN.
        df[col] = df[col].astype("str").str.strip().str.replace(r"\s+", " ", regex=True).replace("", np.nan)

    for col in ("make", "model"):
        df[col] = _unify_case_variants(df[col])

    before_fuel, before_gear = df["fuel"].copy(), df["gear"].copy()
    df["fuel"] = df["fuel"].replace(MISSING_FUEL_TOKEN, np.nan).replace(FUEL_MAP)
    df["gear"] = df["gear"].replace(GEAR_MAP)

    model_missing = df["model"].isna()
    df["model"] = df["model"].fillna(UNKNOWN_MODEL)

    if report is not None:
        report.values_set_to_nan["fuel_placeholder"] = int((before_fuel == MISSING_FUEL_TOKEN).sum())
        report.labels_relabelled["fuel"] = int(
            (before_fuel.isin(FUEL_MAP.keys())).sum()
        )
        report.labels_relabelled["gear"] = int((before_gear.isin(GEAR_MAP.keys())).sum())
        report.labels_relabelled["model_missing_to_unknown"] = int(model_missing.sum())
    return df


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric columns; unparsable values become NaN (handled by the rules)."""
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["hp"] = df["hp"].astype("float64")  # float so it can hold NaN
    return df


# --------------------------------------------------------------------------------------
# Drop rules: each returns a boolean mask of rows to DROP. Pure functions, easy to test.
# --------------------------------------------------------------------------------------
def _car_age(df: pd.DataFrame) -> pd.Series:
    """Age in whole years relative to the scrape year (floored at 1)."""
    return (REFERENCE_YEAR - df["year"]).clip(lower=1)


def is_duplicate(df: pd.DataFrame) -> pd.Series:
    """Exact duplicates across all columns (first occurrence is kept).

    Run after standardisation so rows differing only by whitespace/case also match.
    Removing them before the split prevents identical rows in both train and test.
    """
    return df.duplicated(keep="first")


def is_out_of_scope(df: pd.DataFrame) -> pd.Series:
    """Non-cars, quadricycles and the tiny 'New' offer type."""
    quadricycle_model = pd.Series(False, index=df.index)
    for make, model in QUADRICYCLE_MODELS:
        quadricycle_model |= (df["make"] == make) & (df["model"] == model)
    return (
        df["make"].isin(NON_CAR_MAKES)
        | df["make"].isin(QUADRICYCLE_MAKES)
        | quadricycle_model
        | df["offerType"].isin(EXCLUDED_OFFER_TYPES)
    )


def is_invalid_price(df: pd.DataFrame) -> pd.Series:
    """Missing price, or outside [MIN_PRICE, MAX_PRICE]."""
    return ~df["price"].between(MIN_PRICE, MAX_PRICE)  # NaN -> False -> dropped


def is_invalid_year(df: pd.DataFrame) -> pd.Series:
    """Missing year, or outside [MIN_YEAR, MAX_YEAR]."""
    return ~df["year"].between(MIN_YEAR, MAX_YEAR)


def is_invalid_mileage(df: pd.DataFrame) -> pd.Series:
    """Missing, negative, or above MAX_MILEAGE."""
    return ~df["mileage"].between(0, MAX_MILEAGE)


def is_implausible_km_per_year(df: pd.DataFrame) -> pd.Series:
    """More than MAX_KM_PER_YEAR km driven per year of age."""
    return df["mileage"] / _car_age(df) > MAX_KM_PER_YEAR


def is_used_with_implausibly_low_mileage(df: pd.DataFrame) -> pd.Series:
    """'Used' cars at least 3 years old with under 1,000 km."""
    return (
        (df["offerType"] == "Used")
        & (REFERENCE_YEAR - df["year"] >= USED_MIN_AGE_FOR_MILEAGE_CHECK)
        & (df["mileage"] < USED_MIN_PLAUSIBLE_MILEAGE)
    )


# Order matters for the per-rule counts in the report: a row is attributed to the first
# rule that drops it. Duplicates go first so later counts refer to unique listings.
DROP_RULES: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("exact_duplicates", is_duplicate),
    ("out_of_scope (non-car, quadricycle, 'New')", is_out_of_scope),
    (f"price outside EUR {MIN_PRICE:,}-{MAX_PRICE:,}", is_invalid_price),
    (f"year outside {MIN_YEAR}-{MAX_YEAR}", is_invalid_year),
    (f"mileage outside 0-{MAX_MILEAGE:,} km", is_invalid_mileage),
    (f"over {MAX_KM_PER_YEAR:,} km per year", is_implausible_km_per_year),
    ("'Used', 3+ years old, under 1,000 km", is_used_with_implausibly_low_mileage),
]


def apply_drop_rules(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Apply every drop rule in order, logging how many rows each removes."""
    for name, rule in DROP_RULES:
        mask = rule(df).fillna(False).astype(bool)
        df = df.loc[~mask]
        if report is not None:
            report.drop_rules.append(RuleResult(name, int(mask.sum()), len(df)))
    return df


# --------------------------------------------------------------------------------------
# Null-out rules: implausible values become NaN instead of dropping the whole row.
# --------------------------------------------------------------------------------------
def null_implausible_hp(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Set hp outside [MIN_PLAUSIBLE_HP, MAX_PLAUSIBLE_HP] to NaN (imputed post-split)."""
    df = df.copy()
    bad = ~df["hp"].between(MIN_PLAUSIBLE_HP, MAX_PLAUSIBLE_HP) & df["hp"].notna()
    df.loc[bad, "hp"] = np.nan
    if report is not None:
        report.values_set_to_nan["hp_implausible"] = int(bad.sum())
    return df


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Run the full cleaning stage and return the clean frame plus a report."""
    report = CleaningReport(rows_before=len(df))
    df = standardize_text(df, report)
    df = enforce_dtypes(df)
    df = apply_drop_rules(df, report)
    df = null_implausible_hp(df, report)

    for col in ("mileage", "price", "year"):  # guaranteed non-null by the drop rules
        df[col] = df[col].astype("int64")
    df = df.reset_index(drop=True)

    report.rows_after = len(df)
    report.missing_after = {col: int(n) for col, n in df.isna().sum().items()}
    return df, report


def format_report(report: CleaningReport) -> str:
    """Human-readable summary for the console."""
    dropped = report.rows_before - report.rows_after
    lines = [
        "=" * 64,
        "CLEANING REPORT",
        "=" * 64,
        f"Rows before: {report.rows_before:>7,}",
        f"Rows after:  {report.rows_after:>7,}",
        f"Dropped:     {dropped:>7,}  ({dropped / report.rows_before:.1%})",
        "",
        f"{'Drop rule (applied in order)':<46}{'dropped':>8}{'left':>9}",
        "-" * 64,
    ]
    lines += [f"{r.rule:<46}{r.rows_dropped:>8,}{r.rows_remaining:>9,}" for r in report.drop_rules]
    lines += ["", "Values set to NaN (row kept, imputed after the split):"]
    lines += [f"  {k:<44}{v:>8,}" for k, v in report.values_set_to_nan.items()]
    lines += ["", "Labels mapped to a consistent vocabulary:"]
    lines += [f"  {k:<44}{v:>8,}" for k, v in report.labels_relabelled.items()]
    lines += ["", "Missing values remaining (left for the training pipeline):"]
    lines += [f"  {k:<44}{v:>8,}" for k, v in report.missing_after.items()]
    lines.append("=" * 64)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Clean the raw AutoScout24 dataset.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_PATH)
    parser.add_argument("--report", type=Path, default=CLEANING_REPORT_PATH)
    args = parser.parse_args(argv)

    clean_df, report = clean(load_raw(args.input))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(args.output, index=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report.to_dict(), indent=2))

    print(format_report(report))
    print(f"Clean data -> {args.output}")
    print(f"Report     -> {args.report}")


if __name__ == "__main__":
    main()
