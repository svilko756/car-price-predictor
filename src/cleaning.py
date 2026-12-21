"""Stage 1: structural cleaning of the raw Bulgarian listings (mobile.bg, 2026)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLEANING_REPORT_PATH, PROCESSED_DATA_PATH, RAW_DATA_PATH, REFERENCE_YEAR

RAW_COLUMN_RENAMES = {"mileage_km": "mileage"}
TEXT_COLUMNS = ["make", "model", "fuel", "gear", "currency"]
NUMERIC_COLUMNS = ["mileage", "price", "hp", "year"]
EXPECTED_COLUMNS = ["mileage", "make", "model", "fuel", "gear", "price", "currency", "hp", "year"]
OUTPUT_COLUMNS = ["mileage", "make", "model", "fuel", "gear", "price", "hp", "year"]

FUEL_MAP = {
    # Too few rows each to learn from as separate categories.
    "CNG": "Other",
    "Hydrogen": "Other",
}
# Semi-automatics (automated manuals) price like automatics.
GEAR_MAP = {"Semi-automatic": "Automatic"}
MAKE_MAP = {"VW": "Volkswagen", "Gmc": "GMC", "Mg": "MG", "DONGFENG": "Dongfeng", "Dr": "DR"}
# Bulgaria adopted the euro on 1 January 2026; leva prices use the fixed rate.
BGN_PER_EUR = 1.95583
EUR_PER_UNIT = {"EUR": 1.0, "BGN": 1 / BGN_PER_EUR}
# A fixed label, not a statistic, so it is leakage-free.
UNKNOWN_MODEL = "Unknown"

# mobile.bg's "Други" ("Other") make: no identifiable manufacturer.
NON_CAR_MAKES = {"Други", "Other", "Others"}
# Quadricycles and three-wheelers: not legally passenger cars, a market of their own.
QUADRICYCLE_MAKES = {"Aixam", "Ligier", "Microcar", "Estrima", "Tazzari", "Zhidou", "Piaggio"}
QUADRICYCLE_MODELS = {("Renault", "Twizy")}

# Under EUR 500: parts cars and placeholders. Over EUR 200k: too few supercars to learn.
MIN_PRICE = 500
MAX_PRICE = 200_000

# Pre-2000 cars are beaters or classics whose prices don't follow normal depreciation.
MIN_YEAR = 2000
MAX_YEAR = REFERENCE_YEAR

# Above 500,000 km is mostly placeholders such as 999,999.
MAX_MILEAGE = 500_000
# Even taxis rarely pass 60k km a year; beyond that the mileage or year is mistyped.
MAX_KM_PER_YEAR = 60_000
# A used car 3+ years old with under 1,000 km is almost always an entry error.
USED_MIN_AGE_FOR_MILEAGE_CHECK = 3
USED_MIN_PLAUSIBLE_MILEAGE = 1_000

# Under 30 hp is an entry error; hp is nulled (not dropped) and imputed after the split.
MIN_PLAUSIBLE_HP = 30
MAX_PLAUSIBLE_HP = 1_000  # guard only: above this the value is a typo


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


def load_raw(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=RAW_COLUMN_RENAMES)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    return df[EXPECTED_COLUMNS]


def _unify_case_variants(s: pd.Series) -> pd.Series:
    """Map every case/spacing variant of a label to its most frequent spelling."""
    key = s.str.lower()
    canonical = s.groupby(key).agg(lambda spellings: spellings.value_counts().idxmax())
    return key.map(canonical).astype("str")


def standardize_text(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Trim and normalise text columns, map labels to a consistent vocabulary."""
    df = df.copy()
    for col in TEXT_COLUMNS:
        # String dtype first, so an all-empty column read as float still works.
        df[col] = df[col].astype("str").str.strip().str.replace(r"\s+", " ", regex=True).replace("", np.nan)

    for col in ("make", "model"):
        df[col] = _unify_case_variants(df[col])

    before_make, before_fuel, before_gear = df["make"].copy(), df["fuel"].copy(), df["gear"].copy()
    df["make"] = df["make"].replace(MAKE_MAP)
    df["fuel"] = df["fuel"].replace(FUEL_MAP)
    df["gear"] = df["gear"].replace(GEAR_MAP)
    df["currency"] = df["currency"].str.upper()

    model_missing = df["model"].isna()
    df["model"] = df["model"].fillna(UNKNOWN_MODEL)

    if report is not None:
        report.labels_relabelled["make"] = int((before_make.isin(MAKE_MAP.keys())).sum())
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
    df["hp"] = df["hp"].astype("float64")
    return df


def convert_price_to_eur(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Express every price in EUR using fixed rates (no market data, so leakage-free)."""
    df = df.copy()
    rate = df["currency"].map(EUR_PER_UNIT)
    converted = df["currency"].eq("BGN").fillna(False)
    df["price"] = (df["price"] * rate).round()
    df["currency"] = np.where(rate.notna(), "EUR", df["currency"])
    if report is not None:
        report.labels_relabelled["price_bgn_to_eur"] = int(converted.sum())
    return df


def _car_age(df: pd.DataFrame) -> pd.Series:
    """Age in whole years relative to the scrape year (floored at 1)."""
    return (REFERENCE_YEAR - df["year"]).clip(lower=1)


def is_duplicate(df: pd.DataFrame) -> pd.Series:
    """Exact duplicates across all columns (first occurrence is kept)."""
    return df.duplicated(keep="first")


def is_out_of_scope(df: pd.DataFrame) -> pd.Series:
    """Listings with no real make, and quadricycles."""
    quadricycle_model = pd.Series(False, index=df.index)
    for make, model in QUADRICYCLE_MODELS:
        quadricycle_model |= (df["make"] == make) & (df["model"] == model)
    return (
        df["make"].isin(NON_CAR_MAKES)
        | df["make"].isin(QUADRICYCLE_MAKES)
        | quadricycle_model
    )


def is_invalid_price(df: pd.DataFrame) -> pd.Series:
    """Missing price (or unknown currency), or outside [MIN_PRICE, MAX_PRICE] EUR."""
    return ~df["price"].between(MIN_PRICE, MAX_PRICE)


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
    """Cars at least 3 years old with under 1,000 km (all listings are used cars)."""
    return (
        (REFERENCE_YEAR - df["year"] >= USED_MIN_AGE_FOR_MILEAGE_CHECK)
        & (df["mileage"] < USED_MIN_PLAUSIBLE_MILEAGE)
    )


# Order matters: each row is counted under the first rule that drops it.
DROP_RULES: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("exact_duplicates", is_duplicate),
    ("out_of_scope (no real make, quadricycle)", is_out_of_scope),
    (f"price outside EUR {MIN_PRICE:,}-{MAX_PRICE:,}", is_invalid_price),
    (f"year outside {MIN_YEAR}-{MAX_YEAR}", is_invalid_year),
    (f"mileage outside 0-{MAX_MILEAGE:,} km", is_invalid_mileage),
    (f"over {MAX_KM_PER_YEAR:,} km per year", is_implausible_km_per_year),
    ("3+ years old, under 1,000 km", is_used_with_implausibly_low_mileage),
]


def apply_drop_rules(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    for name, rule in DROP_RULES:
        mask = rule(df).fillna(False).astype(bool)
        df = df.loc[~mask]
        if report is not None:
            report.drop_rules.append(RuleResult(name, int(mask.sum()), len(df)))
    return df


def null_implausible_hp(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Set hp outside [MIN_PLAUSIBLE_HP, MAX_PLAUSIBLE_HP] to NaN (imputed post-split)."""
    df = df.copy()
    bad = ~df["hp"].between(MIN_PLAUSIBLE_HP, MAX_PLAUSIBLE_HP) & df["hp"].notna()
    df.loc[bad, "hp"] = np.nan
    if report is not None:
        report.values_set_to_nan["hp_implausible"] = int(bad.sum())
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    report = CleaningReport(rows_before=len(df))
    df = standardize_text(df, report)
    df = enforce_dtypes(df)
    df = convert_price_to_eur(df, report)
    df = apply_drop_rules(df, report)
    df = null_implausible_hp(df, report)

    for col in ("mileage", "price", "year"):
        df[col] = df[col].astype("int64")
    df = df[OUTPUT_COLUMNS].reset_index(drop=True)

    report.rows_after = len(df)
    report.missing_after = {col: int(n) for col, n in df.isna().sum().items()}
    return df, report


def format_report(report: CleaningReport) -> str:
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
    parser = argparse.ArgumentParser(description="Clean the raw mobile.bg listings.")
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
