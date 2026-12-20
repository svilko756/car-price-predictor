"""Project-wide paths and constants shared by every pipeline stage."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "autoscout24.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "autoscout24_clean.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
CLEANING_REPORT_PATH = REPORTS_DIR / "cleaning_report.json"

# The listings were scraped in 2021 (newest registration year in the data), so all
# age-based logic is measured relative to this year, not today's date. Using the
# current date would silently age every car by several years.
REFERENCE_YEAR = 2021

RANDOM_STATE = 42
