"""Project-wide paths and constants shared by every pipeline stage."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "bulgaria_cars.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "bulgaria_cars_clean.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
CLEANING_REPORT_PATH = REPORTS_DIR / "cleaning_report.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"

IMAGES_DIR = PROJECT_ROOT / "images"
SHAP_SUMMARY_PATH = IMAGES_DIR / "shap_summary.png"
ACTUAL_VS_PREDICTED_PATH = IMAGES_DIR / "actual_vs_predicted.png"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "xgb_car_price_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

# Ages are measured from the scrape year, not today, so predictions don't drift.
REFERENCE_YEAR = 2026

RANDOM_STATE = 42
