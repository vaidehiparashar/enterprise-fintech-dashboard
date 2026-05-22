"""
clean_expenses.py
-----------------
Enterprise-grade ERP finance migration cleaning pipeline.

Transforms a raw expenses CSV into a cleaned dataset, a flagged-transactions
extract, and a JSON quality report — ready for downstream classification and
PostgreSQL loading.

Stages:
    1. Date normalisation
    2. Currency extraction & INR conversion
    3. Department & vendor normalisation
    4. Personal expense detection
    5. Duplicate detection
    6. Flag generation & quality reporting
    7. Export

Usage:
    python clean_expenses.py [input_file] [output_dir]

    Defaults: dirty_expenses.csv → outputs/
    Env vars: INPUT_FILE, OUTPUT_DIR override positional args.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATE_FORMATS: List[str] = [
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
]

EXCHANGE_RATES: Dict[str, float] = {
    "INR": 1.00,
    "USD": 83.50,
    "EUR": 91.20,
    "GBP": 106.40,
    "SGD": 62.30,
    "AED": 22.73,
    "JPY": 0.56,
    "MYR": 19.20,
    "AUD": 54.30,
    "CAD": 61.80,
    "QAR": 22.90,
}

DEPARTMENT_MAP: Dict[str, str] = {
    "engg":        "Engineering",
    "engineering": "Engineering",
    "sales":       "Sales",
    "hr":          "HR",
    "finance":     "Finance",
    "marketing":   "Marketing",
    "ops":         "Operations",
    "devops":      "DevOps",
    "qa":          "QA",
    "it":          "IT",
}

VENDOR_MAP: Dict[str, str] = {
    "aws":          "Amazon Web Services",
    "amazon aws":   "Amazon Web Services",
    "gcp":          "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "azure":        "Microsoft Azure",
    "uber":         "Uber Technologies",
    "zoom":         "Zoom Video Communications",
    "swiggy":       "Swiggy",
    "zomato":       "Zomato",
}

PERSONAL_KEYWORDS: List[str] = [
    "personal", "family", "movie", "gift",
    "vacation", "spouse", "netflix",
]

DUPLICATE_KEYS: List[str] = ["vendor_clean", "amount_inr", "entry_date"]

_AMOUNT_STRIP = re.compile(r"[^0-9.\-]")

# ---------------------------------------------------------------------------
# Field-level transformers
# ---------------------------------------------------------------------------

def _normalize_date(value: object) -> Optional[str]:
    """Parse *value* against known date formats; return ISO string or None."""
    if pd.isna(value):
        return None
    raw = str(value).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    logger.debug("Unparseable date value: %r", value)
    return None


def _extract_currency(value: object) -> str:
    """Infer the ISO currency code from a raw amount string."""
    if pd.isna(value):
        return "INR"
    text = str(value).upper()
    for code in EXCHANGE_RATES:
        if code in text:
            return code
    if "₹" in text:
        return "INR"
    if "$" in text:
        return "USD"
    return "INR"


def _extract_amount(value: object) -> Optional[float]:
    """Strip non-numeric characters and return a float, or None on failure."""
    if pd.isna(value):
        return None
    cleaned = _AMOUNT_STRIP.sub("", str(value))
    try:
        return float(cleaned)
    except ValueError:
        logger.debug("Could not parse amount: %r", value)
        return None


def _to_inr(amount: Optional[float], currency: str) -> Optional[float]:
    """Convert *amount* to INR using the static exchange-rate table."""
    if amount is None:
        return None
    rate = EXCHANGE_RATES.get(currency, 1.0)
    return round(amount * rate, 2)


def _normalize_department(value: object) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    return DEPARTMENT_MAP.get(str(value).strip().lower(), str(value).strip())


def _normalize_vendor(value: object) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    return VENDOR_MAP.get(str(value).strip().lower(), str(value).strip())


def _is_personal(description: object) -> bool:
    if pd.isna(description):
        return False
    text = str(description).lower()
    return any(kw in text for kw in PERSONAL_KEYWORDS)


# ---------------------------------------------------------------------------
# DataFrame-level transformations
# ---------------------------------------------------------------------------

def _apply_dates(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Stage 1/6 — Normalising dates.")
    df["entry_date"] = df["txn_date"].apply(_normalize_date)
    return df


def _apply_currency_and_amounts(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Stage 2/6 — Extracting currencies and converting to INR.")
    df["currency_clean"] = df["amount_raw"].apply(_extract_currency)
    df["amount_clean"]   = df["amount_raw"].apply(_extract_amount)
    df["amount_inr"]     = df.apply(
        lambda r: _to_inr(r["amount_clean"], r["currency_clean"]), axis=1
    )
    return df


def _apply_normalisation(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Stage 3/6 — Normalising departments and vendors.")
    df["department_clean"] = df["department"].apply(_normalize_department)
    df["vendor_clean"]     = df["vendor_raw"].apply(_normalize_vendor)
    return df


def _apply_personal_detection(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Stage 4/6 — Detecting personal expenses.")
    df["is_personal"] = df["description"].apply(_is_personal)
    return df


def _apply_duplicate_detection(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Stage 5/6 — Detecting duplicates.")
    keys = [c for c in DUPLICATE_KEYS if c in df.columns]
    df["is_duplicate"] = df.duplicated(subset=keys, keep=False)
    return df


def _apply_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Derive per-row flag reasons and a boolean is_flagged column."""
    logger.info("Stage 6/6 — Generating flags.")

    def _reasons(row: pd.Series) -> str:
        parts: List[str] = []
        if pd.isna(row.get("entry_date")):
            parts.append("Missing Date")
        if pd.isna(row.get("vendor_clean")) or row.get("vendor_clean") == "UNKNOWN":
            parts.append("Missing Vendor")
        if row.get("is_duplicate"):
            parts.append("Duplicate Transaction")
        if (row.get("amount_inr") or 0) < 0:
            parts.append("Negative Amount")
        if row.get("is_personal"):
            parts.append("Personal Expense")
        return "; ".join(parts)

    df["flag_reason"] = df.apply(_reasons, axis=1)
    df["is_flagged"]  = df["flag_reason"].str.len() > 0
    return df


# ---------------------------------------------------------------------------
# Quality report
# ---------------------------------------------------------------------------

def _build_quality_report(df: pd.DataFrame) -> dict:
    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "summary": {
            "total_rows":     len(df),
            "clean_rows":     int((~df["is_flagged"]).sum()),
            "flagged_rows":   int(df["is_flagged"].sum()),
            "duplicate_rows": int(df["is_duplicate"].sum()),
            "personal_rows":  int(df["is_personal"].sum()),
        },
        "currency_breakdown":   df["currency_clean"].value_counts().to_dict(),
        "department_breakdown": df["department_clean"].value_counts().to_dict(),
        "flag_breakdown":       (
            df.loc[df["is_flagged"], "flag_reason"]
            .str.split("; ")
            .explode()
            .value_counts()
            .to_dict()
        ),
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(input_file: Path, output_dir: Path) -> None:
    """
    Execute the full cleaning pipeline.

    Parameters
    ----------
    input_file:
        Path to the raw expenses CSV.
    output_dir:
        Directory for cleaned_expenses.csv, flagged_transactions.csv,
        and quality_report.json.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load ---
    logger.info("Loading source dataset: %s", input_file)
    df = pd.read_csv(input_file)
    logger.info("  %d rows loaded.", len(df))

    # --- Transform ---
    df = (
        df
        .pipe(_apply_dates)
        .pipe(_apply_currency_and_amounts)
        .pipe(_apply_normalisation)
        .pipe(_apply_personal_detection)
        .pipe(_apply_duplicate_detection)
        .pipe(_apply_flags)
    )

    # --- Export ---
    cleaned_path = output_dir / "cleaned_expenses.csv"
    flagged_path = output_dir / "flagged_transactions.csv"
    report_path  = output_dir / "quality_report.json"

    df.to_csv(cleaned_path, index=False)
    df[df["is_flagged"]].to_csv(flagged_path, index=False)

    report = _build_quality_report(df)
    report_path.write_text(json.dumps(report, indent=2))

    # --- Summary ---
    s = report["summary"]
    logger.info(
        "Pipeline complete — %d total | %d clean | %d flagged | %d duplicates.",
        s["total_rows"], s["clean_rows"], s["flagged_rows"], s["duplicate_rows"],
    )
    logger.info("  Cleaned  → %s", cleaned_path)
    logger.info("  Flagged  → %s", flagged_path)
    logger.info("  Report   → %s", report_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    _input  = Path(sys.argv[1] if len(sys.argv) > 1 else os.getenv("INPUT_FILE",  "dirty_expenses.csv"))
    _output = Path(sys.argv[2] if len(sys.argv) > 2 else os.getenv("OUTPUT_DIR",  "outputs"))

    try:
        run_pipeline(_input, _output)
    except FileNotFoundError:
        logger.error("Input file not found: '%s'.", _input)
        sys.exit(1)
    except KeyError as exc:
        logger.error("Expected column missing from input: %s.", exc)
        sys.exit(1)
    except Exception:
        logger.exception("Pipeline failed.")
        sys.exit(1)
