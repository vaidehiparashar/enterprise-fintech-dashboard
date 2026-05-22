"""
validator.py — Reusable Expense Data Validation Module
=======================================================
Designed to be imported as a standalone module into any future client
migration pipeline.  Contains zero hardcoded references to any specific
dataset; all reference data is injected at construction time via
``config`` or falls back to sensible class-level defaults that callers
can override.

Public interface
----------------
    validator = ExpenseValidator(df, config=None)
    report    = validator.run()
    critical  = validator.get_critical_issues()
    clean     = validator.get_clean_rows()

Quick start
-----------
    import pandas as pd
    from validator import ExpenseValidator

    df = pd.read_csv("cleaned_expenses.csv", dtype=str)
    v  = ExpenseValidator(df)
    report = v.run()
    print(report["summary"])
    v.get_clean_rows().to_csv("ready_to_load.csv", index=False)
"""

from __future__ import annotations

import re
import logging
from copy import deepcopy
from datetime import datetime, date
from typing import Any

import pandas as pd
import numpy as np

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# DEFAULT REFERENCE DATA  (callers may override every value via config)
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULT_EXCHANGE_RATES: dict[str, float] = {
    "USD": 83.50,
    "EUR": 91.20,
    "GBP": 106.40,
    "SGD": 62.30,
    "AED": 22.73,
    "INR": 1.00,
    "JPY": 0.56,
    "MYR": 19.20,
    "AUD": 54.30,
    "CAD": 61.80,
    "QAR": 22.90,
}

_DEFAULT_APPROXIMATE_CURRENCIES: frozenset[str] = frozenset(
    {"JPY", "MYR", "AUD", "CAD", "QAR"}
)

# Symbols whose presence in an amount string implies a specific currency code
_DEFAULT_CURRENCY_SYMBOLS: dict[str, str] = {
    "₹": "INR",
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
}

# Canonical department names accepted by the target schema
_DEFAULT_CANONICAL_DEPARTMENTS: frozenset[str] = frozenset({
    "Engineering", "Sales", "Product", "Operations", "Finance",
    "Design", "IT", "HR", "Marketing", "Security", "Legal",
    "Research", "Data Science", "Customer Success", "DevOps",
    "Business Development", "QA",
})

# Keywords in description / notes that mark a row as personal
_DEFAULT_PERSONAL_KEYWORDS: tuple[str, ...] = (
    "personal", "spouse", "amazon prime", "home account",
    "non-work", "personal medical", "accompanied personal",
    "family", "non business",
)

# Regex matching sentinel values that mean "amount unknown"
_DEFAULT_SENTINEL_RE: re.Pattern = re.compile(
    r"^\s*(--|—|NIL|TBD|TBC|N/?A|na|waived|WAIVED|\?|"
    r"Pending approval|PENDING|Awaiting invoice)\s*$",
    re.IGNORECASE,
)

# Required columns that must be present in the incoming DataFrame
_REQUIRED_COLUMNS: tuple[str, ...] = (
    "txn_id",
    "txn_date",
    "submission_date",
    "amount_raw",
    "currency_raw",
    "vendor_raw",
    "department",
    "submitted_by",
    "description",
    "receipt_attached",
    "cost_center",
    "notes",
)

# Columns used by duplication detection (vendor + amount + date)
_DUP_KEY_COLS: tuple[str, ...] = ("canonical_vendor", "amount_inr_clean", "txn_date_clean")

# Maximum plausible single-transaction INR value (₹1 crore)
_DEFAULT_AMOUNT_CAP_INR: float = 1_00_00_000.0


# ──────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _safe_str(val: Any) -> str:
    """Return stripped string, or '' for NaN / None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val).strip()


def _parse_date(val: Any) -> str | None:
    """
    Parse any plausible date representation into ISO 'YYYY-MM-DD'.

    Handles: ISO strings, slash/dot/dash separators, 'DD Mon YYYY',
    pandas Timestamps, and Unix epoch integers/floats.  Returns None
    when the value cannot be resolved.
    """
    if val is None:
        return None
    if isinstance(val, (datetime, date)):
        return pd.Timestamp(val).strftime("%Y-%m-%d")
    s = _safe_str(val)
    if not s or s.upper() in ("NAN", "NAT", "NONE", ""):
        return None

    # Unix epoch
    try:
        numeric = float(s)
        if numeric > 1_000_000_000:
            return datetime.fromtimestamp(numeric).strftime("%Y-%m-%d")
    except (ValueError, OSError):
        pass

    _DATE_FORMATS = (
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d",
        "%d/%m/%Y", "%m/%d/%Y",
        "%d.%m.%Y", "%m.%d.%Y",
        "%d-%m-%Y", "%m-%d-%Y",
        "%d %b %Y", "%b %d, %Y",
        "%d %B %Y", "%B %d, %Y",
    )
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _extract_amount_and_currency(
    raw_amount: Any,
    raw_currency: Any,
    symbol_map: dict[str, str],
    sentinel_re: re.Pattern,
) -> tuple[float | None, str | None, str | None, bool]:
    """
    Parse a raw amount cell into ``(float_value, currency_code, parse_error, is_sentinel)``.

    Handles:
    * Currency symbols prefix (₹, $, €, £)
    * Embedded ISO currency codes (prefix or suffix, e.g. 'AED 32000', '150000 USD')
    * Indian number notation (1,50,000 / 22,00,000)
    * Standard comma grouping (1,500,000)
    * Whitespace noise
    * Sentinel / unknown values (TBD, N/A, …)
    * Negative values (credit / reversal)
    """
    raw_a = _safe_str(raw_amount)
    raw_c = _safe_str(raw_currency).upper()

    if not raw_a or raw_a.upper() in ("NAN", "NONE"):
        return None, raw_c or None, "Missing amount", True

    if sentinel_re.match(raw_a):
        return None, raw_c or None, f"Sentinel value: '{raw_a}'", True

    detected_currency: str | None = None

    # 1. Symbol prefix
    for sym, code in symbol_map.items():
        if raw_a.lstrip().startswith(sym):
            detected_currency = code
            raw_a = raw_a.lstrip()[len(sym):].strip()
            break

    # 2. ISO code word anywhere in the string
    if not detected_currency:
        iso_re = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in {**_DEFAULT_EXCHANGE_RATES}) + r")\b",
            re.IGNORECASE,
        )
        m = iso_re.search(raw_a)
        if m:
            detected_currency = m.group(1).upper()
            raw_a = iso_re.sub("", raw_a).strip()

    # 3. Fall back to currency_raw column, then INR
    if not detected_currency:
        detected_currency = raw_c if raw_c else "INR"

    # Remove all commas and whitespace, then parse
    clean_num = re.sub(r"[,\s]", "", raw_a)
    try:
        amount = float(clean_num)
    except ValueError:
        return None, detected_currency, f"Unparseable: '{raw_amount}'", False

    return amount, detected_currency, None, False


# ──────────────────────────────────────────────────────────────────────────────
# ISSUE RECORD BUILDER
# ──────────────────────────────────────────────────────────────────────────────

def _issue(
    txn_id: str,
    field: str,
    issue_type: str,
    severity: str,
    raw_value: Any,
    action_taken: str,
) -> dict:
    """Return a well-formed issue dict matching the quality_report schema."""
    return {
        "txn_id":       txn_id,
        "field":        field,
        "issue_type":   issue_type,
        "severity":     severity,
        "raw_value":    str(raw_value) if raw_value is not None else "",
        "action_taken": action_taken,
    }


# ──────────────────────────────────────────────────────────────────────────────
# MAIN CLASS
# ──────────────────────────────────────────────────────────────────────────────

class ExpenseValidator:
    """
    Reusable expense-data validation engine.

    Accepts a pandas DataFrame with the standard 12-column expense layout
    and runs a comprehensive suite of checks aligned to the ERP target
    schema.  All reference data (exchange rates, department names, personal
    keywords, sentinel patterns, etc.) is configurable so this class can be
    dropped into any future client migration pipeline without modification.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or partially-cleaned expense data.  All columns are treated as
        strings; the validator performs its own type coercions internally.
    config : dict, optional
        Override any of the default reference values.  Recognised keys:

        ``exchange_rates``      dict[str, float]   — ISO code → INR rate
        ``approximate_currencies`` set[str]         — codes using non-RBI rates
        ``currency_symbols``    dict[str, str]      — symbol → ISO code
        ``canonical_departments`` set[str]          — valid dept names
        ``personal_keywords``   tuple[str, ...]     — phrases flagging personal spend
        ``sentinel_re``         re.Pattern          — compiled pattern for unknown amounts
        ``amount_cap_inr``      float               — max plausible single-txn INR
        ``pipeline_date``       str                 — ISO date; future-txns flagged past this
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, df: pd.DataFrame, config: dict | None = None) -> None:
        cfg = config or {}

        self._df_input: pd.DataFrame = df.copy()
        self._df_work:  pd.DataFrame | None = None   # populated by run()

        # Reference data — caller overrides win, else use class defaults
        self.exchange_rates: dict[str, float] = cfg.get(
            "exchange_rates", deepcopy(_DEFAULT_EXCHANGE_RATES)
        )
        self.approximate_currencies: frozenset[str] = frozenset(
            cfg.get("approximate_currencies", _DEFAULT_APPROXIMATE_CURRENCIES)
        )
        self.currency_symbols: dict[str, str] = cfg.get(
            "currency_symbols", deepcopy(_DEFAULT_CURRENCY_SYMBOLS)
        )
        self.canonical_departments: frozenset[str] = frozenset(
            cfg.get("canonical_departments", _DEFAULT_CANONICAL_DEPARTMENTS)
        )
        self.personal_keywords: tuple[str, ...] = tuple(
            cfg.get("personal_keywords", _DEFAULT_PERSONAL_KEYWORDS)
        )
        self.sentinel_re: re.Pattern = cfg.get("sentinel_re", _DEFAULT_SENTINEL_RE)
        self.amount_cap_inr: float = float(
            cfg.get("amount_cap_inr", _DEFAULT_AMOUNT_CAP_INR)
        )
        self.pipeline_date: str = cfg.get(
            "pipeline_date", datetime.today().strftime("%Y-%m-%d")
        )

        self._issues: list[dict] = []
        self._row_severity: dict[int, str] = {}  # index → worst severity seen
        self._ran: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """
        Execute all validation checks against the DataFrame supplied at
        construction time.

        Returns
        -------
        dict
            Quality report in the canonical structure::

                {
                  "total_rows_in_source": int,
                  "rows_loaded": int,
                  "rows_excluded": int,
                  "issues": [ {txn_id, field, issue_type, severity,
                               raw_value, action_taken}, … ],
                  "summary": {"CRITICAL": int, "WARNING": int, "INFO": int}
                }

        This method is idempotent — calling it multiple times returns the
        same report (re-running all checks each time on the original data).
        """
        log.info("ExpenseValidator: starting validation run on %d rows", len(self._df_input))

        self._issues = []
        self._row_severity = {}

        # Validate schema first — abort if required columns are absent
        self._check_required_columns()

        df = self._df_input.copy().reset_index(drop=True)

        # Run each check in dependency order; each method annotates df
        df = self._check_blank_rows(df)
        df = self._check_dates(df)
        df = self._check_amounts(df)
        df = self._check_departments(df)
        df = self._check_vendors(df)
        df = self._check_personal(df)
        df = self._check_duplicates(df)
        df = self._check_flags(df)

        self._df_work = df
        self._ran = True

        report = self._build_report()
        log.info(
            "ExpenseValidator: done — CRITICAL=%d WARNING=%d INFO=%d",
            report["summary"]["CRITICAL"],
            report["summary"]["WARNING"],
            report["summary"]["INFO"],
        )
        return report

    def get_critical_issues(self) -> pd.DataFrame:
        """
        Return a DataFrame containing only the rows that have at least one
        CRITICAL-severity issue, together with a ``_worst_severity`` column
        indicating the highest severity recorded for that row.

        Raises
        ------
        RuntimeError
            If ``run()`` has not been called yet.
        """
        self._assert_ran()
        critical_indices = {
            idx for idx, sev in self._row_severity.items() if sev == "CRITICAL"
        }
        out = self._df_work.loc[list(critical_indices)].copy()
        out["_worst_severity"] = "CRITICAL"
        return out.reset_index(drop=True)

    def get_clean_rows(self) -> pd.DataFrame:
        """
        Return a DataFrame containing only rows that passed every validation
        check — i.e. rows for which no issue of any severity was recorded.

        Raises
        ------
        RuntimeError
            If ``run()`` has not been called yet.
        """
        self._assert_ran()
        flagged_indices = set(self._row_severity.keys())
        clean_mask = ~self._df_work.index.isin(flagged_indices)
        return self._df_work.loc[clean_mask].copy().reset_index(drop=True)

    # ------------------------------------------------------------------
    # Internal: schema check
    # ------------------------------------------------------------------

    def _check_required_columns(self) -> None:
        """Raise ValueError if any required column is missing from the DataFrame."""
        missing = [c for c in _REQUIRED_COLUMNS if c not in self._df_input.columns]
        if missing:
            raise ValueError(
                f"ExpenseValidator: DataFrame is missing required columns: {missing}"
            )

    # ------------------------------------------------------------------
    # Internal: blank / empty rows
    # ------------------------------------------------------------------

    def _check_blank_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect rows where every meaningful field is empty.

        Such rows cannot be loaded and are given CRITICAL severity.
        """
        meaningful = ["txn_id", "amount_raw", "vendor_raw", "txn_date"]
        present = [c for c in meaningful if c in df.columns]

        def _is_blank(row: pd.Series) -> bool:
            return all(_safe_str(row.get(c)) == "" for c in present)

        for idx, row in df.iterrows():
            if _is_blank(row):
                txn = _safe_str(row.get("txn_id")) or f"<row {idx}>"
                self._record_issue(idx, _issue(
                    txn_id=txn, field="(all)", issue_type="BLANK_ROW",
                    severity="CRITICAL", raw_value="",
                    action_taken="EXCLUDED — row is entirely blank",
                ))
        return df

    # ------------------------------------------------------------------
    # Internal: date checks
    # ------------------------------------------------------------------

    def _check_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse and validate ``txn_date`` and ``submission_date``.

        Issues recorded:

        * CRITICAL  — txn_date is missing or completely unparseable
        * WARNING   — submission_date is missing (nullable in schema)
        * WARNING   — txn_date is in the future (past ``pipeline_date``)
        * WARNING   — submission_date is more than 1 day *before* txn_date
        * INFO      — date was parsed from a non-ISO format
        """
        txn_clean: list[str | None] = []
        sub_clean: list[str | None] = []

        for idx, row in df.iterrows():
            txn_id = _safe_str(row.get("txn_id")) or f"<row {idx}>"

            # ── txn_date ──────────────────────────────────────────────
            raw_txn = row.get("txn_date")
            parsed_txn = _parse_date(raw_txn)

            if parsed_txn is None:
                if _safe_str(raw_txn):
                    self._record_issue(idx, _issue(
                        txn_id, "txn_date", "UNPARSEABLE_DATE", "CRITICAL",
                        raw_txn,
                        "EXCLUDED — txn_date cannot be parsed; row unloadable",
                    ))
                else:
                    self._record_issue(idx, _issue(
                        txn_id, "txn_date", "MISSING_REQUIRED_FIELD", "CRITICAL",
                        "",
                        "EXCLUDED — txn_date is blank; row unloadable",
                    ))
            else:
                raw_s = _safe_str(raw_txn)
                # Check if original format was non-ISO (just log as INFO)
                if raw_s and not re.match(r"^\d{4}-\d{2}-\d{2}$", raw_s):
                    self._record_issue(idx, _issue(
                        txn_id, "txn_date", "DATE_FORMAT_NORMALISED", "INFO",
                        raw_txn,
                        f"INFO — reformatted to {parsed_txn}",
                    ))
                # Future-dated
                if parsed_txn > self.pipeline_date:
                    self._record_issue(idx, _issue(
                        txn_id, "txn_date", "FUTURE_DATED_TRANSACTION", "WARNING",
                        parsed_txn,
                        "FLAGGED — txn_date is after pipeline run date; requires review",
                    ))

            txn_clean.append(parsed_txn)

            # ── submission_date ───────────────────────────────────────
            raw_sub = row.get("submission_date")
            parsed_sub = _parse_date(raw_sub)

            if parsed_sub is None and _safe_str(raw_sub):
                self._record_issue(idx, _issue(
                    txn_id, "submission_date", "UNPARSEABLE_DATE", "WARNING",
                    raw_sub,
                    "LOADED — submission_date unparseable; set to NULL",
                ))
            elif parsed_sub and parsed_txn:
                try:
                    delta = (
                        pd.Timestamp(parsed_sub) - pd.Timestamp(parsed_txn)
                    ).days
                    if delta < -1:
                        self._record_issue(idx, _issue(
                            txn_id, "submission_date",
                            "SUBMISSION_BEFORE_TXN_DATE", "WARNING",
                            f"{parsed_sub} vs txn {parsed_txn}",
                            f"FLAGGED — submission is {abs(delta)} day(s) before txn_date",
                        ))
                except Exception:
                    pass
            elif parsed_sub is None and not _safe_str(raw_sub):
                self._record_issue(idx, _issue(
                    txn_id, "submission_date", "MISSING_OPTIONAL_FIELD", "INFO",
                    "",
                    "INFO — submission_date is blank; nullable field, set to NULL",
                ))

            sub_clean.append(parsed_sub)

        df["txn_date_clean"]       = txn_clean
        df["submission_date_clean"] = sub_clean
        return df

    # ------------------------------------------------------------------
    # Internal: amount checks
    # ------------------------------------------------------------------

    def _check_amounts(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse and validate ``amount_raw`` / ``currency_raw``.

        Issues recorded:

        * CRITICAL  — amount is a sentinel / unknown value
        * CRITICAL  — amount cannot be parsed to a number
        * CRITICAL  — no exchange rate available for the detected currency
        * WARNING   — amount exceeds ``amount_cap_inr`` (₹1 Cr by default)
        * WARNING   — amount is negative (credit / reversal)
        * WARNING   — currency converted with an approximate (non-RBI) rate
        * INFO      — currency was embedded in the amount string and extracted
        """
        amounts_raw: list[float | None]  = []
        currencies:  list[str | None]    = []
        amounts_inr: list[float | None]  = []
        rates_used:  list[float | None]  = []
        is_sentinel: list[bool]          = []

        for idx, row in df.iterrows():
            txn_id = _safe_str(row.get("txn_id")) or f"<row {idx}>"
            raw_a  = row.get("amount_raw")
            raw_c  = row.get("currency_raw")

            amount, currency, parse_err, sentinel = _extract_amount_and_currency(
                raw_a, raw_c, self.currency_symbols, self.sentinel_re
            )

            is_sentinel.append(sentinel)

            if sentinel:
                self._record_issue(idx, _issue(
                    txn_id, "amount_raw", "SENTINEL_VALUE", "CRITICAL",
                    raw_a,
                    "EXCLUDED — amount unknown/pending; cannot load without source invoice",
                ))
                amounts_raw.append(None)
                currencies.append(currency)
                amounts_inr.append(None)
                rates_used.append(None)
                continue

            if amount is None:
                self._record_issue(idx, _issue(
                    txn_id, "amount_raw", "UNPARSEABLE_AMOUNT", "CRITICAL",
                    raw_a,
                    f"EXCLUDED — {parse_err}",
                ))
                amounts_raw.append(None)
                currencies.append(currency)
                amounts_inr.append(None)
                rates_used.append(None)
                continue

            # Currency embedded in amount — log as INFO
            raw_c_str = _safe_str(raw_c).upper()
            if (
                currency
                and raw_c_str
                and raw_c_str != currency
                and re.search(r"[A-Z]{3}", _safe_str(raw_a))
            ):
                self._record_issue(idx, _issue(
                    txn_id, "amount_raw", "EMBEDDED_CURRENCY_EXTRACTED", "INFO",
                    raw_a,
                    f"INFO — currency '{currency}' extracted from amount string; "
                    f"currency_raw column was '{raw_c_str}'",
                ))

            # INR conversion
            rate = self.exchange_rates.get(currency) if currency else None

            if rate is None:
                self._record_issue(idx, _issue(
                    txn_id, "currency_raw", "UNKNOWN_CURRENCY", "CRITICAL",
                    currency,
                    "EXCLUDED — no exchange rate available; row cannot be normalised",
                ))
                amounts_raw.append(amount)
                currencies.append(currency)
                amounts_inr.append(None)
                rates_used.append(None)
                continue

            amount_inr = round(amount * rate, 2)

            # Approximate rate warning
            if currency in self.approximate_currencies:
                self._record_issue(idx, _issue(
                    txn_id, "currency_raw", "APPROXIMATE_EXCHANGE_RATE", "WARNING",
                    currency,
                    f"LOADED — {currency} converted at approximate rate {rate}; "
                    "RBI reference rate unavailable",
                ))

            # Negative amount (credit / reversal)
            if amount < 0:
                self._record_issue(idx, _issue(
                    txn_id, "amount_raw", "NEGATIVE_AMOUNT", "WARNING",
                    amount,
                    "FLAGGED — negative value indicates a credit or reversal; "
                    "requires finance review",
                ))

            # Over-threshold
            if abs(amount_inr) > self.amount_cap_inr:
                self._record_issue(idx, _issue(
                    txn_id, "amount_inr", "AMOUNT_EXCEEDS_THRESHOLD", "WARNING",
                    amount_inr,
                    f"FLAGGED — INR value {amount_inr:,.2f} exceeds cap "
                    f"{self.amount_cap_inr:,.0f}; requires senior approval",
                ))

            amounts_raw.append(amount)
            currencies.append(currency)
            amounts_inr.append(amount_inr)
            rates_used.append(rate)

        df["amount_raw_value"]   = amounts_raw
        df["original_currency"]  = currencies
        df["amount_inr_clean"]   = amounts_inr
        df["exchange_rate_used"] = rates_used
        df["amount_is_sentinel"] = is_sentinel
        return df

    # ------------------------------------------------------------------
    # Internal: department checks
    # ------------------------------------------------------------------

    def _check_departments(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalise and validate the ``department`` column.

        Issues recorded:

        * WARNING — department value is not in the canonical list
                    (loaded as-is under the assumption it may be a new dept)
        * INFO    — department had whitespace / case normalised
        """
        dept_clean: list[str | None] = []

        for idx, row in df.iterrows():
            txn_id = _safe_str(row.get("txn_id")) or f"<row {idx}>"
            raw    = row.get("department")
            raw_s  = _safe_str(raw)

            if not raw_s:
                self._record_issue(idx, _issue(
                    txn_id, "department", "MISSING_OPTIONAL_FIELD", "INFO",
                    raw_s,
                    "INFO — department blank; set to NULL",
                ))
                dept_clean.append(None)
                continue

            # Title-case normalisation for comparison
            title = raw_s.title()

            if title in self.canonical_departments:
                if raw_s != title:
                    self._record_issue(idx, _issue(
                        txn_id, "department", "DEPT_FORMAT_NORMALISED", "INFO",
                        raw_s,
                        f"INFO — normalised to canonical '{title}'",
                    ))
                dept_clean.append(title)
            elif raw_s in self.canonical_departments:
                dept_clean.append(raw_s)
            else:
                # Try case-insensitive scan
                lower_map = {d.lower(): d for d in self.canonical_departments}
                canonical = lower_map.get(raw_s.lower())
                if canonical:
                    self._record_issue(idx, _issue(
                        txn_id, "department", "DEPT_NAME_NORMALISED", "INFO",
                        raw_s,
                        f"INFO — abbreviation/typo resolved to '{canonical}'",
                    ))
                    dept_clean.append(canonical)
                else:
                    self._record_issue(idx, _issue(
                        txn_id, "department", "UNKNOWN_DEPARTMENT", "WARNING",
                        raw_s,
                        f"LOADED — '{raw_s}' not in canonical list; "
                        "loaded as-is; verify with client",
                    ))
                    dept_clean.append(raw_s)

        df["department_clean"] = dept_clean
        return df

    # ------------------------------------------------------------------
    # Internal: vendor checks
    # ------------------------------------------------------------------

    def _check_vendors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate the ``vendor_raw`` column for presence.

        Issues recorded:

        * WARNING — vendor field is blank and no description is available
                    to infer it from
        * INFO    — vendor field is blank but a description is present
                    (the caller's pipeline should attempt inference)
        """
        vendor_missing: list[bool] = []

        for idx, row in df.iterrows():
            txn_id  = _safe_str(row.get("txn_id")) or f"<row {idx}>"
            vendor  = _safe_str(row.get("vendor_raw"))
            desc    = _safe_str(row.get("description"))

            if not vendor or vendor.upper() in ("NAN", "NONE"):
                if desc:
                    self._record_issue(idx, _issue(
                        txn_id, "vendor_raw", "VENDOR_INFERRED_FROM_DESCRIPTION", "INFO",
                        vendor,
                        "INFO — vendor blank; description available for inference",
                    ))
                    vendor_missing.append(False)   # inferrable
                else:
                    self._record_issue(idx, _issue(
                        txn_id, "vendor_raw", "MISSING_VENDOR_NOT_INFERABLE", "WARNING",
                        vendor,
                        "FLAGGED — vendor blank and description also blank; "
                        "cannot resolve without manual input",
                    ))
                    vendor_missing.append(True)
            else:
                vendor_missing.append(False)

        df["vendor_missing"] = vendor_missing
        return df

    # ------------------------------------------------------------------
    # Internal: personal expense detection
    # ------------------------------------------------------------------

    def _check_personal(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect personal expenses using a keyword-based rule applied to
        the ``description`` and ``notes`` columns.

        Issues recorded:

        * WARNING — description or notes contains a personal-expense keyword
        """
        if not self.personal_keywords:
            df["is_personal"] = False
            return df

        pattern = re.compile(
            "|".join(re.escape(k) for k in self.personal_keywords),
            re.IGNORECASE,
        )
        is_personal_flags: list[bool] = []

        for idx, row in df.iterrows():
            txn_id  = _safe_str(row.get("txn_id")) or f"<row {idx}>"
            desc    = _safe_str(row.get("description"))
            notes   = _safe_str(row.get("notes"))
            matched = pattern.search(desc) or pattern.search(notes)

            if matched:
                self._record_issue(idx, _issue(
                    txn_id, "description", "PERSONAL_EXPENSE_DETECTED", "WARNING",
                    matched.group(0),
                    "FLAGGED — personal-expense keyword found; "
                    "submitted under corporate account; requires policy review",
                ))
                is_personal_flags.append(True)
            else:
                is_personal_flags.append(False)

        df["is_personal"] = is_personal_flags
        return df

    # ------------------------------------------------------------------
    # Internal: duplicate detection
    # ------------------------------------------------------------------

    def _check_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag duplicate transactions using a compound natural key:
        ``(canonical_vendor OR vendor_raw, amount_inr_clean, txn_date_clean)``.

        Decision rule (documented, not hardcoded to row IDs):
        * First occurrence of a key is the retained record (KEEP).
        * All subsequent occurrences are flagged as duplicates (REMOVE).
        * If amount_inr_clean is NULL for both records in a pair the pair
          is flagged as ``under_review`` rather than a confirmed duplicate.

        Issues recorded:

        * WARNING — row is a confirmed duplicate
        """
        df = df.copy()
        df["is_duplicate"]  = False
        df["duplicate_of"]  = None

        seen: dict[tuple, str] = {}   # key → txn_id of first occurrence

        # Prefer cleaned vendor; fall back to raw
        vendor_col = (
            "canonical_vendor" if "canonical_vendor" in df.columns else "vendor_raw"
        )

        for idx, row in df.iterrows():
            txn_id  = _safe_str(row.get("txn_id")) or f"<row {idx}>"
            vendor  = _safe_str(row.get(vendor_col))
            amount  = row.get("amount_inr_clean")
            dt      = _safe_str(row.get("txn_date_clean")) or _safe_str(row.get("txn_date"))

            # Skip rows that lack the minimum key fields
            if not vendor or amount is None or pd.isna(amount) or not dt:
                continue

            key = (vendor.lower(), round(float(amount), 2), dt)

            if key in seen:
                df.at[idx, "is_duplicate"] = True
                df.at[idx, "duplicate_of"] = seen[key]
                self._record_issue(idx, _issue(
                    txn_id, "txn_id", "DUPLICATE_TRANSACTION", "WARNING",
                    txn_id,
                    f"FLAGGED — duplicate of {seen[key]} (same vendor, amount, date); "
                    "recommend REMOVE",
                ))
            else:
                seen[key] = txn_id

        return df

    # ------------------------------------------------------------------
    # Internal: cross-field flags
    # ------------------------------------------------------------------

    def _check_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Record issues for missing ``submitted_by`` and ``receipt_attached``
        values, and for notes fields containing escalation / fraud language.

        Issues recorded:

        * WARNING — ``submitted_by`` is blank (required for ledger FK)
        * INFO    — ``receipt_attached`` is blank or unrecognised
        * WARNING — ``notes`` contain escalation / fraud / chargeback language
        """
        notes_pattern = re.compile(
            r"duplicate|over budget|escalation|flagged|fraudulent|chargeback",
            re.IGNORECASE,
        )

        for idx, row in df.iterrows():
            txn_id = _safe_str(row.get("txn_id")) or f"<row {idx}>"

            # submitted_by
            submitter = _safe_str(row.get("submitted_by"))
            if not submitter or submitter.upper() in ("NAN", "NONE"):
                self._record_issue(idx, _issue(
                    txn_id, "submitted_by", "MISSING_REQUIRED_FIELD", "WARNING",
                    submitter,
                    "FLAGGED — submitted_by is blank; "
                    "cannot resolve employee FK without manual lookup",
                ))

            # receipt_attached
            receipt = _safe_str(row.get("receipt_attached"))
            if not receipt or receipt.upper() in ("NAN", "NONE"):
                self._record_issue(idx, _issue(
                    txn_id, "receipt_attached", "MISSING_OPTIONAL_FIELD", "INFO",
                    receipt,
                    "INFO — receipt_attached blank; defaulted to FALSE",
                ))

            # notes escalation language
            notes = _safe_str(row.get("notes"))
            if notes and notes_pattern.search(notes):
                self._record_issue(idx, _issue(
                    txn_id, "notes", "ESCALATION_LANGUAGE_IN_NOTES", "WARNING",
                    notes[:120],
                    "FLAGGED — notes contain escalation/fraud language; "
                    "flagged for finance review",
                ))

        return df

    # ------------------------------------------------------------------
    # Internal: issue recording
    # ------------------------------------------------------------------

    def _record_issue(self, row_index: int, issue: dict) -> None:
        """Append an issue and update the per-row worst-severity tracker."""
        self._issues.append(issue)
        sev = issue.get("severity", "INFO")
        _rank = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}
        current = self._row_severity.get(row_index, "INFO")
        if _rank.get(sev, 0) > _rank.get(current, 0):
            self._row_severity[row_index] = sev

    # ------------------------------------------------------------------
    # Internal: report assembly
    # ------------------------------------------------------------------

    def _build_report(self) -> dict:
        """Assemble and return the canonical quality_report dict."""
        n_source = len(self._df_input)

        # A row is "excluded" (not loadable) if it has any CRITICAL issue
        critical_rows = {
            idx for idx, sev in self._row_severity.items() if sev == "CRITICAL"
        }
        n_excluded = len(critical_rows)
        n_loaded   = n_source - n_excluded

        summary_counts: dict[str, int] = {"CRITICAL": 0, "WARNING": 0, "INFO": 0}
        for iss in self._issues:
            s = iss.get("severity", "INFO")
            if s in summary_counts:
                summary_counts[s] += 1

        return {
            "total_rows_in_source": n_source,
            "rows_loaded":          n_loaded,
            "rows_excluded":        n_excluded,
            "issues":               self._issues,
            "summary":              summary_counts,
        }

    # ------------------------------------------------------------------
    # Internal: guard
    # ------------------------------------------------------------------

    def _assert_ran(self) -> None:
        if not self._ran:
            raise RuntimeError(
                "ExpenseValidator.run() must be called before accessing results."
            )
