"""
reporting.py — Expense Migration Reporting Module
==================================================
Generates all reporting artefacts for an expense data migration pipeline:

1. ``QualityReportWriter``   — serialises the validator's quality_report dict
                               to JSON with rich supplementary statistics.
2. ``PipelineSummaryReport`` — human-readable console / log summary of a
                               completed pipeline run.
3. ``ClientEmailDraft``      — produces a structured CFO-ready email draft
                               from audit findings without any hardcoded
                               client details.
4. ``FlaggedTransactionReport`` — produces a breakdown of flagged rows
                                   grouped by flag-reason category.

All classes are stateless factories — construct with data, call the
relevant ``build`` or ``write`` method, get an artefact back.

Quick start
-----------
    from reporting import QualityReportWriter, PipelineSummaryReport

    writer  = QualityReportWriter(clean_df, flagged_df, raw_df, exchange_rates)
    report  = writer.build()
    writer.write("quality_report.json")

    summary = PipelineSummaryReport(report)
    summary.print()
"""

from __future__ import annotations

import json
import logging
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _safe_float(x: Any) -> float | None:
    """Return float or None — never raises."""
    try:
        f = float(x)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _df_col_counts(df: pd.DataFrame, col: str) -> dict[str, int]:
    """Value-count a column; return {value: count} sorted descending."""
    if col not in df.columns:
        return {}
    return {
        str(k): int(v)
        for k, v in df[col].value_counts(dropna=True).items()
    }


def _inr_format(value: float) -> str:
    """Return a human-readable INR string (e.g. '₹12,34,567.89')."""
    try:
        # Indian number formatting: last 3 digits, then groups of 2
        s = f"{abs(value):,.2f}"
        # Re-format with Indian grouping
        parts = s.split(".")
        integer_part = parts[0].replace(",", "")
        if len(integer_part) > 3:
            last3  = integer_part[-3:]
            rest   = integer_part[:-3]
            groups = []
            while len(rest) > 2:
                groups.append(rest[-2:])
                rest = rest[:-2]
            if rest:
                groups.append(rest)
            groups.reverse()
            indian = ",".join(groups) + "," + last3
        else:
            indian = integer_part
        sign = "-" if value < 0 else ""
        return f"{sign}₹{indian}.{parts[1]}"
    except Exception:
        return f"₹{value:,.2f}"


# ──────────────────────────────────────────────────────────────────────────────
# 1. QUALITY REPORT WRITER
# ──────────────────────────────────────────────────────────────────────────────

class QualityReportWriter:
    """
    Build and serialise a comprehensive quality_report.json from a completed
    pipeline run.

    Parameters
    ----------
    clean_df : pd.DataFrame
        The fully-cleaned output DataFrame (all rows including flagged ones).
    flagged_df : pd.DataFrame
        Subset of ``clean_df`` where ``is_flagged`` is True.
    raw_df : pd.DataFrame
        The original input DataFrame before any cleaning.
    exchange_rates : dict[str, float]
        Exchange rates applied, keyed by ISO currency code.
    approximate_currencies : set[str], optional
        ISO codes whose rates are approximate rather than RBI reference.
    pipeline_version : str, optional
        Version tag embedded in the report header.
    schema_target : str, optional
        Human-readable label for the target schema version.
    """

    def __init__(
        self,
        clean_df: pd.DataFrame,
        flagged_df: pd.DataFrame,
        raw_df: pd.DataFrame,
        exchange_rates: dict[str, float],
        approximate_currencies: set[str] | None = None,
        pipeline_version: str = "2.2",
        schema_target: str = "Target_Schema v2.1",
    ) -> None:
        self._clean    = clean_df
        self._flagged  = flagged_df
        self._raw      = raw_df
        self._rates    = exchange_rates
        self._approx   = approximate_currencies or set()
        self._version  = pipeline_version
        self._schema   = schema_target
        self._report: dict | None = None

    # ------------------------------------------------------------------

    def build(self) -> dict:
        """
        Assemble and return the full quality_report dict.

        The returned structure extends the minimal assignment schema with
        rich supplementary sections (amount statistics, currency and
        department distributions, flag reason breakdown, per-issue data
        quality counters, and exchange rate provenance).
        """
        self._report = {
            "pipeline_version":  self._version,
            "run_timestamp":     datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "schema_target":     self._schema,
            "summary":           self._build_summary(),
            "amount_stats_inr":  self._build_amount_stats(),
            "currency_distribution":  _df_col_counts(self._clean, "original_currency"),
            "department_distribution": _df_col_counts(
                self._clean,
                "department_clean" if "department_clean" in self._clean.columns
                else "department",
            ),
            "flag_reason_breakdown":  self._build_flag_breakdown(),
            "data_quality_issues":    self._build_dq_issues(),
            "exchange_rates_applied": self._build_rate_section(),
        }
        return self._report

    def write(self, path: str | Path) -> Path:
        """
        Serialise the report to a UTF-8 JSON file at ``path``.

        Calls ``build()`` automatically if it has not been called yet.

        Parameters
        ----------
        path : str or Path
            Destination file path.

        Returns
        -------
        Path
            Resolved absolute path of the written file.
        """
        if self._report is None:
            self.build()
        out = Path(path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self._report, f, indent=2, ensure_ascii=False)
        log.info("QualityReportWriter: wrote %s", out)
        return out

    # ------------------------------------------------------------------
    # Private builders
    # ------------------------------------------------------------------

    def _build_summary(self) -> dict:
        total_raw     = len(self._raw)
        total_clean   = len(self._clean)
        total_flagged = len(self._flagged)

        # Core-field completeness: entry_date + amount + vendor + amount_inr all present
        date_col   = "entry_date"    if "entry_date"    in self._clean.columns else "txn_date_clean"
        amount_col = "amount_raw_value" if "amount_raw_value" in self._clean.columns else "amount_inr_clean"
        vendor_col = "canonical_vendor" if "canonical_vendor" in self._clean.columns else "vendor_raw"
        inr_col    = "amount_inr"    if "amount_inr"    in self._clean.columns else "amount_inr_clean"

        has_date   = self._clean[date_col].notna()   if date_col   in self._clean.columns else pd.Series(False, index=self._clean.index)
        has_amount = self._clean[amount_col].notna() if amount_col in self._clean.columns else pd.Series(False, index=self._clean.index)
        has_vendor = self._clean[vendor_col].notna() if vendor_col in self._clean.columns else pd.Series(False, index=self._clean.index)
        has_inr    = self._clean[inr_col].notna()    if inr_col    in self._clean.columns else pd.Series(False, index=self._clean.index)

        core_complete = int((has_date & has_amount & has_vendor & has_inr).sum())

        return {
            "total_raw_rows":         total_raw,
            "total_cleaned_rows":     total_clean,
            "total_flagged_rows":     total_flagged,
            "total_clean_unflagged":  total_clean - total_flagged,
            "core_fields_complete":   core_complete,
            "core_completeness_pct":  round(core_complete / total_raw * 100, 2) if total_raw else 0.0,
        }

    def _build_amount_stats(self) -> dict:
        inr_col = "amount_inr" if "amount_inr" in self._clean.columns else "amount_inr_clean"
        if inr_col not in self._clean.columns:
            return {}
        series = pd.to_numeric(self._clean[inr_col], errors="coerce").dropna()
        if series.empty:
            return {"null_count": len(self._clean)}
        return {
            "mean":       round(float(series.mean()),   2),
            "median":     round(float(series.median()), 2),
            "min":        round(float(series.min()),    2),
            "max":        round(float(series.max()),    2),
            "total_inr":  round(float(series.sum()),    2),
            "null_count": int(self._clean[inr_col].isna().sum()),
        }

    def _build_flag_breakdown(self) -> dict:
        if "flag_reason" not in self._flagged.columns:
            return {}
        counts: dict[str, int] = {}
        for cell in self._flagged["flag_reason"].dropna():
            for part in str(cell).split(";"):
                part = part.strip()
                if part:
                    counts[part] = counts.get(part, 0) + 1
        return dict(sorted(counts.items(), key=lambda x: -x[1]))

    def _build_dq_issues(self) -> dict:
        c = self._clean

        def _count_col_sentinel(col: str) -> int:
            return int(c[col].sum()) if col in c.columns else 0

        def _count_col_null(col: str) -> int:
            return int(c[col].isna().sum()) if col in c.columns else 0

        def _count_bool_true(col: str) -> int:
            if col not in c.columns:
                return 0
            return int((c[col] == True).sum())  # noqa: E712

        date_col = "entry_date" if "entry_date" in c.columns else "txn_date_clean"
        inr_col  = "amount_inr" if "amount_inr" in c.columns else "amount_inr_clean"
        curr_col = "original_currency"

        # submission_before_txn
        sub_col = "submission_date_clean"
        txn_col = date_col
        if sub_col in c.columns and txn_col in c.columns:
            sub_dt  = pd.to_datetime(c[sub_col], errors="coerce")
            txn_dt  = pd.to_datetime(c[txn_col], errors="coerce")
            sub_before_txn = int(((sub_dt - txn_dt).dt.days < -1).sum())
        else:
            sub_before_txn = 0

        pipeline_date = datetime.utcnow().strftime("%Y-%m-%d")
        if txn_col in c.columns:
            future_dated = int((c[txn_col].fillna("") > pipeline_date).sum())
        else:
            future_dated = 0

        return {
            "missing_txn_date":             _count_col_null(date_col),
            "amount_sentinels":             _count_col_sentinel("amount_is_sentinel"),
            "unparseable_amounts":          int(
                (c["amount_raw_value"].isna() & ~c.get("amount_is_sentinel", pd.Series(False, index=c.index))).sum()
            ) if "amount_raw_value" in c.columns else 0,
            "missing_vendor":               int(
                c.get("vendor_missing", pd.Series(False, index=c.index)).sum()
            ),
            "duplicate_transactions":       _count_bool_true("is_duplicate"),
            "personal_expenses":            _count_bool_true("is_personal"),
            "vendor_inferred_from_desc":    _count_col_sentinel("vendor_inferred_from_desc"),
            "approximate_rate_currencies":  int(
                c[curr_col].isin(self._approx).sum()
            ) if curr_col in c.columns else 0,
            "future_dated":                 future_dated,
            "negative_amounts":             int(
                (pd.to_numeric(c.get("amount_raw_value", pd.Series(dtype=float)), errors="coerce").fillna(0) < 0).sum()
            ),
            "submission_before_txn":        sub_before_txn,
        }

    def _build_rate_section(self) -> dict:
        return {
            code: {
                "rate":   rate,
                "source": "APPROXIMATE" if code in self._approx else "RBI_REFERENCE",
            }
            for code, rate in self._rates.items()
        }


# ──────────────────────────────────────────────────────────────────────────────
# 2. PIPELINE SUMMARY REPORT
# ──────────────────────────────────────────────────────────────────────────────

class PipelineSummaryReport:
    """
    Render a structured, human-readable summary of a completed pipeline run
    to the console (or any file-like object).

    Parameters
    ----------
    report : dict
        Quality report dict as produced by ``QualityReportWriter.build()``
        or ``ExpenseValidator.run()``.
    logger : logging.Logger, optional
        If supplied, lines are written via ``logger.info``; otherwise
        printed to stdout.
    """

    def __init__(
        self,
        report: dict,
        logger: logging.Logger | None = None,
    ) -> None:
        self._r      = report
        self._logger = logger

    def print(self) -> None:
        """Render and emit the summary."""
        lines = self._render()
        for line in lines:
            if self._logger:
                self._logger.info(line)
            else:
                print(line)

    def as_string(self) -> str:
        """Return the full summary as a single newline-separated string."""
        return "\n".join(self._render())

    # ------------------------------------------------------------------

    def _render(self) -> list[str]:
        r   = self._r
        s   = r.get("summary", {})
        dq  = r.get("data_quality_issues", {})
        amt = r.get("amount_stats_inr", {})

        def hr(char: str = "─", width: int = 64) -> str:
            return char * width

        lines: list[str] = [
            "",
            hr("═"),
            "  EXPENSE MIGRATION PIPELINE — QUALITY REPORT SUMMARY",
            hr("═"),
            f"  Pipeline version : {r.get('pipeline_version', 'N/A')}",
            f"  Run timestamp    : {r.get('run_timestamp', 'N/A')}",
            f"  Schema target    : {r.get('schema_target', 'N/A')}",
            hr(),
            "  ROW COUNTS",
            hr(),
            f"  Total source rows      : {s.get('total_raw_rows', 0):>10,}",
            f"  Cleaned rows           : {s.get('total_cleaned_rows', 0):>10,}",
            f"  Flagged rows           : {s.get('total_flagged_rows', 0):>10,}",
            f"  Clean & unflagged      : {s.get('total_clean_unflagged', 0):>10,}",
            f"  Core-field completeness: {s.get('core_completeness_pct', 0):>9.2f}%",
            hr(),
            "  AMOUNT STATISTICS (INR)",
            hr(),
        ]

        if amt:
            total = amt.get("total_inr")
            mn    = amt.get("mean")
            med   = amt.get("median")
            mn_v  = amt.get("min")
            mx_v  = amt.get("max")
            null  = amt.get("null_count", 0)
            lines += [
                f"  Total portfolio (INR)  : {_inr_format(total) if total else 'N/A':>20}",
                f"  Mean transaction (INR) : {_inr_format(mn) if mn else 'N/A':>20}",
                f"  Median transaction     : {_inr_format(med) if med else 'N/A':>20}",
                f"  Min                    : {_inr_format(mn_v) if mn_v is not None else 'N/A':>20}",
                f"  Max                    : {_inr_format(mx_v) if mx_v is not None else 'N/A':>20}",
                f"  Null amounts           : {null:>10,}",
            ]
        else:
            lines.append("  (amount statistics not available)")

        lines += [
            hr(),
            "  DATA QUALITY ISSUES",
            hr(),
            f"  Missing txn_date           : {dq.get('missing_txn_date', 0):>8,}",
            f"  Amount sentinels (TBD/N/A) : {dq.get('amount_sentinels', 0):>8,}",
            f"  Unparseable amounts        : {dq.get('unparseable_amounts', 0):>8,}",
            f"  Missing vendors            : {dq.get('missing_vendor', 0):>8,}",
            f"  Duplicate transactions     : {dq.get('duplicate_transactions', 0):>8,}",
            f"  Personal expenses          : {dq.get('personal_expenses', 0):>8,}",
            f"  Future-dated transactions  : {dq.get('future_dated', 0):>8,}",
            f"  Negative amounts           : {dq.get('negative_amounts', 0):>8,}",
            f"  Submission before txn date : {dq.get('submission_before_txn', 0):>8,}",
            f"  Approx-rate currencies     : {dq.get('approximate_rate_currencies', 0):>8,}",
            f"  Vendors inferred from desc : {dq.get('vendor_inferred_from_desc', 0):>8,}",
        ]

        # Top flag reasons
        flag_bd = r.get("flag_reason_breakdown", {})
        if flag_bd:
            lines += [hr(), "  TOP FLAG REASONS", hr()]
            for i, (reason, count) in enumerate(list(flag_bd.items())[:8]):
                lines.append(f"  {i+1:2}. {reason[:48]:<48}  {count:>6,}")

        # Currency distribution
        curr_dist = r.get("currency_distribution", {})
        if curr_dist:
            lines += [hr(), "  CURRENCY DISTRIBUTION", hr()]
            for ccy, cnt in list(curr_dist.items())[:10]:
                lines.append(f"  {ccy:<6}  {cnt:>8,}")

        lines += [hr("═"), ""]
        return lines


# ──────────────────────────────────────────────────────────────────────────────
# 3. CLIENT EMAIL DRAFT
# ──────────────────────────────────────────────────────────────────────────────

class ClientEmailDraft:
    """
    Generate a professional CFO-ready email draft summarising audit findings.

    The draft is produced entirely from structured data — no hardcoded client
    names, amounts, or findings.  Pass in the audit findings via the
    constructor and call ``build()`` to get a formatted email string.

    Parameters
    ----------
    consultant_name : str
        Full name of the Integration Consultant signing the email.
    client_company : str
        Client company name for the salutation.
    cfo_name : str
        CFO's name for personalisation.
    audit_period : str
        Human-readable period label, e.g. "April 2026".
    personal_expense_count : int
        Number of personal expenses identified.
    personal_expense_inr : float
        Combined INR value of personal expenses.
    duplicate_count : int
        Number of confirmed duplicate transactions.
    duplicate_value_inr : float
        Combined INR value of duplicate transactions.
    unresolvable_amount_count : int
        Rows with TBD / N/A amounts blocking migration.
    other_issues : list[str], optional
        Additional issue descriptions to include (e.g. vendor naming, dates).
    response_deadline : str, optional
        ISO or human-readable date by which the client must respond.
        Defaults to "3 business days from today".
    """

    def __init__(
        self,
        consultant_name: str,
        client_company: str,
        cfo_name: str,
        audit_period: str,
        personal_expense_count: int,
        personal_expense_inr: float,
        duplicate_count: int,
        duplicate_value_inr: float,
        unresolvable_amount_count: int,
        other_issues: list[str] | None = None,
        response_deadline: str = "3 business days from today",
    ) -> None:
        self.consultant_name          = consultant_name
        self.client_company           = client_company
        self.cfo_name                 = cfo_name
        self.audit_period             = audit_period
        self.personal_expense_count   = personal_expense_count
        self.personal_expense_inr     = personal_expense_inr
        self.duplicate_count          = duplicate_count
        self.duplicate_value_inr      = duplicate_value_inr
        self.unresolvable_amount_count = unresolvable_amount_count
        self.other_issues             = other_issues or []
        self.response_deadline        = response_deadline

    # ------------------------------------------------------------------

    def build(self) -> str:
        """
        Produce the full email text as a string.

        Returns
        -------
        str
            Ready-to-send email text including subject line, body, and
            sign-off.
        """
        personal_fmt    = _inr_format(self.personal_expense_inr)
        duplicate_fmt   = _inr_format(self.duplicate_value_inr)
        total_risk_inr  = self.personal_expense_inr + self.duplicate_value_inr
        total_risk_fmt  = _inr_format(total_risk_inr)

        other_bullets = ""
        if self.other_issues:
            items = "\n".join(f"  • {issue}" for issue in self.other_issues)
            other_bullets = f"\nAdditionally, the following issues were identified:\n{items}\n"

        body = textwrap.dedent(f"""
            Subject: Data Audit Complete — {self.audit_period} Expense File — Action Required by {self.response_deadline}

            {self.cfo_name},

            I have completed the initial data audit of {self.client_company}'s {self.audit_period} expense export. \
Before migration can proceed, your team must resolve several issues that, if loaded as-is, would introduce \
{total_risk_fmt} of financial risk into your ledger and create compliance exposure.

            Findings summary:

              1. Personal expenses in corporate submissions — {self.personal_expense_count} transaction(s) \
totalling {personal_fmt} were submitted under corporate expense accounts. These cannot be loaded into the \
ERP as business expenses without written authorisation.

              2. Duplicate transactions — {self.duplicate_count} confirmed duplicate(s) totalling \
{duplicate_fmt} are present in the file. Loading these without resolution would double-count the spend in \
your ledger and overstate liabilities.

              3. Unresolvable amounts — {self.unresolvable_amount_count} transaction(s) contain placeholder \
values (e.g. "TBD" or "N/A") in the amount field. These rows are blocked from migration until source \
invoices are provided.
            {other_bullets}
            Financial risk of loading without remediation: {total_risk_fmt} in mis-stated transactions \
(personal expenses + duplicates alone).

            Required actions from your team before migration can proceed:

              Action 1 — For each personal expense flagged, confirm in writing whether the expense is \
approved for reimbursement or should be removed from the corporate ledger. Provide employee approval sign-off.

              Action 2 — For each duplicate transaction, confirm which transaction reference is the original \
and which should be voided. A deduplicated file or a written confirmation list is acceptable.

              Action 3 — Supply the original invoices or confirmed amounts for the {self.unresolvable_amount_count} \
blocked transaction(s). Rows with unresolvable amounts cannot be loaded under any circumstances.

            Please provide your responses by {self.response_deadline}. Delays beyond this date will push \
the migration timeline.

            I am available to walk through the flagged transactions on a call if that is more efficient.

            Regards,
            {self.consultant_name}
            Integration Consultant
        """).strip()

        return body

    def write(self, path: str | Path) -> Path:
        """
        Write the email draft to a plain-text file at ``path``.

        Returns
        -------
        Path
            Resolved absolute path of the written file.
        """
        out = Path(path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.build(), encoding="utf-8")
        log.info("ClientEmailDraft: wrote %s", out)
        return out


# ──────────────────────────────────────────────────────────────────────────────
# 4. FLAGGED TRANSACTION REPORT
# ──────────────────────────────────────────────────────────────────────────────

class FlaggedTransactionReport:
    """
    Produce a structured breakdown of flagged transactions, grouped by
    flag-reason category, with per-category INR totals and row counts.

    Parameters
    ----------
    flagged_df : pd.DataFrame
        The flagged-transactions DataFrame output by the cleaning pipeline.
        Expected to contain at minimum: ``flag_reason``, ``amount_inr`` (or
        ``amount_inr_clean``), ``txn_id``.
    """

    def __init__(self, flagged_df: pd.DataFrame) -> None:
        self._df = flagged_df.copy()

    # ------------------------------------------------------------------

    def build(self) -> dict:
        """
        Build and return the flagged-transaction breakdown report.

        Returns
        -------
        dict
            Structure::

                {
                  "generated_at": "ISO timestamp",
                  "total_flagged_rows": int,
                  "total_flagged_inr": float,
                  "categories": [
                    {
                      "reason": str,
                      "row_count": int,
                      "total_inr": float,
                      "pct_of_flagged_rows": float,
                      "sample_txn_ids": [str, ...]   # up to 5 examples
                    },
                    ...
                  ]
                }
        """
        inr_col = "amount_inr" if "amount_inr" in self._df.columns else "amount_inr_clean"
        txn_col = "txn_id" if "txn_id" in self._df.columns else self._df.columns[0]

        if "flag_reason" not in self._df.columns:
            return {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "error": "flag_reason column not present in supplied DataFrame",
            }

        total_rows = len(self._df)
        inr_series = pd.to_numeric(self._df.get(inr_col, pd.Series(dtype=float)), errors="coerce")
        total_inr  = float(inr_series.sum())

        # Explode multi-reason rows (reasons delimited by "; ")
        exploded = (
            self._df.assign(
                _reason=self._df["flag_reason"]
                .fillna("")
                .str.split(";")
            )
            .explode("_reason")
        )
        exploded["_reason"] = exploded["_reason"].str.strip()
        exploded = exploded[exploded["_reason"] != ""]

        categories: list[dict] = []
        for reason, grp in exploded.groupby("_reason", sort=False):
            inr_vals  = pd.to_numeric(grp.get(inr_col, pd.Series(dtype=float)), errors="coerce")
            row_count = len(grp)
            cat_inr   = float(inr_vals.sum())
            samples   = grp[txn_col].dropna().head(5).tolist()

            categories.append({
                "reason":               reason,
                "row_count":            row_count,
                "total_inr":            round(cat_inr, 2),
                "pct_of_flagged_rows":  round(row_count / total_rows * 100, 2) if total_rows else 0.0,
                "sample_txn_ids":       [str(s) for s in samples],
            })

        # Sort by row_count descending
        categories.sort(key=lambda x: -x["row_count"])

        return {
            "generated_at":       datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_flagged_rows": total_rows,
            "total_flagged_inr":  round(total_inr, 2),
            "categories":         categories,
        }

    def write(self, path: str | Path) -> Path:
        """
        Serialise the flagged-transaction report to a JSON file.

        Returns
        -------
        Path
            Resolved path of the written file.
        """
        out = Path(path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.build(), f, indent=2, ensure_ascii=False)
        log.info("FlaggedTransactionReport: wrote %s", out)
        return out

    def print_summary(self, top_n: int = 10) -> None:
        """Print the top-N flag categories to stdout."""
        data = self.build()
        print(f"\nFlagged Transaction Report — {data['total_flagged_rows']:,} rows  "
              f"| Total INR: {_inr_format(data['total_flagged_inr'])}\n")
        for i, cat in enumerate(data["categories"][:top_n], 1):
            print(
                f"  {i:2}. {cat['reason'][:52]:<52}  "
                f"{cat['row_count']:>6,} rows  "
                f"({cat['pct_of_flagged_rows']:>5.1f}%)  "
                f"{_inr_format(cat['total_inr']):>22}"
            )
        print()
