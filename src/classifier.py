"""
classifier.py
-------------
AI-powered expense classification engine for enterprise ERP finance migration.

Classifies free-text expense descriptions into canonical categories using a
three-stage pipeline: keyword scoring → amount-band heuristics → LLM fallback.
Supports single-record and batch classification with full audit trails.

Usage:
    classifier = ExpenseClassifier()
    result = classifier.classify("AWS EC2 monthly billing - us-east-1")

    df = classifier.batch_classify(df, description_col="description")
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, asdict, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import anthropic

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

LOW_CONFIDENCE_THRESHOLD: float = 0.65
HIGH_CONFIDENCE_THRESHOLD: float = 0.85
BASE_CONFIDENCE: float = 0.55
CONFIDENCE_PER_MATCH: float = 0.08
MAX_KEYWORD_CONFIDENCE: float = 0.88

LLM_MODEL = "claude-sonnet-4-20250514"
LLM_MAX_TOKENS = 512
LLM_FALLBACK_CONFIDENCE = 0.80

BATCH_LOG_INTERVAL = 50  # log progress every N rows

OUTPUT_COLUMNS: Dict[str, str] = {
    "category":   "expense_category",
    "confidence": "classification_confidence",
    "reasoning":  "classification_reasoning",
    "risk_level": "risk_level",
    "method":     "classification_method",
}

# ---------------------------------------------------------------------------
# Category taxonomy
# ---------------------------------------------------------------------------

class Category(str, Enum):
    CLOUD         = "Cloud Infrastructure"
    SAAS          = "SaaS Subscriptions"
    TRAVEL        = "Travel & Transport"
    MEALS         = "Meals & Catering"
    HARDWARE      = "Hardware & Equipment"
    FINANCE       = "Finance & Banking"
    PERSONAL      = "Personal Expense"
    MISCELLANEOUS = "Miscellaneous"


CATEGORY_KEYWORDS: Dict[Category, List[str]] = {
    Category.CLOUD: [
        "aws", "amazon web services", "azure", "microsoft azure",
        "gcp", "google cloud", "cloud", "server", "hosting",
        "kubernetes", "docker", "compute", "ec2", "s3", "lambda",
        "digitalocean", "cloudflare", "heroku", "databricks",
    ],
    Category.SAAS: [
        "slack", "notion", "zoom", "jira", "confluence", "salesforce",
        "figma", "dropbox", "atlassian", "hubspot", "intercom",
        "subscription", "saas", "license", "seat", "plan",
    ],
    Category.TRAVEL: [
        "uber", "ola", "lyft", "flight", "airline", "airport",
        "hotel", "lodging", "airbnb", "travel", "cab", "taxi",
        "train", "railway", "metro", "boarding pass", "visa fee",
    ],
    Category.MEALS: [
        "restaurant", "swiggy", "zomato", "doordash", "uber eats",
        "dinner", "lunch", "breakfast", "meal", "catering",
        "food", "canteen", "coffee", "cafe", "snack",
    ],
    Category.HARDWARE: [
        "laptop", "macbook", "thinkpad", "monitor", "display",
        "keyboard", "mouse", "headphones", "webcam", "printer",
        "hard drive", "ssd", "ram", "gpu", "hardware", "equipment",
        "desk", "chair", "cable", "charger",
    ],
    Category.FINANCE: [
        "bank", "banking fee", "payment gateway", "stripe", "razorpay",
        "gst", "tax", "tds", "invoice", "finance charge",
        "transaction fee", "wire transfer", "forex", "exchange rate",
        "late fee", "penalty", "interest",
    ],
    Category.PERSONAL: [
        "netflix", "spotify", "amazon prime", "shopping", "vacation",
        "birthday", "anniversary", "gift", "personal", "family",
        "spouse", "movie", "gym", "salon", "apparel",
    ],
}

# ---------------------------------------------------------------------------
# Risk configuration
# ---------------------------------------------------------------------------

CATEGORY_RISK: Dict[Category, str] = {
    Category.CLOUD:         "LOW",
    Category.SAAS:          "LOW",
    Category.TRAVEL:        "MEDIUM",
    Category.MEALS:         "MEDIUM",
    Category.HARDWARE:      "LOW",
    Category.FINANCE:       "MEDIUM",
    Category.PERSONAL:      "HIGH",
    Category.MISCELLANEOUS: "HIGH",
}

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class ClassificationMethod(str, Enum):
    KEYWORD = "keyword"
    LLM     = "llm"
    FALLBACK = "fallback"


@dataclass
class ClassificationResult:
    """Full audit record for a single expense classification."""

    category:   str
    confidence: float
    reasoning:  str
    risk_level: str
    method:     str
    raw_input:  str = field(default="", repr=False)

    def to_dict(self) -> Dict:
        return asdict(self)


def _fallback_result(raw: str = "", reason: str = "") -> ClassificationResult:
    return ClassificationResult(
        category=Category.MISCELLANEOUS.value,
        confidence=0.0,
        reasoning=reason or "Classification could not be completed.",
        risk_level="HIGH",
        method=ClassificationMethod.FALLBACK.value,
        raw_input=raw,
    )


# ---------------------------------------------------------------------------
# Keyword scoring
# ---------------------------------------------------------------------------

def _normalize(text: object) -> str:
    """Lowercase and strip *text*; return empty string for nulls."""
    if pd.isna(text):
        return ""
    return str(text).strip().lower()


def _score_keywords(description: str) -> Tuple[Optional[Category], float, List[str]]:
    """
    Score *description* against every category's keyword list.

    Returns
    -------
    (best_category, confidence, matched_keywords)
    None for best_category when no keyword matches at all.
    """
    best_category: Optional[Category] = None
    best_score = 0.0
    best_matches: List[str] = []

    for category, keywords in CATEGORY_KEYWORDS.items():
        matched = [kw for kw in keywords if kw in description]
        if not matched:
            continue
        score = min(MAX_KEYWORD_CONFIDENCE, BASE_CONFIDENCE + len(matched) * CONFIDENCE_PER_MATCH)
        if score > best_score:
            best_category = category
            best_score    = round(score, 3)
            best_matches  = matched

    return best_category, best_score, best_matches


# ---------------------------------------------------------------------------
# LLM classification
# ---------------------------------------------------------------------------

_LLM_SYSTEM = """\
You are a senior finance analyst classifying corporate expense descriptions for an ERP migration audit.

Respond with a JSON object — no markdown, no preamble — using exactly this schema:
{
  "category": "<one of the allowed values>",
  "confidence": <float 0.0–1.0>,
  "reasoning": "<one concise sentence>"
}

Allowed category values:
  Cloud Infrastructure | SaaS Subscriptions | Travel & Transport |
  Meals & Catering | Hardware & Equipment | Finance & Banking |
  Personal Expense | Miscellaneous

Rules:
- Choose the single most appropriate category.
- confidence reflects how certain you are given the text alone.
- reasoning must cite the specific signal(s) that led to your decision.
- Never invent facts not present in the description.
"""


def _llm_classify(client: anthropic.Anthropic, description: str) -> ClassificationResult:
    """Call the Anthropic API to classify *description*."""
    import json

    prompt = f'Classify this expense description:\n\n"{description}"'

    message = client.messages.create(
        model=LLM_MAX_TOKENS and LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        system=_LLM_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )

    raw_text = message.content[0].text.strip()

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned non-JSON response: {raw_text!r}") from exc

    category   = parsed.get("category", Category.MISCELLANEOUS.value)
    confidence = float(parsed.get("confidence", LLM_FALLBACK_CONFIDENCE))
    reasoning  = parsed.get("reasoning", "LLM classification — no reasoning supplied.")

    # Validate category
    valid_values = {c.value for c in Category}
    if category not in valid_values:
        logger.warning("LLM returned unknown category %r — defaulting to Miscellaneous.", category)
        category = Category.MISCELLANEOUS.value

    risk = CATEGORY_RISK.get(Category(category), "HIGH")

    return ClassificationResult(
        category=category,
        confidence=round(confidence, 3),
        reasoning=reasoning,
        risk_level=risk,
        method=ClassificationMethod.LLM.value,
        raw_input=description,
    )


# ---------------------------------------------------------------------------
# Classifier engine
# ---------------------------------------------------------------------------

class ExpenseClassifier:
    """
    Three-stage expense classification engine.

    Stage 1 — Keyword scoring: fast, deterministic, zero-cost.
    Stage 2 — LLM classification: high accuracy for ambiguous descriptions;
               invoked when keyword confidence is below *llm_threshold* or
               when *force_llm=True*.
    Stage 3 — Fallback: returns Miscellaneous on any unhandled exception.

    Parameters
    ----------
    llm_threshold:
        Keyword confidence below which the LLM is consulted.
        Set to 0.0 to disable LLM entirely; 1.0 to always use it.
    api_key:
        Anthropic API key. Falls back to the ``ANTHROPIC_API_KEY``
        environment variable when omitted.
    retry_attempts:
        Number of LLM retry attempts on transient API errors.
    retry_delay:
        Seconds to wait between retry attempts.
    """

    def __init__(
        self,
        llm_threshold: float = LOW_CONFIDENCE_THRESHOLD,
        api_key: Optional[str] = None,
        retry_attempts: int = 2,
        retry_delay: float = 1.5,
    ) -> None:
        self._threshold     = llm_threshold
        self._retry_attempts = retry_attempts
        self._retry_delay   = retry_delay

        resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self._client: Optional[anthropic.Anthropic] = (
            anthropic.Anthropic(api_key=resolved_key) if resolved_key else None
        )
        if not self._client:
            logger.warning(
                "ANTHROPIC_API_KEY not set — LLM fallback disabled. "
                "Only keyword classification will be used."
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _keyword_result(
        self, description: str, category: Category, score: float, matches: List[str]
    ) -> ClassificationResult:
        kw_list  = ", ".join(f'"{m}"' for m in matches)
        risk     = CATEGORY_RISK.get(category, "HIGH")
        return ClassificationResult(
            category=category.value,
            confidence=score,
            reasoning=f"Keyword match on: {kw_list}.",
            risk_level=risk,
            method=ClassificationMethod.KEYWORD.value,
            raw_input=description,
        )

    def _llm_with_retry(self, description: str) -> ClassificationResult:
        last_exc: Exception = RuntimeError("No attempts made.")
        for attempt in range(1, self._retry_attempts + 2):
            try:
                return _llm_classify(self._client, description)
            except anthropic.APIStatusError as exc:
                logger.warning("LLM API error (attempt %d/%d): %s", attempt, self._retry_attempts + 1, exc)
                last_exc = exc
                if attempt <= self._retry_attempts:
                    time.sleep(self._retry_delay)
            except Exception as exc:
                logger.exception("Unexpected LLM error on attempt %d.", attempt)
                last_exc = exc
                break

        raise last_exc

    # ------------------------------------------------------------------
    # Public API — single record
    # ------------------------------------------------------------------

    def classify(self, description: str, force_llm: bool = False) -> ClassificationResult:
        """
        Classify a single expense description.

        Parameters
        ----------
        description:
            Free-text expense description.
        force_llm:
            Skip keyword scoring and go directly to the LLM.

        Returns
        -------
        ClassificationResult
        """
        try:
            normalised = _normalize(description)

            if not normalised:
                return _fallback_result(description, "Empty description provided.")

            # Stage 1 — keyword scoring
            if not force_llm:
                category, score, matches = _score_keywords(normalised)
                if category and score >= self._threshold:
                    logger.debug(
                        "Keyword hit: %r → %s (%.0f%%)", description, category.value, score * 100
                    )
                    return self._keyword_result(normalised, category, score, matches)

            # Stage 2 — LLM
            if self._client:
                logger.debug("Routing to LLM: %r", description)
                return self._llm_with_retry(normalised)

            # Stage 2 degraded — no API key, use keyword result even if low-confidence
            if not force_llm:
                category, score, matches = _score_keywords(normalised)
                if category:
                    logger.debug("Low-confidence keyword result (no LLM): %r", description)
                    return self._keyword_result(normalised, category, score, matches)

            return _fallback_result(normalised, "No keyword match and LLM unavailable.")

        except Exception:
            logger.exception("Classification failed for: %r", description)
            return _fallback_result(description, "Unexpected error during classification.")

    # ------------------------------------------------------------------
    # Public API — batch
    # ------------------------------------------------------------------

    def batch_classify(
        self,
        dataframe: pd.DataFrame,
        description_col: str = "description",
        force_llm: bool = False,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> pd.DataFrame:
        """
        Classify all rows in *dataframe* and append result columns.

        Parameters
        ----------
        dataframe:
            Input DataFrame; must contain *description_col*.
        description_col:
            Column holding free-text expense descriptions.
        force_llm:
            Route every row through the LLM regardless of keyword score.
        on_progress:
            Optional callback ``fn(current, total)`` called every
            ``BATCH_LOG_INTERVAL`` rows.

        Returns
        -------
        pd.DataFrame
            Original frame with five appended columns (see ``OUTPUT_COLUMNS``).

        Raises
        ------
        ValueError
            If *description_col* is absent from *dataframe*.
        """
        if description_col not in dataframe.columns:
            raise ValueError(
                f"Column '{description_col}' not found. "
                f"Available: {list(dataframe.columns)}"
            )

        total = len(dataframe)
        logger.info("Batch classification started — %d rows.", total)

        results: List[ClassificationResult] = []

        for idx, raw in enumerate(dataframe[description_col].fillna(""), start=1):
            results.append(self.classify(raw, force_llm=force_llm))

            if idx % BATCH_LOG_INTERVAL == 0 or idx == total:
                logger.info("  %d / %d rows classified.", idx, total)
                if on_progress:
                    on_progress(idx, total)

        col = OUTPUT_COLUMNS
        dataframe[col["category"]]   = [r.category   for r in results]
        dataframe[col["confidence"]] = [r.confidence for r in results]
        dataframe[col["reasoning"]]  = [r.reasoning  for r in results]
        dataframe[col["risk_level"]] = [r.risk_level for r in results]
        dataframe[col["method"]]     = [r.method     for r in results]

        logger.info("Batch classification complete.")
        return dataframe

    # ------------------------------------------------------------------
    # Public API — analytics
    # ------------------------------------------------------------------

    def low_confidence_records(
        self,
        dataframe: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Return rows whose confidence falls below *threshold*."""
        col = OUTPUT_COLUMNS["confidence"]
        if col not in dataframe.columns:
            raise ValueError("Run `batch_classify` before calling this method.")
        cutoff = threshold if threshold is not None else self._threshold
        return dataframe[dataframe[col] < cutoff].copy()

    def category_summary(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame with per-category counts, total spend, and
        average confidence — useful for audit reporting.
        """
        cat_col  = OUTPUT_COLUMNS["category"]
        conf_col = OUTPUT_COLUMNS["confidence"]

        if cat_col not in dataframe.columns:
            raise ValueError("Run `batch_classify` before calling this method.")

        agg: Dict[str, object] = {cat_col: "count"}
        if conf_col in dataframe.columns:
            agg[conf_col] = "mean"
        if "amount_inr" in dataframe.columns:
            agg["amount_inr"] = "sum"

        summary = (
            dataframe.groupby(cat_col)
            .agg(agg)
            .rename(columns={
                cat_col:      "transaction_count",
                conf_col:     "avg_confidence",
                "amount_inr": "total_spend_inr",
            })
            .sort_values("transaction_count", ascending=False)
            .reset_index()
        )
        return summary


# ---------------------------------------------------------------------------
# CLI / smoke-test entry point
# ---------------------------------------------------------------------------

def _run_demo() -> None:
    classifier = ExpenseClassifier()

    sample = pd.DataFrame({
        "description": [
            "AWS EC2 compute — us-east-1 monthly billing",
            "Uber airport transfer — BLR terminal 2",
            "Swiggy team lunch order",
            "Netflix annual family plan",
            "MacBook Pro 14-inch — engineering hire",
            "Stripe payment gateway transaction fee",
            "Notion team workspace annual subscription",
            "Random petty cash — no receipt",
        ],
        "amount_inr": [42800, 680, 3200, 649, 189900, 240, 9600, 500],
    })

    df = classifier.batch_classify(sample)
    summary = classifier.category_summary(df)
    low_conf = classifier.low_confidence_records(df)

    _section("CLASSIFIED EXPENSES")
    print(df[[
        "description",
        OUTPUT_COLUMNS["category"],
        OUTPUT_COLUMNS["confidence"],
        OUTPUT_COLUMNS["risk_level"],
        OUTPUT_COLUMNS["method"],
    ]].to_string(index=False))

    _section("CATEGORY SUMMARY")
    print(summary.to_string(index=False))

    _section("LOW CONFIDENCE RECORDS")
    if low_conf.empty:
        print("  (none)")
    else:
        print(low_conf[["description", OUTPUT_COLUMNS["category"], OUTPUT_COLUMNS["confidence"]]].to_string(index=False))


def _section(title: str) -> None:
    width = 72
    print(f"\n{'─' * width}\n  {title}\n{'─' * width}")


if __name__ == "__main__":
    try:
        _run_demo()
    except Exception:
        logger.exception("Demo execution failed.")
