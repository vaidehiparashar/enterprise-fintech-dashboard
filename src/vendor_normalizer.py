"""
vendor_normalizer.py
--------------------
Enterprise-grade vendor normalization engine with exact matching, fuzzy
matching, and description-level inference against a canonical vendor taxonomy.

Usage:
    normalizer = VendorNormalizer()
    result = normalizer.normalize_vendor("amazon aws")
    results = normalizer.batch_normalize(["AWS India", "uber trip"])
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, asdict
from difflib import get_close_matches
from typing import Dict, List, Optional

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

EXACT_MATCH_CONFIDENCE: float = 0.98
FUZZY_MATCH_CUTOFF: float = 0.70
FUZZY_CONFIDENCE_MIN: float = 0.70
FUZZY_CONFIDENCE_MAX: float = 0.95
INFERRED_CONFIDENCE: float = 0.78
UNKNOWN_CONFIDENCE: float = 0.25

# ---------------------------------------------------------------------------
# Canonical vendor taxonomy
# ---------------------------------------------------------------------------

CANONICAL_VENDOR_MAP: Dict[str, List[str]] = {
    "Amazon Web Services": [
        "aws", "amazon aws", "amazon web services", "aws india", "amazon cloud",
    ],
    "Microsoft Azure": [
        "azure", "microsoft azure", "azure cloud",
    ],
    "Google Cloud Platform": [
        "gcp", "google cloud", "google cloud platform",
    ],
    "Zoom Video Communications": [
        "zoom", "zoom.us", "zoom subscription",
    ],
    "Uber Technologies": [
        "uber", "uber trip", "uber business", "uber ride",
    ],
    "Swiggy": [
        "swiggy", "swiggy food", "swiggy order",
    ],
    "Zomato": [
        "zomato", "zomato order", "zomato food",
    ],
    "Atlassian": [
        "jira", "atlassian", "confluence",
    ],
    "Notion": [
        "notion", "notion.so",
    ],
}

# Flat alias → canonical lookup, built once at import time.
ALIAS_LOOKUP: Dict[str, str] = {
    alias.lower(): canonical
    for canonical, aliases in CANONICAL_VENDOR_MAP.items()
    for alias in aliases
}

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class NormalizationResult:
    """Normalisation output for a single vendor string."""

    canonical_vendor: str
    confidence: float
    matched_alias: str
    reasoning: str

    def to_dict(self) -> Dict:
        return asdict(self)


_UNKNOWN = NormalizationResult(
    canonical_vendor="UNKNOWN",
    confidence=0.0,
    matched_alias="",
    reasoning="",
)


# ---------------------------------------------------------------------------
# Normalizer engine
# ---------------------------------------------------------------------------

class VendorNormalizer:
    """
    Resolves raw vendor strings to canonical vendor names via a three-stage
    pipeline: exact alias lookup → fuzzy alias matching → substring inference.

    Parameters
    ----------
    vendor_map:
        Override the default canonical vendor taxonomy.
    fuzzy_cutoff:
        Minimum similarity ratio accepted by the fuzzy matcher (0–1).
    """

    _STRIP_PATTERN = re.compile(r"[^a-z0-9\s]")

    def __init__(
        self,
        vendor_map: Optional[Dict[str, List[str]]] = None,
        fuzzy_cutoff: float = FUZZY_MATCH_CUTOFF,
    ) -> None:
        self._vendor_map = vendor_map or CANONICAL_VENDOR_MAP
        self._fuzzy_cutoff = fuzzy_cutoff

        # Rebuild alias lookup if a custom map was supplied.
        if vendor_map:
            self._alias_lookup: Dict[str, str] = {
                alias.lower(): canonical
                for canonical, aliases in self._vendor_map.items()
                for alias in aliases
            }
        else:
            self._alias_lookup = ALIAS_LOOKUP

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalize(self, text: object) -> str:
        """Lowercase, strip, and remove non-alphanumeric characters."""
        if text is None:
            return ""
        cleaned = str(text).strip().lower()
        return self._STRIP_PATTERN.sub("", cleaned)

    def _exact_match(self, vendor: str) -> Optional[NormalizationResult]:
        canonical = self._alias_lookup.get(vendor)
        if canonical:
            return NormalizationResult(
                canonical_vendor=canonical,
                confidence=EXACT_MATCH_CONFIDENCE,
                matched_alias=vendor,
                reasoning="Exact alias match.",
            )
        return None

    def _fuzzy_match(self, vendor: str) -> Optional[NormalizationResult]:
        matches = get_close_matches(
            vendor,
            self._alias_lookup.keys(),
            n=1,
            cutoff=self._fuzzy_cutoff,
        )
        if not matches:
            return None

        best_alias = matches[0]
        canonical = self._alias_lookup[best_alias]
        confidence = self._jaccard_similarity(vendor, best_alias)

        return NormalizationResult(
            canonical_vendor=canonical,
            confidence=round(confidence, 2),
            matched_alias=best_alias,
            reasoning="Fuzzy alias match via similarity scoring.",
        )

    def _infer_from_description(self, vendor: str) -> Optional[NormalizationResult]:
        """Substring scan — catches aliases embedded in longer strings."""
        for canonical, aliases in self._vendor_map.items():
            for alias in aliases:
                if alias.lower() in vendor:
                    return NormalizationResult(
                        canonical_vendor=canonical,
                        confidence=INFERRED_CONFIDENCE,
                        matched_alias=alias,
                        reasoning="Vendor inferred from embedded alias.",
                    )
        return None

    @staticmethod
    def _jaccard_similarity(a: str, b: str) -> float:
        """Token-level Jaccard similarity, clamped to [0.70, 0.95]."""
        tokens_a, tokens_b = set(a.split()), set(b.split())
        if not tokens_a or not tokens_b:
            return FUZZY_CONFIDENCE_MIN
        score = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
        return min(FUZZY_CONFIDENCE_MAX, max(FUZZY_CONFIDENCE_MIN, score))

    # ------------------------------------------------------------------
    # Public API — single record
    # ------------------------------------------------------------------

    def normalize_vendor(self, raw_vendor: str) -> Dict:
        """
        Resolve *raw_vendor* to its canonical name.

        Resolution order: exact match → fuzzy match → description inference
        → UNKNOWN fallback.

        Parameters
        ----------
        raw_vendor:
            Raw vendor string from a transaction or expense record.

        Returns
        -------
        dict
            Keys: ``canonical_vendor``, ``confidence``,
            ``matched_alias``, ``reasoning``.
        """
        try:
            normalised = self._normalize(raw_vendor)
            logger.debug("Normalising vendor: %r", raw_vendor)

            if not normalised:
                return NormalizationResult(
                    canonical_vendor="UNKNOWN",
                    confidence=0.0,
                    matched_alias="",
                    reasoning="Empty vendor input received.",
                ).to_dict()

            for strategy in (
                self._exact_match,
                self._fuzzy_match,
                self._infer_from_description,
            ):
                result = strategy(normalised)
                if result:
                    logger.debug(
                        "Resolved %r → %s (%.0f%%) via %s",
                        raw_vendor,
                        result.canonical_vendor,
                        result.confidence * 100,
                        strategy.__name__,
                    )
                    return result.to_dict()

            logger.warning("Unresolved vendor: %r", raw_vendor)
            return NormalizationResult(
                canonical_vendor="UNKNOWN",
                confidence=UNKNOWN_CONFIDENCE,
                matched_alias="",
                reasoning="No reliable canonical mapping found.",
            ).to_dict()

        except Exception:
            logger.exception("Normalisation failed for vendor: %r", raw_vendor)
            return NormalizationResult(
                canonical_vendor="UNKNOWN",
                confidence=0.0,
                matched_alias="",
                reasoning="Normalisation encountered an unexpected error.",
            ).to_dict()

    # ------------------------------------------------------------------
    # Public API — batch processing
    # ------------------------------------------------------------------

    def batch_normalize(self, vendors: List[str]) -> List[Dict]:
        """
        Normalise a list of raw vendor strings.

        Parameters
        ----------
        vendors:
            List of raw vendor strings.

        Returns
        -------
        list[dict]
            One result dict per input vendor, in the same order.
        """
        logger.info("Batch normalisation started — %d vendors.", len(vendors))
        results = [self.normalize_vendor(v) for v in vendors]
        logger.info("Batch normalisation complete.")
        return results

    # ------------------------------------------------------------------
    # Public API — analytics
    # ------------------------------------------------------------------

    def generate_vendor_summary(self, results: List[Dict]) -> Dict[str, int]:
        """
        Return a frequency count of resolved canonical vendors.

        Parameters
        ----------
        results:
            Output of ``batch_normalize``.
        """
        summary: Dict[str, int] = defaultdict(int)
        for r in results:
            summary[r["canonical_vendor"]] += 1
        return dict(summary)


# ---------------------------------------------------------------------------
# CLI / smoke-test entry point
# ---------------------------------------------------------------------------

def _run_demo() -> None:
    normalizer = VendorNormalizer()

    sample_vendors = [
        "AWS India",
        "amazon aws",
        "uber trip",
        "zoom.us",
        "swiggy order",
        "random unknown vendor",
    ]

    results = normalizer.batch_normalize(sample_vendors)
    summary = normalizer.generate_vendor_summary(results)

    _section("NORMALIZED RESULTS")
    for raw, result in zip(sample_vendors, results):
        print(
            f"  {raw!r:<30} → {result['canonical_vendor']:<32}"
            f"(conf: {result['confidence']:.0%},  {result['reasoning']})"
        )

    _section("VENDOR SUMMARY")
    for vendor, count in summary.items():
        print(f"  {vendor:<32} {count}")


def _section(title: str) -> None:
    width = 72
    print(f"\n{'─' * width}\n  {title}\n{'─' * width}")


if __name__ == "__main__":
    try:
        _run_demo()
    except Exception:
        logger.exception("Demo execution failed.")
