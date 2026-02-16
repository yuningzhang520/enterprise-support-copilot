"""
Tests for retrieval confidence (Scheme A: top1 + margin).
Run from repo root: python -m unittest tests.test_confidence -v
"""
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.run import confidence_from_top1_margin, _retrieval_confidence_signals


class TestConfidenceFromTop1Margin(unittest.TestCase):
    """Scheme A: continuous confidence from top1 and margin; audit-friendly reason."""

    def test_n0_conf_zero_reason_no_results(self) -> None:
        """n=0 -> conf=0.0, reason contains no_results."""
        conf, reason = confidence_from_top1_margin(0.0, 0.0, 0.0, 0)
        self.assertEqual(conf, 0.0)
        self.assertIn("no_results", reason)
        self.assertIn("n=0", reason)

    def test_n1_top1_80_continuous_in_range(self) -> None:
        """n=1, top1=0.80 -> confidence in (0.6, 1.0); n<2 so bonus=0.000 in reason."""
        conf, reason = confidence_from_top1_margin(0.80, 0.0, 0.80, 1)
        self.assertGreater(conf, 0.60)
        self.assertLess(conf, 1.0)
        self.assertIn("bonus=0.000", reason)
        self.assertIn("n=1", reason)

    def test_n2_small_margin_lower_than_large_margin(self) -> None:
        """n=2, top1=0.80 top2=0.79 margin=0.01 -> confidence lower than margin=0.20 case."""
        conf_small, _ = confidence_from_top1_margin(0.80, 0.79, 0.01, 2)
        conf_large, _ = confidence_from_top1_margin(0.80, 0.60, 0.20, 2)
        self.assertLess(conf_small, conf_large)

    def test_monotonicity_top1(self) -> None:
        """Increasing top1 (fixed margin) increases confidence."""
        conf_low, _ = confidence_from_top1_margin(0.50, 0.30, 0.20, 2)
        conf_high, _ = confidence_from_top1_margin(0.90, 0.70, 0.20, 2)
        self.assertLess(conf_low, conf_high)

    def test_monotonicity_margin(self) -> None:
        """Increasing margin (fixed top1) increases confidence."""
        conf_small, _ = confidence_from_top1_margin(0.80, 0.79, 0.01, 2)
        conf_large, _ = confidence_from_top1_margin(0.80, 0.60, 0.20, 2)
        self.assertLess(conf_small, conf_large)

    def test_reason_contains_expected_tokens(self) -> None:
        """Reason string is audit-friendly: n, top1, top2, margin, base, bonus, conf."""
        _, reason = confidence_from_top1_margin(0.78, 0.70, 0.08, 5)
        for token in ("n=5", "top1=", "top2=", "margin=", "base=", "bonus=", "conf="):
            self.assertIn(token, reason, msg=f"expected {token!r} in reason")


class TestRetrievalConfidenceSignals(unittest.TestCase):
    """Extraction of top1, top2, margin, n_results from result list."""

    def test_empty_results(self) -> None:
        top1, top2, margin, n = _retrieval_confidence_signals([])
        self.assertEqual(n, 0)
        self.assertEqual(top1, 0.0)
        self.assertEqual(top2, 0.0)
        self.assertEqual(margin, 0.0)

    def test_single_result_uses_final_score(self) -> None:
        results = [{"final_score": 0.9, "doc_path": "/a.md"}]
        top1, top2, margin, n = _retrieval_confidence_signals(results)
        self.assertEqual(n, 1)
        self.assertEqual(top1, 0.9)
        self.assertEqual(top2, 0.0)
        self.assertEqual(margin, 0.9)

    def test_two_results_margin_top1_minus_top2(self) -> None:
        results = [
            {"final_score": 0.8, "doc_path": "/a.md"},
            {"final_score": 0.6, "doc_path": "/b.md"},
        ]
        top1, top2, margin, n = _retrieval_confidence_signals(results)
        self.assertEqual(n, 2)
        self.assertEqual(top1, 0.8)
        self.assertEqual(top2, 0.6)
        self.assertAlmostEqual(margin, 0.2)

    def test_fallback_to_score_key(self) -> None:
        """When final_score missing, use score (e.g. keyword-only path)."""
        results = [{"score": 0.7, "doc_path": "/a.md"}]
        top1, top2, margin, n = _retrieval_confidence_signals(results)
        self.assertEqual(n, 1)
        self.assertEqual(top1, 0.7)
        self.assertEqual(margin, 0.7)
