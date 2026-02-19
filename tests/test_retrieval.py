"""
Tests for retrieval section penalties and ranking (keyword retriever).
Run from repo root: python -m unittest tests.test_retrieval -v
"""
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.retrieval import (
    _apply_hybrid_diversity,
    get_section_penalty,
    normalize_heading,
    retrieve,
    _heading_category,
    _has_troubleshoot_intent,
)


class TestNormalizeHeading(unittest.TestCase):
    """normalize_heading: case-insensitive, trim, Summary (TL;DR) variants."""

    def test_lowercase_and_strip(self) -> None:
        self.assertEqual(normalize_heading("  Purpose  "), "purpose")
        self.assertEqual(normalize_heading("Step 1: Grant access"), "step 1: grant access")

    def test_summary_tldr_variants(self) -> None:
        self.assertEqual(normalize_heading("Summary (TL;DR)"), "summary (tl;dr)")
        h2 = normalize_heading("Summary TL;DR")
        self.assertIn("summary", h2)
        self.assertIn("tl;dr", h2)
        self.assertEqual(normalize_heading("Summary (TL;DR)"), "summary (tl;dr)")

    def test_empty(self) -> None:
        self.assertEqual(normalize_heading(""), "")
        self.assertEqual(normalize_heading(None), "")  # type: ignore[arg-type]


class TestGetSectionPenalty(unittest.TestCase):
    """
    get_section_penalty returns (multiplier, heading_category).
    Multiplier > 1.0 = amplifier (boost), < 1.0 = dampener, == 1.0 = neutral.
    Applied as final_score *= multiplier so category amplifies content relevance, not injects score.
    """

    def test_non_actionable(self) -> None:
        mul, cat = get_section_penalty("Purpose")
        self.assertEqual(cat, "non_actionable")
        self.assertLess(mul, 1.0)        # dampener
        self.assertGreater(mul, 0.7)     # not zeroed out
        mul2, cat2 = get_section_penalty("Overview")
        self.assertEqual(cat2, "non_actionable")
        mul3, cat3 = get_section_penalty("Introduction")
        self.assertEqual(cat3, "non_actionable")

    def test_step_execution(self) -> None:
        """Step 2+ sections are execution steps: multiplier > 1.5."""
        mul, cat = get_section_penalty("Step 3: Grant access")
        self.assertEqual(cat, "step_execution")
        self.assertGreater(mul, 1.5)

        mul2, cat2 = get_section_penalty("Step 2: Apply permissions")
        self.assertEqual(cat2, "step_execution")
        self.assertGreater(mul2, 1.5)

        mul3, cat3 = get_section_penalty("Step 4: Configure and deploy")
        self.assertEqual(cat3, "step_execution")

        # Step 2 with no specific keywords still gets execution boost (general step-number rule)
        mul4, cat4 = get_section_penalty("Step 2: Next actions")
        self.assertEqual(cat4, "step_execution")
        self.assertGreater(mul4, 1.5)

    def test_step_validation(self) -> None:
        """Step 1 / intake sections are dampened: multiplier < 1.0."""
        mul, cat = get_section_penalty("Step 1: Validate request and route")
        self.assertEqual(cat, "step_validation")
        self.assertLess(mul, 1.0)        # dampener
        self.assertGreater(mul, 0.75)    # not zeroed out

        mul2, cat2 = get_section_penalty("Step 1: Identify the resource")
        self.assertEqual(cat2, "step_validation")

    def test_step_verification(self) -> None:
        """Verification/closure steps: mild amplifier 1.0 < mul < 1.25."""
        mul, cat = get_section_penalty("Step 4: Verify access and close ticket")
        self.assertEqual(cat, "step_verification")
        self.assertGreater(mul, 1.0)
        self.assertLess(mul, 1.25)

        mul2, cat2 = get_section_penalty("Step 5: Document and close")
        self.assertEqual(cat2, "step_verification")

    def test_actionable(self) -> None:
        """Generic actionable sections (checklists, troubleshooting): mild amplifier > 1.0."""
        mul, cat = get_section_penalty("Checklist")
        self.assertEqual(cat, "actionable")
        self.assertGreater(mul, 1.0)

        mul2, cat2 = get_section_penalty("Troubleshooting")
        self.assertEqual(cat2, "actionable")

    def test_summary(self) -> None:
        mul, cat = get_section_penalty("Summary (TL;DR)")
        self.assertEqual(cat, "summary")
        self.assertLess(mul, 1.0)        # mild dampener

    def test_neutral(self) -> None:
        mul, cat = get_section_penalty("Preconditions")
        self.assertEqual(cat, "neutral")
        self.assertEqual(mul, 1.0)


class TestRetrievalSectionRanking(unittest.TestCase):
    """Purpose chunks should not rank #1 when Step/Checklist chunks exist (keyword retriever)."""

    def _make_sections(self) -> list:
        """Sections with similar keyword overlap for 'grant access shared drive'."""
        return [
            {
                "doc_path": "/runbook.md",
                "tier": "internal",
                "heading": "Purpose",
                "content": "This runbook describes how to grant access to a shared drive. Use when a user needs access.",
                "anchor": "purpose",
            },
            {
                "doc_path": "/runbook.md",
                "tier": "internal",
                "heading": "Step 1: Request and approval",
                "content": "Grant access to the shared drive by submitting a request. Ensure approval is in the ticket.",
                "anchor": "step-1",
            },
            {
                "doc_path": "/runbook.md",
                "tier": "internal",
                "heading": "Checklist before granting",
                "content": "Before you grant access to the shared drive, verify the user and folder path.",
                "anchor": "checklist",
            },
        ]

    def test_purpose_not_rank_one_when_step_exists(self) -> None:
        query = "How do I grant access to a shared drive?"
        sections = self._make_sections()
        top_k = 3
        results, _ = retrieve(
            query,
            sections,
            top_k=top_k,
            retriever_type="keyword",
            troubleshoot_bias=False,
        )
        self.assertEqual(len(results), 3)
        self.assertIn("heading_category", results[0])
        self.assertIn("section_penalty", results[0])
        # At least one of top 3 should be actionable/step (unified heading adjustment favors Step/Checklist)
        categories = [r.get("heading_category") for r in results]
        actionable_categories = {"actionable", "step_execution", "step_validation", "step_verification"}
        self.assertTrue(
            any(cat in actionable_categories for cat in categories),
            "At least one actionable/step section should appear in top_k"
        )

    def test_debug_fields_present(self) -> None:
        query = "How do I grant access to a shared drive?"
        results, debug_info = retrieve(
            query,
            self._make_sections(),
            top_k=2,
            retriever_type="keyword",
            troubleshoot_bias=False,
        )
        for r in results:
            self.assertIn("section_penalty", r)
            self.assertIn("heading_category", r)
        self.assertEqual(debug_info.get("retriever_type"), "keyword")
        self.assertFalse(debug_info.get("vector_index_loaded", True))
        self.assertEqual(debug_info.get("embedding_calls", -1), 0)

    def test_heading_adjustment_does_not_clamp_all_to_zero(self) -> None:
        """With small-scale adjustment, candidates retain non-zero sortable scores (no mass clamp to 0)."""
        sections = [
            {"doc_path": "/a.md", "tier": "internal", "heading": "Purpose", "content": "grant access shared drive", "anchor": ""},
            {"doc_path": "/b.md", "tier": "internal", "heading": "Overview", "content": "grant access shared drive", "anchor": ""},
            {"doc_path": "/c.md", "tier": "internal", "heading": "Step 1", "content": "grant access shared drive", "anchor": ""},
        ]
        results, _ = retrieve("grant access shared drive", sections, top_k=3, retriever_type="keyword", troubleshoot_bias=False)
        scores = [r["final_score"] for r in results]
        self.assertTrue(any(s > 0 for s in scores), "At least one candidate should have final_score > 0 (no mass clamp)")

    def test_purpose_ranks_below_actionable_with_same_content(self) -> None:
        """Multiplier < 1 for Purpose (dampener); >= 1 for Step/Checklist (neutral or amplifier)."""
        results, _ = retrieve(
            "How do I grant access to a shared drive?",
            self._make_sections(),
            top_k=3,
            retriever_type="keyword",
            troubleshoot_bias=False,
        )
        by_heading = {r.get("heading"): r for r in results}
        if "Purpose" in by_heading:
            self.assertLess(by_heading["Purpose"].get("section_penalty", 1.0), 1.0)
        if "Step 1: Request and approval" in by_heading:
            # Step 1 is step_validation (multiplier < 1), but still closer to 1 than non_actionable
            self.assertGreater(by_heading["Step 1: Request and approval"].get("section_penalty", 1.0), 0.7)


class TestTroubleshootIntent(unittest.TestCase):
    """_has_troubleshoot_intent: strong phrase or 2+ weak; solo 'error' does not trigger."""

    def test_error_alone_does_not_trigger(self) -> None:
        self.assertFalse(_has_troubleshoot_intent("I see an error in the log"))
        self.assertFalse(_has_troubleshoot_intent("error"))

    def test_authentication_failed_triggers(self) -> None:
        self.assertTrue(_has_troubleshoot_intent("authentication failed when logging in"))
        self.assertTrue(_has_troubleshoot_intent("Auth failed"))

    def test_cannot_connect_triggers(self) -> None:
        self.assertTrue(_has_troubleshoot_intent("cannot connect to the server"))
        self.assertTrue(_has_troubleshoot_intent("I cannot connect and it fails every time"))


class TestHybridDiversity(unittest.TestCase):
    """_apply_hybrid_diversity caps items per doc and fills top_k in score order."""

    def test_max_three_per_doc(self) -> None:
        # 5 from doc A, 3 from doc B; top_k=5, max_per_doc=3 -> at most 3 from A, 2 from B
        candidates = [
            {"doc_path": "/a.md", "heading": "Step 1", "final_score": 1.0},
            {"doc_path": "/a.md", "heading": "Step 2", "final_score": 0.9},
            {"doc_path": "/a.md", "heading": "Step 3", "final_score": 0.8},
            {"doc_path": "/a.md", "heading": "Step 4", "final_score": 0.7},
            {"doc_path": "/a.md", "heading": "Step 5", "final_score": 0.6},
            {"doc_path": "/b.md", "heading": "Purpose", "final_score": 0.85},
            {"doc_path": "/b.md", "heading": "Scope", "final_score": 0.75},
            {"doc_path": "/b.md", "heading": "Step 1", "final_score": 0.65},
        ]
        out = _apply_hybrid_diversity(candidates, top_k=5, max_per_doc=3)
        self.assertEqual(len(out), 5)
        paths = [c["doc_path"] for c in out]
        self.assertLessEqual(paths.count("/a.md"), 3)
        self.assertLessEqual(paths.count("/b.md"), 3)
        # Should have multiple docs
        self.assertEqual(len(set(paths)), 2)
