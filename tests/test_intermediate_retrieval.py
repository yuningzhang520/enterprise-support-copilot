"""
Minimal tests for extract_key_lines_for_llm (run.py) and heading_preference_delta (retrieval.py).
Run from repo root: python -m pytest tests/test_intermediate_retrieval.py -v
"""
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.run import extract_key_lines_for_llm
from src.retrieval import heading_preference_delta


class TestExtractKeyLinesForLlm(unittest.TestCase):
    """extract_key_lines_for_llm prefers numbered steps and action phrases, drops scaffold."""

    def test_prefers_numbered_steps(self) -> None:
        text = (
            "Use this runbook when: something.\n"
            "1. Confirm approval is present in the ticket.\n"
            "2. Have user sign out and sign back in.\n"
        )
        lines = extract_key_lines_for_llm(text, max_lines=12)
        self.assertIn("1. Confirm approval is present in the ticket.", lines)
        self.assertIn("2. Have user sign out and sign back in.", lines)
        self.assertNotIn("Use this runbook when: something.", lines)

    def test_includes_resolution_verification(self) -> None:
        text = "Resolution: Grant access via admin console.\nExpected result: User sees the drive."
        lines = extract_key_lines_for_llm(text, max_lines=12)
        # Resolution content kept; Expected result: is scaffold label and filtered
        self.assertTrue(any("Resolution:" in ln for ln in lines))
        self.assertFalse(any(ln.strip().lower().startswith("expected result:") for ln in lines))

    def test_max_lines_cap(self) -> None:
        lines_text = "\n".join(f"{i}. Step {i}." for i in range(20))
        lines = extract_key_lines_for_llm(lines_text, max_lines=5)
        self.assertEqual(len(lines), 5)


class TestHeadingPreferenceDelta(unittest.TestCase):
    """heading_preference_delta boosts Step/Troubleshooting, penalizes Purpose/Summary."""

    def test_positive_for_step_troubleshooting(self) -> None:
        self.assertEqual(heading_preference_delta("Step 1: Verify"), 0.12)
        self.assertEqual(heading_preference_delta("Troubleshooting"), 0.12)
        self.assertEqual(heading_preference_delta("Common Issues"), 0.12)

    def test_negative_for_purpose_summary_scope(self) -> None:
        self.assertEqual(heading_preference_delta("Purpose"), -0.18)
        self.assertEqual(heading_preference_delta("Summary"), -0.18)
        self.assertEqual(heading_preference_delta("Scope"), -0.18)

    def test_zero_else(self) -> None:
        self.assertEqual(heading_preference_delta("Preconditions"), 0.0)
        self.assertEqual(heading_preference_delta(""), 0.0)
