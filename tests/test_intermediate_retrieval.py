"""
Minimal tests for extract_key_lines_for_llm (run.py), retrieval ranking, and intermediate validation.
Run from repo root: python -m unittest tests.test_intermediate_retrieval -v
"""
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.run import (
    _build_output_json,
    _deterministic_intermediate,
    answer_from_intermediate,
    extract_key_lines_for_llm,
    _validate_intermediate_v2,
)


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

    def test_verification_with_content_preserved(self) -> None:
        """Verification: lines with substantive content are kept (not dropped as noise)."""
        text = "Verification: user can access the drive and see shared folders."
        lines = extract_key_lines_for_llm(text, max_lines=12)
        self.assertTrue(any("Verification:" in ln and "user can access" in ln for ln in lines))

    def test_colon_ended_header_concatenated_with_next(self) -> None:
        """Lines ending with ':' and no content after are merged with next non-empty line for grounding."""
        text = (
            "1. Confirm approval.\n"
            "2. Add user to the correct group:\n"
            "   - Add them to group X.\n"
            "3. Verify access.\n"
        )
        lines = extract_key_lines_for_llm(text, max_lines=12)
        # "2. Add user to the correct group:" should be merged with "   - Add them to group X."
        merged = [ln for ln in lines if "Add user to the correct group" in ln and "Add them to group X" in ln]
        self.assertTrue(len(merged) >= 1, msg=f"Expected merged line, got lines={lines}")


class TestValidateIntermediateV2EvidenceCoverage(unittest.TestCase):
    """Validation checks evidence_bullets count/shape and valid source_ids; it does NOT enforce distinct source_id coverage.
    Intermediates with 1-2 source_ids in evidence are accepted (avoids brittle failures from LLM variability)."""

    def _source_map(self, n: int):
        return {f"S{i+1}": {"source_id": f"S{i+1}", "doc_name": f"doc{i+1}", "anchor": ""} for i in range(n)}

    def test_five_sources_two_distinct_accepted(self) -> None:
        """Evidence from 2 distinct sources is accepted; no min distinct-source count."""
        source_map = self._source_map(5)
        obj = {
            "summary_steps": [
                {"step": "Check the application log", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Restart the service", "rationale": "From S2", "source_ids": ["S2"]},
            ],
            "evidence_bullets": [
                {"text": "Check the application log.", "source_id": "S1"},
                {"text": "Restart the service if needed.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Relevant runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_one_source_evidence_accepted(self) -> None:
        """Evidence from a single source is accepted (no min distinct-source rule)."""
        source_map = self._source_map(3)
        obj = {
            "summary_steps": [
                {"step": "Check the application log", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Restart the service", "rationale": "From S1", "source_ids": ["S1"]},
            ],
            "evidence_bullets": [
                {"text": "Check the application log.", "source_id": "S1"},
                {"text": "Restart the service if needed.", "source_id": "S1"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Relevant runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_five_sources_three_distinct_accepted(self) -> None:
        source_map = self._source_map(5)
        obj = {
            "summary_steps": [
                {"step": "Check the application log", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Restart the service", "rationale": "From S2", "source_ids": ["S2"]},
                {"step": "Verify network connectivity", "rationale": "From S3", "source_ids": ["S3"]},
            ],
            "evidence_bullets": [
                {"text": "Check the application log.", "source_id": "S1"},
                {"text": "Restart the service if needed.", "source_id": "S2"},
                {"text": "Verify network connectivity.", "source_id": "S3"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Relevant runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_three_sources_two_bullets_accepted(self) -> None:
        source_map = self._source_map(3)
        obj = {
            "summary_steps": [
                {"step": "Check the application log", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Restart the service", "rationale": "From S2", "source_ids": ["S2"]},
            ],
            "evidence_bullets": [
                {"text": "Check the application log.", "source_id": "S1"},
                {"text": "Restart the service if needed.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Relevant runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)


class TestAnswerFromIntermediateProposedActions(unittest.TestCase):
    """proposed_actions includes up to 5 summary steps; demo: clarifying question not shown or added."""

    def test_five_steps_yields_five_proposed_actions(self) -> None:
        intermediate = {
            "summary_steps": [
                {"step": "Step one", "rationale": "r1", "source_ids": ["S1"]},
                {"step": "Step two", "rationale": "r2", "source_ids": ["S2"]},
                {"step": "Step three", "rationale": "r3", "source_ids": ["S3"]},
                {"step": "Step four", "rationale": "r4", "source_ids": ["S4"]},
                {"step": "Verify access and document", "rationale": "r5", "source_ids": ["S5"]},
            ],
            "evidence_bullets": [],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "",
        }
        _, proposed_actions = answer_from_intermediate(intermediate)
        self.assertEqual(len(proposed_actions), 5)
        self.assertIn("Verify access and document", proposed_actions)

    def test_clarifying_not_in_answer_or_proposed_actions(self) -> None:
        """Demo: clarifying_question is not shown in answer and not added to proposed_actions."""
        intermediate = {
            "summary_steps": [
                {"step": "A", "rationale": "r1", "source_ids": []},
                {"step": "B", "rationale": "r2", "source_ids": []},
                {"step": "C", "rationale": "r3", "source_ids": []},
                {"step": "D", "rationale": "r4", "source_ids": []},
                {"step": "E", "rationale": "r5", "source_ids": []},
            ],
            "evidence_bullets": [],
            "clarifying_question": "What is your user ID?",
            "confidence_level": "Medium",
            "confidence_reason": "",
        }
        answer_text, proposed_actions = answer_from_intermediate(intermediate)
        self.assertNotIn("Clarifying question", answer_text)
        self.assertEqual(len(proposed_actions), 5)
        self.assertNotIn("Provide requested details to proceed", proposed_actions)

    def test_empty_steps_fallback(self) -> None:
        intermediate = {
            "summary_steps": [],
            "evidence_bullets": [],
            "clarifying_question": "",
            "confidence_level": "Low",
            "confidence_reason": "",
        }
        _, proposed_actions = answer_from_intermediate(intermediate)
        self.assertEqual(proposed_actions, ["Follow the cited runbook steps"])

    def test_duplicate_steps_deduped(self) -> None:
        intermediate = {
            "summary_steps": [
                {"step": "Same step", "rationale": "r1", "source_ids": []},
                {"step": "Same step", "rationale": "r2", "source_ids": []},
                {"step": "Other step", "rationale": "r3", "source_ids": []},
            ],
            "evidence_bullets": [],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "",
        }
        _, proposed_actions = answer_from_intermediate(intermediate)
        self.assertEqual(len(proposed_actions), 2)
        self.assertEqual(proposed_actions[0], "Same step")
        self.assertEqual(proposed_actions[1], "Other step")


class TestValidateIntermediateV2Grounding(unittest.TestCase):
    """Extract-then-compose: step must be substring of evidence or stitch of 2-3 phrases from cited evidence (max 2 sources)."""

    def _source_map(self, n: int):
        return {f"S{i+1}": {"source_id": f"S{i+1}", "doc_name": f"doc{i+1}", "anchor": ""} for i in range(n)}

    def test_valid_step_substring_of_evidence(self) -> None:
        """Step is a substring of one cited evidence line -> valid."""
        source_map = self._source_map(2)
        obj = {
            "summary_steps": [
                {"step": "Confirm approval is present in the ticket", "rationale": "From runbook", "source_ids": ["S1"]},
                {"step": "Add user to the shared drive group", "rationale": "From runbook", "source_ids": ["S2"]},
            ],
            "evidence_bullets": [
                {"text": "Confirm approval is present in the ticket before proceeding.", "source_id": "S1"},
                {"text": "Add user to the shared drive group via admin console.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_valid_step_stitched_from_two_evidence_lines(self) -> None:
        """Step is composed of two phrases, each from a different cited evidence line -> valid."""
        source_map = self._source_map(2)
        obj = {
            "summary_steps": [
                {"step": "Confirm approval in ticket; add user to group", "rationale": "Combined from S1 and S2", "source_ids": ["S1", "S2"]},
                {"step": "Verify access was granted", "rationale": "From S2", "source_ids": ["S2"]},
            ],
            "evidence_bullets": [
                {"text": "Confirm approval in ticket and check request form.", "source_id": "S1"},
                {"text": "Add user to group and verify access was granted.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_ungrounded_step_accepted_with_warning(self) -> None:
        """Step not literally grounded in evidence is accepted (grounding is warning-only); valid source_ids and non-empty step."""
        source_map = self._source_map(2)
        obj = {
            "summary_steps": [
                {"step": "Verify authorization and business justification", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Check the request form", "rationale": "From S2", "source_ids": ["S2"]},
            ],
            "evidence_bullets": [
                {"text": "Check the request form for approval signature.", "source_id": "S1"},
                {"text": "Add user to the shared drive group.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "Medium",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_step_extra_specificity_accepted(self) -> None:
        """Step with extra specificity not in evidence (e.g. 'Update ticket with group granted' vs 'Update ticket with:') passes."""
        source_map = self._source_map(1)
        obj = {
            "summary_steps": [
                {"step": "Update ticket with group granted", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Confirm access with user", "rationale": "From S1", "source_ids": ["S1"]},
            ],
            "evidence_bullets": [
                {"text": "Update ticket with:", "source_id": "S1"},
                {"text": "Confirm access with user after propagation.", "source_id": "S1"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_empty_rationale_allowed(self) -> None:
        """Empty rationale is allowed; validation passes."""
        source_map = self._source_map(2)
        obj = {
            "summary_steps": [
                {"step": "Confirm approval is present in the ticket", "rationale": "", "source_ids": ["S1"]},
                {"step": "Add user to the shared drive group", "rationale": "", "source_ids": ["S2"]},
            ],
            "evidence_bullets": [
                {"text": "Confirm approval is present in the ticket before proceeding.", "source_id": "S1"},
                {"text": "Add user to the shared drive group via admin console.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_stitch_with_many_phrases_truncation_allows_pass(self) -> None:
        """Step with 4+ phrases passes because validator uses only first 3 for grounding."""
        source_map = self._source_map(2)
        obj = {
            "summary_steps": [
                {
                    "step": "Confirm approval in ticket; add user to group; verify access; allow propagation window",
                    "rationale": "From S1 and S2",
                    "source_ids": ["S1", "S2"],
                },
            ],
            "evidence_bullets": [
                {"text": "Confirm approval in ticket and check request form.", "source_id": "S1"},
                {"text": "Add user to group and verify access was granted.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        # Add a second step so we have 2-5 steps
        obj["summary_steps"].append(
            {"step": "Confirm approval in ticket", "rationale": "From S1", "source_ids": ["S1"]}
        )
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_have_verb_allowed(self) -> None:
        """Step starting with 'Have' (e.g. Have user sign out...) is allowed and grounded."""
        source_map = self._source_map(1)
        obj = {
            "summary_steps": [
                {"step": "Have user sign out and sign back in", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Verify access was granted", "rationale": "From S1", "source_ids": ["S1"]},
            ],
            "evidence_bullets": [
                {"text": "Have user sign out and sign back in to refresh permissions.", "source_id": "S1"},
                {"text": "Verify access was granted in the admin console.", "source_id": "S1"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_non_whitelist_verbs_accepted(self) -> None:
        """Steps not in the old verb whitelist (Validate, Coordinate, Ensure as first word) are accepted when grounded."""
        source_map = self._source_map(1)
        obj = {
            "summary_steps": [
                {"step": "Validate identity and business justification", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Coordinate with IT admin for approval", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Ensure the correct group is applied", "rationale": "From S1", "source_ids": ["S1"]},
            ],
            "evidence_bullets": [
                {"text": "Validate identity and business justification before proceeding.", "source_id": "S1"},
                {"text": "Coordinate with IT admin for approval and then notify the user.", "source_id": "S1"},
                {"text": "Ensure the correct group is applied to the shared drive.", "source_id": "S1"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_empty_step_rejected(self) -> None:
        """Empty or whitespace-only step fails with summary_step_step_empty."""
        source_map = self._source_map(1)
        obj = {
            "summary_steps": [
                {"step": "Confirm approval in the ticket", "rationale": "", "source_ids": ["S1"]},
                {"step": "   ", "rationale": "", "source_ids": ["S1"]},
            ],
            "evidence_bullets": [
                {"text": "Confirm approval in the ticket before proceeding.", "source_id": "S1"},
                {"text": "Add user to group via admin console.", "source_id": "S1"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "Runbooks found.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertFalse(ok)
        self.assertEqual(reason, "summary_step_step_empty")


class TestValidateIntermediateV2VerbatimEvidence(unittest.TestCase):
    """When key_lines_by_source_id is provided, evidence_bullets text must match a key line for that source."""

    def _source_map(self, n: int):
        return {f"S{i+1}": {"source_id": f"S{i+1}", "doc_name": f"doc{i+1}", "anchor": ""} for i in range(n)}

    def test_evidence_not_verbatim_fails(self) -> None:
        """Evidence bullet text not in key_lines for that source_id fails validation."""
        source_map = self._source_map(1)
        key_lines_by_source_id = {"S1": {"Confirm approval is present in the ticket."}}
        obj = {
            "summary_steps": [
                {"step": "Confirm approval is present in the ticket", "rationale": "From S1", "source_ids": ["S1"]},
                {"step": "Add user to group", "rationale": "From S1", "source_ids": ["S1"]},
            ],
            "evidence_bullets": [
                {"text": "Confirm approval is present in the ticket.", "source_id": "S1"},
                {"text": "Paraphrased line not in key_lines.", "source_id": "S1"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map, key_lines_by_source_id=key_lines_by_source_id)
        self.assertFalse(ok)
        self.assertIn("evidence_bullet_not_verbatim_key_line", reason)

    def test_evidence_verbatim_passes(self) -> None:
        """Evidence bullet text exactly matching a key line passes."""
        source_map = self._source_map(2)
        key_lines_by_source_id = {
            "S1": {"Confirm approval is present in the ticket."},
            "S2": {"Add user to the shared drive group."},
        }
        obj = {
            "summary_steps": [
                {"step": "Confirm approval is present in the ticket", "rationale": "", "source_ids": ["S1"]},
                {"step": "Add user to the shared drive group", "rationale": "", "source_ids": ["S2"]},
            ],
            "evidence_bullets": [
                {"text": "Confirm approval is present in the ticket.", "source_id": "S1"},
                {"text": "Add user to the shared drive group.", "source_id": "S2"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "From key lines.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map, key_lines_by_source_id=key_lines_by_source_id)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")

    def test_verbatim_skipped_when_key_lines_not_provided(self) -> None:
        """When key_lines_by_source_id is None, verbatim check is skipped (e.g. legacy path)."""
        source_map = self._source_map(1)
        obj = {
            "summary_steps": [
                {"step": "Confirm approval is present in the ticket", "rationale": "", "source_ids": ["S1"]},
                {"step": "Add user to group", "rationale": "", "source_ids": ["S1"]},
            ],
            "evidence_bullets": [
                {"text": "Confirm approval is present in the ticket.", "source_id": "S1"},
                {"text": "Add user to group.", "source_id": "S1"},
            ],
            "clarifying_question": "",
            "confidence_level": "High",
            "confidence_reason": "From key lines.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map, key_lines_by_source_id=None)
        self.assertTrue(ok, msg=reason)


class TestBuildOutputJsonDebugSectionPenalty(unittest.TestCase):
    """Debug JSON includes section_penalty when present on retrieved items."""

    def test_debug_retrieved_includes_section_penalty(self) -> None:
        from types import SimpleNamespace
        args = SimpleNamespace(user_id="test", llm_intermediate=False, llm_propose=False, mode="cli")
        retrieved = [
            {"doc_path": "/a.md", "heading": "Step 1", "tier": "internal", "score": 0.9, "final_score": 0.9, "section_penalty": 0.12, "heading_category": "actionable"},
        ]
        out = _build_output_json(
            args,
            answer_data={"answer": "", "citations": [], "confidence": 0.5, "proposed_actions": [], "intermediate": {}, "intermediate_meta": {}},
            triage_data={},
            proposed_actions_struct={},
            proposal=None,
            proposal_meta={},
            role="",
            allowed_tiers=[],
            issue_text_source="",
            issue_text_raw="",
            issue_text_normalized="",
            retrieved=retrieved,
            retriever_debug={"retriever_type": "keyword"},
        )
        self.assertIn("debug", out)
        self.assertIn("retrieved", out["debug"])
        self.assertEqual(len(out["debug"]["retrieved"]), 1)
        self.assertIn("section_penalty", out["debug"]["retrieved"][0])
        self.assertEqual(out["debug"]["retrieved"][0]["section_penalty"], 0.12)


class TestDeterministicIntermediateVerbSteps(unittest.TestCase):
    """Deterministic intermediate produces steps starting with allowed verbs when sources exist."""

    def test_deterministic_step_starts_with_allowed_verb_when_sources_exist(self) -> None:
        """Context with 'Resolution: Grant access via admin console.' yields step starting with allowed verb (e.g. Check)."""
        context_sections = [
            {
                "doc_path": "/runbook.md",
                "content": "Resolution: Grant access via admin console.",
                "heading": "Resolution",
                "anchor": "",
                "tier": "internal",
                "final_score": 0.8,
            },
        ]
        result = _deterministic_intermediate(context_sections, "How do I grant access?")
        steps = result.get("summary_steps", [])
        self.assertGreaterEqual(len(steps), 1)
        step_text = steps[0].get("step", "")
        allowed_starts = (
            "confirm", "verify", "check", "ask", "add", "remove", "retry", "restart",
            "reconnect", "disconnect", "open", "close", "escalate", "ensure", "sign in",
            "have",
        )
        step_lower = step_text.lower()
        self.assertTrue(
            any(step_lower.startswith(v) for v in allowed_starts),
            f"Step should start with an allowed verb; got: {step_text!r}",
        )


class TestValidateIntermediateV2EmptySources(unittest.TestCase):
    """When source_map is empty, validation allows empty source_ids and does not crash."""

    def test_empty_source_map_allows_empty_source_ids(self) -> None:
        """With no sources, summary_steps may have empty source_ids; validation passes."""
        source_map = {}
        obj = {
            "summary_steps": [
                {"step": "Escalate through official IT support.", "rationale": "", "source_ids": []},
                {"step": "Provide more details or error message.", "rationale": "", "source_ids": []},
            ],
            "evidence_bullets": [
                {"text": "No accessible runbook sections were retrieved.", "source_id": "N/A"},
                {"text": "Escalate or provide more details.", "source_id": "N/A"},
            ],
            "clarifying_question": "",
            "confidence_level": "Low",
            "confidence_reason": "No retrieved evidence.",
        }
        ok, reason = _validate_intermediate_v2(obj, source_map)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(reason, "")
