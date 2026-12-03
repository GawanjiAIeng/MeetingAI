"""Offline tests: multi-result candidates and transient Groq errors.

Run from project root:
    python -m unittest tests.test_llm_robustness_offline -v
No Groq requests are made.
"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend import action_extractor as ae
from backend import llm_client

CANDIDATE = {"candidate_segment_ids": ["SEG_005"], "segments": []}
OTHER = {"candidate_segment_ids": ["SEG_009"], "segments": []}


def result(ids, is_action=True, task="Collect documents", owner="Nurlan", deadline="by Friday"):
    return {
        "candidate_segment_ids": ids,
        "is_action": is_action,
        "task": task,
        "owner": owner,
        "deadline": deadline,
        "evidence_segment_ids": ids,
    }


class MultiResultCandidateTests(unittest.TestCase):
    def resolve(self, results, candidates=(CANDIDATE,)):
        with patch.object(ae, "resolve_candidates_with_context", return_value={"results": results}):
            enriched = {"candidates": list(candidates)}
            resolved = ae.resolve_candidates_batched(enriched)
            return resolved, ae.validate_candidate_resolution(enriched, resolved)

    def test_two_distinct_tasks_are_both_kept_and_valid(self):
        # The exact failure reported: "got 2 matching of 2 returned".
        resolved, validation = self.resolve([
            result(["SEG_005"], task="Collect documents", owner="Nurlan"),
            result(["SEG_005"], task="Check accounts", owner="Daniyar", deadline="by Monday"),
        ])
        actions = [r for r in resolved["results"] if r["is_action"] is True]
        self.assertEqual([a["task"] for a in actions], ["Collect documents", "Check accounts"])
        self.assertTrue(validation["valid"], validation["errors"])
        self.assertEqual(validation["decisions"], 1)

    def test_identical_duplicates_collapse_to_one(self):
        resolved, validation = self.resolve([result(["SEG_005"]), result(["SEG_005"])])
        self.assertEqual(len(resolved["results"]), 1)
        self.assertEqual(resolved["results"][0]["resolution_status"], "resolved")
        self.assertTrue(validation["valid"], validation["errors"])

    def test_two_not_action_answers_give_one_decision(self):
        resolved, validation = self.resolve([
            result(["SEG_005"], is_action=False), result(["SEG_005"], is_action=False),
        ])
        self.assertEqual(len(resolved["results"]), 1)
        self.assertIs(resolved["results"][0]["is_action"], False)
        self.assertTrue(validation["valid"], validation["errors"])

    def test_action_wins_over_not_action_for_same_anchor(self):
        resolved, _ = self.resolve([result(["SEG_005"], is_action=False), result(["SEG_005"])])
        self.assertEqual(len(resolved["results"]), 1)
        self.assertIs(resolved["results"][0]["is_action"], True)

    def test_results_about_other_candidates_are_still_rejected(self):
        resolved, validation = self.resolve([result(["SEG_009"])])
        self.assertEqual(resolved["results"][0]["resolution_status"], "unresolved")
        self.assertFalse(validation["valid"])

    def test_undecided_answers_stay_unresolved(self):
        resolved, validation = self.resolve([
            result(["SEG_005"], is_action=None), result(["SEG_005"], is_action=None),
        ])
        self.assertEqual(resolved["results"][0]["resolution_status"], "unresolved")
        self.assertFalse(validation["valid"])


class FakeCompletions:
    """Fails with the given errors in JSON mode, then answers."""

    def __init__(self, json_mode_errors, plain_reply='{"SEG_001": "Nurlan"}', ok_reply='{"ok": true}'):
        self.json_mode_errors = list(json_mode_errors)
        self.plain_reply = plain_reply
        self.ok_reply = ok_reply
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if "response_format" in kwargs:
            if self.json_mode_errors:
                raise self.json_mode_errors.pop(0)
            content = self.ok_reply
        else:
            content = self.plain_reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


JSON_ERROR = RuntimeError(
    "Error code: 400 - {'error': {'message': \"Failed to generate JSON. Please adjust your prompt.\", "
    "'type': 'invalid_request_error', 'code': 'json_validate_failed', 'failed_generation': '{\"}\"}'}}"
)
RATE_ERROR = RuntimeError(
    "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b`. "
    "Please try again in 7.66s.', 'code': 'rate_limit_exceeded'}}"
)


def wrapped(fake):
    return llm_client.with_retries(SimpleNamespace(chat=SimpleNamespace(completions=fake)))


class RetryWrapperTests(unittest.TestCase):
    ARGS = {"model": "openai/gpt-oss-120b", "messages": [], "temperature": 0,
            "response_format": {"type": "json_object"}}

    def test_json_failure_is_retried(self):
        fake = FakeCompletions([JSON_ERROR])
        reply = wrapped(fake).chat.completions.create(**self.ARGS)
        self.assertEqual(json.loads(reply.choices[0].message.content), {"ok": True})
        self.assertEqual(len(fake.calls), 2)

    def test_persistent_json_failure_falls_back_to_plain_reply(self):
        # The reported addressee-detection failure, every time in JSON mode.
        fake = FakeCompletions([JSON_ERROR] * 3, plain_reply='Here you go: {"SEG_001": "Nurlan"} done')
        reply = wrapped(fake).chat.completions.create(**self.ARGS)
        self.assertEqual(json.loads(reply.choices[0].message.content), {"SEG_001": "Nurlan"})
        self.assertNotIn("response_format", fake.calls[-1])
        self.assertEqual(fake.calls[-1]["temperature"], 0)  # same settings otherwise

    def test_fallback_without_json_still_raises(self):
        fake = FakeCompletions([JSON_ERROR] * 3, plain_reply="no json here")
        with self.assertRaises(RuntimeError):
            wrapped(fake).chat.completions.create(**self.ARGS)

    def test_rate_limit_waits_and_retries(self):
        fake = FakeCompletions([RATE_ERROR])
        with patch.object(llm_client.time, "sleep") as sleep:
            reply = wrapped(fake).chat.completions.create(**self.ARGS)
        sleep.assert_called_once()
        self.assertAlmostEqual(sleep.call_args[0][0], 8.66, places=2)
        self.assertEqual(json.loads(reply.choices[0].message.content), {"ok": True})

    def test_rate_limit_wait_parsing(self):
        self.assertAlmostEqual(llm_client._rate_limit_wait(RuntimeError("429 try again in 1m2.5s")), 60.0)
        self.assertIsNone(llm_client._rate_limit_wait(RuntimeError("401 invalid api key")))

    def test_other_errors_are_not_retried(self):
        fake = FakeCompletions([RuntimeError("401 - Invalid API Key")])
        with self.assertRaises(RuntimeError):
            wrapped(fake).chat.completions.create(**self.ARGS)
        self.assertEqual(len(fake.calls), 1)

    def test_extractor_client_is_wrapped(self):
        self.assertIsInstance(ae.client, llm_client.RetryingClient)


if __name__ == "__main__":
    unittest.main()
