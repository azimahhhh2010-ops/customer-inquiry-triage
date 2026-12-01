"""Tests for the Claude code path, with the API faked.

Run with:  python test_ai_mode.py

No API key, no network, no cost. A stand-in `anthropic` module is installed
into sys.modules before classifier.py imports it, so every API response -
including the failures - is scripted by the test.

WHAT THIS PROVES
  * the request we send has the shape the API expects
  * a valid response is parsed into a correct Triage record
  * business rules override the model, not the other way round
  * every failure mode surfaces as a clean TriageError, not a stack trace
  * one failed message mid-batch does not kill the run
  * the reports render from AI results

WHAT THIS DOES NOT PROVE
  * that a real API key works
  * that the model's judgement is any good
Both need one real run once a key exists.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


# ---------------------------------------------------------------------------
# A stand-in for the anthropic package
# ---------------------------------------------------------------------------


def install_fake_anthropic() -> types.ModuleType:
    """Mirror the real SDK's exception hierarchy closely enough to test ours.

    The order of `except` clauses in classify_ai only works if the subclass
    relationships match the real SDK, so the fakes reproduce them:
    AuthenticationError/RateLimitError/BadRequestError all inherit from
    APIStatusError, while APIConnectionError does not.
    """
    module = types.ModuleType("anthropic")

    class APIError(Exception):
        def __init__(self, message="", status_code=None, response=None):
            super().__init__(message)
            self.message = message
            self.status_code = status_code
            self.response = response

    class APIStatusError(APIError):
        pass

    class BadRequestError(APIStatusError):
        pass

    class AuthenticationError(APIStatusError):
        pass

    class RateLimitError(APIStatusError):
        pass

    class APIConnectionError(APIError):
        pass

    class Anthropic:  # never used by these tests, but must exist
        def __init__(self, **kwargs):
            self.messages = None

    for obj in (
        APIError, APIStatusError, BadRequestError, AuthenticationError,
        RateLimitError, APIConnectionError, Anthropic,
    ):
        setattr(module, obj.__name__, obj)

    sys.modules["anthropic"] = module
    return module


anthropic = install_fake_anthropic()

import classifier  # noqa: E402  - must come after the fake is installed
import report  # noqa: E402
import triage  # noqa: E402
from classifier import TriageError  # noqa: E402


# ---------------------------------------------------------------------------
# Scripted responses
# ---------------------------------------------------------------------------


class _Block:
    def __init__(self, text: str):
        self.type = "text"
        self.text = text


class _StopDetails:
    def __init__(self, category="cyber", explanation="declined"):
        self.type = "refusal"
        self.category = category
        self.explanation = explanation


class _Response:
    def __init__(self, payload=None, *, raw=None, stop_reason="end_turn",
                 stop_details=None):
        body = raw if raw is not None else json.dumps(payload)
        self.content = [_Block(body)]
        self.stop_reason = stop_reason
        self.stop_details = stop_details


class _FakeMessages:
    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._scripted:
            raise AssertionError("the code made more API calls than the test scripted")
        item = self._scripted.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, *scripted):
        self.messages = _FakeMessages(scripted)


def payload(**overrides):
    base = {
        "category": "sales_lead",
        "urgency": "high",
        "confidence": 0.93,
        "summary": "Wants a quote for order processing automation.",
        "key_details": ["budget 3,000-5,000 USD", "wants a call this week"],
        "suggested_reply": "Hi Sarah,\n\nThanks for reaching out...",
        "needs_human": False,
    }
    base.update(overrides)
    return base


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = classifier.load_config(HERE / "config.json")
        cls.emails = classifier.load_inbox(HERE / "inbox")
        cls.lead = cls.emails[0]        # 01.eml - BrightPath sales lead
        cls.billing = cls.emails[2]     # 03.eml - duplicate invoice charge


# ---------------------------------------------------------------------------


class TestRequestShape(Base):
    """What we send has to match what the API accepts."""

    def test_request_fields(self):
        client = FakeClient(_Response(payload()))
        classifier.classify_ai(self.lead, self.config, client)
        sent = client.messages.calls[0]

        self.assertEqual(sent["model"], self.config["model"])
        self.assertGreater(sent["max_tokens"], 0)
        self.assertIn("system", sent)
        self.assertTrue(sent["system"].strip())
        self.assertEqual(sent["messages"][0]["role"], "user")

        # Thinking must not be sent: it cannot be disabled on this model, and a
        # budget is rejected outright. Depth is controlled by effort instead.
        self.assertNotIn("thinking", sent)

        fmt = sent["output_config"]["format"]
        self.assertEqual(sent["output_config"]["effort"], "low")
        self.assertEqual(fmt["type"], "json_schema")

    def test_schema_is_closed_and_matches_config(self):
        client = FakeClient(_Response(payload()))
        classifier.classify_ai(self.lead, self.config, client)
        schema = client.messages.calls[0]["output_config"]["format"]["schema"]

        # A closed schema is what makes the output safe to index into.
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(
            set(schema["required"]), set(schema["properties"].keys())
        )
        # The model must only be able to pick a category we can route.
        self.assertEqual(
            schema["properties"]["category"]["enum"],
            list(self.config["categories"].keys()),
        )

    def test_email_content_reaches_the_model(self):
        client = FakeClient(_Response(payload()))
        classifier.classify_ai(self.lead, self.config, client)
        content = client.messages.calls[0]["messages"][0]["content"]
        self.assertIn(self.lead.subject, content)
        self.assertIn(self.lead.sender_email, content)
        self.assertIn("warehouse system", content)


class TestHappyPath(Base):
    def test_fields_map_across(self):
        client = FakeClient(_Response(payload()))
        result = classifier.classify_ai(self.lead, self.config, client)

        self.assertEqual(result.category, "sales_lead")
        self.assertEqual(result.category_label, "Sales lead")
        self.assertEqual(result.urgency, "high")
        self.assertAlmostEqual(result.confidence, 0.93, places=3)
        self.assertEqual(result.owner, "sales@acme-ops.com")
        self.assertEqual(result.sla_hours, 4)
        self.assertIn("quote", result.summary.lower())
        self.assertTrue(result.suggested_reply.startswith("Hi Sarah"))
        self.assertIn("claude", result.engine)

    def test_entities_still_extracted_locally(self):
        # Amounts and refs are pulled by regex regardless of engine, so the
        # same facts appear whichever classifier ran.
        client = FakeClient(_Response(payload()))
        result = classifier.classify_ai(self.lead, self.config, client)
        self.assertTrue(any("5,000" in a for a in result.amounts))

    def test_empty_reply_becomes_none(self):
        client = FakeClient(_Response(payload(category="spam", suggested_reply="")))
        result = classifier.classify_ai(self.emails[3], self.config, client)
        self.assertIsNone(result.suggested_reply)

    def test_confidence_is_clamped(self):
        client = FakeClient(_Response(payload(confidence=4.2)))
        result = classifier.classify_ai(self.lead, self.config, client)
        self.assertLessEqual(result.confidence, 1.0)


class TestBusinessRulesWin(Base):
    """The model does not get to waive company policy."""

    def test_billing_is_held_even_when_model_says_otherwise(self):
        client = FakeClient(_Response(payload(
            category="billing", needs_human=False, confidence=0.99,
        )))
        result = classifier.classify_ai(self.billing, self.config, client)

        self.assertTrue(result.needs_review)
        self.assertTrue(
            any("policy" in reason for reason in result.review_reasons),
            f"expected a policy reason, got {result.review_reasons}",
        )

    def test_model_flag_is_respected_too(self):
        client = FakeClient(_Response(payload(needs_human=True)))
        result = classifier.classify_ai(self.lead, self.config, client)
        self.assertTrue(result.needs_review)
        self.assertIn("judgement call", result.review_reasons[0])

    def test_low_confidence_is_held(self):
        client = FakeClient(_Response(payload(confidence=0.21)))
        result = classifier.classify_ai(self.lead, self.config, client)
        self.assertTrue(result.needs_review)

    def test_a_large_figure_is_held_even_when_everything_else_is_clean(self):
        # 18,000 EUR in 11.eml. A deal that size gets a person, not a template.
        big = next(m for m in self.emails if "Q1 audit" in m.subject)
        client = FakeClient(_Response(payload(confidence=0.98, needs_human=False)))
        result = classifier.classify_ai(big, self.config, client)
        self.assertTrue(result.needs_review)
        self.assertTrue(
            any("threshold" in reason for reason in result.review_reasons),
            f"expected an amount reason, got {result.review_reasons}",
        )

    def test_a_small_figure_is_not_held(self):
        small = next(m for m in self.emails if "export my data" in m.subject)
        client = FakeClient(_Response(payload(
            category="support", confidence=0.95, needs_human=False,
        )))
        result = classifier.classify_ai(small, self.config, client)
        self.assertFalse(result.needs_review)

    def test_a_huge_figure_in_spam_is_still_ignored(self):
        # 10.eml dangles $240,000. Spam is exempt, or every scam would page
        # someone at 4am.
        scam = next(m for m in self.emails if "Congratulations" in m.subject)
        client = FakeClient(_Response(payload(
            category="spam", confidence=0.99, needs_human=False,
            suggested_reply="",
        )))
        result = classifier.classify_ai(scam, self.config, client)
        self.assertFalse(result.needs_review)

    def test_spam_is_never_held_for_review(self):
        client = FakeClient(_Response(payload(
            category="spam", confidence=0.97, needs_human=False,
            suggested_reply="",
        )))
        result = classifier.classify_ai(self.emails[9], self.config, client)
        self.assertFalse(result.needs_review)


class TestFailureModes(Base):
    """Every failure has to arrive as a clean, actionable message."""

    def test_refusal(self):
        client = FakeClient(_Response(
            payload(), stop_reason="refusal", stop_details=_StopDetails(),
        ))
        with self.assertRaises(TriageError) as caught:
            classifier.classify_ai(self.lead, self.config, client)
        self.assertIn("declined", str(caught.exception))

    def test_truncated_json(self):
        client = FakeClient(_Response(raw='{"category": "sales_lea',
                                      stop_reason="max_tokens"))
        with self.assertRaises(TriageError) as caught:
            classifier.classify_ai(self.lead, self.config, client)
        self.assertIn("max_tokens", str(caught.exception))

    def test_auth_error_tells_you_what_to_do(self):
        client = FakeClient(anthropic.AuthenticationError("invalid x-api-key"))
        with self.assertRaises(TriageError) as caught:
            classifier.classify_ai(self.lead, self.config, client)
        message = str(caught.exception)
        self.assertIn("ANTHROPIC_API_KEY", message)
        self.assertIn("offline", message)

    def test_rate_limit_surfaces_retry_after(self):
        error = anthropic.RateLimitError("slow down")
        error.response = types.SimpleNamespace(headers={"retry-after": "30"})
        client = FakeClient(error)
        with self.assertRaises(TriageError) as caught:
            classifier.classify_ai(self.lead, self.config, client)
        self.assertIn("30", str(caught.exception))

    def test_bad_request(self):
        client = FakeClient(anthropic.BadRequestError("bad model id"))
        with self.assertRaises(TriageError) as caught:
            classifier.classify_ai(self.lead, self.config, client)
        self.assertIn("bad model id", str(caught.exception))

    def test_connection_error(self):
        client = FakeClient(anthropic.APIConnectionError("dns failure"))
        with self.assertRaises(TriageError) as caught:
            classifier.classify_ai(self.lead, self.config, client)
        self.assertIn("network", str(caught.exception).lower())

    def test_status_error_is_the_catch_all(self):
        error = anthropic.APIStatusError("upstream exploded")
        error.status_code = 503
        client = FakeClient(error)
        with self.assertRaises(TriageError) as caught:
            classifier.classify_ai(self.lead, self.config, client)
        self.assertIn("503", str(caught.exception))


class TestMidBatchFallback(Base):
    """One bad message must not take the run down."""

    def test_failure_on_message_two_falls_back_and_continues(self):
        client = FakeClient(
            _Response(payload()),
            anthropic.APIConnectionError("dropped"),
            _Response(payload(category="billing", needs_human=True)),
        )
        original = triage.build_client
        triage.build_client = lambda: client
        try:
            with tempfile.TemporaryDirectory() as tmp:
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    code = triage.main(
                        ["--mode", "ai", "--limit", "3", "--out", tmp]
                    )
                output = buffer.getvalue()
                self.assertEqual(code, 0)
                self.assertIn("offline engine", output)
                self.assertIn("1 message(s) fell back", output)

                rows = (Path(tmp) / "triage.csv").read_text(
                    encoding="utf-8-sig"
                ).strip().splitlines()
                self.assertEqual(len(rows), 4)  # header + 3 messages
        finally:
            triage.build_client = original

    def test_failure_on_the_first_message_aborts(self):
        # A failure on message one is a configuration problem, not a blip -
        # downgrading all 12 silently would hide it.
        client = FakeClient(anthropic.AuthenticationError("bad key"))
        original = triage.build_client
        triage.build_client = lambda: client
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # stderr too: the abort prints the error, and that is expected.
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = triage.main(["--mode", "ai", "--out", tmp])
                self.assertEqual(code, 1)
        finally:
            triage.build_client = original


class TestReportsRenderFromAiResults(Base):
    def test_csv_and_html_are_written(self):
        results = []
        for msg, data in (
            (self.lead, payload()),
            (self.billing, payload(category="billing", needs_human=True,
                                   suggested_reply="Hi there,\n\nLooking into it.")),
        ):
            client = FakeClient(_Response(data))
            results.append(classifier.classify_ai(msg, self.config, client))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report.write_csv(results, out / "triage.csv")
            report.write_json(results, out / "triage.json")
            report.write_html(results, out / "dashboard.html", self.config, "Claude")

            html = (out / "dashboard.html").read_text(encoding="utf-8")
            self.assertIn("Sales lead", html)
            self.assertIn("needs a human", html)
            self.assertIn("Draft reply", html)

            data = json.loads((out / "triage.json").read_text(encoding="utf-8"))
            self.assertEqual(data["count"], 2)

    def test_html_escapes_hostile_content(self):
        # Email is attacker-controlled text. It must never reach the page raw.
        nasty = classifier.Email(
            path="x.eml", sender_name="<script>alert(1)</script>",
            sender_email="a@b.c", subject="<img src=x onerror=alert(1)>",
            date="", body="hello",
        )
        client = FakeClient(_Response(payload()))
        result = classifier.classify_ai(nasty, self.config, client)

        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "dashboard.html"
            report.write_html([result], page, self.config, "Claude")
            html = page.read_text(encoding="utf-8")
            self.assertNotIn("<script>alert(1)</script>", html)
            self.assertNotIn("<img src=x onerror", html)
            self.assertIn("&lt;script&gt;", html)


class TestUnclassifiedEscapeHatch(Base):
    """Both engines must be able to say "I do not know"."""

    def test_the_model_is_offered_the_escape_hatch(self):
        client = FakeClient(_Response(payload()))
        classifier.classify_ai(self.lead, self.config, client)
        schema = client.messages.calls[0]["output_config"]["format"]["schema"]
        self.assertIn("unclassified", schema["properties"]["category"]["enum"])

    def test_unclassified_is_always_held_for_review(self):
        # Even at 0.95 confidence with the model saying no human is needed:
        # nobody can action a message that was never categorised.
        client = FakeClient(_Response(payload(
            category="unclassified", confidence=0.95, needs_human=False,
            suggested_reply="",
        )))
        result = classifier.classify_ai(self.lead, self.config, client)
        self.assertTrue(result.needs_review)
        self.assertEqual(result.category_label, "Unclassified")
        self.assertEqual(result.owner, "hello@acme-ops.com")

    def test_offline_lands_there_when_nothing_matches(self):
        blank = classifier.Email(
            path="blank.eml", sender_name="Someone", sender_email="s@example.com",
            subject="Hello", date="", body="Hello.",
        )
        result = classifier.classify_offline(blank, self.config)
        self.assertEqual(result.category, "unclassified")
        self.assertEqual(result.confidence, 0.0)
        self.assertTrue(result.needs_review)
        self.assertTrue(result.review_reasons)
        self.assertIsNone(result.suggested_reply)

    def test_the_keyword_engine_can_never_score_into_it(self):
        # It has no keywords by design. If someone adds one to the config this
        # test fails loudly, because the bucket would stop meaning "no match".
        self.assertEqual(self.config["categories"]["unclassified"]["keywords"], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
