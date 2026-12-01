"""Tests for turning real email bodies into readable text.

Run with:  python test_textclean.py

Real inboxes are full of HTML mail and long reply chains. These tests use the
shapes that actually turn up - Outlook quote headers, Gmail "On ... wrote:",
tracking pixels, style blocks, malformed markup - rather than tidy examples.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import classifier  # noqa: E402
from textclean import (  # noqa: E402
    MAX_BODY_CHARS,
    clamp,
    clean_body,
    html_to_text,
    trim_quoted_thread,
)


class TestHtmlToText(unittest.TestCase):
    def test_tags_go_text_stays(self):
        html = '<div><p>Hi <b>Sarah</b>,</p><p>Can you send a <i>quote</i>?</p></div>'
        text = html_to_text(html)
        self.assertIn("Hi Sarah,", text)
        self.assertIn("Can you send a quote?", text)
        self.assertNotIn("<", text)

    def test_style_and_script_contents_are_dropped(self):
        html = (
            "<html><head><style>.x{color:red}</style></head>"
            "<body><script>var t=1;</script><p>Real message here.</p></body></html>"
        )
        text = html_to_text(html)
        self.assertEqual(text, "Real message here.")

    def test_entities_are_decoded(self):
        text = html_to_text("<p>Fish&nbsp;&amp;&nbsp;Chips &lt;Ltd&gt;</p>")
        self.assertIn("Fish & Chips <Ltd>", text)

    def test_block_tags_become_line_breaks(self):
        text = html_to_text("<p>Line one</p><p>Line two</p>")
        self.assertIn("Line one", text)
        self.assertIn("Line two", text)
        self.assertNotIn("Line oneLine two", text)

    def test_table_rows_do_not_run_together(self):
        html = "<table><tr><td>Invoice</td></tr><tr><td>Total 420 GBP</td></tr></table>"
        text = html_to_text(html)
        self.assertNotIn("InvoiceTotal", text)

    def test_malformed_markup_does_not_raise(self):
        for broken in ("<p>unclosed", "<<>>", "<div><span>x</div>", "<a href=>y</a>"):
            self.assertIsInstance(html_to_text(broken), str)

    def test_empty_input(self):
        self.assertEqual(html_to_text(""), "")

    def test_whitespace_is_collapsed(self):
        text = html_to_text("<p>too    many     spaces</p>\n\n\n<p>ok</p>")
        self.assertIn("too many spaces", text)
        self.assertNotIn("\n\n\n", text)


class TestTrimQuotedThread(unittest.TestCase):
    def test_gmail_style_reply(self):
        body = (
            "Thanks, that works for me. Tuesday at 10 is fine.\n"
            "\n"
            "On Mon, 24 Nov 2026 at 09:14, Sarah Mitchell <s@x.com> wrote:\n"
            "> Could we set up a call this week?\n"
            "> Sarah\n"
        )
        kept = trim_quoted_thread(body)
        self.assertIn("Tuesday at 10", kept)
        self.assertNotIn("set up a call", kept)

    def test_original_message_separator(self):
        body = (
            "Please see my answers below, happy to proceed on those terms.\n"
            "\n"
            "-----Original Message-----\n"
            "From: someone@else.com\n"
            "Our proposal was 5,000 USD.\n"
        )
        kept = trim_quoted_thread(body)
        self.assertIn("happy to proceed", kept)
        self.assertNotIn("5,000 USD", kept)

    def test_outlook_header_block(self):
        body = (
            "Approved on our side, go ahead and invoice us for the first phase.\n"
            "\n"
            "From: Ops Team <ops@acme.com>\n"
            "Sent: 24 November 2026 09:14\n"
            "To: Finance\n"
            "Subject: Phase one\n"
            "\n"
            "The earlier thread nobody needs.\n"
        )
        kept = trim_quoted_thread(body)
        self.assertIn("Approved on our side", kept)
        self.assertNotIn("earlier thread", kept)

    def test_from_in_ordinary_prose_is_not_a_quote(self):
        # No Sent:/Date:/Subject: underneath, so this is just someone writing.
        body = (
            "From: all of us here at Greenfold, thank you for the quick fix.\n"
            "The warehouse team noticed the difference immediately.\n"
        )
        kept = trim_quoted_thread(body)
        self.assertIn("Greenfold", kept)
        self.assertIn("warehouse team", kept)

    def test_a_marker_at_the_very_top_is_ignored(self):
        # Cutting here would leave nothing to classify, so keep the lot.
        body = (
            "On Mon, 24 Nov 2026, Sarah wrote:\n"
            "> The original question about pricing and timelines is in here,\n"
            "> and it is the only content this message has.\n"
        )
        kept = trim_quoted_thread(body)
        self.assertIn("pricing and timelines", kept)

    def test_trailing_quoted_lines_without_a_header(self):
        body = (
            "Yes, that is correct - please proceed with the order as discussed.\n"
            "\n"
            "> previous line one\n"
            "> previous line two\n"
        )
        kept = trim_quoted_thread(body)
        self.assertIn("please proceed", kept)
        self.assertNotIn("previous line", kept)

    def test_plain_message_is_untouched(self):
        body = "Hi there,\n\nCould you send me a quote for 400 orders a day?\n\nThanks"
        self.assertEqual(trim_quoted_thread(body).strip(), body.strip())

    def test_empty_body(self):
        self.assertEqual(trim_quoted_thread(""), "")


class TestClamp(unittest.TestCase):
    def test_short_text_is_untouched(self):
        self.assertEqual(clamp("short"), "short")

    def test_long_text_says_it_was_cut(self):
        clamped = clamp("x" * (MAX_BODY_CHARS + 500))
        self.assertLess(len(clamped), MAX_BODY_CHARS + 100)
        self.assertIn("truncated", clamped)

    def test_a_real_enquiry_is_never_clamped(self):
        enquiry = (HERE / "inbox" / "01.eml").read_text(encoding="utf-8")
        self.assertEqual(clamp(enquiry), enquiry)


class TestWholePipeline(unittest.TestCase):
    def test_html_reply_reduces_to_the_new_message(self):
        html = (
            "<html><head><style>p{margin:0}</style></head><body>"
            "<p>Thanks for the quick turnaround &mdash; approved, please invoice us.</p>"
            "<div>On Mon, 24 Nov 2026 at 09:14, Ops &lt;ops@x.com&gt; wrote:</div>"
            "<blockquote><p>Shall we proceed at 5,000 USD?</p></blockquote>"
            "<img src='https://tracker.example/pixel.gif' width='1' height='1'>"
            "</body></html>"
        )
        cleaned = clean_body(html, is_html=True)
        self.assertIn("approved, please invoice us", cleaned)
        self.assertNotIn("5,000 USD", cleaned)
        self.assertNotIn("<", cleaned)
        self.assertNotIn("tracker.example", cleaned)

    def test_plain_text_path_still_works(self):
        plain = "Hi,\n\nOur order sync has stopped working since last night.\n\nDmitri"
        self.assertIn("stopped working", clean_body(plain, is_html=False))


class TestRealOutlookMessage(unittest.TestCase):
    """Regression tests from a real HTML email, which found a live bug.

    <meta> and <link> are void elements with no closing tag. Treating them as
    "drop content until closed" swallowed every message after the head - and
    every Outlook message has a <meta> in its head. The tidy HTML in the tests
    above did not catch it; one realistic message did.
    """

    def test_void_tags_do_not_swallow_the_document(self):
        html = (
            '<html><head><meta charset="utf-8"><link rel="s" href="x.css">'
            "<title>ignored</title></head>"
            "<body><p>The message survives.</p></body></html>"
        )
        text = html_to_text(html)
        self.assertIn("The message survives.", text)
        self.assertNotIn("ignored", text)

    def test_the_sample_html_email_becomes_readable_text(self):
        message = classifier.parse_email(HERE / "inbox" / "13.eml")
        self.assertTrue(message.body.strip(), "the HTML body came out empty")
        self.assertIn("returns process", message.body)
        self.assertIn("12,000 USD", message.body)
        self.assertNotIn("<", message.body)
        self.assertNotIn("MsoNormal", message.body)

    def test_the_quoted_thread_below_it_is_dropped(self):
        message = classifier.parse_email(HERE / "inbox" / "13.eml")
        self.assertNotIn("handover pack", message.body)
        self.assertNotIn("login details", message.body)

    def test_the_tracking_pixel_url_never_reaches_the_text(self):
        message = classifier.parse_email(HERE / "inbox" / "13.eml")
        self.assertNotIn("track.example.com", message.body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
