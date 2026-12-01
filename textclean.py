"""Turn a real email body into the few lines a person actually wrote.

Three jobs, in order:

  html_to_text        most business email is HTML. Without this the classifier
                      reads markup instead of words.
  trim_quoted_thread  a reply carries the whole conversation below it. The new
                      message is the part that matters; the rest is noise to
                      the classifier and tokens you pay for.
  clamp               one pasted report should not blow up a request.

All standard library. Nothing here ever raises on malformed input - email from
the open internet is malformed constantly, and a triage tool that crashes on
one bad message is useless.
"""

from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser

# Enough for any genuine message; long enough that a real enquiry is never cut.
MAX_BODY_CHARS = 4000

# Tags whose contents are never readable text.
#
# Only tags that actually wrap content belong here. <meta> and <link> are void
# elements with no closing tag, so counting them as "drop until closed" would
# swallow the rest of the document - which is exactly what it did before, on
# every Outlook message, because they all carry a <meta> in the head.
_DROP_CONTENT = {"script", "style", "head", "title", "noscript"}

# Tags that imply a line break around their content.
_BLOCK = {
    "p", "div", "br", "tr", "li", "ul", "ol", "table", "blockquote",
    "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "header",
    "footer", "hr", "pre",
}


class _HtmlToText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out: list[str] = []
        # A stack, not a counter: a tag that is never closed then costs only
        # itself, instead of silently dropping the rest of the message.
        self._dropping: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _DROP_CONTENT:
            self._dropping.append(tag)
        elif tag in _BLOCK:
            self._out.append("\n")

    def handle_startendtag(self, tag: str, attrs) -> None:
        # Self-closing form: it wraps nothing, so never start dropping.
        if tag in _BLOCK:
            self._out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _DROP_CONTENT:
            if tag in self._dropping:
                while self._dropping and self._dropping.pop() != tag:
                    pass
        elif tag in _BLOCK:
            self._out.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._dropping:
            self._out.append(data)

    def result(self) -> str:
        return "".join(self._out)


def html_to_text(markup: str) -> str:
    """Flatten HTML into readable plain text."""
    parser = _HtmlToText()
    try:
        parser.feed(markup)
        parser.close()
        text = parser.result()
    except Exception:
        # A parser failure must never lose the message. Fall back to a blunt
        # tag strip rather than returning nothing.
        text = re.sub(r"<[^>]+>", " ", markup)
        text = unescape(text)

    # Collapse the whitespace the markup left behind.
    text = text.replace(" ", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# Quoted replies
# --------------------------------------------------------------------------

# Strong, unambiguous markers for "everything below is the older conversation".
_QUOTE_MARKERS = (
    re.compile(r"^\s*-{2,}\s*Original Message\s*-{2,}\s*$", re.I),
    re.compile(r"^\s*-{2,}\s*Forwarded message\s*-{2,}", re.I),
    re.compile(r"^\s*_{10,}\s*$"),
    re.compile(r"^\s*On\b.{0,200}\bwrote:\s*$", re.I),
    re.compile(r"^\s*El\b.{0,200}\bescribió:\s*$", re.I),
    re.compile(r"^\s*Le\b.{0,200}\ba écrit\s*:\s*$", re.I),
    re.compile(r"^\s*في\b.{0,200}\bكتب\s*:\s*$"),
)

# An Outlook quote header: "From: ..." followed closely by Sent:/Date:/Subject:.
# "From:" alone is too common in ordinary prose to cut on.
_FROM_LINE = re.compile(r"^\s*From:\s*\S", re.I)
_HEADER_FOLLOWER = re.compile(r"^\s*(Sent|Date|To|Subject|Cc):\s*\S", re.I)

# Keep at least this much of the message, so an over-eager marker near the top
# cannot leave an empty body.
_MIN_KEPT_CHARS = 40


def _is_quote_start(lines: list[str], index: int) -> bool:
    line = lines[index]
    if any(marker.match(line) for marker in _QUOTE_MARKERS):
        return True
    if _FROM_LINE.match(line):
        for follower in lines[index + 1: index + 5]:
            if _HEADER_FOLLOWER.match(follower):
                return True
    return False


def trim_quoted_thread(body: str) -> str:
    """Drop the quoted conversation below a reply, keeping the new message."""
    if not body:
        return ""

    lines = body.split("\n")
    cut = None
    for index in range(len(lines)):
        if _is_quote_start(lines, index):
            cut = index
            break

    if cut is not None:
        kept = "\n".join(lines[:cut]).strip()
        if len(kept) >= _MIN_KEPT_CHARS:
            return kept
        # The marker was too near the top to trust - keep the whole thing.

    # Also drop a trailing run of ">" quoted lines, which some clients use
    # without any "On ... wrote:" header above them.
    trimmed = list(lines)
    while trimmed and (not trimmed[-1].strip() or trimmed[-1].lstrip().startswith(">")):
        trimmed.pop()
    rebuilt = "\n".join(trimmed).strip()
    return rebuilt if len(rebuilt) >= _MIN_KEPT_CHARS else body.strip()


def clamp(text: str, limit: int = MAX_BODY_CHARS) -> str:
    """Cut an overlong body, saying so rather than truncating silently."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n\n[... truncated at {limit} characters]"


def clean_body(raw_text: str, is_html: bool) -> str:
    """The whole pipeline: markup out, quoted thread out, length capped."""
    text = html_to_text(raw_text) if is_html else raw_text
    return clamp(trim_quoted_thread(text))
