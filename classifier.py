"""Email parsing and classification.

Two classifiers live here and both return the same `Triage` record:

  classify_offline  - keyword scoring, pure standard library, no network, free.
  classify_ai       - Claude via the official Anthropic SDK, much more accurate.

The offline path exists so the tool always runs: on a laptop with no API key,
in a client demo with bad wifi, and as the fallback whenever an API call fails.
"""

from __future__ import annotations

import email
import json
import re
from dataclasses import dataclass, field, asdict
from email import policy
from email.utils import parseaddr
from pathlib import Path
from typing import Any

from textclean import clean_body

# Order matters only for display.
URGENCY_RANK = {"high": 2, "medium": 1, "low": 0}

# Amounts like "$51.25", "3,000-5,000 USD", "420.00 GBP", "18,000 EUR".
_AMOUNT_RE = re.compile(
    r"(?:(?:USD|EUR|GBP|\$|€|£)\s?[\d,]+(?:\.\d{1,2})?)"
    r"|(?:[\d,]+(?:\.\d{1,2})?\s?(?:USD|EUR|GBP))",
    re.IGNORECASE,
)

# Customer account references like "NL-4471", "MD-2213".
_ACCOUNT_RE = re.compile(r"\b[A-Z]{2,4}-\d{3,6}\b")

# Rough date mentions that usually signal a deadline.
_DATE_RE = re.compile(
    r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\b"
    r"|\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2}\b"
    r"|\bQ[1-4]\b|\bend of (?:the )?(?:week|month|year|January|February|March)\b",
    re.IGNORECASE,
)


class TriageError(RuntimeError):
    """Raised for problems we want to report to the user, not a stack trace."""


@dataclass
class Email:
    """One parsed message."""

    path: str
    sender_name: str
    sender_email: str
    subject: str
    date: str
    body: str

    @property
    def first_name(self) -> str:
        if self.sender_name:
            first = self.sender_name.split()[0].strip(".,")
            # Skip titles so we don't write "Hi Dr.".
            if first.lower().rstrip(".") in {"dr", "mr", "mrs", "ms", "prof", "eng"}:
                parts = self.sender_name.split()
                if len(parts) > 1:
                    return parts[1].strip(".,")
            return first
        return "there"

    @property
    def searchable(self) -> str:
        return f"{self.subject}\n{self.body}".lower()


@dataclass
class Triage:
    """The classification result for one email."""

    email: Email
    category: str
    category_label: str
    urgency: str
    confidence: float
    owner: str | None
    sla_hours: int | None
    summary: str
    suggested_reply: str | None
    needs_review: bool
    engine: str
    review_reasons: list[str] = field(default_factory=list)
    matched_signals: list[str] = field(default_factory=list)
    amounts: list[str] = field(default_factory=list)
    account_refs: list[str] = field(default_factory=list)
    deadlines: list[str] = field(default_factory=list)

    def as_row(self) -> dict[str, Any]:
        """Flat dict for CSV output."""
        return {
            "file": Path(self.email.path).name,
            "from": self.email.sender_email,
            "sender_name": self.email.sender_name,
            "subject": self.email.subject,
            "date": self.email.date,
            "category": self.category,
            "urgency": self.urgency,
            "confidence": f"{self.confidence:.2f}",
            "route_to": self.owner or "",
            "sla_hours": self.sla_hours if self.sla_hours is not None else "",
            "needs_review": "yes" if self.needs_review else "no",
            "review_reason": "; ".join(self.review_reasons),
            "engine": self.engine,
            "summary": self.summary,
            "amounts": "; ".join(self.amounts),
            "account_refs": "; ".join(self.account_refs),
            "signals": "; ".join(self.matched_signals[:8]),
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["email"] = asdict(self.email)
        return data


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TriageError(f"Config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise TriageError(f"Config file {path} is not valid JSON: {exc}") from exc

    for key in ("categories", "urgency_signals", "reply_templates"):
        if key not in config:
            raise TriageError(f"Config file {path} is missing the '{key}' section.")
    return config


def parse_message_bytes(raw: bytes, origin: str) -> Email:
    """Parse raw RFC822 bytes, whether they came from a file or an IMAP server.

    `origin` is just a label for reports - a file path, or a folder and UID.
    """
    msg = email.message_from_bytes(raw, policy=policy.default)

    # Plain text if the sender provided it, otherwise HTML - which most
    # business mail is. Without the HTML branch the classifier reads markup.
    body_part = msg.get_body(preferencelist=("plain", "html"))
    if body_part is not None:
        is_html = body_part.get_content_subtype() == "html"
        try:
            content = body_part.get_content()
        except (LookupError, UnicodeDecodeError):
            content = raw.decode("utf-8", errors="replace")
        if not isinstance(content, str):
            content = bytes(content).decode("utf-8", errors="replace")
    else:
        payload = msg.get_payload()
        content = payload if isinstance(payload, str) else raw.decode("utf-8", "replace")
        is_html = "<html" in content[:2000].lower()

    name, addr = parseaddr(msg.get("From", ""))
    return Email(
        path=origin,
        sender_name=name.strip('" '),
        sender_email=addr,
        subject=(msg.get("Subject") or "(no subject)").strip(),
        date=(msg.get("Date") or "").strip(),
        body=clean_body(content, is_html),
    )


def parse_email(path: Path) -> Email:
    """Read one .eml / .txt file into an Email."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TriageError(f"Could not read {path}: {exc}") from exc
    return parse_message_bytes(raw, str(path))


def load_inbox(inbox: Path) -> list[Email]:
    if not inbox.is_dir():
        raise TriageError(f"Inbox folder not found: {inbox}")
    files = sorted(
        p for p in inbox.iterdir()
        if p.is_file() and p.suffix.lower() in {".eml", ".txt", ".msg"}
    )
    if not files:
        raise TriageError(f"No .eml or .txt files found in {inbox}")
    return [parse_email(p) for p in files]


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _extract_entities(msg: Email) -> tuple[list[str], list[str], list[str]]:
    text = f"{msg.subject}\n{msg.body}"
    amounts = sorted({m.group(0).strip() for m in _AMOUNT_RE.finditer(text)})
    accounts = sorted({m.group(0) for m in _ACCOUNT_RE.finditer(text)})
    deadlines = sorted({m.group(0) for m in _DATE_RE.finditer(text)})
    return amounts, accounts, deadlines


def _largest_amount(amounts: list[str]) -> float:
    """The biggest figure mentioned, ignoring which currency it is in.

    Converting currencies would mean live exchange rates for no benefit: the
    rule is about order of magnitude, and 12,000 of anything is a big deal to
    a small business.
    """
    biggest = 0.0
    for text in amounts:
        match = re.search(r"[\d,]+(?:\.\d{1,2})?", text)
        if not match:
            continue
        try:
            biggest = max(biggest, float(match.group(0).replace(",", "")))
        except ValueError:
            continue
    return biggest


def _force_review(
    msg: Email,
    category: str,
    config: dict[str, Any],
    amounts: list[str] | None = None,
) -> list[str]:
    """Business rules that demand a human, whatever the classifier thinks.

    Money, legal and complaint handling are judgement calls. The classifier is
    good at sorting mail; it has no business deciding a refund.
    """
    rules = config.get("review_rules", {})
    if category == "spam":
        return []

    reasons: list[str] = []
    if category in rules.get("always_review_categories", []):
        label = config["categories"].get(category, {}).get("label", category)
        reasons.append(f"policy: all {label.lower()} mail is reviewed")

    text = msg.searchable
    hits = [kw for kw in rules.get("trigger_keywords", []) if kw in text]
    if hits:
        reasons.append("mentions " + ", ".join(f"'{kw}'" for kw in hits[:3]))

    threshold = rules.get("review_above_amount")
    if threshold and amounts:
        biggest = _largest_amount(amounts)
        if biggest >= float(threshold):
            reasons.append(
                f"a figure of {biggest:,.0f} is at or above the "
                f"{float(threshold):,.0f} review threshold"
            )
    return reasons


def _render_reply(msg: Email, category: str, config: dict[str, Any]) -> str | None:
    template = config.get("reply_templates", {}).get(category)
    if not template:
        return None
    spec = config["categories"][category]
    subject_short = msg.subject.lower()
    for prefix in ("re: ", "fwd: ", "urgent - ", "urgent: "):
        if subject_short.startswith(prefix):
            subject_short = subject_short[len(prefix):]
    # The template puts a full stop after the subject, so drop any the sender
    # already ended with - otherwise the draft reads "... phase two cost?.".
    subject_short = subject_short.strip().rstrip("?!.,;: ")
    return template.format(
        first_name=msg.first_name,
        subject_short=subject_short or "your message",
        company_name=config.get("company_name", "our team"),
        sla_hours=spec.get("sla_hours") or 24,
    )


# --------------------------------------------------------------------------
# Offline classifier
# --------------------------------------------------------------------------


def _score_keywords(text: str, keywords: dict[str, float]) -> tuple[float, list[str]]:
    score = 0.0
    hits: list[str] = []
    for keyword, weight in keywords.items():
        if keyword in text:
            score += float(weight)
            hits.append(keyword)
    return score, hits


def classify_offline(msg: Email, config: dict[str, Any]) -> Triage:
    """Keyword scoring. No network, no cost, roughly 70-80% accurate."""
    subject = msg.subject.lower()
    body = msg.body.lower()
    full = msg.searchable

    scores: dict[str, float] = {}
    signals: dict[str, list[str]] = {}
    for category, spec in config["categories"].items():
        keywords = spec.get("keywords", {})
        body_score, body_hits = _score_keywords(body, keywords)
        subj_score, subj_hits = _score_keywords(subject, keywords)
        # A keyword in the subject line is a much stronger signal than in the body.
        scores[category] = body_score + 2.0 * subj_score
        signals[category] = sorted(set(body_hits + subj_hits))

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_category, top_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if top_score <= 0:
        # Nothing matched at all - do not guess, send it to a human.
        spec = config["categories"].get("unclassified", {})
        amounts, accounts, deadlines = _extract_entities(msg)
        return Triage(
            email=msg,
            category="unclassified",
            category_label=spec.get("label", "Unclassified"),
            urgency=spec.get("base_urgency", "medium"),
            confidence=0.0,
            owner=spec.get("owner"),
            sla_hours=spec.get("sla_hours"),
            summary="No routing keywords matched. Needs a human to read it.",
            suggested_reply=None,
            needs_review=True,
            engine="offline",
            review_reasons=["nothing matched - cannot route automatically"],
            amounts=amounts,
            account_refs=accounts,
            deadlines=deadlines,
        )

    # Two separate things make a classification trustworthy: how far ahead the
    # winning category is (margin), and how much evidence there was at all
    # (saturation). One weak keyword hit must not report 100% confidence.
    margin = top_score / (top_score + runner_up_score)
    saturation = min(1.0, top_score / 10.0)
    # Capped below 1.0 on purpose: keyword matching is never certain, and a
    # report claiming 100% invites exactly the question you cannot answer.
    confidence = min(0.95, margin * saturation)
    spec = config["categories"][top_category]

    # Urgency: category baseline, nudged by explicit urgency / de-escalation wording.
    base = float(URGENCY_RANK[spec.get("base_urgency", "medium")])
    urgency_hits = [k for k in config["urgency_signals"] if k in full]
    calm_hits = [k for k in config.get("deescalation_signals", {}) if k in full]
    urgency_score = (
        base
        + sum(config["urgency_signals"][k] for k in urgency_hits) / 3.0
        - sum(config["deescalation_signals"][k] for k in calm_hits) / 2.0
    )
    if top_category == "spam":
        urgency = "low"
    elif urgency_score >= 2.0:
        urgency = "high"
    elif urgency_score >= 1.0:
        urgency = "medium"
    else:
        urgency = "low"

    amounts, accounts, deadlines = _extract_entities(msg)

    # Flag what the engine is unsure about, plus whatever business rules say a
    # person must see regardless of the classifier's confidence.
    review_reasons = _force_review(msg, top_category, config, amounts)
    if confidence < 0.65:
        review_reasons.append(f"low confidence ({confidence:.0%})")
    if top_score < 4.0:
        review_reasons.append("weak keyword evidence")
    needs_review = bool(review_reasons)

    summary_bits = [f"Matched {len(signals[top_category])} routing keywords"]
    if amounts:
        summary_bits.append(f"mentions {amounts[0]}")
    if accounts:
        summary_bits.append(f"account {accounts[0]}")
    if urgency_hits:
        summary_bits.append(f"urgency wording: {urgency_hits[0]}")

    return Triage(
        email=msg,
        category=top_category,
        category_label=spec.get("label", top_category),
        urgency=urgency,
        confidence=round(confidence, 3),
        owner=spec.get("owner"),
        sla_hours=spec.get("sla_hours"),
        summary="; ".join(summary_bits) + ".",
        suggested_reply=_render_reply(msg, top_category, config),
        needs_review=needs_review,
        engine="offline",
        review_reasons=review_reasons,
        matched_signals=signals[top_category] + urgency_hits,
        amounts=amounts,
        account_refs=accounts,
        deadlines=deadlines,
    )


# --------------------------------------------------------------------------
# AI classifier (Claude)
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You triage incoming email for {company} and route each message to the right team.

Judge the sender's actual intent, not the words they used. A message opening
"quick question" that describes a production outage is urgent. A message full of
urgent wording from a stranger selling something is spam.

CATEGORIES
  sales_lead   someone who might buy: a new enquiry, a quote or pricing request,
               a scoping question, or an existing customer asking to expand
  support      an existing customer with a problem, question or suggestion about
               something they already have
  billing      invoices, charges, refunds, payment methods, subscriptions
  partnership  agencies, resellers and collaborations - a real proposal from a
               real company, not a cold mass pitch
  recruitment  job applications and candidate enquiries
  spam         cold mass outreach, scams, and anything selling to {company} that
               nobody asked for
  unclassified a message that genuinely fits none of the above

When a message spans two categories, pick the one the sender most wants answered.
Reach for unclassified sparingly - only when no category above applies at all.
If you are torn between two that do apply, choose the better fit and lower your
confidence instead; that is what the confidence number is for.

URGENCY - business impact on {company} or on a paying customer:
  high    a customer is blocked or losing money, or a sizeable deal needs an
          answer now
  medium  a real request with no hard deadline
  low     informational, a nice-to-have, a job application, or spam

CONFIDENCE - this number decides what a person double-checks, so be honest:
  above 0.9  unambiguous
  0.6 - 0.9  clear enough to route, with some doubt
  below 0.6  genuinely could be two categories, or too vague to tell. Use this
             freely. A flagged guess is useful; a confident wrong answer is not.

REPLY - write suggested_reply as a complete, sendable message:
  - in the sender's own language, addressed to them by name
  - three to six sentences, courteous and plain
  - say only what happens next
  - never invent facts, prices, refunds, dates or commitments not in the email
  - sign off as "{company}", never a placeholder such as [Your Name]
  - for spam, return an empty string

NEEDS_HUMAN - true when someone must make a judgement before anyone replies: a
refund or credit decision, a legal or contractual question, a complaint, a
request you could not confidently interpret, or a deal above routine size.
"""


def _build_schema(categories: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "enum": categories,
                "description": "The single best routing category.",
            },
            "urgency": {"type": "string", "enum": ["high", "medium", "low"]},
            "confidence": {
                "type": "number",
                "description": "0.0 to 1.0 - how certain the category is.",
            },
            "summary": {
                "type": "string",
                "description": "One sentence: what the sender wants and why it matters.",
            },
            "key_details": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Concrete facts worth acting on: amounts, account "
                "references, deadlines, named systems. Empty if none.",
            },
            "suggested_reply": {"type": "string"},
            "needs_human": {"type": "boolean"},
        },
        "required": [
            "category",
            "urgency",
            "confidence",
            "summary",
            "key_details",
            "suggested_reply",
            "needs_human",
        ],
        "additionalProperties": False,
    }


def _get_sdk():
    """Import the Anthropic SDK lazily so offline mode needs nothing installed."""
    try:
        import anthropic
    except ImportError as exc:
        raise TriageError(
            "AI mode needs the Anthropic SDK. Install it with:\n"
            "    pip install anthropic\n"
            "Or run with --mode offline, which needs nothing installed."
        ) from exc
    return anthropic


def build_client():
    """Create an Anthropic client. Credentials come from the environment."""
    anthropic = _get_sdk()
    try:
        return anthropic.Anthropic()
    except Exception as exc:
        # The SDK looks for ANTHROPIC_API_KEY, then ANTHROPIC_AUTH_TOKEN, then an
        # `ant auth login` profile, and raises if it finds none of them.
        raise TriageError(
            "No Anthropic credentials found. Set a key with:\n"
            '    $env:ANTHROPIC_API_KEY = "sk-ant-..."\n'
            f"Or run with --mode offline. ({exc})"
        ) from exc


def classify_ai(
    msg: Email,
    config: dict[str, Any],
    client: Any,
    model: str | None = None,
) -> Triage:
    """Classify with Claude. Raises TriageError on any API problem."""
    anthropic = _get_sdk()
    categories = list(config["categories"].keys())
    model = model or config.get("model", "claude-opus-5-5")

    rendered = (
        f"From: {msg.sender_name} <{msg.sender_email}>\n"
        f"Subject: {msg.subject}\n"
        f"Date: {msg.date}\n\n"
        f"{msg.body}"
    )

    try:
        response = client.messages.create(
            model=model,
            max_tokens=8000,
            system=SYSTEM_PROMPT.format(
                company=config.get("company_name", "the company")
            ),
            messages=[{"role": "user", "content": rendered}],
            output_config={
                # Classification is a simple task - low effort keeps cost and
                # latency down without hurting accuracy here.
                "effort": "low",
                "format": {"type": "json_schema", "schema": _build_schema(categories)},
            },
        )
    except anthropic.AuthenticationError as exc:
        raise TriageError(
            "Anthropic rejected the credentials. Set a key with:\n"
            '    $env:ANTHROPIC_API_KEY = "sk-ant-..."\n'
            "Or run with --mode offline."
        ) from exc
    except anthropic.RateLimitError as exc:
        retry_after = exc.response.headers.get("retry-after", "60")
        raise TriageError(f"Rate limited by the API. Retry after {retry_after}s.") from exc
    except anthropic.BadRequestError as exc:
        raise TriageError(f"The API rejected the request: {exc.message}") from exc
    except anthropic.APIStatusError as exc:
        raise TriageError(f"API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise TriageError(f"Could not reach the API (network problem): {exc}") from exc

    if response.stop_reason == "refusal":
        detail = getattr(response, "stop_details", None)
        reason = getattr(detail, "explanation", None) or "no explanation given"
        raise TriageError(f"The model declined to classify this email ({reason}).")

    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # output_config.format guarantees valid JSON, so this means the response
        # was cut short - almost always max_tokens.
        raise TriageError(
            f"Model returned unparseable JSON (stop_reason={response.stop_reason}): {exc}"
        ) from exc

    category = data["category"]
    spec = config["categories"].get(category, {})
    amounts, accounts, deadlines = _extract_entities(msg)

    reply = (data.get("suggested_reply") or "").strip() or None
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))

    # The same business rules apply to the AI engine. A model saying "no human
    # needed" does not override company policy on refunds and legal questions.
    review_reasons = _force_review(msg, category, config, amounts)
    if data["needs_human"]:
        review_reasons.insert(0, "flagged as a judgement call")
    if confidence < 0.65:
        review_reasons.append(f"low confidence ({confidence:.0%})")

    return Triage(
        email=msg,
        category=category,
        category_label=spec.get("label", category),
        urgency=data["urgency"],
        confidence=round(confidence, 3),
        owner=spec.get("owner"),
        sla_hours=spec.get("sla_hours"),
        summary=data["summary"],
        suggested_reply=reply,
        needs_review=bool(review_reasons),
        engine=f"claude ({model})",
        review_reasons=review_reasons,
        matched_signals=list(data.get("key_details", [])),
        amounts=amounts,
        account_refs=accounts,
        deadlines=deadlines,
    )
