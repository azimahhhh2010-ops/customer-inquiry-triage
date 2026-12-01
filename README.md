# Customer Inquiry Triage

Sorts an inbox of customer email into categories, decides how urgent each message
is, routes it to the right person, and drafts a reply for a human to approve.

![Dashboard: 13 messages triaged, 4 urgent, 6 held for human review](docs/dashboard.jpg)

Built for small teams where one shared inbox receives sales leads, support
tickets, billing disputes, job applications and spam, and someone has to read
every message to work out which is which.

## What it does

| Input | Output |
|---|---|
| A live mailbox over IMAP, or a folder of `.eml` files | `out/dashboard.html` — a report to look at |
| | `out/triage.csv` — one row per message, opens in Excel |
| | `out/triage.json` — for feeding into another system |

For each message it produces: category, urgency, confidence, who to route it
to, the SLA clock, extracted amounts / account numbers / deadlines, a drafted
reply, and a flag when a human must look before anyone answers.

![One triaged message with its drafted reply expanded](docs/message-and-draft.png)

It copes with real mail, not just tidy samples: HTML-only messages are flattened
to readable text, the quoted conversation below a reply is dropped before
anything is classified or billed for, and overlong bodies are capped.

On the 13 sample messages in `inbox/` — one of them a realistic HTML Outlook
reply with a quoted thread and a tracking pixel — the offline engine gets 13/13
categories right, flags the four urgent messages, and holds six for human
review.

## Running it

```
python triage.py                  # uses Claude if credentials exist, else keywords
python triage.py --mode offline   # keyword engine: no network, no key, no install
python triage.py --mode ai        # require Claude, fail loudly if unavailable
python triage.py --open           # open the dashboard when finished
```

Other flags: `--inbox`, `--config`, `--out`, `--model`, `--limit`, `--quiet`.

### Reading a live mailbox

```powershell
$env:TRIAGE_IMAP_PASSWORD = "your-app-password"
python triage.py --source imap --imap-host imap.gmail.com --imap-user you@gmail.com --imap-unseen --limit 50
```

Works with Gmail, Outlook, Zoho, Fastmail or a company mail server — it is
plain IMAP from the standard library, not a provider-specific API.

**It is strictly read-only.** The mailbox is opened with `readonly=True` and
bodies are fetched with `BODY.PEEK[]`, so nothing is marked as read, moved,
flagged or deleted. There is no flag to turn that off, and the test suite fails
if any mutating IMAP command is ever issued. A triage tool that silently marks
400 messages as read has destroyed how that team works.

The password is read from `TRIAGE_IMAP_PASSWORD` and never accepted as a flag —
a password on the command line lands in shell history and in process listings.

Gmail and Outlook reject normal account passwords over IMAP. Turn on two-factor
authentication and create an **app password**, then use that.

IMAP flags: `--imap-folder` (default `INBOX`), `--imap-port`, `--imap-unseen`,
`--imap-since YYYY-MM-DD`, `--imap-no-ssl` (local test servers only).

### Offline mode

Runs on a clean Python 3.10+ install with nothing to install. Keyword scoring
against `config.json`. Roughly 70–80% accurate on real mail — good enough for
sorting, not good enough to answer unsupervised.

### AI mode

```
pip install anthropic
$env:ANTHROPIC_API_KEY = "sk-ant-..."
python triage.py --mode ai
```

Uses the Messages API with a JSON schema (`output_config.format`), so the model
cannot return anything but a valid routing decision. Effort is set to `low` —
classification does not need deep reasoning, and low effort costs less and
returns faster.

Understands intent rather than keywords: it catches the message that says
"quick question" but describes a production outage, and the message full of
urgent language that is really a cold sales pitch.

**Cost per 1,000 emails** (estimates, roughly 600 input + 400 output tokens each):

| Model | Cost |
|---|---|
| `claude-opus-5-5` (default) | ~$10 |
| `claude-haiku-5-5` | ~$0.26 |

Change `model` in `config.json`. Opus is the default because it is the most
capable; at high volume Haiku is ~40× cheaper and usually fine for sorting mail.
Measure both on your own inbox before deciding.

## Tests

```
python test_ai_mode.py
```

```
python -m unittest discover -p "test_*.py"
```

70 tests, no key, no network, no cost — the Claude API and the IMAP server are
both faked.

`test_ai_mode.py` checks the request shape, response parsing, that business
rules override the model, that either engine can decline to classify, that
every API failure surfaces as a clean error rather than a stack trace, that one
failed message mid-batch does not kill the run, and that email content is
HTML-escaped before it reaches the dashboard.

`test_imap_source.py` checks the read-only guarantees against a fake server
that raises on any mutating command, so a change that starts writing to a
mailbox fails the suite instead of altering someone's inbox.

`test_textclean.py` works on the shapes real mail arrives in — Outlook quote
headers, Gmail "On … wrote:", style blocks, tracking pixels, malformed markup.
Its regression tests come from a live bug: `<meta>` is a void tag with no
closing tag, and treating it as "drop content until closed" silently swallowed
the body of every Outlook message. The tidy HTML in the earlier tests did not
catch it; one realistic sample did.

They do not prove a real API key or a real mailbox works; that needs one real
run of each.

## Adapting it to a client

Everything client-specific lives in `config.json` — no code changes:

- **`categories`** — the buckets, their keywords, the owner's address, the SLA
- **`urgency_signals` / `deescalation_signals`** — wording that raises or lowers urgency
- **`review_rules`** — what always needs a human regardless of the classifier:
  categories, trigger words, and a money threshold above which no draft is sent
- **`reply_templates`** — the drafted replies, with `{first_name}` placeholders

![The categories and review rules in config.json](docs/config-rules.png)

A new client is normally an hour of editing this file.

## How it is put together

```
triage.py       CLI: load, classify, report
sources.py      where mail comes from - a folder, or IMAP (read-only)
textclean.py    HTML to text, quoted-thread trimming, length capping
classifier.py   message parsing + both classifiers, one shared result type
report.py       CSV, JSON and the HTML dashboard
config.json     all client-specific rules
inbox/          sample messages
```

Both classifiers return the same `Triage` record, so the reporting layer does
not know or care which one ran. That is what makes the fallback possible: if an
API call fails halfway through a batch, that message is classified offline and
the run continues instead of dying.

## Design decisions worth knowing

**Business rules override the classifier.** Billing mail and anything mentioning
refunds, legal action or complaints is always held for a human — even when the
model is confident and even when it says no human is needed. A classifier should
sort mail; it has no business deciding a refund.

**Nothing is sent automatically.** Replies are drafts. The system proposes; a
person approves. This is deliberate and should stay that way until a client has
watched it run for a few weeks.

**Low confidence is reported, not hidden.** A message the engine is unsure about
is marked as unsure. A triage tool that quietly misroutes is worse than no tool.

## Limitations

- Attachments are ignored. A PDF invoice is not read, only the covering message.
- The quoted-thread trimmer handles English, Spanish, French and Arabic reply
  headers plus the Outlook block. Other clients may leave a thread in place —
  harmless, just noisier.
- IMAP reads at most 200 messages per run, and only reads — it does not send
  replies or file messages into folders. Sending is deliberately not built.
- IMAP authenticates with a password or app password, not OAuth. For a client
  who requires OAuth, the Gmail or Graph API would be the next step.
- The offline engine's keywords are English. The AI engine handles other
  languages, including replying in the sender's language.
- Accuracy numbers above are from 13 sample messages, which is a demo, not an
  evaluation. Measure on a few hundred real messages before quoting a number to
  anyone.
