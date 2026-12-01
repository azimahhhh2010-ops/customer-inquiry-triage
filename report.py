"""Output: a CSV the client's team can filter, and an HTML dashboard to show them."""

from __future__ import annotations

import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from classifier import URGENCY_RANK, Triage

# Minutes a person spends reading, deciding and forwarding one email by hand.
# Used for the "time saved" figure. Conservative on purpose.
MANUAL_MINUTES_PER_EMAIL = 1.5

URGENCY_COLORS = {
    "high": ("#b42318", "#fef3f2", "#fecdca"),
    "medium": ("#b54708", "#fffaeb", "#fedf89"),
    "low": ("#475467", "#f9fafb", "#e4e7ec"),
}

CATEGORY_COLORS = {
    "sales_lead": "#0b8a5f",
    "support": "#2563eb",
    "billing": "#b54708",
    "partnership": "#7c3aed",
    "recruitment": "#0891b2",
    "spam": "#98a2b3",
    "unclassified": "#475467",
}


def sort_results(results: Iterable[Triage]) -> list[Triage]:
    """Most urgent first, then items a human must look at, then least certain."""
    return sorted(
        results,
        key=lambda r: (
            -URGENCY_RANK.get(r.urgency, 0),
            not r.needs_review,
            r.confidence,
        ),
    )


def write_csv(results: list[Triage], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.as_row() for r in results]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(results: list[Triage], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(results),
        "results": [r.to_dict() for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _stats(results: list[Triage]) -> dict[str, Any]:
    total = len(results)
    spam = sum(1 for r in results if r.category == "spam")
    actionable = total - spam
    return {
        "total": total,
        "high": sum(1 for r in results if r.urgency == "high"),
        "needs_review": sum(1 for r in results if r.needs_review),
        "spam": spam,
        "auto_replied": sum(
            1 for r in results if r.suggested_reply and not r.needs_review
        ),
        "actionable": actionable,
        "minutes_saved": round(total * MANUAL_MINUTES_PER_EMAIL),
    }


def _category_counts(results: list[Triage]) -> list[tuple]:
    counts: dict[str, int] = {}
    labels: dict[str, str] = {}
    for r in results:
        counts[r.category] = counts.get(r.category, 0) + 1
        labels[r.category] = r.category_label
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    biggest = max(counts.values()) if counts else 1
    return [
        (labels[cat], count, round(100 * count / biggest), CATEGORY_COLORS.get(cat, "#475467"))
        for cat, count in ordered
    ]


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _render_row(result: Triage) -> str:
    fg, bg, border = URGENCY_COLORS.get(result.urgency, URGENCY_COLORS["low"])
    cat_color = CATEGORY_COLORS.get(result.category, "#475467")
    pct = round(result.confidence * 100)

    chips = []
    for amount in result.amounts[:3]:
        chips.append(f'<span class="chip chip-money">{_esc(amount)}</span>')
    for ref in result.account_refs[:2]:
        chips.append(f'<span class="chip">{_esc(ref)}</span>')
    for due in result.deadlines[:2]:
        chips.append(f'<span class="chip chip-date">{_esc(due)}</span>')
    if result.needs_review:
        reason = result.review_reasons[0] if result.review_reasons else "unsure"
        chips.append(
            f'<span class="chip chip-review">needs a human &middot; {_esc(reason)}</span>'
        )
    chips_html = f'<div class="chips">{"".join(chips)}</div>' if chips else ""

    if result.suggested_reply:
        reply_html = (
            "<details class='reply'><summary>Draft reply</summary>"
            f"<pre>{_esc(result.suggested_reply)}</pre></details>"
        )
    else:
        reply_html = "<div class='no-reply'>No reply drafted</div>"

    signals = ", ".join(result.matched_signals[:5])
    signals_html = (
        f"<div class='signals'><strong>Signals:</strong> {_esc(signals)}</div>"
        if signals
        else ""
    )

    route = result.owner or "not routed"
    sla = f"{result.sla_hours}h SLA" if result.sla_hours else "no SLA"

    return f"""
      <tr>
        <td class="c-urgency">
          <span class="pill" style="color:{fg};background:{bg};border-color:{border}">
            {_esc(result.urgency)}
          </span>
        </td>
        <td class="c-main">
          <div class="subject">{_esc(result.email.subject)}</div>
          <div class="sender">{_esc(result.email.sender_name or result.email.sender_email)}
            &lt;{_esc(result.email.sender_email)}&gt;</div>
          <div class="summary">{_esc(result.summary)}</div>
          {chips_html}
          {signals_html}
          {reply_html}
        </td>
        <td class="c-cat">
          <span class="cat" style="background:{cat_color}">{_esc(result.category_label)}</span>
          <div class="conf-wrap" title="Confidence {pct}%">
            <div class="conf-bar"><span style="width:{pct}%"></span></div>
            <span class="conf-num">{pct}%</span>
          </div>
        </td>
        <td class="c-route">
          <div class="owner">{_esc(route)}</div>
          <div class="sla">{_esc(sla)}</div>
        </td>
      </tr>"""


def write_html(results: list[Triage], path: Path, config: dict[str, Any], engine: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stats = _stats(results)
    company = config.get("company_name", "the company")
    generated = datetime.now().strftime("%d %B %Y, %H:%M")

    bars = "".join(
        f"""<div class="bar-row">
              <span class="bar-label">{_esc(label)}</span>
              <div class="bar"><span style="width:{width}%;background:{color}"></span></div>
              <span class="bar-count">{count}</span>
            </div>"""
        for label, count, width, color in _category_counts(results)
    )

    rows = "".join(_render_row(r) for r in sort_results(results))

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inbox triage report - {_esc(company)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: #f2f4f7; color: #101828;
    font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  header {{
    background: #101828; color: #fff; padding: 28px 32px 24px;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 21px; font-weight: 600; letter-spacing: -0.01em; }}
  header .meta {{ color: #98a2b3; font-size: 13px; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 24px 20px 56px; }}
  .cards {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
    gap: 12px; margin: -46px 0 24px;
  }}
  .card {{
    background: #fff; border: 1px solid #e4e7ec; border-radius: 10px;
    padding: 16px 18px; box-shadow: 0 1px 3px rgba(16,24,40,.07);
  }}
  .card .n {{ font-size: 26px; font-weight: 650; letter-spacing: -0.02em; }}
  .card .k {{ font-size: 12px; color: #667085; text-transform: uppercase;
             letter-spacing: .05em; margin-top: 2px; }}
  .card.accent .n {{ color: #b42318; }}
  .card.good .n {{ color: #0b8a5f; }}
  .panel {{
    background: #fff; border: 1px solid #e4e7ec; border-radius: 10px;
    padding: 20px 22px; margin-bottom: 22px;
    box-shadow: 0 1px 3px rgba(16,24,40,.07);
  }}
  .panel h2 {{ margin: 0 0 16px; font-size: 14px; text-transform: uppercase;
               letter-spacing: .05em; color: #667085; font-weight: 600; }}
  .bar-row {{ display: grid; grid-template-columns: 130px 1fr 36px;
              align-items: center; gap: 12px; margin-bottom: 9px; }}
  .bar-label {{ font-size: 13px; color: #344054; }}
  .bar {{ background: #f2f4f7; border-radius: 4px; height: 9px; overflow: hidden; }}
  .bar span {{ display: block; height: 100%; border-radius: 4px; }}
  .bar-count {{ font-size: 13px; color: #667085; text-align: right;
                font-variant-numeric: tabular-nums; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff;
           border: 1px solid #e4e7ec; border-radius: 10px; overflow: hidden;
           box-shadow: 0 1px 3px rgba(16,24,40,.07); }}
  thead th {{
    background: #f9fafb; text-align: left; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: .06em; color: #667085;
    padding: 11px 14px; border-bottom: 1px solid #e4e7ec;
  }}
  tbody td {{ padding: 15px 14px; border-bottom: 1px solid #f2f4f7;
              vertical-align: top; }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  .c-urgency {{ width: 84px; }}
  .c-cat {{ width: 150px; }}
  .c-route {{ width: 180px; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px;
           border: 1px solid; font-size: 11px; font-weight: 600;
           text-transform: uppercase; letter-spacing: .04em; }}
  .subject {{ font-weight: 600; margin-bottom: 2px; }}
  .sender {{ font-size: 12.5px; color: #667085; margin-bottom: 7px; }}
  .summary {{ font-size: 13.5px; color: #344054; }}
  .chips {{ margin-top: 9px; display: flex; flex-wrap: wrap; gap: 6px; }}
  .chip {{ font-size: 11.5px; padding: 2px 8px; border-radius: 5px;
           background: #f2f4f7; color: #344054; border: 1px solid #e4e7ec; }}
  .chip-money {{ background: #ecfdf3; color: #027a48; border-color: #abefc6; }}
  .chip-date {{ background: #eff8ff; color: #175cd3; border-color: #b2ddff; }}
  .chip-review {{ background: #fef3f2; color: #b42318; border-color: #fecdca;
                  font-weight: 600; }}
  .signals {{ margin-top: 9px; font-size: 12px; color: #667085; }}
  .reply {{ margin-top: 11px; }}
  .reply summary {{ cursor: pointer; font-size: 12.5px; color: #175cd3;
                    font-weight: 500; width: fit-content; }}
  .reply pre {{ margin: 9px 0 0; padding: 12px 14px; background: #f9fafb;
                border: 1px solid #e4e7ec; border-left: 3px solid #2563eb;
                border-radius: 6px; font: 12.5px/1.6 ui-monospace, "Cascadia Code",
                Consolas, monospace; white-space: pre-wrap; color: #344054; }}
  .no-reply {{ margin-top: 11px; font-size: 12px; color: #98a2b3;
               font-style: italic; }}
  .cat {{ display: inline-block; padding: 3px 9px; border-radius: 5px;
          color: #fff; font-size: 11.5px; font-weight: 600; }}
  .conf-wrap {{ display: flex; align-items: center; gap: 7px; margin-top: 9px; }}
  .conf-bar {{ flex: 1; background: #f2f4f7; border-radius: 3px; height: 5px;
               overflow: hidden; }}
  .conf-bar span {{ display: block; height: 100%; background: #475467; }}
  .conf-num {{ font-size: 11px; color: #667085; font-variant-numeric: tabular-nums; }}
  .owner {{ font-size: 13px; color: #344054; word-break: break-all; }}
  .sla {{ font-size: 12px; color: #98a2b3; margin-top: 3px; }}
  footer {{ margin-top: 22px; font-size: 12.5px; color: #667085; }}
  @media (max-width: 820px) {{
    .c-cat, .c-route {{ display: none; }}
    header, main {{ padding-left: 14px; padding-right: 14px; }}
  }}
</style>
</head>
<body>
<header>
  <h1>Inbox triage report &mdash; {_esc(company)}</h1>
  <div class="meta">{stats['total']} messages processed &middot; {_esc(engine)}
    &middot; generated {_esc(generated)}</div>
</header>
<main>
  <section class="cards">
    <div class="card"><div class="n">{stats['total']}</div><div class="k">Processed</div></div>
    <div class="card accent"><div class="n">{stats['high']}</div><div class="k">Urgent</div></div>
    <div class="card"><div class="n">{stats['needs_review']}</div><div class="k">Needs a human</div></div>
    <div class="card"><div class="n">{stats['spam']}</div><div class="k">Spam filtered</div></div>
    <div class="card good"><div class="n">{stats['minutes_saved']}<span style="font-size:15px"> min</span></div>
      <div class="k">Time saved</div></div>
  </section>

  <section class="panel">
    <h2>Where the mail went</h2>
    {bars}
  </section>

  <table>
    <thead>
      <tr><th>Urgency</th><th>Message</th><th>Category</th><th>Routed to</th></tr>
    </thead>
    <tbody>{rows}
    </tbody>
  </table>

  <footer>
    Sorted by urgency, then by messages needing a human, then by lowest confidence.
    Time saved assumes {MANUAL_MINUTES_PER_EMAIL} minutes of manual triage per message.
    Draft replies are suggestions for a person to approve &mdash; nothing is sent automatically.
  </footer>
</main>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")
