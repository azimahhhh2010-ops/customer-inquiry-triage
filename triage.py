"""Customer inquiry triage - command line entry point.

    python triage.py                  # auto: use Claude if available, else offline
    python triage.py --mode offline   # no network, no API key, no install
    python triage.py --mode ai        # require Claude
    python triage.py --open           # open the dashboard when done
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from classifier import (
    TriageError,
    build_client,
    classify_ai,
    classify_offline,
    load_config,
    load_inbox,
)
from report import sort_results, write_csv, write_html, write_json

HERE = Path(__file__).resolve().parent


def _resolve(value: str) -> Path:
    """Treat relative paths as relative to this script, not the shell's cwd."""
    path = Path(value)
    return path if path.is_absolute() else (HERE / path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="triage.py",
        description="Classify and route incoming customer email.",
    )
    parser.add_argument("--inbox", default="inbox", help="folder of .eml/.txt files")
    parser.add_argument("--config", default="config.json", help="routing rules")
    parser.add_argument("--out", default="out", help="output folder")
    parser.add_argument(
        "--mode",
        choices=("auto", "ai", "offline"),
        default="auto",
        help="auto (default) uses Claude when it can and falls back to keywords",
    )
    parser.add_argument("--model", default=None, help="override the model id")
    parser.add_argument("--limit", type=int, default=None, help="process only N emails")
    parser.add_argument("--open", action="store_true", help="open the dashboard")
    parser.add_argument("--quiet", action="store_true", help="suppress per-email lines")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        config = load_config(_resolve(args.config))
        emails = load_inbox(_resolve(args.inbox))
    except TriageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.limit is not None:
        emails = emails[: args.limit]

    # Decide which engine to use before touching any email.
    client = None
    engine_label = "keyword engine (offline)"
    if args.mode in ("auto", "ai"):
        try:
            client = build_client()
            model = args.model or config.get("model", "claude-opus-5-5")
            engine_label = f"Claude ({model})"
        except TriageError as exc:
            if args.mode == "ai":
                print(f"error: {exc}", file=sys.stderr)
                return 1
            print(f"note: {exc.args[0].splitlines()[0]}")
            print("note: falling back to the offline keyword engine.\n")

    print(f"Processing {len(emails)} message(s) with {engine_label}...\n")

    results = []
    fallbacks = 0
    for index, msg in enumerate(emails, start=1):
        if client is not None:
            try:
                result = classify_ai(msg, config, client, args.model)
            except TriageError as exc:
                # A failure on the very first email is almost always a bad key,
                # a bad model id or no network - stop instead of silently
                # downgrading every message.
                if index == 1:
                    print(f"error: {exc}", file=sys.stderr)
                    return 1
                print(f"  ! {msg.path}: {exc} - using the offline engine")
                result = classify_offline(msg, config)
                fallbacks += 1
        else:
            result = classify_offline(msg, config)

        results.append(result)
        if not args.quiet:
            flag = "  <-- needs a human" if result.needs_review else ""
            print(
                f"  [{index:>2}/{len(emails)}] {result.urgency:<6} "
                f"{result.category_label:<16} {msg.subject[:46]}{flag}"
            )

    out_dir = _resolve(args.out)
    csv_path = out_dir / "triage.csv"
    json_path = out_dir / "triage.json"
    html_path = out_dir / "dashboard.html"

    ordered = sort_results(results)
    write_csv(ordered, csv_path)
    write_json(ordered, json_path)
    write_html(results, html_path, config, engine_label)

    urgent = sum(1 for r in results if r.urgency == "high")
    review = sum(1 for r in results if r.needs_review)
    spam = sum(1 for r in results if r.category == "spam")

    print(f"\nDone. {len(results)} processed - {urgent} urgent, "
          f"{review} need a human, {spam} spam.")
    if fallbacks:
        print(f"      {fallbacks} message(s) fell back to the offline engine.")
    print(f"\n  CSV       {csv_path}")
    print(f"  JSON      {json_path}")
    print(f"  Dashboard {html_path}")

    if args.open:
        webbrowser.open(html_path.as_uri())

    return 0


if __name__ == "__main__":
    sys.exit(main())
