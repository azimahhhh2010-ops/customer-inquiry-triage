"""Where the mail comes from: a folder of files, or a live IMAP mailbox.

IMAP is used instead of the Gmail API on purpose. imaplib ships with Python, so
there is nothing to install, and the same code reads Gmail, Outlook, Zoho,
Fastmail and any company mail server. The Gmail API would mean an OAuth app,
a Google Cloud project and client secrets to look after - all for one provider.

TWO RULES THIS MODULE WILL NOT BREAK

1. It never marks anything as read. The mailbox is opened read-only and bodies
   are fetched with BODY.PEEK[] rather than BODY[]. Point a triage tool at a
   real inbox, silently mark 400 messages as read, and you have destroyed how
   that team works. There is no flag to turn this off.

2. It never writes, moves, flags or deletes anything. This module reads.
"""

from __future__ import annotations

import imaplib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable

from classifier import Email, TriageError, load_inbox, parse_message_bytes

# IMAP responses are bytes; a UID is a run of digits.
_UID_RE = re.compile(rb"^\d+$")

# Fetched payloads come back as a nest of tuples and bare bytes. Guard the
# shape rather than assuming it - servers differ.
_MAX_FETCH_BATCH = 200


def _default_connect(host: str, port: int, use_ssl: bool):
    if use_ssl:
        return imaplib.IMAP4_SSL(host, port)
    return imaplib.IMAP4(host, port)


@dataclass
class ImapSettings:
    host: str
    user: str
    password: str
    folder: str = "INBOX"
    port: int = 993
    use_ssl: bool = True


class ImapSource:
    """Read messages from an IMAP mailbox without changing anything in it."""

    def __init__(self, settings: ImapSettings, connect: Callable | None = None):
        self.settings = settings
        # Injectable so the tests can run a fake server with no network.
        self._connect = connect or _default_connect

    # -- internals ---------------------------------------------------------

    def _search_criteria(
        self, unseen_only: bool, since: date | None
    ) -> list[str]:
        criteria: list[str] = []
        if unseen_only:
            criteria.append("UNSEEN")
        if since is not None:
            # IMAP wants 01-Dec-2026 and nothing else.
            criteria += ["SINCE", since.strftime("%d-%b-%Y")]
        return criteria or ["ALL"]

    @staticmethod
    def _extract_rfc822(parts: Iterable) -> bytes | None:
        """Pull the message bytes out of whatever shape the server returned."""
        for part in parts or ():
            if isinstance(part, tuple) and len(part) >= 2:
                if isinstance(part[1], (bytes, bytearray)):
                    return bytes(part[1])
        return None

    # -- public ------------------------------------------------------------

    def fetch(
        self,
        limit: int | None = None,
        unseen_only: bool = False,
        since: date | None = None,
    ) -> list[Email]:
        settings = self.settings
        try:
            conn = self._connect(settings.host, settings.port, settings.use_ssl)
        except OSError as exc:
            raise TriageError(
                f"Could not reach {settings.host}:{settings.port} - {exc}"
            ) from exc

        try:
            try:
                conn.login(settings.user, settings.password)
            except imaplib.IMAP4.error as exc:
                raise TriageError(
                    f"{settings.host} rejected the login for {settings.user}.\n"
                    "If this is Gmail or Outlook, a normal account password will "
                    "not work: turn on two-factor authentication and create an "
                    "app password, then put that in TRIAGE_IMAP_PASSWORD."
                ) from exc

            # readonly=True means the server will not set \Seen on anything,
            # even if some later code asks for a non-peeking fetch.
            status, _ = conn.select(settings.folder, readonly=True)
            if status != "OK":
                raise TriageError(
                    f"Could not open folder {settings.folder!r} on "
                    f"{settings.host}. Check the name - Gmail labels with "
                    'spaces need quoting, e.g. "[Gmail]/All Mail".'
                )

            criteria = self._search_criteria(unseen_only, since)
            status, data = conn.search(None, *criteria)
            if status != "OK":
                raise TriageError(f"IMAP search failed: {criteria}")

            uids = [u for u in (data[0] or b"").split() if _UID_RE.match(u)]
            if limit is not None and limit > 0:
                uids = uids[-limit:]          # newest N, not oldest N
            uids = uids[-_MAX_FETCH_BATCH:]

            messages: list[Email] = []
            for uid in uids:
                # BODY.PEEK[] is the whole point: BODY[] would mark it read.
                status, parts = conn.fetch(uid, "(BODY.PEEK[])")
                if status != "OK":
                    continue
                raw = self._extract_rfc822(parts)
                if raw is None:
                    continue
                origin = f"{settings.folder}-{uid.decode('ascii')}.eml"
                messages.append(parse_message_bytes(raw, origin))
            return messages

        except imaplib.IMAP4.error as exc:
            raise TriageError(f"IMAP error from {settings.host}: {exc}") from exc
        finally:
            try:
                conn.logout()
            except Exception:
                # Never let a failed logout mask the real error above.
                pass


def load_from_folder(inbox: Path) -> list[Email]:
    """The original source: a folder of .eml files."""
    return load_inbox(inbox)
