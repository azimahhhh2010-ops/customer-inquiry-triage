"""Tests for the IMAP reader, against a fake server.

Run with:  python test_imap_source.py

No network and no mailbox. The fake server records every command it is given,
which is how the important guarantees get tested: that the mailbox is opened
read-only, that bodies are fetched with BODY.PEEK[], and that nothing in this
module can write, flag, move or delete a message.

The fake raises on any mutating command rather than returning an error, so a
future change that starts writing to a mailbox fails the suite loudly instead
of quietly altering someone's inbox.
"""

from __future__ import annotations

import imaplib
import sys
import unittest
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from classifier import TriageError  # noqa: E402
from sources import ImapSettings, ImapSource  # noqa: E402

MUTATING = ("store", "copy", "move", "expunge", "delete", "append", "setacl",
            "rename", "create", "subscribe", "uid")


class FakeImap:
    """Records commands; refuses to do anything that changes a mailbox."""

    def __init__(self, messages, login_fails=False, select_fails=False,
                 search_fails=False):
        self.messages = messages          # {uid bytes: raw rfc822 bytes}
        self.login_fails = login_fails
        self.select_fails = select_fails
        self.search_fails = search_fails
        self.calls: list[tuple] = []
        self.logged_out = False

    def __getattr__(self, name):
        if name.lower() in MUTATING:
            raise AssertionError(
                f"the IMAP reader called {name!r} - it must never change a mailbox"
            )
        raise AttributeError(name)

    def login(self, user, password):
        self.calls.append(("login", user, password))
        if self.login_fails:
            raise imaplib.IMAP4.error("AUTHENTICATIONFAILED")
        return ("OK", [b"ok"])

    def select(self, folder, readonly=False):
        self.calls.append(("select", folder, readonly))
        if self.select_fails:
            return ("NO", [b"no such mailbox"])
        return ("OK", [str(len(self.messages)).encode()])

    def search(self, charset, *criteria):
        self.calls.append(("search",) + criteria)
        if self.search_fails:
            return ("NO", [b""])
        return ("OK", [b" ".join(self.messages)])

    def fetch(self, uid, spec):
        self.calls.append(("fetch", uid, spec))
        raw = self.messages[uid]
        return ("OK", [(b"1 (" + spec.encode() + b" {%d}" % len(raw), raw), b")"])

    def logout(self):
        self.logged_out = True
        return ("BYE", [b"bye"])


def build_source(messages=None, **kwargs):
    """An ImapSource wired to a fake server instead of a socket."""
    raw = {}
    for index, name in enumerate(("01.eml", "02.eml", "03.eml"), start=1):
        raw[str(index).encode()] = (HERE / "inbox" / name).read_bytes()
    server = FakeImap(messages if messages is not None else raw, **kwargs)
    settings = ImapSettings(
        host="imap.example.com", user="ops@example.com", password="secret",
    )
    source = ImapSource(settings, connect=lambda h, p, s: server)
    return source, server


class TestItNeverChangesTheMailbox(unittest.TestCase):
    """The guarantees that matter when this is pointed at a real inbox."""

    def test_bodies_are_peeked_never_read(self):
        source, server = build_source()
        source.fetch()
        fetches = [c for c in server.calls if c[0] == "fetch"]
        self.assertTrue(fetches, "nothing was fetched")
        for call in fetches:
            self.assertIn("BODY.PEEK[]", call[2])
            # BODY[] without PEEK is what sets the \Seen flag.
            self.assertNotIn("(BODY[])", call[2])

    def test_mailbox_is_opened_read_only(self):
        source, server = build_source()
        source.fetch()
        select = next(c for c in server.calls if c[0] == "select")
        self.assertTrue(select[2], "select() was not called with readonly=True")

    def test_no_mutating_command_is_reachable(self):
        # The fake raises on store/copy/delete/expunge/... so a clean run here
        # means the reader issued none of them.
        source, server = build_source()
        source.fetch()
        issued = {c[0] for c in server.calls}
        self.assertEqual(issued, {"login", "select", "search", "fetch"})

    def test_it_always_logs_out(self):
        source, server = build_source()
        source.fetch()
        self.assertTrue(server.logged_out)

    def test_it_logs_out_even_when_the_search_fails(self):
        source, server = build_source(search_fails=True)
        with self.assertRaises(TriageError):
            source.fetch()
        self.assertTrue(server.logged_out)


class TestReading(unittest.TestCase):
    def test_messages_are_parsed(self):
        source, _ = build_source()
        messages = source.fetch()
        self.assertEqual(len(messages), 3)
        first = messages[0]
        self.assertEqual(first.sender_email, "s.mitchell@brightpath-retail.com")
        self.assertIn("order processing", first.subject)
        self.assertIn("warehouse system", first.body)

    def test_origin_label_names_folder_and_uid(self):
        source, _ = build_source()
        messages = source.fetch()
        self.assertEqual(Path(messages[0].path).name, "INBOX-1.eml")

    def test_limit_takes_the_newest_not_the_oldest(self):
        source, server = build_source()
        messages = source.fetch(limit=2)
        self.assertEqual(len(messages), 2)
        fetched_uids = [c[1] for c in server.calls if c[0] == "fetch"]
        self.assertEqual(fetched_uids, [b"2", b"3"])

    def test_empty_mailbox_returns_nothing(self):
        source, _ = build_source(messages={})
        self.assertEqual(source.fetch(), [])


class TestSearchCriteria(unittest.TestCase):
    def test_default_is_all(self):
        source, server = build_source()
        source.fetch()
        search = next(c for c in server.calls if c[0] == "search")
        self.assertEqual(search[1:], ("ALL",))

    def test_unseen_only(self):
        source, server = build_source()
        source.fetch(unseen_only=True)
        search = next(c for c in server.calls if c[0] == "search")
        self.assertIn("UNSEEN", search[1:])

    def test_since_uses_the_imap_date_format(self):
        source, server = build_source()
        source.fetch(since=date(2026, 11, 1))
        search = next(c for c in server.calls if c[0] == "search")
        self.assertEqual(search[1:], ("SINCE", "01-Nov-2026"))

    def test_unseen_and_since_combine(self):
        source, server = build_source()
        source.fetch(unseen_only=True, since=date(2026, 3, 9))
        search = next(c for c in server.calls if c[0] == "search")
        self.assertEqual(search[1:], ("UNSEEN", "SINCE", "09-Mar-2026"))


class TestFailures(unittest.TestCase):
    def test_bad_password_explains_app_passwords(self):
        source, _ = build_source(login_fails=True)
        with self.assertRaises(TriageError) as caught:
            source.fetch()
        message = str(caught.exception)
        self.assertIn("app password", message)
        self.assertIn("TRIAGE_IMAP_PASSWORD", message)

    def test_missing_folder_is_reported_clearly(self):
        source, _ = build_source(select_fails=True)
        with self.assertRaises(TriageError) as caught:
            source.fetch()
        self.assertIn("INBOX", str(caught.exception))

    def test_unreachable_host(self):
        settings = ImapSettings(host="nope.invalid", user="a@b.c", password="x")

        def refuse(host, port, use_ssl):
            raise OSError("connection refused")

        with self.assertRaises(TriageError) as caught:
            ImapSource(settings, connect=refuse).fetch()
        self.assertIn("nope.invalid", str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
