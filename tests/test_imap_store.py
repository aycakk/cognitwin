"""tests/test_imap_store.py — single-account IMAP credential store (pure SQLite)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import src.auth.imap_store as store


class ImapStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        store._DB_PATH = Path(self._tmp.name) / "imap_account.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_by_default(self):
        self.assertIsNone(store.load_account())
        self.assertFalse(store.is_configured())
        self.assertFalse(store.status()["configured"])

    def test_save_and_load_defaults_host(self):
        store.save_account(email="a@stu.iku.edu.tr", password="secret")
        row = store.load_account()
        self.assertEqual(row["email"], "a@stu.iku.edu.tr")
        self.assertEqual(row["host"], store.DEFAULT_HOST)
        self.assertEqual(row["port"], store.DEFAULT_PORT)
        self.assertTrue(store.is_configured())

    def test_status_hides_password(self):
        store.save_account(email="a@x.edu", password="secret", host="mail.x.edu", port=993)
        st = store.status()
        self.assertNotIn("password", st)
        self.assertEqual(st["email"], "a@x.edu")
        self.assertEqual(st["host"], "mail.x.edu")

    def test_last_sync_and_clear(self):
        store.save_account(email="a@x.edu", password="p")
        store.set_last_sync("2026-06-04T10:00:00+00:00")
        self.assertEqual(store.load_account()["last_sync"], "2026-06-04T10:00:00+00:00")
        self.assertTrue(store.clear_account())
        self.assertIsNone(store.load_account())


if __name__ == "__main__":
    unittest.main()
