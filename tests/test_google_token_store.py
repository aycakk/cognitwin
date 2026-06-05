"""tests/test_google_token_store.py — single-user OAuth token store.

Pure SQLite; no Google libraries required. Mirrors test_persona_store.py:
monkeypatch _DB_PATH into a TemporaryDirectory before each test.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import src.auth.google_token_store as store


class GoogleTokenStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        store._DB_PATH = Path(self._tmp.name) / "google_oauth.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_by_default(self):
        self.assertIsNone(store.load_tokens())
        self.assertFalse(store.is_connected())

    def test_save_and_load(self):
        store.save_tokens(
            refresh_token="r1", access_token="a1", token_expiry="2026-01-01T00:00:00+00:00",
            scopes="s1 s2", token_uri="uri", client_id="cid", client_secret="sec",
        )
        row = store.load_tokens()
        self.assertIsNotNone(row)
        self.assertEqual(row["refresh_token"], "r1")
        self.assertEqual(row["access_token"], "a1")
        self.assertTrue(store.is_connected())

    def test_refresh_token_preserved_on_reconsent(self):
        store.save_tokens(refresh_token="r1", access_token="a1", token_expiry=None,
                          scopes="s", token_uri="u", client_id="c", client_secret="x")
        # Re-consent often returns NO refresh token; the old one must survive.
        store.save_tokens(refresh_token=None, access_token="a2", token_expiry=None,
                          scopes="s", token_uri="u", client_id="c", client_secret="x")
        row = store.load_tokens()
        self.assertEqual(row["refresh_token"], "r1")
        self.assertEqual(row["access_token"], "a2")

    def test_set_last_sync(self):
        store.save_tokens(refresh_token="r", access_token="a", token_expiry=None,
                          scopes="s", token_uri="u", client_id="c", client_secret="x")
        store.set_last_sync("2026-06-04T10:00:00+00:00")
        self.assertEqual(store.load_tokens()["last_sync"], "2026-06-04T10:00:00+00:00")

    def test_clear(self):
        store.save_tokens(refresh_token="r", access_token="a", token_expiry=None,
                          scopes="s", token_uri="u", client_id="c", client_secret="x")
        self.assertTrue(store.clear_tokens())
        self.assertIsNone(store.load_tokens())
        self.assertFalse(store.clear_tokens())  # idempotent


if __name__ == "__main__":
    unittest.main()
