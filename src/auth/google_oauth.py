"""auth/google_oauth.py — Google OAuth 2.0 flow + credentials provider.

Thin wrapper around google-auth-oauthlib (already in requirements.txt). Owns:
  * config reading (GOOGLE_CLIENT_ID / SECRET / REDIRECT_URI / SCOPES)
  * building the consent-screen URL  (build_auth_url)
  * exchanging the callback code for tokens  (exchange_code)
  * producing refreshed Credentials for API calls  (get_credentials)

Tokens are persisted via google_token_store (single-user). All google.* and
google_auth_oauthlib imports are LAZY so importing this module never requires
the Google libraries to be installed — the rest of the Student Agent keeps
working when Google features are disabled.

Env vars (see .env.example):
    GOOGLE_CLIENT_ID
    GOOGLE_CLIENT_SECRET
    GOOGLE_REDIRECT_URI      default http://localhost:8000/api/student/agent/google/callback
    GOOGLE_OAUTH_SCOPES      space-separated; default gmail.readonly + calendar.events
"""

from __future__ import annotations

import logging
import os
from datetime import timezone
from typing import Optional

from src.auth import google_token_store

logger = logging.getLogger(__name__)

# Browser-facing callback. With docker-compose the portal (nginx, :8080)
# proxies /api/ to the backend, so the callback returns through :8080.
_DEFAULT_REDIRECT = "http://localhost:8080/api/student/agent/google/callback"
_DEFAULT_SCOPES = (
    "https://www.googleapis.com/auth/gmail.readonly "
    "https://www.googleapis.com/auth/calendar.events"
)

_TOKEN_URI = "https://oauth2.googleapis.com/token"


class GoogleAuthError(RuntimeError):
    """Raised when OAuth config is missing or a token operation fails."""


# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────

def get_config() -> dict:
    """Resolve OAuth config: UI-entered settings take precedence over env.

    Lets the app be configured entirely from the portal (no .env editing).
    For each field a non-empty stored value wins; otherwise the env value (or
    built-in default) is used. Read at call time so changes apply immediately.
    """
    stored: dict = {}
    try:
        stored = google_token_store.load_settings() or {}
    except Exception as exc:  # store unavailable → fall back to env
        logger.info("google settings store unavailable, using env (%s)", exc)

    def _pick(stored_key: str, env_key: str, default: str = "") -> str:
        val = (stored.get(stored_key) or "").strip() if stored else ""
        if val:
            return val
        return os.environ.get(env_key, default).strip()

    return {
        "client_id":     _pick("client_id", "GOOGLE_CLIENT_ID"),
        "client_secret": _pick("client_secret", "GOOGLE_CLIENT_SECRET"),
        "redirect_uri":  _pick("redirect_uri", "GOOGLE_REDIRECT_URI", _DEFAULT_REDIRECT),
        "scopes":        _pick("scopes", "GOOGLE_OAUTH_SCOPES", _DEFAULT_SCOPES).split(),
    }


def is_configured() -> bool:
    cfg = get_config()
    return bool(cfg["client_id"] and cfg["client_secret"])


def _require_config() -> dict:
    cfg = get_config()
    if not (cfg["client_id"] and cfg["client_secret"]):
        raise GoogleAuthError(
            "Google OAuth is not configured. Set GOOGLE_CLIENT_ID and "
            "GOOGLE_CLIENT_SECRET in your .env."
        )
    return cfg


def _client_config(cfg: dict) -> dict:
    """Build the google-auth-oauthlib client_config dict from env values."""
    return {
        "web": {
            "client_id":     cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "auth_uri":      "https://accounts.google.com/o/oauth2/auth",
            "token_uri":     _TOKEN_URI,
            "redirect_uris": [cfg["redirect_uri"]],
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Flow
# ─────────────────────────────────────────────────────────────────────────────

def build_auth_url() -> str:
    """Return the Google consent-screen URL.

    Uses access_type=offline + prompt=consent so Google reliably returns a
    refresh_token (needed for unattended background sync later).
    """
    cfg = _require_config()
    from google_auth_oauthlib.flow import Flow  # lazy

    flow = Flow.from_client_config(
        _client_config(cfg), scopes=cfg["scopes"], redirect_uri=cfg["redirect_uri"]
    )
    auth_url, _state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    # PKCE: persist the code_verifier so the callback (a fresh Flow) can replay
    # it during token exchange. Without this Google returns
    # "(invalid_grant) Missing code verifier."
    try:
        verifier = getattr(flow, "code_verifier", None)
        if verifier:
            google_token_store.save_pending_verifier(verifier)
    except Exception as exc:
        logger.info("could not persist PKCE verifier (%s)", exc)
    return auth_url


def exchange_code(code: str) -> dict:
    """Exchange the OAuth callback `code` for tokens and persist them.

    Returns a small summary dict {scopes, has_refresh_token}.
    """
    cfg = _require_config()
    from google_auth_oauthlib.flow import Flow  # lazy

    flow = Flow.from_client_config(
        _client_config(cfg), scopes=cfg["scopes"], redirect_uri=cfg["redirect_uri"]
    )
    # Replay the PKCE code_verifier captured when the auth URL was built.
    try:
        verifier = google_token_store.pop_pending_verifier()
        if verifier:
            flow.code_verifier = verifier
    except Exception as exc:
        logger.info("could not load PKCE verifier (%s)", exc)
    flow.fetch_token(code=code)
    creds = flow.credentials

    expiry_iso = None
    if creds.expiry is not None:
        # google-auth stores naive UTC; normalise to aware ISO-8601.
        expiry_iso = creds.expiry.replace(tzinfo=timezone.utc).isoformat()

    granted = " ".join(creds.scopes or cfg["scopes"])
    google_token_store.save_tokens(
        refresh_token=creds.refresh_token,
        access_token=creds.token,
        token_expiry=expiry_iso,
        scopes=granted,
        token_uri=creds.token_uri or _TOKEN_URI,
        client_id=cfg["client_id"],
        client_secret=cfg["client_secret"],
    )
    return {"scopes": granted.split(), "has_refresh_token": bool(creds.refresh_token)}


def get_credentials():
    """Return refreshed google Credentials for API calls.

    Raises GoogleAuthError if not connected. Refreshes the access token via
    the stored refresh_token when expired and persists the new access token.
    """
    row = google_token_store.load_tokens()
    if not row or not (row.get("refresh_token") or row.get("access_token")):
        raise GoogleAuthError("Google account not connected. Visit the connect endpoint first.")

    from google.oauth2.credentials import Credentials  # lazy
    from google.auth.transport.requests import Request  # lazy

    scopes = (row.get("scopes") or _DEFAULT_SCOPES).split()
    creds = Credentials(
        token=row.get("access_token"),
        refresh_token=row.get("refresh_token"),
        token_uri=row.get("token_uri") or _TOKEN_URI,
        client_id=row.get("client_id"),
        client_secret=row.get("client_secret"),
        scopes=scopes,
    )

    if not creds.valid:
        if creds.refresh_token:
            creds.refresh(Request())
            expiry_iso = None
            if creds.expiry is not None:
                expiry_iso = creds.expiry.replace(tzinfo=timezone.utc).isoformat()
            google_token_store.save_tokens(
                refresh_token=creds.refresh_token,
                access_token=creds.token,
                token_expiry=expiry_iso,
                scopes=" ".join(creds.scopes or scopes),
                token_uri=creds.token_uri or _TOKEN_URI,
                client_id=row.get("client_id"),
                client_secret=row.get("client_secret"),
            )
        else:
            raise GoogleAuthError("Stored credentials expired and no refresh token is available. Reconnect.")
    return creds


def status() -> dict:
    """Connection status for the UI."""
    row = google_token_store.load_tokens()
    return {
        "configured": is_configured(),
        "connected": bool(row and (row.get("refresh_token") or row.get("access_token"))),
        "scopes": (row.get("scopes").split() if row and row.get("scopes") else []),
        "connected_at": row.get("connected_at") if row else None,
        "last_sync": row.get("last_sync") if row else None,
    }
