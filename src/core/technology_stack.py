"""core/technology_stack.py — TechnologyStack dataclass and helpers.

Single fact-source for all valid technology stack option values used across
the CogniTwin system.  Every module that needs to validate, persist, render,
or inject stack information imports from here.

Design decisions
----------------
* Plain dataclass (not Pydantic) consistent with core/schemas.py.
* from_dict() silently coerces unknown values to defaults so that old project
  records (pre-Phase 1A) that carry no technology_stack field continue to work
  without a migration script.
* validate() is a separate method so callers can surface errors to the UI
  without raising exceptions in the middle of a sprint run.
* to_context_block() produces the canonical === TECHNOLOGY STACK === block
  injected into sprint state and LLM prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
#  Option catalogues
#  key   → internal identifier stored in JSON / sent over the API
#  value → human-readable label shown in the UI and in LLM context blocks
# ─────────────────────────────────────────────────────────────────────────────

FRONTEND_OPTIONS: dict[str, str] = {
    "html_css_js": "HTML + CSS + JavaScript",
    "react":       "React",
    "vue":         "Vue.js",
    "angular":     "Angular",
    "svelte":      "Svelte",
}

BACKEND_OPTIONS: dict[str, str] = {
    "fastapi": "FastAPI (Python)",
    "flask":   "Flask (Python)",
    "django":  "Django (Python)",
    "nodejs":  "Node.js + Express",
    "spring":  "Spring Boot (Java)",
}

DATABASE_OPTIONS: dict[str, str] = {
    "sqlite":     "SQLite",
    "postgresql": "PostgreSQL",
    "mysql":      "MySQL",
    "mongodb":    "MongoDB",
    "redis":      "Redis",
}

_DEFAULTS: dict[str, str] = {
    "frontend": "html_css_js",
    "backend":  "fastapi",
    "database": "sqlite",
}


# ─────────────────────────────────────────────────────────────────────────────
#  Dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TechnologyStack:
    """Represents the technology choices for a project.

    Attributes
    ----------
    frontend : str
        Key from FRONTEND_OPTIONS.  Defaults to "html_css_js".
    backend : str
        Key from BACKEND_OPTIONS.  Defaults to "fastapi".
    database : str
        Key from DATABASE_OPTIONS.  Defaults to "sqlite".
    """

    frontend: str = field(default="html_css_js")
    backend:  str = field(default="fastapi")
    database: str = field(default="sqlite")

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TechnologyStack":
        """Build a TechnologyStack from a plain dict.

        Unknown or missing values fall back to defaults so that legacy
        project records without technology_stack data remain valid.
        """
        def _coerce(key: str, options: dict[str, str]) -> str:
            val = (data.get(key) or "").strip().lower()
            return val if val in options else _DEFAULTS[key]

        return cls(
            frontend=_coerce("frontend", FRONTEND_OPTIONS),
            backend =_coerce("backend",  BACKEND_OPTIONS),
            database=_coerce("database", DATABASE_OPTIONS),
        )

    def to_dict(self) -> dict[str, str]:
        """Serialize to a plain dict for JSON persistence."""
        return {
            "frontend": self.frontend,
            "backend":  self.backend,
            "database": self.database,
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> list[str]:
        """Return a list of validation error strings.  Empty list = valid."""
        errors: list[str] = []
        if self.frontend not in FRONTEND_OPTIONS:
            errors.append(
                f"Unknown frontend '{self.frontend}'. "
                f"Valid values: {', '.join(FRONTEND_OPTIONS)}"
            )
        if self.backend not in BACKEND_OPTIONS:
            errors.append(
                f"Unknown backend '{self.backend}'. "
                f"Valid values: {', '.join(BACKEND_OPTIONS)}"
            )
        if self.database not in DATABASE_OPTIONS:
            errors.append(
                f"Unknown database '{self.database}'. "
                f"Valid values: {', '.join(DATABASE_OPTIONS)}"
            )
        return errors

    # ------------------------------------------------------------------
    # Label helpers
    # ------------------------------------------------------------------

    @property
    def frontend_label(self) -> str:
        return FRONTEND_OPTIONS.get(self.frontend, self.frontend)

    @property
    def backend_label(self) -> str:
        return BACKEND_OPTIONS.get(self.backend, self.backend)

    @property
    def database_label(self) -> str:
        return DATABASE_OPTIONS.get(self.database, self.database)

    # ------------------------------------------------------------------
    # Context block formatters
    # ------------------------------------------------------------------

    def to_context_block(self) -> str:
        """Produce the canonical context block injected into sprint state
        and LLM system prompts.

        Format::

            === TECHNOLOGY STACK ===
            Frontend:  HTML + CSS + JavaScript
            Backend:   FastAPI (Python)
            Database:  SQLite
            === END TECHNOLOGY STACK ===
        """
        lines = [
            "=== TECHNOLOGY STACK ===",
            f"Frontend:  {self.frontend_label}",
            f"Backend:   {self.backend_label}",
            f"Database:  {self.database_label}",
            "=== END TECHNOLOGY STACK ===",
        ]
        return "\n".join(lines)

    def to_system_prompt_rule(self) -> str:
        """Return a one-line constraint suitable for injection into an LLM
        system prompt rule list (replaces the old hardcoded rule 8).

        Example output::

            Sadece şu teknoloji yığınını kullan: Frontend=HTML + CSS + JavaScript,
            Backend=FastAPI (Python), Database=SQLite.
            Yığın dışındaki teknolojilere referans verme.
        """
        return (
            f"Sadece şu teknoloji yığınını kullan: "
            f"Frontend={self.frontend_label}, "
            f"Backend={self.backend_label}, "
            f"Database={self.database_label}. "
            f"Yığın dışındaki teknolojilere referans verme."
        )

    def to_workflow_assumption_rule(self) -> str:
        """Return a one-line assumption rule for the workflow developer path
        (replaces the old hardcoded rule 6).

        Example output::

            Teknoloji yığını: Backend=FastAPI (Python), Database=SQLite.
            Bu yığına göre kod üret.
        """
        return (
            f"Teknoloji yığını: "
            f"Backend={self.backend_label}, "
            f"Database={self.database_label}. "
            f"Bu yığına göre kod üret."
        )

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"TechnologyStack("
            f"frontend={self.frontend!r}, "
            f"backend={self.backend!r}, "
            f"database={self.database!r})"
        )
