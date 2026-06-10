"""project_materializer/file_router.py — Route generated files to storage layers.

Pure function: no I/O, no state.

Layer keys
----------
``"frontend"``  — HTML / CSS / JSX / TSX / Vue files
``"backend"``   — Python application files (FastAPI / Flask / Django) or
                  Node.js entry-point files (server.js, app.js, index.js)
``"database"``  — SQL files; Python model/schema files regardless of backend
``""``          — root of the generated project (package.json, README.md,
                  manifest.json, anything not matched above)
"""

from __future__ import annotations

from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
#  Sentinel sets
# ──────────────────────────────────────────────────────────────────────────────

#: Extensions that always route to the frontend layer.
_FRONTEND_EXTENSIONS: frozenset[str] = frozenset(
    {".html", ".htm", ".css", ".jsx", ".tsx", ".vue"}
)

#: Python filenames that always route to the database layer.
_DATABASE_PY_NAMES: frozenset[str] = frozenset({"models.py", "schema.py"})

#: Python backends that own .py application files.
_PYTHON_BACKENDS: frozenset[str] = frozenset({"fastapi", "flask", "django"})

#: Node.js server entry-point filenames.
_NODEJS_ENTRY_NAMES: frozenset[str] = frozenset({"server.js", "app.js", "index.js"})


# ──────────────────────────────────────────────────────────────────────────────
#  Public API
# ──────────────────────────────────────────────────────────────────────────────

def route_file(filename: str, stack: "TechnologyStack") -> str:  # type: ignore[name-defined]  # noqa: F821
    """Return the storage-layer key for *filename* given the active *stack*.

    Parameters
    ----------
    filename:
        The bare filename (or relative path — only the final component is
        evaluated).  Case is normalised to lower-case internally.
    stack:
        An instance of :class:`~src.core.technology_stack.TechnologyStack`.
        Only ``stack.backend`` is consulted; the frontend and database fields
        are not required for routing decisions.

    Returns
    -------
    ``"frontend"`` | ``"backend"`` | ``"database"`` | ``""``
        An empty string means the file belongs at the project root.
    """
    name = Path(filename).name.lower()
    ext  = Path(filename).suffix.lower()

    # ── Frontend: always frontend regardless of stack ─────────────────────────
    if ext in _FRONTEND_EXTENSIONS:
        return "frontend"

    # ── Database: SQL always; specific .py names always ──────────────────────
    if ext == ".sql":
        return "database"
    if name in _DATABASE_PY_NAMES:
        return "database"

    # ── Backend: Python application files (Python-stack backends only) ────────
    if ext == ".py" and stack.backend in _PYTHON_BACKENDS:
        return "backend"

    # ── Backend: Node.js server entry-points ──────────────────────────────────
    if ext == ".js" and stack.backend == "nodejs" and name in _NODEJS_ENTRY_NAMES:
        return "backend"

    # ── Frontend: all other JS / TS files (utility / component files) ─────────
    if ext == ".js":
        return "frontend"

    # ── Root: everything else (package.json, README.md, manifest.json, …) ────
    return ""
