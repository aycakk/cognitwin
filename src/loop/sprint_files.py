"""loop/sprint_files.py — extract and persist developer-generated code files.

Parses markdown code blocks from developer LLM responses and writes them
to runtime/sprint_runs/{sprint_id}/generated_files/.

Security: all writes are validated to stay within the sprint's generated_files
directory (no path traversal).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_PROJECT_ROOT  = Path(__file__).resolve().parents[2]
_RUNTIME_BASE  = _PROJECT_ROOT / "runtime" / "sprint_runs"
_PROJECTS_BASE = _PROJECT_ROOT / "generated_projects"

# Map common language tags → default filenames when no explicit name is given
_LANG_TO_FILENAME: dict[str, str] = {
    "html":       "index.html",
    "css":        "style.css",
    "javascript": "main.js",
    "js":         "main.js",
    "typescript": "main.ts",
    "ts":         "main.ts",
    "python":     "main.py",
    "py":         "main.py",
    "markdown":   "README.md",
    "md":         "README.md",
    "json":       "data.json",
    "bash":       "run.sh",
    "sh":         "run.sh",
    "sql":        "schema.sql",
}

# Regex: ```optional-filename.ext  OR  ```lang
_FENCE_RE = re.compile(
    r"```[ \t]*([^\n`]*)\n(.*?)```",
    re.DOTALL,
)


def extract_code_blocks(text: str) -> list[dict]:
    """Parse markdown fenced code blocks from developer response text.

    Returns a list of dicts: {"filename": str, "lang": str, "content": str}
    Skips empty blocks.
    """
    blocks: list[dict] = []
    seen_filenames: dict[str, int] = {}

    for m in _FENCE_RE.finditer(text):
        hint    = m.group(1).strip()   # e.g. "html", "index.html", "python"
        content = m.group(2)

        if not content.strip():
            continue

        # Determine filename and language.
        # Supported fence hint formats (most specific first):
        #   ```python:models.py   → lang="python", filename="models.py"  (lang:filename)
        #   ```models.py          → lang="py",     filename="models.py"  (filename only)
        #   ```python             → lang="python", filename="main.py"    (lang only → default)
        if ":" in hint:
            # lang:filename format — split on first colon
            lang_part, _, name_part = hint.partition(":")
            lang_part = lang_part.strip().lower()
            name_part = name_part.strip()
            if name_part and "." in name_part and "/" not in name_part:
                # Valid lang:filename.ext — use both parts
                lang     = lang_part
                filename = name_part
            elif lang_part and not name_part:
                # Colon at end with no filename — treat as lang-only
                lang     = lang_part
                filename = _LANG_TO_FILENAME.get(lang, f"output.{lang or 'txt'}")
            else:
                # Fallback: treat whole hint as lang
                lang     = hint.lower()
                filename = _LANG_TO_FILENAME.get(lang, f"output.{lang or 'txt'}")
        elif "." in hint and "/" not in hint and not hint.startswith("#"):
            # Plain filename with extension (no language prefix)
            filename = hint
            lang     = hint.rsplit(".", 1)[-1].lower()
        else:
            # Language name only → look up default filename
            lang     = hint.lower()
            filename = _LANG_TO_FILENAME.get(lang, f"output.{lang or 'txt'}")

        # Deduplicate filenames within this response
        base = filename
        n = seen_filenames.get(base, 0)
        if n > 0:
            stem, _, ext = base.rpartition(".")
            filename = f"{stem}_{n}.{ext}" if ext else f"{base}_{n}"
        seen_filenames[base] = n + 1

        blocks.append({"filename": filename, "lang": lang, "content": content})

    return blocks


def _safe_path(base: Path, filename: str) -> Optional[Path]:
    """Resolve a filename within base, rejecting any path traversal."""
    # Strip leading slashes/dots to prevent traversal
    clean = Path(filename).name
    if not clean or clean.startswith("."):
        return None
    candidate = (base / clean).resolve()
    try:
        candidate.relative_to(base.resolve())
        return candidate
    except ValueError:
        logger.warning("sprint_files: path traversal rejected: %s", filename)
        return None


def write_developer_files(
    sprint_id: str,
    task_id: str,
    response_text: str,
) -> list[str]:
    """Extract code blocks from response_text and write to generated_files dir.

    Returns list of relative filenames written (e.g. ["index.html", "style.css"]).
    Returns empty list when no code blocks are found.
    """
    blocks = extract_code_blocks(response_text)
    if not blocks:
        logger.debug(
            "sprint_files: no code blocks found for sprint=%s task=%s",
            sprint_id, task_id,
        )
        return []

    # Validate sprint_id contains no path separators
    if "/" in sprint_id or "\\" in sprint_id or ".." in sprint_id:
        logger.error("sprint_files: invalid sprint_id rejected: %s", sprint_id)
        return []

    out_dir = _RUNTIME_BASE / sprint_id / "generated_files"
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for block in blocks:
        dest = _safe_path(out_dir, block["filename"])
        if dest is None:
            continue
        try:
            dest.write_text(block["content"], encoding="utf-8")
            written.append(block["filename"])
            logger.info(
                "sprint_files: wrote %s (sprint=%s task=%s)",
                block["filename"], sprint_id, task_id,
            )
        except OSError as exc:
            logger.error("sprint_files: write failed %s: %s", dest, exc)

    return written


def write_fallback_artefact(
    sprint_id: str,
    goal: str,
    accepted_stories: list[dict],
) -> list[str]:
    """When the developer never produced parsable code blocks, synthesise a
    minimal index.html + manifest.json from the goal and accepted stories so
    the cockpit's Live Preview / Code panes always have something concrete
    to show.

    Returns the list of filenames written (relative to generated_files/).
    """
    if "/" in sprint_id or "\\" in sprint_id or ".." in sprint_id:
        return []

    out_dir = _RUNTIME_BASE / sprint_id / "generated_files"
    out_dir.mkdir(parents=True, exist_ok=True)

    # If files already exist, do not overwrite them.
    existing = [p.name for p in out_dir.iterdir() if p.is_file()]
    if existing:
        return []

    def _esc(s: str) -> str:
        return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    items = "\n    ".join(
        f"<li><strong>{_esc(s.get('title', 'Story'))}</strong>"
        f"<div style='color:#94a3b8;font-size:13px;margin-top:4px'>"
        f"{_esc(s.get('description', '') or '')}</div></li>"
        for s in (accepted_stories or [])
    ) or "<li><em>No accepted stories yet.</em></li>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{_esc(goal)[:80]}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background:#0f1117; color:#e2e8f0;
            max-width:760px; margin:40px auto; padding:0 24px; line-height:1.6; }}
    h1   {{ color:#d4ff3a; font-size:22px; margin-bottom:8px; }}
    .sub {{ color:#64748b; font-size:13px; text-transform:uppercase;
            letter-spacing:.12em; margin-bottom:24px; }}
    ul   {{ list-style:none; padding:0; }}
    li   {{ background:#1e2130; border:1px solid #2d3148; border-radius:8px;
            padding:14px 16px; margin-bottom:10px; }}
  </style>
</head>
<body>
  <h1>{_esc(goal)}</h1>
  <div class="sub">Sprint deliverable · auto-generated outline</div>
  <ul>
    {items}
  </ul>
</body>
</html>
"""
    manifest = {
        "sprint_id": sprint_id,
        "goal": goal,
        "accepted_stories": [
            {"title": s.get("title", ""), "story_id": s.get("story_id", "")}
            for s in (accepted_stories or [])
        ],
        "note": "Fallback artefact generated because developer output contained no parsable code blocks.",
    }

    written: list[str] = []
    try:
        (out_dir / "index.html").write_text(html, encoding="utf-8")
        written.append("index.html")
    except OSError as exc:
        logger.error("sprint_files: fallback index.html write failed: %s", exc)

    try:
        import json as _json  # noqa: PLC0415
        (out_dir / "manifest.json").write_text(
            _json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written.append("manifest.json")
    except OSError as exc:
        logger.error("sprint_files: fallback manifest.json write failed: %s", exc)

    return written


def list_generated_files(sprint_id: str) -> list[dict]:
    """Return metadata + content for all files in the sprint's generated_files dir.

    Returns list of dicts: {path, name, kind, content}
    """
    if "/" in sprint_id or "\\" in sprint_id or ".." in sprint_id:
        return []

    out_dir = _RUNTIME_BASE / sprint_id / "generated_files"
    if not out_dir.exists():
        return []

    _KIND_MAP = {
        ".html": "html",
        ".htm":  "html",
        ".css":  "css",
        ".js":   "javascript",
        ".ts":   "typescript",
        ".py":   "python",
        ".md":   "markdown",
        ".json": "json",
        ".sh":   "bash",
        ".sql":  "sql",
    }

    files: list[dict] = []
    for f in sorted(out_dir.iterdir()):
        if not f.is_file():
            continue
        # Only read files directly inside generated_files (no subdirs for now)
        try:
            f.relative_to(out_dir)
        except ValueError:
            continue
        try:
            content = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            content = ""
        kind = _KIND_MAP.get(f.suffix.lower(), "other")
        files.append({
            "path":    f"generated_files/{f.name}",
            "name":    f.name,
            "kind":    kind,
            "content": content,
        })
    return files


def get_preview_content(sprint_id: str) -> Optional[str]:
    """Return the best previewable HTML content for the sprint.

    Priority:
      1. index.html
      2. any other .html file
      3. simple HTML wrapper around the primary non-HTML file
      4. None when generated_files dir is empty
    """
    if "/" in sprint_id or "\\" in sprint_id or ".." in sprint_id:
        return None

    out_dir = _RUNTIME_BASE / sprint_id / "generated_files"
    if not out_dir.exists():
        return None

    files = list_generated_files(sprint_id)
    if not files:
        return None

    # Priority 1: index.html
    for f in files:
        if f["name"].lower() == "index.html":
            return f["content"]

    # Priority 2: any .html
    for f in files:
        if f["kind"] == "html":
            return f["content"]

    # Priority 3: simple wrapper
    primary = files[0]
    file_list_html = "\n".join(
        f'<li><code>{f["name"]}</code></li>' for f in files
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <style>
    body {{ font-family: monospace; background: #0f1117; color: #e2e8f0; padding: 24px; }}
    h1 {{ color: #d4ff3a; font-size: 16px; text-transform: uppercase; letter-spacing: 0.1em; }}
    ul {{ margin: 12px 0; padding-left: 20px; color: #94a3b8; }}
    pre {{ background: #1e2130; border: 1px solid #2d3148; padding: 16px;
           border-radius: 6px; overflow: auto; font-size: 13px; line-height: 1.5; }}
  </style>
</head>
<body>
  <h1>Generated Files</h1>
  <ul>{file_list_html}</ul>
  <h1>{primary["name"]}</h1>
  <pre>{primary["content"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")}</pre>
</body>
</html>"""


# =============================================================================
#  Persistent Project Workspace
#
#  Directory layout (human-readable project name as folder):
#
#    generated_projects/
#    └── task_manager/              ← slugified project title, NOT the internal ID
#        ├── project.json           ← metadata: title, project_id, goal, sprints, files
#        ├── workspace/             ← accumulated live files (each sprint adds/overwrites)
#        │   ├── main.py
#        │   ├── models.py
#        │   └── README.md
#        ├── sprints/               ← per-sprint changelogs
#        │   ├── sprint-001-summary.md
#        │   └── sprint-002-summary.md
#        └── ontology_trace/        ← which ontology concepts shaped each sprint
#            ├── sprint_001.json
#            └── sprint_002.json
# =============================================================================

def _slugify(title: str) -> str:
    """Convert a project title to a safe directory name.

    'Task Manager App'  → 'task_manager_app'
    'E-Commerce Demo!'  → 'e_commerce_demo'
    'notes a webapp'    → 'notes_a_webapp'
    """
    import unicodedata as _ud
    # Normalise unicode → ASCII, lowercase, replace non-alnum with _
    text = _ud.normalize("NFKD", title).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return text or "project"


def _resolve_project_dir(project_id: str, title: str) -> Path:
    """Return the project directory under generated_projects/.

    Naming priority:
      1. If a directory named after the slug already exists → use it.
      2. Otherwise create a new slug-named directory.
    The internal project_id is stored inside project.json, not in the path.
    """
    slug     = _slugify(title) if title else project_id
    proj_dir = _PROJECTS_BASE / slug

    # If a different folder already claims this project_id, find it
    if not proj_dir.exists():
        for existing in _PROJECTS_BASE.iterdir():
            if not existing.is_dir():
                continue
            pj = existing / "project.json"
            if pj.exists():
                try:
                    import json as _j
                    meta = _j.loads(pj.read_text(encoding="utf-8"))
                    if meta.get("project_id") == project_id:
                        return existing          # found the existing folder
                except Exception:
                    pass

    return proj_dir


def persist_to_workspace(
    project_id: str,
    sprint_id:  str,
    written_files: list[str],
    project_meta:  dict | None = None,
    ontology_events: list[dict] | None = None,
) -> dict:
    """Copy sprint generated_files/ into the persistent workspace/ of the project.

    The workspace folder is named after the project title (human-readable slug),
    not the internal project_id.

    Parameters
    ----------
    project_id      : internal CogniTwin project ID ("proj-20260605-adcb9b")
    sprint_id       : sprint that produced the files
    written_files   : list of filenames from write_developer_files()
    project_meta    : dict with title, project_goal, tech_stack, owner_user_name
    ontology_events : list of event dicts whose type=="ontology" — written to
                      ontology_trace/sprint_NNN.json

    Returns {"workspace_dir", "project_dir", "copied", "project_json_updated"}
    """
    import json     as _json
    import shutil   as _shutil
    import datetime as _dt

    if not project_id or ".." in project_id:
        logger.warning("persist_to_workspace: invalid project_id: %r", project_id)
        return {"workspace_dir": None, "project_dir": None,
                "copied": [], "project_json_updated": False}

    if not written_files:
        return {"workspace_dir": None, "project_dir": None,
                "copied": [], "project_json_updated": False}

    title    = (project_meta or {}).get("title", "") or project_id
    proj_dir = _resolve_project_dir(project_id, title)
    ws_dir   = proj_dir / "workspace"
    sp_dir   = proj_dir / "sprints"
    ot_dir   = proj_dir / "ontology_trace"
    src_dir  = _RUNTIME_BASE / sprint_id / "generated_files"

    for d in (ws_dir, sp_dir, ot_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ── 1. Copy files into workspace/ ────────────────────────────────────────
    copied: list[str] = []
    for fname in written_files:
        src = src_dir / fname
        dst = ws_dir  / fname
        if src.exists():
            action = "modified" if dst.exists() else "created"
            try:
                _shutil.copy2(str(src), str(dst))
                copied.append(fname)
                logger.info(
                    "persist_to_workspace: %s [%s] → %s/workspace/ (project=%s slug=%s)",
                    fname, action, proj_dir.name, project_id, proj_dir.name,
                )
            except OSError as exc:
                logger.error("persist_to_workspace: copy failed %s: %s", fname, exc)

    # ── 2. Sprint summary (sprints/sprint-NNN-summary.md) ────────────────────
    sprint_number = len(list(sp_dir.glob("sprint-*-summary.md"))) + 1
    summary_path  = sp_dir / f"sprint-{sprint_number:03d}-summary.md"
    now_str       = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Sprint {sprint_number}",
        f"",
        f"**Sprint ID:** `{sprint_id}`",
        f"**Date:** {now_str}",
        f"**Files written:** {len(copied)}",
        f"",
        "## Changes",
        "",
    ]
    for fname in copied:
        action = "modified" if (ws_dir / fname).exists() else "created"
        lines.append(f"- `{fname}` — {action}")
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    # ── 3. Ontology trace (ontology_trace/sprint_NNN.json) ───────────────────
    onto_events = [e for e in (ontology_events or []) if e.get("type") == "ontology"]
    onto_path   = ot_dir / f"sprint_{sprint_number:03d}.json"
    onto_record = {
        "sprint_id":     sprint_id,
        "sprint_number": sprint_number,
        "date":          _dt.datetime.now().isoformat(timespec="seconds"),
        "ontology_calls": [
            {
                "agent":   e.get("agent", "system"),
                "message": e.get("message", "").replace("[ONTO] ", ""),
            }
            for e in onto_events
        ],
    }
    try:
        onto_path.write_text(
            _json.dumps(onto_record, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.error("persist_to_workspace: ontology_trace write failed: %s", exc)

    # ── 4. Update / create project.json ──────────────────────────────────────
    json_path    = proj_dir / "project.json"
    json_updated = False
    try:
        meta = _json.loads(json_path.read_text(encoding="utf-8")) \
               if json_path.exists() else {}

        meta.setdefault("project_id",   project_id)
        meta.setdefault("title",        title)
        meta.setdefault("project_goal", (project_meta or {}).get("project_goal", ""))
        meta.setdefault("tech_stack",   (project_meta or {}).get("tech_stack", "Python 3.11"))
        meta.setdefault("owner",        (project_meta or {}).get("owner_user_name", ""))
        meta.setdefault("sprints",      [])
        meta.setdefault("files",        [])
        meta.setdefault("created_at",   _dt.datetime.now().isoformat(timespec="seconds"))

        if sprint_id not in meta["sprints"]:
            meta["sprints"].append(sprint_id)
        meta["sprint_count"]  = len(meta["sprints"])
        meta["last_sprint_id"] = sprint_id
        meta["files"]         = sorted(set(meta["files"]) | set(copied))
        meta["updated_at"]    = _dt.datetime.now().isoformat(timespec="seconds")

        json_path.write_text(
            _json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        json_updated = True
    except Exception as exc:
        logger.error("persist_to_workspace: project.json update failed: %s", exc)

    return {
        "workspace_dir":        str(ws_dir),
        "project_dir":          str(proj_dir),
        "copied":               copied,
        "project_json_updated": json_updated,
    }


def build_workspace_context(project_id: str, title: str = "", max_chars: int = 4000) -> str:
    """Read the project workspace and return a CODEBASE CONTEXT block for the LLM.

    Phase 2: injected into developer prompts so Sprint N sees Sprint 1..N-1 files.
    Returns "" when workspace doesn't exist (first sprint — Phase 1 behaviour, no change).
    """
    proj_dir  = _resolve_project_dir(project_id, title)
    workspace = proj_dir / "workspace"

    if not workspace.exists():
        return ""

    files = sorted(f for f in workspace.iterdir() if f.is_file())
    if not files:
        return ""

    lines: list[str] = [f"=== WORKSPACE CODEBASE CONTEXT ({proj_dir.name}) ==="]
    total = 0

    for f in files:
        try:
            content = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        snippet = content[:600]
        entry   = f"\n--- {f.name} ---\n{snippet}" + ("\n...(truncated)" if len(content) > 600 else "")
        if total + len(entry) > max_chars:
            remaining = len(files) - files.index(f)
            lines.append(f"\n({remaining} more file(s) omitted — context limit)")
            break
        lines.append(entry)
        total += len(entry)

    lines.append("\n=== END WORKSPACE CODEBASE CONTEXT ===")
    return "\n".join(lines)
