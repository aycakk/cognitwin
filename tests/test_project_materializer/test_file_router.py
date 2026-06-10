"""
tests/test_project_materializer/test_file_router.py
====================================================
Wave 3 tests for file_router.route_file().

All tests are pure (no I/O, no state).  A TechnologyStack instance is built
for each test that needs stack context.

Test groups
-----------
  TestFrontendRouting      — html/css/jsx/tsx/vue always go to frontend
  TestDatabaseRouting      — sql always; models.py / schema.py always
  TestBackendPythonRouting — .py files routed by backend value
  TestBackendNodejsRouting — server.js / app.js / index.js with nodejs backend
  TestJsFrontendFallback   — non-entry .js files always go to frontend
  TestRootRouting          — package.json, README.md, manifest.json, unknowns
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.project_materializer.file_router import route_file            # noqa: E402
from src.core.technology_stack import TechnologyStack                  # noqa: E402


def _stack(backend: str = "fastapi", frontend: str = "html_css_js", database: str = "sqlite") -> TechnologyStack:
    return TechnologyStack(frontend=frontend, backend=backend, database=database)


# ─────────────────────────────────────────────────────────────────────────────
#  Frontend routing
# ─────────────────────────────────────────────────────────────────────────────

class TestFrontendRouting:

    def test_html_always_frontend(self):
        assert route_file("index.html", _stack()) == "frontend"

    def test_htm_always_frontend(self):
        assert route_file("page.htm", _stack()) == "frontend"

    def test_css_always_frontend(self):
        assert route_file("style.css", _stack()) == "frontend"

    def test_jsx_always_frontend(self):
        assert route_file("App.jsx", _stack()) == "frontend"

    def test_tsx_always_frontend(self):
        assert route_file("App.tsx", _stack(backend="nodejs")) == "frontend"

    def test_vue_always_frontend(self):
        assert route_file("App.vue", _stack()) == "frontend"

    def test_html_is_frontend_for_nodejs_stack(self):
        """Frontend extensions go to frontend even with Node.js backend."""
        assert route_file("index.html", _stack(backend="nodejs")) == "frontend"


# ─────────────────────────────────────────────────────────────────────────────
#  Database routing
# ─────────────────────────────────────────────────────────────────────────────

class TestDatabaseRouting:

    def test_sql_always_database(self):
        assert route_file("schema.sql", _stack()) == "database"

    def test_sql_database_for_nodejs_stack(self):
        assert route_file("init.sql", _stack(backend="nodejs")) == "database"

    def test_models_py_always_database(self):
        """models.py routes to database regardless of backend."""
        for backend in ("fastapi", "flask", "django", "nodejs", "spring"):
            assert route_file("models.py", _stack(backend=backend)) == "database", backend

    def test_schema_py_always_database(self):
        """schema.py routes to database regardless of backend."""
        for backend in ("fastapi", "flask", "django", "nodejs", "spring"):
            assert route_file("schema.py", _stack(backend=backend)) == "database", backend


# ─────────────────────────────────────────────────────────────────────────────
#  Backend: Python application files
# ─────────────────────────────────────────────────────────────────────────────

class TestBackendPythonRouting:

    def test_py_fastapi_backend(self):
        assert route_file("main.py", _stack(backend="fastapi")) == "backend"

    def test_py_flask_backend(self):
        assert route_file("main.py", _stack(backend="flask")) == "backend"

    def test_py_django_backend(self):
        assert route_file("app.py", _stack(backend="django")) == "backend"

    def test_py_nodejs_backend_goes_to_root(self):
        """A .py file with a Node.js backend is not a backend file — goes to root."""
        assert route_file("helper.py", _stack(backend="nodejs")) == ""

    def test_py_spring_backend_goes_to_root(self):
        assert route_file("helper.py", _stack(backend="spring")) == ""


# ─────────────────────────────────────────────────────────────────────────────
#  Backend: Node.js entry-points
# ─────────────────────────────────────────────────────────────────────────────

class TestBackendNodejsRouting:

    def test_server_js_nodejs_backend(self):
        assert route_file("server.js", _stack(backend="nodejs")) == "backend"

    def test_app_js_nodejs_backend(self):
        assert route_file("app.js", _stack(backend="nodejs")) == "backend"

    def test_index_js_nodejs_backend(self):
        assert route_file("index.js", _stack(backend="nodejs")) == "backend"

    def test_js_nodejs_other_goes_to_frontend(self):
        """Non-entry JS files with Node.js backend route to frontend."""
        assert route_file("utils.js", _stack(backend="nodejs")) == "frontend"


# ─────────────────────────────────────────────────────────────────────────────
#  JS frontend fallback
# ─────────────────────────────────────────────────────────────────────────────

class TestJsFrontendFallback:

    def test_js_fastapi_stack_frontend(self):
        """Any .js file with a Python backend goes to frontend."""
        assert route_file("main.js", _stack(backend="fastapi")) == "frontend"

    def test_js_flask_stack_frontend(self):
        assert route_file("utils.js", _stack(backend="flask")) == "frontend"


# ─────────────────────────────────────────────────────────────────────────────
#  Root routing
# ─────────────────────────────────────────────────────────────────────────────

class TestRootRouting:

    def test_package_json_root(self):
        assert route_file("package.json", _stack()) == ""

    def test_readme_root(self):
        assert route_file("README.md", _stack()) == ""

    def test_manifest_json_root(self):
        assert route_file("manifest.json", _stack()) == ""

    def test_unknown_extension_root(self):
        assert route_file("config.xyz", _stack()) == ""

    def test_java_file_root(self):
        """Java files have no routing rule — go to root."""
        assert route_file("Main.java", _stack(backend="spring")) == ""
