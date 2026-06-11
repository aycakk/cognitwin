# Bug Fix Report — Job Packages "X-Recruiter-ID header is required"

## Root cause

The Job Packages frontend (`infra/portal/hr_agent.html`) builds request headers
with `_apiH()`, which is **structurally identical** to `_authFetchHeaders()`
(used by the working ATS / Persona / Twin Fidelity / CV-upload requests):

```js
// _apiH() — used by Job Package requests
function _apiH() {
  const h = { 'Content-Type': 'application/json' };
  if (_authToken) h['Authorization'] = 'Bearer ' + _authToken;
  else h['X-Recruiter-ID'] = RECRUITER_ID;
  return h;
}

// _authFetchHeaders() — used by ATS/Persona/Fidelity (known working)
function _authFetchHeaders() {
  const h = {};
  if (_authToken) h['Authorization'] = 'Bearer ' + _authToken;
  else h['X-Recruiter-ID'] = RECRUITER_ID;
  return h;
}
```

Both helpers send **either** `Authorization: Bearer <token>` (when the
recruiter is logged in) **or** `X-Recruiter-ID` (demo mode, no token) — never
both. This is the existing, correct HR Workspace authentication contract, and
the frontend was already using it correctly for Job Package requests.

The actual bug was on the **backend** (`src/services/api/hr_router.py`).
Three Job Package endpoints did not call the shared `_resolve_auth(authorization,
x_recruiter_id)` helper that every other HR endpoint (including the working
`GET /ats/candidates`, `GET /job-packages/overview`, `GET
/job-packages/{id}/board`) uses. Instead they called the stricter
`_require_recruiter_id(x_recruiter_id)`, which:

- Ignores the `Authorization` header entirely.
- Raises `HTTPException(400, "X-Recruiter-ID header is required.")` whenever
  `X-Recruiter-ID` is absent — even when a valid `Authorization: Bearer
  <token>` is present.

So whenever a recruiter is logged in (has `_authToken`), `_apiH()` correctly
omits `X-Recruiter-ID` (matching `_authFetchHeaders()`'s behavior for the
working ATS calls) — but these three endpoints rejected the request anyway.

## Affected endpoints (backend) — fixed

| Endpoint | Frontend caller(s) | Before | After |
|---|---|---|---|
| `GET /api/hr/job-packages` | `_step1_pkg()`, line ~4604 (job-package picker) | `recruiter_id = _require_recruiter_id(x_recruiter_id)` | `recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)` |
| `GET /api/hr/job-packages/{package_id}` | (single-package lookup) | `recruiter_id = _require_recruiter_id(x_recruiter_id)` | `recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)` |
| `POST /api/hr/job-packages` | `_createPkg()` | `recruiter_id = _require_recruiter_id(x_recruiter_id)` | `recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)` |

All three now also declare `authorization: Optional[str] = Header(default=None)`,
matching the signature of `list_ats_candidates`, `job_packages_overview`,
`job_package_board`, `assign_candidate_job`, and the interview-package
endpoints — which were already correct.

## Frontend changes

**None required.** `_apiH()` already builds headers identically to
`_authFetchHeaders()` (plus `Content-Type: application/json`, needed for the
POST/PATCH bodies). All Job Package call sites
(`_renderJobsGrid`, `_renderJobsBoard`, `_step1_pkg`, `_persistJobAssignment`,
`_createPkg`, `_generateInterviewPackage`) already use `_apiH()` correctly —
no hardcoded recruiter IDs, no new helpers introduced.

## Recruiter Intelligence overlay — audited, no changes needed

`fetchAndRenderPersona`, `recomputeRecruiterPersona`, `fetchAndRenderFidelity`,
`recomputeTwinFidelity` all use `_authFetchHeaders()` against:
- `GET /recruiter-persona/me`
- `POST /recruiter-persona/recompute`
- `GET /recruiter-persona/fidelity`
- `POST /recruiter-persona/fidelity/recompute`

All four backend endpoints already call `_resolve_auth(authorization,
x_recruiter_id)` (lines 1661, 1675, 1693, 1708 of `hr_router.py`) — same
pattern as `list_ats_candidates`. No bug found here.

## Before / after request examples

**Logged-in recruiter (`_authToken` set), opening İş Paketleri → Step 1
(İş Paketi picker):**

Request (unchanged, frontend already correct):
```
GET /api/hr/job-packages
Authorization: Bearer <jwt>
Content-Type: application/json
```

- **Before:** `_require_recruiter_id(None)` → `400 {"detail": "X-Recruiter-ID header is required."}`
- **After:** `_resolve_auth("Bearer <jwt>", None)` decodes the JWT →
  `recruiter_id = <jwt sub>` → `200 {"packages": [...]}`

**Demo mode (no `_authToken`):**
```
GET /api/hr/job-packages
X-Recruiter-ID: demo-recruiter
Content-Type: application/json
```
Unaffected — `_resolve_auth` falls back to `x_recruiter_id` exactly as
`_require_recruiter_id` did, so behavior for demo mode is unchanged.

## Out-of-scope observation (not changed)

`POST /api/hr/upload-cv` (line ~693 of `hr_router.py`) also uses the strict
`_require_recruiter_id(x_recruiter_id)` and would exhibit the same failure
mode for a logged-in recruiter sending only `Authorization`. This is outside
the Job Packages / Recruiter Intelligence scope of this task and was left
unmodified — flagged here for awareness only.

## Validation

- `python -m pytest tests/pipeline/hr -q` → **69 passed**
- `python -m pytest tests/pipeline/hr tests/test_hr_phase_b1.py
  tests/test_hr_phase_a5.py tests/test_hr_phase_a.py -q` → **107 passed**
  (added 2 new regression tests in
  `tests/pipeline/hr/test_job_package_endpoints.py`:
  `test_list_job_packages_with_bearer_token_no_recruiter_header`,
  `test_create_job_package_with_bearer_token_no_recruiter_header`, both
  reproduce the exact bug scenario — `Authorization: Bearer <token>` with no
  `X-Recruiter-ID` — and confirm `list_job_packages`/`create_job_package` now
  succeed instead of raising the 400).
- No live browser available in this environment; the fix is purely a
  backend auth-resolution change to match the already-correct frontend
  headers, covered by the new regression tests above. Manual smoke test in a
  browser: log in, open **📋 İş Paketleri** and the candidate panel's **Step 1
  (İş Paketi)** — both should load the package list without the
  "X-Recruiter-ID header is required" error.

## Files changed

- `src/services/api/hr_router.py` — `list_job_packages`, `get_job_package`,
  `create_job_package` now use `_resolve_auth(authorization, x_recruiter_id)`.
- `tests/pipeline/hr/test_job_package_endpoints.py` — 2 new regression tests.

**ATS scoring, ranking, Recruiter Weight Learning, Twin Fidelity, and
recruiter-feedback-persistence logic were not touched.**
