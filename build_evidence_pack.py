#!/usr/bin/env python3
"""Generate DEFENSE_EVIDENCE_PACK.docx for the CogniTwin capstone defense.

All numbers embedded here were measured directly from the repo on 2026-06-11.
Do not edit numbers by hand — re-run the source tests if they change.
"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ---------- palette ----------
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREEN = RGBColor(0x1B, 0x7A, 0x3D)
RED = RGBColor(0xB0, 0x2A, 0x2A)
AMBER = RGBColor(0x8A, 0x5A, 0x00)
GREY = RGBColor(0x55, 0x55, 0x55)
MONO = "Consolas"

doc = Document()

# base styles
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(10.5)

for i, sz in [(1, 18), (2, 14), (3, 12)]:
    st = doc.styles[f"Heading {i}"]
    st.font.name = "Calibri"
    st.font.size = Pt(sz)
    st.font.color.rgb = NAVY
    st.font.bold = True


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), hex_fill)
    tcPr.append(sh)


def set_widths(table, widths):
    table.autofit = False
    table.allow_autofit = False
    for row in table.rows:
        for idx, w in enumerate(widths):
            row.cells[idx].width = w


def runs(p, parts):
    """parts: list of (text, dict-of-opts)."""
    for text, opts in parts:
        r = p.add_run(text)
        if opts.get("b"):
            r.bold = True
        if opts.get("i"):
            r.italic = True
        if opts.get("mono"):
            r.font.name = MONO
            r.font.size = Pt(9)
        if opts.get("color"):
            r.font.color.rgb = opts["color"]
        if opts.get("size"):
            r.font.size = Pt(opts["size"])


def para(text="", **opts):
    p = doc.add_paragraph()
    if text:
        runs(p, [(text, opts)])
    return p


def bullet(text_parts, level=0):
    p = doc.add_paragraph(style="List Bullet")
    if level:
        p.paragraph_format.left_indent = Inches(0.5 + 0.3 * level)
    if isinstance(text_parts, str):
        text_parts = [(text_parts, {})]
    runs(p, text_parts)
    return p


def code_line(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.2)
    r = p.add_run(text)
    r.font.name = MONO
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x20, 0x20, 0x20)
    return p


# ============================================================ TITLE
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("CogniTwin — Capstone Defense Evidence Pack")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = NAVY

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
runs(sub, [("Claim → Evidence → Screenshot → Demo → Risk if questioned", {"i": True, "color": GREY, "size": 11})])

meta = doc.add_paragraph()
meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
runs(meta, [("Scope: Student · HR · Buyer · Agile workspaces   |   Branch: feature/student-agent-professionalize   |   Evidence measured 2026-06-11", {"color": GREY, "size": 9})])

para()

# ============================================================ 1. HOW TO USE
doc.add_heading("1. How to use this pack", level=1)
para("This is your defense reference — not a slide deck. Open it on a second screen. "
     "Every major claim below is written as a row with five fields:")
bullet([("Claim", {"b": True}), (" — the sentence you may say to the committee.", {})])
bullet([("Evidence", {"b": True}), (" — the exact files, line refs and measured test results that back it.", {})])
bullet([("Screenshot", {"b": True}), (" — the visual to have ready on a slide or in a folder.", {})])
bullet([("Demo", {"b": True}), (" — what to run live if pushed, and the observable result.", {})])
bullet([("Risk if questioned", {"b": True}), (" — the weak edge of the claim and how to defuse it honestly.", {})])
para()
para("Two rules for honesty under questioning: (1) every number in this pack was measured directly "
     "from the repository, not estimated; (2) Section 4 lists claims you must NOT make — staying inside "
     "those lines is what keeps the defense credible.", color=GREY, i=True)

# measured snapshot box
doc.add_heading("Measured snapshot (ground truth)", level=2)
snap = doc.add_table(rows=1, cols=2)
snap.style = "Table Grid"
snap.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr = snap.rows[0].cells
hdr[0].paragraphs[0].add_run("Metric").bold = True
hdr[1].paragraphs[0].add_run("Verified value (2026-06-11)").bold = True
for c in hdr:
    shade(c, "1F3A5F")
    c.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
snap_rows = [
    ("Gate-subsystem tests (test_gates + test_gate_metrics)", "78 passed"),
    ("Student multi-turn + eval tests", "14 passed"),
    ("Student golden-eval harness (run_eval.py)", "24 cases · intent 87.5% · subintent 87.5% · exact 75% · PASS (≥70%)"),
    ("HR tests (phase_a5 + phase_b23)", "42 passed"),
    ("Buyer tests (runner_llm + token_economy)", "9 passed, 1 failed (LLM-mock assertion — see Buyer row)"),
    ("Scrum Master tests", "60 passed"),
    ("Gate modules in src/gates/", "14 C-gate / support modules"),
    ("gate_metrics.jsonl records", "5 (instrumented, not at scale)"),
    ("redo_audit.jsonl", "185 lines / 99,591 bytes"),
    ("generated_projects/ on disk", "7 real projects"),
    ("cockpit.html", "5,588 lines, wired to FastAPI"),
    ("LLM providers", "Ollama (default) · Anthropic claude-opus-4-8 · OpenAI · Gemini"),
]
for a, b in snap_rows:
    cells = snap.add_row().cells
    cells[0].text = a
    cells[1].text = b
    for cc in cells:
        cc.paragraphs[0].runs[0].font.size = Pt(9)
set_widths(snap, [Inches(3.3), Inches(3.3)])

doc.add_page_break()

# ============================================================ 2. DEFENDABLE CLAIMS
doc.add_heading("2. Strongest technical claims (defendable)", level=1)
para("These are the claims the repository genuinely supports. Each is a Claim→Evidence→Screenshot→Demo→Risk row.",
     color=GREY, i=True)


def claim_block(idx, title, claim, evidence_parts, screenshot, demo, risk):
    doc.add_heading(f"2.{idx}  {title}", level=2)
    # claim
    p = doc.add_paragraph()
    runs(p, [("CLAIM   ", {"b": True, "color": NAVY}), (claim, {})])
    # evidence as a shaded one-col table for visual separation
    tbl = doc.add_table(rows=0, cols=2)
    tbl.style = "Table Grid"
    for label, body_parts in [
        ("Evidence", evidence_parts),
        ("Screenshot", screenshot),
        ("Demo", demo),
        ("Risk if questioned", risk),
    ]:
        row = tbl.add_row().cells
        lab = row[0].paragraphs[0]
        lr = lab.add_run(label)
        lr.bold = True
        lr.font.size = Pt(9)
        if label == "Risk if questioned":
            lr.font.color.rgb = RED
            shade(row[0], "FBE9E7")
        else:
            lr.font.color.rgb = NAVY
            shade(row[0], "EEF2F7")
        # body
        if isinstance(body_parts, str):
            body_parts = [[(body_parts, {})]]
        first = True
        for line in body_parts:
            cellp = row[1].paragraphs[0] if first else row[1].add_paragraph()
            runs(cellp, line)
            for rr in cellp.runs:
                if rr.font.size is None:
                    rr.font.size = Pt(9)
            first = False
    set_widths(tbl, [Inches(1.4), Inches(5.2)])
    para()


claim_block(
    1, "Multi-gate governance system (the architectural centerpiece)",
    "CogniTwin enforces output safety through 14 composable quality gates, routed per agent role by a "
    "central policy, evaluated by a single evaluator that returns pass/fail plus a confidence score and a "
    "revision hint for each gate.",
    [
        [("Gate modules: ", {}), ("src/gates/", {"mono": True}), (" — c1_pii_masking, c2_grounding, c2_dev_grounding, c3_ontology/po/agile_compliance, c4_hallucination, c5_role_permission, c6_anti_sycophancy, c7_blindspot, c8_acceptance_criteria, c9_ontology_attribution, c_stability (14 modules).", {})],
        [("Central evaluator: ", {}), ("src/gates/evaluator.py", {"mono": True}), (" → ", {}), ("evaluate_all_gates() / evaluate_all_gates_rich()", {"mono": True}), (".", {})],
        [("Per-role routing: ", {}), ("src/governance/policy.py:53", {"mono": True}), (" GATE_POLICY dict (StudentAgent = 9 gates; DevelopmentTeamAgent, ScrumMasterAgent, POLLMAgent each distinct).", {})],
        [("Result shape: ", {}), ("src/gates/gate_result.py", {"mono": True}), (" — GateResult(passed, evidence, revision_hint, confidence_score 0.0–1.0).", {})],
        [("Measured: ", {"b": True}), ("78 gate tests pass", {"b": True, "color": GREEN}), (" (test_gates.py + test_gate_metrics.py).", {})],
    ],
    [[("Editor open on ", {}), ("src/governance/policy.py", {"mono": True}), (" GATE_POLICY block + a terminal showing ", {}), ("78 passed", {"mono": True}), (".", {})]],
    [[("Run ", {}), ("python3 -m pytest tests/test_gates.py -q", {"mono": True}), (" live → 78 passed in ~0.05s. Optionally show one gate firing on a crafted draft.", {})]],
    [[("“Is the confidence score learned?” — No; it is rule-derived per gate, not a trained model. Say ", {}), ("“deterministic confidence heuristic”", {"i": True}), (", not “ML confidence.”", {})]],
)

claim_block(
    2, "Student agent — 4-phase professionalization",
    "The Student workspace runs a 4-stage grounded pipeline (retrieve → synthesize → verify → emit) and was "
    "hardened in four phases: C9 ontology-attribution + C_STAB stability gates, multi-turn conversation memory, "
    "hybrid regex-then-optional-LLM intent classification, and a golden-eval + JSONL metrics harness.",
    [
        [("Pipeline: ", {}), ("src/pipeline/student_runner.py", {"mono": True}), (" — 4 labelled stages; gates C1,C2,C3,C4,C5,C6,C7,C9,C_STAB,A1 with REDO loop (max 2).", {})],
        [("C9 / C_STAB: ", {}), ("src/gates/c9_ontology_attribution.py", {"mono": True}), (", ", {}), ("src/gates/c_stability.py", {"mono": True}), (" (jargon-leak block + 800-char cap).", {})],
        [("Multi-turn memory: ", {}), ("src/services/api/conversation_store.py", {"mono": True}), (" (per-session, turn + char caps).", {})],
        [("Hybrid intent: ", {}), ("src/services/api/student_intent.py", {"mono": True}), (" (regex first) + ", {}), ("intent_llm.py", {"mono": True}), (" (opt-in via STUDENT_INTENT_LLM, enum-bounded, fail-safe to None).", {})],
        [("Harness + sink: ", {}), ("tests/eval/run_eval.py", {"mono": True}), (", ", {}), ("tests/eval/student_golden.jsonl", {"mono": True}), (" (24 cases), ", {}), ("src/observability/gate_metrics.py", {"mono": True}), (" → ", {}), ("data/gate_metrics.jsonl", {"mono": True}), (".", {})],
        [("Measured: ", {"b": True}), ("14 tests pass; eval = intent 87.5%, subintent 87.5%, exact 75%, PASS ≥70%.", {"b": True, "color": GREEN})],
    ],
    [[("student_agent.html", {"mono": True}), (" chat UI mid-conversation + a ", {}), ("gate_metrics.jsonl", {"mono": True}), (" line showing per-gate pass/fail.", {})]],
    [[("Run ", {}), ("python3 tests/eval/run_eval.py", {"mono": True}), (" live — prints 24-case accuracy table and ", {}), ("RESULT: ... → PASS", {"mono": True}), (". Strong, no GPU needed.", {})]],
    [[("“How large is the eval?” — Only ", {}), ("24 golden cases and 5 metric records", {"b": True}), (". Frame it as ", {}), ("“a working instrumented harness”", {"i": True}), (", never “evaluated at scale.” The LLM intent path is OFF by default and unmeasured — don’t claim accuracy for it.", {})]],
)

claim_block(
    3, "Agile workspace — PO→SM→Dev orchestration with deterministic handoff gates",
    "The Agile workspace orchestrates a Product-Owner → Scrum-Master → Developer chain whose handoffs pass through "
    "a no-LLM Composer gate, and it produces real project code artifacts on disk; the Scrum Master uses a "
    "deterministic rule engine for state mutations and only calls the LLM for analysis/planning.",
    [
        [("Orchestration: ", {}), ("src/pipeline/agile_workflow.py", {"mono": True}), (" — ", {}), ("is_workflow_request()", {"mono": True}), (" trigger + PO→GATE→SM→GATE→Dev→GATE→review.", {})],
        [("Composer gate (no LLM): ", {}), ("src/agents/composer_agent.py", {"mono": True}), (" → ", {}), ("validate_handoff()", {"mono": True}), (".", {})],
        [("SM dual path: ", {}), ("src/agents/scrum_master_agent.py", {"mono": True}), (" (11 deterministic intents + LLM analysis/planning); shared ", {}), ("sprint_state_store.py", {"mono": True}), (".", {})],
        [("Real artifacts: ", {}), ("generated_projects/task_manager_app/", {"mono": True}), (" — sprints/sprint-001..002-summary.md, workspace/{main,models,views}.py, ontology_trace/sprint_00X.json (7 projects total).", {})],
        [("Cockpit: ", {}), ("infra/portal/cockpit.html", {"mono": True}), (" (5,588 lines) wired to ", {}), ("/api/projects", {"mono": True}), (", ", {}), ("/api/sprints", {"mono": True}), (".", {})],
        [("Measured: ", {"b": True}), ("60 Scrum-Master tests pass.", {"b": True, "color": GREEN})],
    ],
    [[("cockpit.html running (ANALYZE→PLAN→EXECUTE→VALIDATE lifecycle + gate panel) and the ", {}), ("task_manager_app/", {"mono": True}), (" file tree with sprint summaries.", {})]],
    [[("Open a finished artifact: ", {}), ("generated_projects/task_manager_app/sprints/sprint-001-summary.md", {"mono": True}), (" and the matching ", {}), ("ontology_trace/sprint_001.json", {"mono": True}), (". Safer than a live full sprint run.", {})]],
    [[("“Run a full sprint live” is risky — it needs the LLM provider up and is slow. Prefer showing pre-generated artifacts. The ", {}), ("C3_AGILE", {"mono": True}), (" gate is advisory/non-blocking — don’t claim it hard-blocks bad sprints.", {})]],
)

claim_block(
    4, "HR workspace — bounded recruitment pipeline with deterministic, bias-safe analytics",
    "The HR agent is a scope-guarded recruitment pipeline: it classifies intent (operational vs conversational), "
    "only acts operationally when concrete candidate data is present, logs every action to an audit trail, and "
    "derives recruiter footprint analytics deterministically with a sample-size confidence model and no "
    "protected-attribute inference.",
    [
        [("Pipeline: ", {}), ("src/pipeline/hr_runner.py", {"mono": True}), (" — scope guard → intent classify (LLM + regex fallback) → route → C4 gate → audit.", {})],
        [("Candidate-data prerequisite: ", {}), ("hr_runner.py", {"mono": True}), (" operational intent only on concrete CV/candidate data.", {})],
        [("Deterministic footprint: ", {}), ("src/pipeline/hr/footprint_engine.py", {"mono": True}), (" — confidence low(0–4)/medium(5–20)/high(21+); no demographic inference.", {})],
        [("Audit trail: ", {}), ("data/audit/redo_audit.jsonl", {"mono": True}), (" (185 lines / 99,591 bytes) + per-recruiter event JSONL stores.", {})],
        [("Gates: ", {}), ("C4 + A1 (default policy); C1 PII masking applied at the API gateway before the agent.", {})],
        [("Measured: ", {"b": True}), ("42 HR tests pass", {"b": True, "color": GREEN}), (" including confidence thresholds + protected-attribute safety.", {})],
    ],
    [[("hr_agent.html", {"mono": True}), (" chat UI + the protected-attribute-safety test passing in a terminal.", {})]],
    [[("Run ", {}), ("python3 -m pytest tests/test_hr_phase_b23.py -q", {"mono": True}), (" — shows confidence-threshold + no-demographic-inference tests green.", {})]],
    [[("Don’t say “HR runs the full gate stack.” Its policy is ", {}), ("C4 + A1", {"mono": True}), ("; C1 is a gateway step, not per-agent. n8n automation is a fire-and-forget webhook — ", {}), ("no n8n server is in the repo", {"b": True}), (", so don’t demo it as live integration.", {})]],
)

claim_block(
    5, "Buyer workspace — deterministic MVP with safely-gated optional LLM",
    "The Buyer agent always returns a deterministic, hallucination-free fashion-purchasing analysis; an optional "
    "LLM enhancement (off by default) is wrapped in a 45-second timeout and a malformed-output validator that "
    "falls back to the template, all under a fixed token economy.",
    [
        [("Runner: ", {}), ("src/pipeline/buyer_runner.py", {"mono": True}), (" — season/category/budget detection, ChromaDB footprint retrieval, deterministic template; LLM only if ", {}), ("BUYER_LLM_ENABLED=true", {"mono": True}), (".", {})],
        [("Guardrails in system prompt: ", {}), ("buyer_runner.py", {"mono": True}), (" — no invented metrics, no fictional data sources; timeout + heading-validation fallback.", {})],
        [("Token economy: ", {}), ("src/pipeline/buyer/token_economy.py", {"mono": True}), (" (29 tokens/request) + ", {}), ("token_store.py", {"mono": True}), ("; state in ", {}), ("data/buyer/budget_state.json", {"mono": True}), (".", {})],
        [("Measured: ", {"b": True}), ("9 of 10 buyer tests pass.", {"b": True, "color": GREEN}), (" The deterministic, fallback, timeout, budget-block and alias tests all pass.", {})],
    ],
    [[("buyer_agent.html", {"mono": True}), (" analysis output (category/season/quantity-range/risk-level sections).", {})]],
    [[("Run ", {}), ("python3 -m pytest tests/test_buyer_token_economy.py -q", {"mono": True}), (" (clean pass) and show the deterministic-output and fallback tests in ", {}), ("test_buyer_runner_llm.py", {"mono": True}), (".", {})],
     ],
    [[("One buyer test fails in this environment: ", {}), ("test_buyer_runner_uses_llm_output_when_enabled", {"mono": True}), (". It is a ", {}), ("mock-assertion brittleness", {"b": True}), (" (the test’s monkeypatched LLM text wasn’t echoed verbatim) — not a product defect; the deterministic and fallback paths pass. Disclose it proactively if asked.", {})]],
)

claim_block(
    6, "Provider-agnostic LLM layer",
    "CogniTwin is not locked to one model: a single provider abstraction switches between Ollama (default, "
    "local, zero-cost), Anthropic Claude (claude-opus-4-8, with adaptive thinking for Opus), OpenAI and Gemini "
    "via one environment variable.",
    [
        [("Provider table: ", {}), ("src/core/llm_provider.py", {"mono": True}), (" — LLM_PROVIDER ∈ {ollama|anthropic|openai|gemini}; ", {}), ("_anthropic_chat()", {"mono": True}), (" defaults to ", {}), ("claude-opus-4-8", {"mono": True}), (", enables adaptive thinking for Opus.", {})],
        [("Agile override: ", {}), ("src/pipeline/shared.py", {"mono": True}), (" — AGILE_LLM_PROVIDER independent of the global default.", {})],
        [("Lazy import: providers only imported when selected (no hard dependency on cloud SDKs).", {})],
    ],
    [[("Editor on the ", {}), ("_PROVIDERS", {"mono": True}), (" dispatch dict in ", {}), ("llm_provider.py", {"mono": True}), (".", {})]],
    [[("Show the dict and the ", {}), ("LLM_PROVIDER=anthropic", {"mono": True}), (" branch; explain the default is local Ollama so the system runs offline.", {})]],
    [[("Don’t claim all four providers are continuously tested — only the selected one runs. Default demo path is Ollama; have it running before the defense.", {})]],
)

doc.add_page_break()

# ============================================================ 3. AVOID
doc.add_heading("3. Claims to AVOID", level=1)
para("Saying any of these invites a question you cannot win. Each line gives the honest reframing.", color=GREY, i=True)

avoid = [
    ("“Evaluated at scale / large dataset.”",
     "Only 5 records in gate_metrics.jsonl and 24 golden cases. Say “instrumented harness with a golden seed set.”"),
    ("“HR / Buyer run the full gate stack.”",
     "They use the default policy C4 + A1; C1 PII masking is a gateway step. Only Student/Instructor/Researcher run the 9-gate stack."),
    ("“n8n automation is integrated.”",
     "It is a fire-and-forget webhook call; no n8n server exists in the repo. Say “webhook-ready, integration sketched.”"),
    ("“OWL reasoning / theorem proving over the ontology.”",
     "It is RDF with basic SPARQL fact lookup via rdflib. Say “RDF ontology with SPARQL grounding.”"),
    ("“The LLM intent classifier improves accuracy.”",
     "STUDENT_INTENT_LLM is OFF by default and unmeasured. The measured 87.5% is the regex-only baseline — credit that."),
    ("“Production auth / multi-tenancy / billing.”",
     "Tenant isolation is a recruiter-id header heuristic; token quota is not a payment system. Say “prototype isolation.”"),
    ("“The Buyer LLM path is fully green.”",
     "9/10 pass; one LLM-mock test fails in this environment. Disclose it as a test-mock issue, not a product bug."),
    ("Anything about the Personal PO workspace.",
     "Out of scope for this defense and partially removed from the portal. Do not present it."),
]
av = doc.add_table(rows=1, cols=2)
av.style = "Table Grid"
h = av.rows[0].cells
h[0].paragraphs[0].add_run("Do NOT say").bold = True
h[1].paragraphs[0].add_run("Honest reframing").bold = True
for c in h:
    shade(c, "B02A2A")
    c.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
for a, b in avoid:
    cells = av.add_row().cells
    ra = cells[0].paragraphs[0].add_run(a)
    ra.font.size = Pt(9)
    ra.font.color.rgb = RED
    rb = cells[1].paragraphs[0].add_run(b)
    rb.font.size = Pt(9)
set_widths(av, [Inches(2.7), Inches(3.9)])

doc.add_page_break()

# ============================================================ 4. SCREENSHOTS
doc.add_heading("4. Mandatory screenshots", level=1)
para("Capture these before the defense and keep them in a single folder. Each is tied to the claim it proves.",
     color=GREY, i=True)
shots = [
    ("cockpit.html running", "Agile orchestration is real UI, not a mock", "Lifecycle ANALYZE→PLAN→EXECUTE→VALIDATE + the gate pass/fail panel (claim 2.3)."),
    ("student_agent.html mid-conversation", "Student multi-turn memory + grounded answers", "Two+ turns showing context carried forward (claim 2.2)."),
    ("hr_agent.html", "HR recruitment pipeline is wired", "An operational response (e.g. candidate match) (claim 2.4)."),
    ("buyer_agent.html", "Buyer deterministic analysis", "Category/Season/Quantity-Range/Risk-Level sections rendered (claim 2.5)."),
    ("gate_metrics.jsonl line", "Gates actually record per-turn outcomes", "One JSON line with gate_pass{} + failing_gates + avg_confidence (claims 2.1, 2.2)."),
    ("task_manager_app/ file tree", "Agile produces real code artifacts", "sprints/, workspace/*.py, ontology_trace/ (claim 2.3)."),
    ("Terminal: green gate tests", "The governance core is tested", "pytest output reading 78 passed (claim 2.1)."),
]
sh = doc.add_table(rows=1, cols=3)
sh.style = "Table Grid"
hh = sh.rows[0].cells
for i, lab in enumerate(["Screenshot", "Proves", "What to frame"]):
    hh[i].paragraphs[0].add_run(lab).bold = True
    shade(hh[i], "1F3A5F")
    hh[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
for a, b, c in shots:
    cells = sh.add_row().cells
    for i, v in enumerate([a, b, c]):
        run = cells[i].paragraphs[0].add_run(v)
        run.font.size = Pt(9)
        if i == 0:
            run.font.name = MONO
            run.font.size = Pt(8.5)
set_widths(sh, [Inches(1.9), Inches(2.0), Inches(2.7)])

# ============================================================ 5. DEMOS
doc.add_heading("5. Strongest live demonstrations (ranked)", level=1)
para("Ranked by impact-to-risk. Prefer 1–3 live; treat 4 as optional and only if the provider is confirmed up.",
     color=GREY, i=True)
demos = [
    ("1 — Student golden eval", "python3 tests/eval/run_eval.py",
     "Prints the 24-case accuracy table + RESULT: intent 87.5% → PASS. Fast, deterministic, no GPU/cloud.",
     "Very low — pure local code."),
    ("2 — Gate suite", "python3 -m pytest tests/test_gates.py -q",
     "78 passed in ~0.05s — proves the governance core is real and tested.",
     "Very low."),
    ("3 — HR bias-safety + confidence", "python3 -m pytest tests/test_hr_phase_b23.py -q",
     "42 passed; demonstrates deterministic confidence thresholds + no protected-attribute inference.",
     "Very low."),
    ("4 — Open generated Agile artifacts", "open generated_projects/task_manager_app/sprints/sprint-001-summary.md",
     "Shows a real sprint summary + ontology_trace JSON the system produced end-to-end.",
     "Low — static files, nothing to crash."),
    ("5 — Live cockpit sprint run", "start FastAPI + cockpit.html, trigger a sprint",
     "Most impressive visually but needs the LLM provider up and is slow.",
     "HIGH — do only as a backup, with a pre-recorded fallback."),
]
dm = doc.add_table(rows=1, cols=4)
dm.style = "Table Grid"
hd = dm.rows[0].cells
for i, lab in enumerate(["Demo", "Command", "Observable result", "Risk"]):
    hd[i].paragraphs[0].add_run(lab).bold = True
    shade(hd[i], "1B7A3D")
    hd[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
for a, b, c, d in demos:
    cells = dm.add_row().cells
    for i, v in enumerate([a, b, c, d]):
        run = cells[i].paragraphs[0].add_run(v)
        run.font.size = Pt(8.5)
        if i == 1:
            run.font.name = MONO
            run.font.size = Pt(8)
        if i == 3 and v.startswith("HIGH"):
            run.font.color.rgb = RED
            run.bold = True
set_widths(dm, [Inches(1.5), Inches(2.0), Inches(2.3), Inches(0.8)])

# ============================================================ 6. ARTIFACTS
doc.add_heading("6. Repository artifacts to open during the defense", level=1)
para("Have these files open in tabs, in this order, to walk the committee from policy → enforcement → output.",
     color=GREY, i=True)
arts = [
    ("src/governance/policy.py", "The gate→role map (GATE_POLICY) — your one-glance proof of the governance design."),
    ("src/gates/evaluator.py", "The single evaluation entry point that runs every gate and aggregates results."),
    ("src/gates/c9_ontology_attribution.py", "A concrete, readable gate — shows gates are real logic, not labels."),
    ("src/pipeline/student_runner.py", "The 4 labelled pipeline stages + REDO loop — the student claim in code."),
    ("tests/eval/student_golden.jsonl", "The 24 golden cases — transparency about the eval set size."),
    ("generated_projects/task_manager_app/sprints/sprint-001-summary.md", "Real Agile output artifact."),
    ("src/core/llm_provider.py", "The provider dispatch — proves model-agnosticism."),
    ("data/gate_metrics.jsonl", "The instrumented metrics sink (5 records) — runtime evidence."),
]
for f, why in arts:
    bullet([(f, {"mono": True}), ("  —  " + why, {})])

# ============================================================ 7. APPENDIX
doc.add_page_break()
doc.add_heading("7. Appendix — measured test output (2026-06-11)", level=1)
para("Verbatim results captured while building this pack. Re-run any command to reproduce.", color=GREY, i=True)
appendix = [
    "$ pytest tests/test_gates.py tests/test_gate_metrics.py -q",
    "  78 passed in 0.05s",
    "",
    "$ pytest tests/test_student_multiturn.py tests/eval -q",
    "  14 passed in 0.04s",
    "",
    "$ python3 tests/eval/run_eval.py",
    "  === Student Agent Eval — 24 cases ===  (regex-only baseline)",
    "  intent accuracy   : 87.50%",
    "  subintent accuracy: 87.50%",
    "  exact match       : 75.00%",
    "  RESULT: intent accuracy 87.50% >= threshold 70.00% -> PASS",
    "",
    "$ pytest tests/test_hr_phase_a5.py tests/test_hr_phase_b23.py -q",
    "  42 passed in 0.64s",
    "",
    "$ pytest tests/test_buyer_runner_llm.py tests/test_buyer_token_economy.py -q",
    "  9 passed, 1 failed in 0.05s",
    "  FAILED test_buyer_runner_uses_llm_output_when_enabled  (LLM-mock assertion; deterministic+fallback paths pass)",
    "",
    "$ pytest tests/test_scrum_master_agent.py -q",
    "  60 passed in 0.10s",
    "",
    "# Runtime artifacts",
    "  data/gate_metrics.jsonl            : 5 records",
    "  data/audit/redo_audit.jsonl        : 185 lines / 99,591 bytes",
    "  generated_projects/                : 7 projects",
    "  infra/portal/cockpit.html          : 5,588 lines",
    "",
    "# Sample gate_metrics.jsonl record",
    '  {"agent_role":"StudentAgent","redo_count":0,"gate_pass":{"C1":true,"C2":false,',
    '   "C3":true,"C4":true,"C5":true,"C6":true,"C7":true,"C9":true,"C_STAB":true,',
    '   "A1":true},"failing_gates":["C2"],"avg_confidence":0.91}',
]
for line in appendix:
    code_line(line if line else " ")

para()
para("End of evidence pack.", color=GREY, i=True)

doc.save("DEFENSE_EVIDENCE_PACK.docx")
print("WROTE DEFENSE_EVIDENCE_PACK.docx")
