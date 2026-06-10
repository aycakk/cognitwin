from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import textwrap
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont


INPUT = Path("/Users/ayca/Downloads/cognitwin_no41_43_ai_recruitment.docx")
OUTPUT = Path("/Users/ayca/Desktop/Projects/cognitwin/cognitwin_no41_43_ai_recruitment_portrait_figures.docx")
PREVIEW_DIR = Path("/Users/ayca/Desktop/Projects/cognitwin/portrait_figure_previews")

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
EMU_PER_INCH = 914400

FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_ITALIC = "/System/Library/Fonts/Supplemental/Arial Italic.ttf"


def qn(ns: str, name: str) -> str:
    return f"{{{ns}}}{name}"


def font(size: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    if italic and Path(FONT_ITALIC).exists():
        return ImageFont.truetype(FONT_ITALIC, size)
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont) -> tuple[int, int]:
    if not text:
        return (0, 0)
    box = draw.textbbox((0, 0), text, font=fnt)
    return (box[2] - box[0], box[3] - box[1])


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, width: int) -> str:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        current: list[str] = []
        for word in words:
            candidate = " ".join(current + [word])
            if text_size(draw, candidate, fnt)[0] <= width or not current:
                current.append(word)
            else:
                lines.append(" ".join(current))
                current = [word]
        if current:
            lines.append(" ".join(current))
    return "\n".join(lines)


def centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: str = "#1f2437",
    line_gap: int = 8,
) -> None:
    x1, y1, x2, y2 = box
    wrapped = wrap_text(draw, text, fnt, x2 - x1 - 34)
    lines = wrapped.split("\n")
    heights = [text_size(draw, line, fnt)[1] for line in lines]
    total_h = sum(heights) + line_gap * (len(lines) - 1)
    y = y1 + (y2 - y1 - total_h) / 2
    for line, h in zip(lines, heights):
        w, _ = text_size(draw, line, fnt)
        draw.text((x1 + (x2 - x1 - w) / 2, y), line, font=fnt, fill=fill)
        y += h + line_gap


def left_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    fnt: ImageFont.FreeTypeFont,
    width: int,
    fill: str = "#1f2437",
    line_gap: int = 8,
) -> int:
    x, y = xy
    wrapped = wrap_text(draw, text, fnt, width)
    for line in wrapped.split("\n"):
        draw.text((x, y), line, font=fnt, fill=fill)
        y += text_size(draw, line, fnt)[1] + line_gap
    return y


def box(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    label: str,
    fill: str,
    outline: str,
    fnt: ImageFont.FreeTypeFont,
    radius: int = 18,
    stroke: int = 4,
    text_fill: str = "#20263a",
) -> None:
    draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=stroke)
    centered_text(draw, rect, label, fnt, text_fill)


def section(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    title: str,
    fill: str,
    outline: str,
) -> None:
    draw.rounded_rectangle(rect, radius=24, fill=fill, outline=outline, width=5)
    draw.text((rect[0] + 28, rect[1] + 20), title, font=font(42, bold=True), fill=outline)


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = "#36415f",
    width: int = 5,
) -> None:
    draw.line([start, end], fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    if abs(x2 - x1) > abs(y2 - y1):
        sign = 1 if x2 > x1 else -1
        pts = [(x2, y2), (x2 - 22 * sign, y2 - 12), (x2 - 22 * sign, y2 + 12)]
    else:
        sign = 1 if y2 > y1 else -1
        pts = [(x2, y2), (x2 - 12, y2 - 22 * sign), (x2 + 12, y2 - 22 * sign)]
    draw.polygon(pts, fill=color)


def save_png(img: Image.Image) -> bytes:
    data = BytesIO()
    img.save(data, format="PNG", optimize=True)
    return data.getvalue()


def title(draw: ImageDraw.ImageDraw, text: str, subtitle: str | None = None) -> None:
    w, _ = text_size(draw, text, font(60, bold=True))
    draw.text(((1800 - w) / 2, 48), text, font=font(60, bold=True), fill="#1f2437")
    if subtitle:
        sw, _ = text_size(draw, subtitle, font(34, italic=True))
        draw.text(((1800 - sw) / 2, 124), subtitle, font=font(34, italic=True), fill="#6c7280")


def make_use_case() -> bytes:
    img = Image.new("RGB", (1800, 2250), "#ffffff")
    d = ImageDraw.Draw(img)
    title(d, "CogniTwin - Use Case Diagram", "Three-workspace intelligent orchestration ecosystem")

    section(d, (120, 210, 1680, 1830), "CogniTwin Platform", "#f7f9ff", "#29334f")
    workspaces = [
        ((190, 330, 820, 800), "Student Agent Workspace", "#e8f4ff", "#2b74ad",
         ["Submit academic query", "Receive personalized advisory response", "Review masked footprint"]),
        ((980, 330, 1610, 800), "Agile Cockpit Workspace", "#e7f8ec", "#21a964",
         ["Start autonomous sprint", "Manage product backlog", "Review sprint output"]),
        ((190, 900, 1610, 1510), "HR Recruitment Workspace", "#f5eafa", "#8e4fa8",
         ["Upload candidate CV", "Analyze and score CV", "Generate interview questions", "Review ATS pipeline",
          "Manage candidate stage", "Approve outbound communication", "Supervisor validation", "Token/quota safety"]),
    ]

    for rect, heading, fill, outline, items in workspaces:
        section(d, rect, heading, fill, outline)
        cols = 2 if len(items) > 4 else 1
        gap = 26
        top = rect[1] + 105
        cell_w = (rect[2] - rect[0] - 90 - gap * (cols - 1)) // cols
        cell_h = 82
        for i, item in enumerate(items):
            col = i % cols
            row = i // cols
            x = rect[0] + 45 + col * (cell_w + gap)
            y = top + row * (cell_h + 24)
            box(d, (x, y, x + cell_w, y + cell_h), item, "#ffffff", outline, font(32, bold=True), radius=42, stroke=4)

    section(d, (240, 1600, 1560, 1760), "Shared Platform Services", "#eef8ff", "#2b74ad")
    service_w = 280
    for i, service in enumerate(["PII Masking & Privacy", "Ontology Validation", "Vector Memory Retrieval", "Runtime Gate Compliance"]):
        x = 310 + i * 310
        box(d, (x, 1665, x + service_w, 1730), service, "#ffffff", "#2b74ad", font(26, bold=True), radius=10, stroke=3)

    actors = [
        ((120, 535), "Student", "#2b74ad", (190, 575)),
        ((1680, 535), "Scrum Team\nMember", "#21a964", (1610, 575)),
        ((120, 1210), "Recruiter /\nHR Specialist", "#8e4fa8", (190, 1220)),
        ((1680, 1715), "System\nAdmin", "#29334f", (1560, 1705)),
    ]
    for (x, y), label, color, target_pt in actors:
        d.ellipse((x - 24, y - 80, x + 24, y - 32), fill="#29334f")
        d.line((x, y - 32, x, y + 40), fill="#29334f", width=6)
        d.line((x - 46, y - 4, x + 46, y - 4), fill="#29334f", width=6)
        d.line((x, y + 40, x - 40, y + 105), fill="#29334f", width=6)
        d.line((x, y + 40, x + 40, y + 105), fill="#29334f", width=6)
        centered_text(d, (x - 90, y + 118, x + 90, y + 205), label, font(30, bold=True), "#29334f")
        arrow(d, (x + (52 if x < 900 else -52), y + 18), target_pt, color=color, width=4)

    return save_png(img)


def make_class_diagram() -> bytes:
    img = Image.new("RGB", (1800, 2450), "#ffffff")
    d = ImageDraw.Draw(img)
    title(d, "COGNITWIN Main Class Diagram", "Portrait-readable view of pipeline, agent, context, validation, and persistence classes")

    section(d, (80, 180, 1720, 510), "Pipeline Layer", "#eef6ff", "#2b74ad")
    x_positions = [140, 685, 1230]
    pipeline = [
        "Pipeline\nprocess_user_message()",
        "Router\nresolve_mode()",
        "PIIMasker\nmask_data()",
    ]
    for x, label in zip(x_positions, pipeline):
        box(d, (x, 295, x + 430, 420), label, "#ffffff", "#2b74ad", font(30, bold=True), radius=14)
    arrow(d, (570, 357), (685, 357), "#2b74ad")
    arrow(d, (1115, 357), (1230, 357), "#2b74ad")

    section(d, (80, 600, 850, 1045), "Validation Layer", "#f1f3ff", "#394789")
    for rect, label in [
        ((150, 720, 470, 835), "GateEvaluator\nevaluate_all_gates()"),
        ((525, 720, 780, 835), "GatePolicy"),
        ((270, 890, 650, 1005), "RedoLoop\nrun_redo_loop()"),
    ]:
        box(d, rect, label, "#ffffff", "#394789", font(30, bold=True), radius=14)
    arrow(d, (310, 835), (390, 890), "#394789")
    arrow(d, (590, 835), (505, 890), "#394789")

    section(d, (950, 600, 1720, 1045), "Context Layer", "#eefaf1", "#21a964")
    for rect, label in [
        ((1010, 720, 1260, 850), "OntologyLoader\nload_graph()\nbuild_context()"),
        ((1310, 720, 1560, 850), "ChromaManager\nretrieve()\nupsert()"),
        ((1160, 900, 1510, 1010), "AgileContract\nvalid_scrum_events()\nvalid_scrum_roles()"),
    ]:
        box(d, rect, label, "#ffffff", "#21a964", font(27, bold=True), radius=14)

    section(d, (80, 1135, 1720, 1825), "Agent Layer", "#fffaf0", "#b49300")
    box(d, (650, 1245, 1150, 1360), "AgentBase\nprocess()\ncapability_manifest()", "#ffffff", "#b49300", font(31, bold=True), radius=14)
    agent_labels = [
        "StudentAgent", "ScrumMasterAgent", "ProductOwnerAgent",
        "POLLMAgent", "ComposerOrchestrator", "DeveloperAgent",
    ]
    for i, label in enumerate(agent_labels):
        row, col = divmod(i, 3)
        x = 180 + col * 500
        y = 1450 + row * 135
        box(d, (x, y, x + 390, y + 85), label, "#ffffff", "#b49300", font(30, bold=True), radius=14)
        arrow(d, (900, 1360), (x + 195, y), "#b49300", width=4)

    for rect, label in [
        ((180, 1715, 450, 1780), "AgentTask"),
        ((765, 1715, 1035, 1780), "AgentResponse"),
        ((1350, 1715, 1620, 1780), "CapabilityManifest"),
    ]:
        box(d, rect, label, "#ffffff", "#b49300", font(26, bold=True), radius=12)

    section(d, (80, 1925, 1720, 2285), "Sprint and Persistence Layer", "#f8f9fa", "#68737d")
    sprint_labels = [
        "SprintLoop\nrun / plan\nexecute / validate",
        "SprintStateStore\nstate",
        "ProductBacklogStore\nbacklog",
        "SprintResult\nresult",
    ]
    for i, label in enumerate(sprint_labels):
        x = 140 + i * 405
        box(d, (x, 2060, x + 340, 2215), label, "#ffffff", "#68737d", font(27, bold=True), radius=14)
    d.line([(910, 1825), (910, 1995), (310, 1995)], fill="#68737d", width=5)
    arrow(d, (310, 1995), (310, 2060), "#68737d")
    arrow(d, (480, 2137), (545, 2137), "#68737d")
    arrow(d, (885, 2137), (950, 2137), "#68737d")
    arrow(d, (1290, 2137), (1355, 2137), "#68737d")

    return save_png(img)


def make_deployment() -> bytes:
    img = Image.new("RGB", (1800, 2350), "#ffffff")
    d = ImageDraw.Draw(img)
    title(d, "CogniTwin - Deployment Diagram", "Portrait-readable local prototype deployment")

    section(d, (80, 190, 820, 645), "Browser / nginx Container", "#fff9e8", "#b49300")
    for i, label in enumerate(["HR Recruitment Portal", "Agile Cockpit Dashboard", "Student Agent Portal", "API Proxy /api/*", "Static File Serving", "Workspace Selector"]):
        x = 135 + (i % 2) * 330
        y = 310 + (i // 2) * 95
        box(d, (x, y, x + 290, y + 70), label, "#ffffff", "#b49300", font(24, bold=True), radius=10, stroke=3)

    section(d, (930, 190, 1720, 645), "External Services", "#f7f9fa", "#68737d")
    for i, label in enumerate(["Ollama Container\n:11434/v1", "ChromaDB Service\nCollections", "n8n Automation\nWebhook + Email"]):
        y = 310 + i * 95
        box(d, (1010, y, 1640, y + 70), label, "#ffffff", "#68737d", font(24, bold=True), radius=10, stroke=3)

    section(d, (80, 735, 1720, 1510), "FastAPI Backend Container", "#eef2ff", "#394789")
    backend = [
        ("OpenAI-Compatible API\n/v1/chat", "#ffffff", "#394789"),
        ("PII Masking Gate\nC1_PRIVACY", "#ffffff", "#394789"),
        ("StudentAgent Pipeline", "#e8f4ff", "#2b74ad"),
        ("ComposerOrchestrator\nAgile Cockpit", "#e7f8ec", "#21a964"),
        ("Validation Gate Array\nC1-C8 + A1", "#ffffff", "#394789"),
        ("Ontology Context\nrdflib / SPARQL", "#ffffff", "#394789"),
        ("Sprint Loop\nsprint_loop.py", "#e7f8ec", "#21a964"),
        ("HR Router\n/api/hr/*", "#f5eafa", "#8e4fa8"),
        ("Intent Classifier\nhr_runner.py", "#f5eafa", "#8e4fa8"),
        ("HRAgent Pipeline\ncv_analyze / eval", "#f5eafa", "#8e4fa8"),
        ("ATS Scoring Engine\nats_scoring.py", "#f5eafa", "#8e4fa8"),
        ("Supervisor Agent\ngovernance.py", "#ead3f0", "#8e4fa8"),
        ("n8n Webhook Client\nfire-and-forget", "#f5eafa", "#8e4fa8"),
        ("Tenant Quota Store\nSaaS-inspired", "#f5eafa", "#8e4fa8"),
    ]
    for i, (label, fill, outline) in enumerate(backend):
        col = i // 7
        row = i % 7
        x = 160 + col * 780
        y = 855 + row * 84
        box(d, (x, y, x + 680, y + 62), label, fill, outline, font(23, bold=True), radius=10, stroke=3)

    section(d, (80, 1600, 1720, 2205), "Host Filesystem and Runtime Data", "#f8f9fa", "#68737d")
    files = [
        "Footprint Events", "Session History", "Ontology OWL/TTL\n7 files", "Sprint / Backlog JSON",
        "Recruitment Ontology\nTTL", "Tenant Quota Store\ntenant_store.json", "HR Templates\nemail / outreach", "ATS Candidates JSON\ndata/hr_ats/",
    ]
    for i, label in enumerate(files):
        x = 150 + (i % 2) * 760
        y = 1725 + (i // 2) * 100
        box(d, (x, y, x + 650, y + 70), label, "#ffffff", "#68737d", font(24, bold=True), radius=10, stroke=3)

    arrow(d, (820, 410), (930, 980), "#394789", width=5)
    arrow(d, (1720, 980), (1640, 410), "#68737d", width=5)
    arrow(d, (1240, 1510), (1240, 1600), "#68737d", width=5)

    return save_png(img)


def make_hr_pipeline() -> bytes:
    img = Image.new("RGB", (1800, 2550), "#ffffff")
    d = ImageDraw.Draw(img)
    title(d, "CogniTwin - HR Recruitment Workspace", "ATS-style pipeline with privacy, scoring, supervisor governance, and automation")

    lanes = [
        ("Recruiter Interaction", "#e8f4ff", "#2b74ad",
         ["CV Upload", "Session Init", "Review Analysis", "Evaluate Candidate", "Review ATS Stage", "Approve Outreach"]),
        ("HRAgent Pipeline", "#e8fbf3", "#18b89b",
         ["Text Extraction", "PII Masking", "Intent Classify", "LLM Analysis", "Email / Q Draft", "Session Memory", "n8n Trigger"]),
        ("ATS Scoring & Store", "#f5eafa", "#8e4fa8",
         ["Heuristic CV Score\n6 dims", "Decision Threshold\n>=80/50/0", "Stage Assign\n7 stages", "ATS Persist JSON", "REST Endpoints\n/ats/*"]),
        ("Supervisor Agent", "#fff0df", "#ed7d23",
         ["Format & Name Check", "Decision Consistency", "PII & Tone Check", "Action Eligibility", "PASS / BLOCK Decision"]),
        ("Automation & Output", "#fff9df", "#b49300",
         ["Email Draft Approved", "n8n Email Workflow Triggered", "Recruiter Blocked Report", "ATS Stage Updated", "Audit Log Stored"]),
    ]

    lane_heights = [340, 430, 430, 390, 400]
    y = 210
    for lane_index, (lane_title, fill, outline, items) in enumerate(lanes):
        height = lane_heights[lane_index]
        section(d, (80, y, 1720, y + height), lane_title, fill, outline)
        cols = 3 if len(items) > 5 else 2
        cell_w = 455 if cols == 3 else 700
        start_x = 190 if cols == 3 else 190
        top = y + 115
        for i, item in enumerate(items):
            col = i % cols
            row = i // cols
            x = start_x + col * (cell_w + 70)
            yy = top + row * 102
            box(d, (x, yy, x + cell_w, yy + 72), item, "#ffffff", outline, font(27, bold=True), radius=12, stroke=4)
            if col > 0:
                arrow(d, (x - 70, yy + 36), (x, yy + 36), outline, width=4)
        y += height + 42

    notes = [
        "Privacy gate runs before model interaction.",
        "Scoring and stage decisions are persisted for cross-session ATS queries.",
        "Supervisor validation blocks unsafe or inconsistent outreach before automation.",
    ]
    y_note = 2375
    for i, note in enumerate(notes):
        d.ellipse((130, y_note + i * 44, 150, y_note + i * 44 + 20), fill="#394789")
        left_text(d, (170, y_note - 4 + i * 44), note, font(25), 1450, fill="#29334f")

    return save_png(img)


def update_docx(images: dict[str, bytes], display_sizes: dict[str, tuple[float, float]]) -> None:
    with ZipFile(INPUT) as zin:
        document_xml = zin.read("word/document.xml")
        rels_xml = zin.read("word/_rels/document.xml.rels")

    for _, (prefix, uri) in ET.iterparse(BytesIO(document_xml), events=["start-ns"]):
        ET.register_namespace(prefix or "", uri)

    root = ET.fromstring(document_xml)
    rels = ET.fromstring(rels_xml)
    relmap = {rel.attrib["Id"]: rel.attrib.get("Target", "") for rel in rels}

    for paragraph in root.findall(f".//{qn(W_NS, 'body')}/{qn(W_NS, 'p')}"):
        blip = paragraph.find(f".//{qn(A_NS, 'blip')}")
        if blip is None:
            continue
        rid = blip.attrib.get(qn(R_NS, "embed"))
        target = relmap.get(rid, "")
        if target not in display_sizes:
            continue
        width_in, height_in = display_sizes[target]
        cx = str(round(width_in * EMU_PER_INCH))
        cy = str(round(height_in * EMU_PER_INCH))
        for extent in paragraph.findall(f".//{qn(WP_NS, 'extent')}"):
            extent.set("cx", cx)
            extent.set("cy", cy)
        for extent in paragraph.findall(f".//{qn(PIC_NS, 'spPr')}/{qn(A_NS, 'xfrm')}/{qn(A_NS, 'ext')}"):
            extent.set("cx", cx)
            extent.set("cy", cy)
        p_pr = paragraph.find(qn(W_NS, "pPr"))
        if p_pr is None:
            p_pr = ET.Element(qn(W_NS, "pPr"))
            paragraph.insert(0, p_pr)
        jc = p_pr.find(qn(W_NS, "jc"))
        if jc is None:
            jc = ET.SubElement(p_pr, qn(W_NS, "jc"))
        jc.set(qn(W_NS, "val"), "center")

    updated_document_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with ZipFile(INPUT) as zin, ZipFile(OUTPUT, "w", ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "word/document.xml":
                data = updated_document_xml
            elif item.filename in images:
                data = images[item.filename]
            else:
                data = zin.read(item.filename)
            zout.writestr(item, data)


def main() -> None:
    PREVIEW_DIR.mkdir(exist_ok=True)
    generated = {
        "word/media/image3.png": make_use_case(),
        "word/media/image5.png": make_class_diagram(),
        "word/media/image6.png": make_deployment(),
        "word/media/image7.png": make_hr_pipeline(),
    }
    for filename, data in generated.items():
        (PREVIEW_DIR / Path(filename).name).write_bytes(data)

    display = {}
    for name, data in generated.items():
        image = Image.open(BytesIO(data))
        width_in = 6.0
        height_in = width_in * image.height / image.width
        display[name.replace("word/", "")] = (width_in, height_in)

    update_docx(generated, display)
    print(OUTPUT)
    for target, (width, height) in display.items():
        print(f"{target}: {width:.2f} x {height:.2f} in")


if __name__ == "__main__":
    main()
