import asyncio
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv(override=True)

from fastapi import FastAPI, HTTPException

from src.services.api.cockpit_routes import cockpit_router
from src.services.api.project_routes import project_router
from src.services.api.product_backlog_routes import product_backlog_router
from src.services.api.generated_project_routes import generated_project_router
from src.services.api.student_routes import student_router
from src.services.api.student_agent_routes import student_agent_router
from src.services.api.student_google_routes import student_google_router
from src.services.api.student_imap_routes import student_imap_router
from src.services.api.personal_po_routes import personal_po_router
from src.services.api.openai_routes import openai_router
from src.services.api.hr_router import hr_router
from src.services.api.hr_auth_router import hr_auth_router
from src.core.session_store import SESSION_STORE

logger = logging.getLogger("cognitwin.bootstrap")

SEED_FILE = "src/data/masked/footprints_masked.txt"


def _seed_academic_memory() -> None:
    """Populate the academic ChromaDB collection if it is empty."""
    from src.database.chroma_manager import db_manager
    count = db_manager.collection.count()
    if count > 0:
        logger.info("[BOOTSTRAP] academic_memory already has %d records — skipping ingest.", count)
        return
    logger.info("[BOOTSTRAP] academic_memory is empty — starting ingest from %s", SEED_FILE)
    try:
        from src.database.bulk_ingest import bulk_ingest_masked_data
        bulk_ingest_masked_data(SEED_FILE)
        new_count = db_manager.collection.count()
        logger.info("[BOOTSTRAP] Ingest completed — %d records now in academic_memory.", new_count)
    except Exception:
        logger.exception("[BOOTSTRAP] Ingest failed — student memory will be empty until next restart.")


def _init_hr_db() -> None:
    try:
        from src.pipeline.hr.db import init_db  # noqa: PLC0415
        init_db(migrate=True)
    except Exception as _db_exc:
        logger.warning("[STARTUP] HR DB init failed (non-fatal): %s", _db_exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Run heavy startup work in a thread so the server accepts requests immediately.
    # /health passes before these complete — Docker healthcheck won't timeout.
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _seed_academic_memory)
    loop.run_in_executor(None, _init_hr_db)
    yield


app = FastAPI(title="CogniTwin API", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/sessions/{session_id:path}")
async def get_session(session_id: str):
    record = SESSION_STORE.get_session(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return record


@app.get("/sessions/{session_id:path}/children")
async def get_session_children(session_id: str):
    children = SESSION_STORE.list_children(session_id)
    return {"session_id": session_id, "children": children}


@app.get("/sessions")
async def list_sessions(n: int = 20):
    return {"sessions": SESSION_STORE.recent(n)}


app.include_router(hr_auth_router, prefix="/api/hr/auth")
app.include_router(hr_router, prefix="/api/hr")
app.include_router(cockpit_router)
app.include_router(project_router)
app.include_router(product_backlog_router)
app.include_router(generated_project_router)
app.include_router(student_router)
app.include_router(student_agent_router)
app.include_router(student_google_router)
app.include_router(student_imap_router)
app.include_router(personal_po_router)
app.include_router(openai_router)
