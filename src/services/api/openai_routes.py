from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from fastapi.responses import Response, StreamingResponse
import asyncio
import hashlib
import json
import logging
import time
import traceback as _tb

from src.services.api.pipeline import process_user_message
from src.services.api.model_access import get_role, get_models_for_role, is_model_allowed
from src.services.api.attachment_extractor import extract_from_messages
from src.pipeline.shared import DEFAULT_MODEL

logger = logging.getLogger(__name__)

openai_router = APIRouter()

# Maximum wall-clock time for any single pipeline run (seconds).
#
# Worst-case call count (with MAX_REDO=2 per stage):
#   PO decompose_goal  (1 + 2 REDO) = 3
#   PO generate_stories(1 + 2 REDO) = 3
#   SM _sm_chat        (1, no REDO) = 1
#   Dev generate()     (1 + 2 REDO) = 3
#   PO final review    (1 + 2 REDO) = 3
#   ─────────────────────────────────
#   Total worst-case                = 13 LLM calls
#
# At ~114 s/call (local Ollama on CPU): 13 × 114 ≈ 1 482 s
# Best-case (no REDO):                   5 × 114 ≈   570 s
#
# 1 800 s (30 min) covers worst-case REDO with ~5 min spare.
_PIPELINE_TIMEOUT = 1800.0

# How often to send an SSE keepalive comment while waiting for the pipeline.
# Must be shorter than LibreChat's inactivity timeout (~120 s).
# 20 s gives a 6× safety margin.
_KEEPALIVE_INTERVAL = 20.0


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    stream: Optional[bool] = False
    session_id: Optional[str] = None

    class Config:
        extra = "allow"   # capture LibreChat-specific fields (files, tool_resources, …)


class SprintRunRequest(BaseModel):
    goal: str
    reset_state: Optional[bool] = False


class FeedbackRequest(BaseModel):
    task_id: str
    action: str                                      # accept | reject | change_request
    reason: Optional[str] = ""
    failed_acceptance_criteria: Optional[List[str]] = None


def _derive_session_id(req: "ChatCompletionRequest") -> str:
    """Return a stable session ID.

    Priority:
      1. Explicit session_id in the request body.
      2. Deterministic hash of first user message + model name.
    """
    if req.session_id:
        return req.session_id.strip()
    first_user = ""
    for m in req.messages or []:
        if m.get("role") == "user":
            first_user = str(m.get("content", ""))
            break
    seed = f"{req.model or 'default'}::{first_user[:200]}"
    return "conv-" + hashlib.sha256(seed.encode()).hexdigest()[:16]


def _make_chunk(chat_id: str, now: int, model: str, delta: dict, finish_reason=None) -> str:
    """Build a single SSE data line from a delta dict."""
    payload = {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": now,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@openai_router.get("/v1/models")
async def list_models(request: Request):
    """Return only the models the caller is authorised to see.

    Role is derived from the Authorization: Bearer <api_key> header.
    The api_key comes from librechat.yaml endpoint → apiKey field.

    student role  → cognitwin-student-llm, llama3.2
    agile role    → cognitwin-product-owner, cognitwin-scrum,
                    cognitwin-developer, cognitwin-composer
    admin role    → all of the above
    unknown key   → treated as student (most restrictive fallback)
    """
    role = get_role(request)
    visible = get_models_for_role(role)
    now = int(time.time())
    payload = {
        "object": "list",
        "data": [
            {
                "id":       m["id"],
                "object":   "model",
                "created":  now,
                "owned_by": "cognitwin",
            }
            for m in visible
        ],
    }
    logger.info(
        "openai-routes: GET /v1/models  role=%s  count=%d",
        role, len(visible),
    )
    return Response(
        content=json.dumps(payload, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
    )


@openai_router.post("/v1/sprint/run")
async def sprint_run(req: SprintRunRequest, request: Request):
    """Debug endpoint: invoke run_sprint(goal) directly, bypassing LibreChat.

    Role gate: same as /v1/chat/completions for model "cognitwin-sprint"
    (agile or admin role required).

    Body:
      {"goal": "<free-text goal>", "reset_state": false}

    Returns the sprint_bridge summary dict plus the full SprintResult fields.
    """
    role = get_role(request)
    if not is_model_allowed(role, "cognitwin-sprint"):
        raise HTTPException(
            status_code=403,
            detail=f"Role {role!r} cannot invoke /v1/sprint/run.",
        )

    loop = asyncio.get_running_loop()

    def _invoke() -> dict:
        from src.services.api.sprint_bridge import run_sprint_for_ui  # noqa: PLC0415
        # isolated=req.reset_state: full state reset when requested; default False
        # so /v1/sprint/run preserves state across successive API calls unless
        # the caller explicitly passes "reset_state": true.
        return run_sprint_for_ui(req.goal, isolated=req.reset_state)

    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(None, _invoke),
            timeout=_PIPELINE_TIMEOUT,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Sprint run timed out.")
    except Exception as exc:
        logger.error("sprint-run: failure: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Sprint run failed: {exc}")

    return Response(
        content=json.dumps(result, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
    )


@openai_router.post("/v1/feedback")
async def task_feedback(req: FeedbackRequest, request: Request):
    """Apply human feedback (accept / reject / change_request) to a sprint task.

    Role gate: agile or admin role required (same as /v1/sprint/run).

    Body:
      {
        "task_id": "T-002",
        "action":  "reject",
        "reason":  "Delete button does not remove the task",
        "failed_acceptance_criteria": ["User can delete a task"]
      }

    Supported actions
    -----------------
    accept         — mark task as human-accepted; add to increment when ac_validated.
    reject         — reopen task; clear ac_validated; remove from increment.
    change_request — reopen task; record revision hint; remove from increment.

    Returns {"ok": bool, "message": str, "task": dict | None}
    """
    role = get_role(request)
    if not is_model_allowed(role, "cognitwin-sprint"):
        raise HTTPException(
            status_code=403,
            detail=f"Role {role!r} cannot invoke /v1/feedback.",
        )

    from src.pipeline.scrum_team.sprint_state_store import SprintStateStore  # noqa: PLC0415

    result = SprintStateStore().apply_human_feedback(
        task_id=req.task_id,
        action=req.action,
        reason=req.reason or "",
        actor="human",
        failed_acceptance_criteria=req.failed_acceptance_criteria,
    )

    status_code = 200 if result["ok"] else 422
    return Response(
        content=json.dumps(result, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
        status_code=status_code,
    )


@openai_router.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    # 0) Role-based access control — enforced before any pipeline work.
    #    Rejects requests where the model name does not match the caller's role,
    #    even if the model name was guessed manually (e.g. a student typing
    #    "cognitwin-product-owner" into the LibreChat model field).
    role  = get_role(request)
    model = req.model or DEFAULT_MODEL

    print(f"DEBUG: ENTERED /v1/chat/completions  role={role!r}  model={model!r}  stream={req.stream}", flush=True)

    if not is_model_allowed(role, model):
        print(f"DEBUG: ACCESS DENIED  role={role!r}  model={model!r}", flush=True)
        logger.warning(
            "openai-routes: access denied  role=%s  model=%r",
            role, model,
        )
        raise HTTPException(
            status_code=403,
            detail=(
                f"Model '{model}' is not accessible for your role ('{role}'). "
                "Contact your administrator if you believe this is an error."
            ),
        )

    logger.info(
        "openai-routes: POST /v1/chat/completions  role=%s  model=%r",
        role, model,
    )

    # 1) Extract the most recent user message (multimodal-aware)
    #
    # content can be a plain string (text-only) or a list of content parts
    # (OpenAI multimodal format).  We always normalise to a plain string so
    # the rest of the pipeline never sees a list.
    user_text       = ""
    attachment_text = ""
    attachment_meta: dict = {}

    for _m in reversed(req.messages or []):
        if _m.get("role") != "user":
            continue
        _content = _m.get("content", "") or ""
        if isinstance(_content, str):
            user_text = _content
        elif isinstance(_content, list):
            _text_parts: list[str] = []
            for _part in _content:
                if isinstance(_part, dict) and _part.get("type") == "text":
                    _text_parts.append(_part.get("text", ""))
            user_text = " ".join(_text_parts)
        else:
            user_text = str(_content)
        break

    # Debug: log full request structure so we can see what LibreChat actually sends
    if "hr" in model.lower():
        try:
            _req_dict = req.model_dump()
        except AttributeError:
            _req_dict = req.dict()
        _top_keys = [k for k, v in _req_dict.items() if v is not None and k != "messages"]
        print(f"DEBUG: REQUEST_TOP_LEVEL_KEYS = {_top_keys}", flush=True)

        _last_msg = next(
            (m for m in reversed(req.messages or []) if m.get("role") == "user"),
            None,
        )
        if _last_msg is not None:
            _lc = _last_msg.get("content")
            print(f"DEBUG: MESSAGE_CONTENT_TYPE = {type(_lc).__name__}", flush=True)
            if isinstance(_lc, list):
                _part_types = [
                    p.get("type", "?") if isinstance(p, dict) else type(p).__name__
                    for p in _lc
                ]
                print(f"DEBUG: CHAT_COMPLETION_MULTIMODAL_CONTENT part_types={_part_types}", flush=True)
            else:
                print(f"DEBUG: CHAT_COMPLETION_TEXT_ONLY len={len(user_text)}", flush=True)

    # 2) For the HR model: scan messages for a base64 file attachment and extract text
    if "hr" in model.lower():
        attachment_text, attachment_meta = extract_from_messages(req.messages or [], model)
        if attachment_meta.get("filename") or attachment_meta.get("mime_type"):
            _fn  = attachment_meta.get("filename", "")
            _fmt = attachment_meta.get("format",   "?")
            _mi  = attachment_meta.get("mime_type", "?")
            print(
                f"DEBUG: HR_ATTACHMENT_DETECTED filename={_fn!r} fmt={_fmt!r} mime={_mi!r}",
                flush=True,
            )
        if attachment_text:
            _chars = attachment_meta.get("chars", len(attachment_text))
            print(f"DEBUG: HR_ATTACHMENT_TEXT_EXTRACTED chars={_chars}", flush=True)
            user_text = user_text.rstrip() + "\n\n[Uploaded CV text]\n" + attachment_text
        elif attachment_meta.get("format") == "unsupported":
            _mime = attachment_meta.get("mime_type", "bilinmiyor")
            user_text = (
                user_text.rstrip()
                + f"\n\n[Desteklenmeyen dosya formatı: {_mime}. "
                f"Desteklenen formatlar: PDF, DOCX, TXT.]"
            )

    session_id = _derive_session_id(req)

    def _run_pipeline() -> dict:
        """Synchronous pipeline wrapper — runs in a thread executor."""
        result = process_user_message(
            user_text,
            model=model,
            messages=req.messages,
            session_id=session_id,
            attachment_meta=attachment_meta if attachment_meta else None,
        )
        return result if isinstance(result, dict) else {"answer": str(result)}

    def _extract_answer(result: dict) -> tuple[str, dict]:
        answer = result.get("answer", "")
        if not isinstance(answer, str):
            answer = str(answer)
        if not answer.strip():
            answer = "Hata: Boş yanıt döndü."
        return answer, result.get("workflow_meta") or {}

    # ── STREAMING path ────────────────────────────────────────────────────────
    #
    # Why this structure matters:
    #   The agile workflow makes 5+ sequential LLM calls and takes 3-10 minutes.
    #   If we call process_user_message() BEFORE returning StreamingResponse,
    #   the ASGI event loop is blocked and LibreChat gets zero SSE bytes for
    #   the entire duration, triggering its inactivity timeout (~120 s).
    #
    # Fix:
    #   1. Return StreamingResponse immediately so HTTP headers reach LibreChat.
    #   2. Inside gen(), yield the role chunk first so LibreChat shows activity.
    #   3. Submit the pipeline to run_in_executor (releases the event loop).
    #   4. Poll with asyncio.shield + short timeout, yielding SSE comment
    #      keepalives every _KEEPALIVE_INTERVAL seconds.
    #      SSE comments (": …\n\n") are invisible to the user but keep the
    #      TCP connection alive, preventing LibreChat's "terminated" abort.
    #   5. When the pipeline finishes, stream content word-by-word.
    #
    if req.stream:
        async def gen():
            now_     = int(time.time())
            chat_id_ = f"chatcmpl-{now_}"

            # Role chunk — arrives in < 1 s, prevents immediate timeout
            yield _make_chunk(chat_id_, now_, model, {"role": "assistant"})
            await asyncio.sleep(0)  # flush to LibreChat before blocking work starts

            # Submit synchronous pipeline to thread executor.
            # asyncio.get_running_loop() is the correct modern API (3.10+).
            loop = asyncio.get_running_loop()
            future = loop.run_in_executor(None, _run_pipeline)

            final_answer = ""
            elapsed      = 0.0

            while elapsed < _PIPELINE_TIMEOUT:
                try:
                    # asyncio.shield keeps the executor future alive even when
                    # wait_for raises TimeoutError after _KEEPALIVE_INTERVAL.
                    result = await asyncio.wait_for(
                        asyncio.shield(future),
                        timeout=_KEEPALIVE_INTERVAL,
                    )
                    # Pipeline completed — break out of the polling loop
                    final_answer, _ = _extract_answer(result)
                    logger.info(
                        "openai-routes: pipeline done in %.0f s  session=%s",
                        elapsed, session_id,
                    )
                    break

                except asyncio.TimeoutError:
                    # Not done yet — send an SSE comment to keep the connection
                    # alive.  Comments are invisible in LibreChat but prevent
                    # the browser/fetch client from aborting the SSE stream.
                    elapsed += _KEEPALIVE_INTERVAL
                    yield f": keepalive {int(elapsed)}s\n\n"
                    logger.debug(
                        "openai-routes: keepalive sent  elapsed=%.0f s  session=%s",
                        elapsed, session_id,
                    )
                    continue

                except Exception as exc:
                    print(f"=== openai-routes: streaming pipeline exception  session={session_id} ===", flush=True)
                    _tb.print_exc()
                    final_answer = f"Pipeline Hatası: {exc}"
                    break
            else:
                # Total timeout exceeded
                final_answer = (
                    "⚠ Workflow zaman aşımına uğradı (10 dakika). "
                    "Lütfen isteği daha kısa tutun veya daha sonra tekrar deneyin."
                )
                logger.warning(
                    "openai-routes: pipeline timeout (%.0f s)  session=%s",
                    _PIPELINE_TIMEOUT, session_id,
                )

            # Stream content word-by-word so LibreChat renders progressively
            words = final_answer.split(" ")
            for i, word in enumerate(words):
                token = word if i == 0 else " " + word
                yield _make_chunk(chat_id_, now_, model, {"content": token})
                await asyncio.sleep(0.01)

            # Close the SSE stream cleanly
            yield _make_chunk(chat_id_, now_, model, {}, finish_reason="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control":     "no-cache",
                "Connection":        "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ── NON-STREAMING path ────────────────────────────────────────────────────
    # Also run in executor so the event loop is not blocked for 3-10 minutes.
    loop = asyncio.get_running_loop()
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(None, _run_pipeline),
            timeout=_PIPELINE_TIMEOUT,
        )
        final_answer, workflow_meta = _extract_answer(result)
    except asyncio.TimeoutError:
        final_answer  = (
            "⚠ Workflow zaman aşımına uğradı (10 dakika). "
            "Lütfen isteği daha kısa tutun veya daha sonra tekrar deneyin."
        )
        workflow_meta = {}
    except Exception as exc:
        print(f"=== openai-routes: non-streaming pipeline exception  session={session_id} ===", flush=True)
        _tb.print_exc()
        final_answer  = f"Pipeline Hatası: {exc}"
        workflow_meta = {}

    now_    = int(time.time())
    chat_id = f"chatcmpl-{now_}"

    child_sessions = workflow_meta.get("child_sessions", [])
    session_info: dict = {
        "session_id":     session_id,
        "child_sessions": child_sessions,
    }

    response_payload = {
        "id": chat_id,
        "object": "chat.completion",
        "created": now_,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": final_answer},
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "cognitwin_session": session_info,
    }

    return Response(
        content=json.dumps(response_payload, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
    )
