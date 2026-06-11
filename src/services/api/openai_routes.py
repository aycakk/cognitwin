from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from src.pipeline.shared import DEFAULT_MODEL
from src.services.api.attachment_extractor import extract_from_messages
from src.services.api.pipeline import process_user_message

logger = logging.getLogger(__name__)

openai_router = APIRouter(tags=["openai"])

_PIPELINE_TIMEOUT_SECONDS = 1800.0
_KEEPALIVE_INTERVAL_SECONDS = 20.0

_MODEL_CATALOG: dict[str, list[str]] = {
    "student": [
        "cognitwin-student-llm",
    ],
    "agile": [
        "cognitwin-product-owner",
        "cognitwin-scrum",
        "cognitwin-developer",
        "cognitwin-composer",
        "cognitwin-buyer",
    ],
    "admin": [
        "cognitwin-student-llm",
        "cognitwin-product-owner",
        "cognitwin-scrum",
        "cognitwin-developer",
        "cognitwin-composer",
        "cognitwin-buyer",
        "cognitwin-hr",
    ],
}


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: list[dict[str, Any]]
    stream: Optional[bool] = False
    session_id: Optional[str] = None


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("authorization", "").strip()
    if not auth_header.lower().startswith("bearer "):
        return ""
    return auth_header[7:].strip()


def _resolve_role(token: str) -> str:
    student_key = os.getenv("COGNITWIN_STUDENT_KEY", "cognitwin-student")
    agile_key = os.getenv("COGNITWIN_AGILE_KEY", "cognitwin-agile")
    admin_key = os.getenv("COGNITWIN_ADMIN_KEY", "cognitwin-admin")
    if token == student_key:
        return "student"
    if token == agile_key:
        return "agile"
    if token == admin_key:
        return "admin"
    if token in {"cognitwin", "cognitwin-api"}:
        return "admin"
    return "admin"


def _models_for_role(role: str) -> list[str]:
    if role == "student":
        return _MODEL_CATALOG["student"]
    if role == "agile":
        return _MODEL_CATALOG["agile"]
    return _MODEL_CATALOG["admin"]


def _is_model_allowed(role: str, model: str) -> bool:
    if not model:
        return True
    allowed = _models_for_role(role)
    model_normalized = model.strip().lower()
    return any(candidate.lower() == model_normalized for candidate in allowed)


def _derive_session_id(req: ChatCompletionRequest) -> str:
    if req.session_id:
        return req.session_id.strip()
    first_user = ""
    for message in req.messages or []:
        if message.get("role") == "user":
            content = message.get("content", "")
            first_user = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            break
    seed = f"{req.model or DEFAULT_MODEL}::{first_user[:200]}"
    return "conv-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def _make_chunk(chat_id: str, now_ts: int, model: str, delta: dict[str, Any], finish_reason: str | None = None) -> str:
    payload = {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": now_ts,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _extract_latest_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages or []):
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_value = part.get("text", "")
                    if text_value:
                        text_parts.append(str(text_value))
            return "\n".join(text_parts).strip()
    return ""


def _run_pipeline_sync(req: ChatCompletionRequest, session_id: str) -> dict[str, Any]:
    model = req.model or DEFAULT_MODEL
    user_text = _extract_latest_user_text(req.messages)
    attachment_text, attachment_meta = extract_from_messages(req.messages, model=model)
    if attachment_text:
        user_text = f"{user_text}\n\n{attachment_text}".strip()
    result = process_user_message(
        user_text=user_text,
        model=model,
        messages=req.messages,
        session_id=session_id,
        attachment_meta=attachment_meta or None,
    )
    return result if isinstance(result, dict) else {"answer": str(result)}


def _extract_answer_and_meta(result: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    answer = result.get("answer", "")
    if not isinstance(answer, str):
        answer = str(answer)
    if not answer.strip():
        answer = "Hata: Boş yanıt döndü."
    workflow_meta = result.get("workflow_meta") or {}
    if not isinstance(workflow_meta, dict):
        workflow_meta = {}
    return answer, workflow_meta


@openai_router.get("/v1/models")
async def list_models(request: Request):
    role = _resolve_role(_extract_bearer_token(request))
    now_ts = int(time.time())
    payload = {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": now_ts,
                "owned_by": "cognitwin",
            }
            for model_id in _models_for_role(role)
        ],
    }
    return Response(
        content=json.dumps(payload, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
    )


@openai_router.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    role = _resolve_role(_extract_bearer_token(request))
    model = req.model or DEFAULT_MODEL
    if not _is_model_allowed(role, model):
        raise HTTPException(
            status_code=403,
            detail=f"Model '{model}' bu erişim anahtarı için yetkili değil.",
        )

    session_id = _derive_session_id(req)

    if req.stream:
        async def gen():
            now_ts = int(time.time())
            chat_id = f"chatcmpl-{now_ts}"
            yield _make_chunk(chat_id, now_ts, model, {"role": "assistant"})
            await asyncio.sleep(0)

            loop = asyncio.get_running_loop()
            future = loop.run_in_executor(None, _run_pipeline_sync, req, session_id)
            elapsed = 0.0
            final_answer = ""

            while elapsed < _PIPELINE_TIMEOUT_SECONDS:
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(future),
                        timeout=_KEEPALIVE_INTERVAL_SECONDS,
                    )
                    final_answer, _ = _extract_answer_and_meta(result)
                    break
                except asyncio.TimeoutError:
                    elapsed += _KEEPALIVE_INTERVAL_SECONDS
                    yield f": keepalive {int(elapsed)}s\n\n"
                    continue
                except Exception as exc:
                    logger.exception("openai-routes stream pipeline error")
                    final_answer = f"Pipeline Hatası: {exc}"
                    break
            else:
                final_answer = "⚠ Workflow zaman aşımına uğradı. Lütfen daha sonra tekrar deneyin."

            for index, word in enumerate(final_answer.split(" ")):
                token = word if index == 0 else " " + word
                yield _make_chunk(chat_id, now_ts, model, {"content": token})
                await asyncio.sleep(0.01)

            yield _make_chunk(chat_id, now_ts, model, {}, finish_reason="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    loop = asyncio.get_running_loop()
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(None, _run_pipeline_sync, req, session_id),
            timeout=_PIPELINE_TIMEOUT_SECONDS,
        )
        final_answer, workflow_meta = _extract_answer_and_meta(result)
    except asyncio.TimeoutError:
        final_answer = "⚠ Workflow zaman aşımına uğradı. Lütfen daha sonra tekrar deneyin."
        workflow_meta = {}
    except Exception as exc:
        logger.exception("openai-routes pipeline error")
        final_answer = f"Pipeline Hatası: {exc}"
        workflow_meta = {}

    now_ts = int(time.time())
    payload = {
        "id": f"chatcmpl-{now_ts}",
        "object": "chat.completion",
        "created": now_ts,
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
        "cognitwin_session": {
            "session_id": session_id,
            "child_sessions": workflow_meta.get("child_sessions", []),
        },
    }
    return Response(
        content=json.dumps(payload, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
    )
