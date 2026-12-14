"""Grounded RAG Q&A endpoint (`POST /ask`) supporting JSON and SSE streaming responses."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from uuid import UUID

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from arxivlm.api.deps import ContainerDep, SessionDep
from arxivlm.llm.answer import AnswerResponse, answer_question

router = APIRouter(tags=["ask"])


class AskRequest(BaseModel):
    """Payload for ``POST /ask``."""

    query_id: UUID
    question: str = Field(min_length=1)
    version: int | None = Field(default=None, ge=1)
    version_num: int | None = Field(default=None, ge=1)
    stream: bool = False


@router.post("/ask", response_model=None)
async def ask_dataset_question(
    req: AskRequest,
    session: SessionDep,
    container: ContainerDep,
) -> AnswerResponse | StreamingResponse:
    """Answer a research question strictly grounded in the query's dataset + SQL stats tools."""
    pinned_version = req.version if req.version is not None else req.version_num
    result = await answer_question(
        session,
        req.query_id,
        req.question,
        version_num=pinned_version,
        llm_client=container.get_llm_client(),
        settings=container.settings,
    )
    await session.commit()

    if not req.stream:
        return result

    async def _stream_answer() -> AsyncIterator[str]:
        paragraphs = [p for p in result.answer.split("\n\n") if p]
        for chunk in paragraphs:
            yield f"event: chunk\ndata: {json.dumps({'delta': chunk + '\\n\\n'}, ensure_ascii=False)}\n\n"
        full_payload = result.model_dump(mode="json")
        yield f"event: done\ndata: {json.dumps(full_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _stream_answer(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
