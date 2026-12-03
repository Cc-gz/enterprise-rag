"""RAG 问答接口：普通问答、流式问答、复杂 Agent 问答。"""

import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.api.schemas.rag import (
    RAGRequest,
    RAGResponse,
    StreamRAGRequest,
)
from src.services.deep_agent import ask_deep_agent
from src.services.rag import ask_rag, stream_rag

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


def _sse_data(event: dict) -> str:
    # 统一 SSE 格式；JSON 序列化可安全处理 token 中的换行和中文
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/ask", response_model=RAGResponse)
async def rag_ask(request: RAGRequest):
    return await ask_rag(request.question, request.user)


@router.post("/stream-ask")
async def rag_ask_stream(request: StreamRAGRequest):
    async def event_generator():
        async for event in stream_rag(
            request.question,
            request.user,
            [message.model_dump() for message in request.history],
        ):
            yield _sse_data(event)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # 防止反向代理缓冲，保证逐段输出
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/complex-cask", response_model=RAGResponse)
async def rag_complex_ask(request: RAGRequest):
    return await ask_deep_agent(request.question, request.user)
