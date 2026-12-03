import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.rag_graph import ask_rag, stream_rag
from src.deep_agent import ask_deep_agent
from src.upload_api import router as upload_router

app = FastAPI(
    title="Enterprise RAG API",
    description="企业 AI 知识库",
    version="1.0.0",
)

# 注册独立的知识库上传路由
app.include_router(upload_router)


class RAGRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # 调用方用户身份：admin 可查全部文档，其他/为空仅可查 public 文档
    user: str | None = None


class SourceItem(BaseModel):
    index: int
    file_name: str
    source: str
    page: int | None = None


class RAGResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]


@app.get("/")
async def root():
    return {"msg": "服务正常，请访问 /docs 查看接口文档"}

@app.post(
    "/api/v1/rag/ask",
    response_model=RAGResponse,
)
async def rag_ask(request: RAGRequest):
    result = await ask_rag(request.question, request.user)
    return result

def sse_data(event: dict) -> str:
    # 统一 SSE 格式；JSON 序列化可安全处理 token 中的换行和中文
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.post("/api/v1/rag/stream-ask")
async def rag_ask_stream(request: RAGRequest):

    async def event_generator():
        async for event in stream_rag(request.question, request.user):
            yield sse_data(event)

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


@app.post(
    "/api/v1/rag/complex-cask",
    response_model=RAGResponse,
)
async def rag_complex_ask(request: RAGRequest):
    result = await ask_deep_agent(request.question, request.user)
    return result