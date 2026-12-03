import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.rag_graph import ask_rag, stream_rag
from src.deep_agent import ask_deep_agent
from src.upload_api import router as upload_router
from src.knowledge import init_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    # —— 启动阶段：显式初始化向量库，依赖不可用时给出明确提示，
    #    而不是在模块导入阶段静默卡住。
    print("\n[启动] 正在初始化向量库（PostgreSQL + pgvector + Ollama）...")
    try:
        init_vector_store()
        print("[启动] ✅ 向量库初始化完成，服务就绪")
    except Exception as exc:
        print(f"[启动] ❌ 向量库初始化失败：{exc}")
        print(
            "[启动] 请确认 PostgreSQL（含 pgvector 扩展）和 Ollama 已启动，"
            ".env 中 POSTGRES_URL / OLLAMA_BASE_URL 配置正确。"
        )
        # 启动失败仍让服务起来，等依赖恢复后首次检索会再次触发懒加载
    print()
    yield


app = FastAPI(
    title="Enterprise RAG API",
    description="企业 AI 知识库",
    version="1.0.0",
    lifespan=lifespan,
)

# 注册独立的知识库上传路由
app.include_router(upload_router)


class RAGRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # 调用方用户身份：admin 可查全部文档，其他/为空仅可查 public 文档
    user: str | None = None


class ChatMessage(BaseModel):
    # 多轮对话中的单条消息：user 为用户提问，assistant 为历史回答
    role: Literal["user", "assistant"]
    # 历史回答可能较长，上限放宽，避免长答案在下一轮触发 422
    content: str = Field(min_length=1, max_length=20000)


class StreamRAGRequest(RAGRequest):
    # 历史对话按时间顺序排列；不传等价于单轮问答
    history: list[ChatMessage] = Field(default_factory=list)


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
async def rag_ask_stream(request: StreamRAGRequest):

    async def event_generator():
        async for event in stream_rag(
            request.question,
            request.user,
            [message.model_dump() for message in request.history],
        ):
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