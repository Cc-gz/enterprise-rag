from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.rag_graph import ask_rag
from src.deep_agent import ask_deep_agent

app = FastAPI(
    title="Enterprise RAG API",
    description="企业 AI 知识库",
    version="1.0.0",
)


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
def rag_ask(request: RAGRequest):
    result = ask_rag(request.question, request.user)
    return result


@app.post(
    "/api/v1/rag/complex-cask",
    response_model=RAGResponse,
)
def rag_complex_ask(request: RAGRequest):
    result = ask_deep_agent(request.question, request.user)
    return result