"""RAG 问答接口的请求与响应模型。"""

from typing import Literal

from pydantic import BaseModel, Field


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
