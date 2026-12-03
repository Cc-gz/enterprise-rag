"""知识库接口的请求与响应模型。"""

from pydantic import BaseModel

from src.services.access import DEFAULT_ACCESS


class IngestResult(BaseModel):
    document_count: int
    chunk_count: int
    inserted_count: int


class FileInfo(BaseModel):
    name: str
    size: int
    modified: str
    permission: str = DEFAULT_ACCESS


class IngestRequest(BaseModel):
    # 指定则增量入库这些文件；不传等价于全量重建
    files: list[str] | None = None


class IngestAccepted(BaseModel):
    # True=已启动新的入库任务；False=已有任务在跑，本次请求已排队等待处理
    started: bool
    files: list[str] = []


class IngestStatus(BaseModel):
    running: bool
    # 是否还有排队中的入库请求（含正在运行的任务后续轮次）
    pending: bool
    current_files: list[str] = []
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    result: IngestResult | None = None
