"""文件上传 & 知识入库接口 —— 独立模块，不改动原有逻辑。

提供：
  POST /api/v1/knowledge/upload        上传文件到 data/knowledge（保存后立即返回，
                                       后台自动对本次文件做增量入库）
  POST /api/v1/knowledge/ingest        手动触发入库（files 不传 = 全量重建，
                                       传文件名列表 = 增量），立即返回不阻塞
  GET  /api/v1/knowledge/ingest/status 查询后台入库任务状态（前端轮询用）
  GET  /api/v1/knowledge/files         查看已上传文件列表
  DELETE /api/v1/knowledge/files/{name} 删除已上传文件（同步清理向量库）
"""

import asyncio
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.access import (
    DEFAULT_ACCESS,
    is_valid_access,
    load_file_access,
    remove_file_access,
    save_file_access,
)
from src.knowledge import DATA_DIR, delete_source_vectors, ingest_documents

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])

ALLOWED_EXT = {".pdf", ".txt", ".docx"}


class IngestResult(BaseModel):
    document_count: int
    chunk_count: int
    inserted_count: int


class FileInfo(BaseModel):
    name: str
    size: int
    modified: str
    permission: str = DEFAULT_ACCESS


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


# ---------------------------------------------------------------------------
# 后台入库任务调度：单进程内存态（当前部署为单 worker，够用）
# ---------------------------------------------------------------------------
_INGEST_STATE: dict = {
    "running": False,
    "pending_files": set(),   # 排队中的增量文件名
    "pending_full": False,    # 是否排队了全量重建
    "current_files": [],
    "started_at": None,
    "finished_at": None,
    "error": None,
    "result": None,
}
_INGEST_WORKER_TASK: asyncio.Task | None = None


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _schedule_ingest(file_names: list[str] | None) -> bool:
    """调度一次入库任务；已有任务运行中则合并进队列，收尾时自动续跑。

    file_names 为 None 表示全量重建。返回是否新启动了 worker。
    """
    if file_names is None:
        _INGEST_STATE["pending_full"] = True
    else:
        _INGEST_STATE["pending_files"].update(file_names)

    if _INGEST_STATE["running"]:
        return False

    # 先同步标记 running，避免 /ingest/status 在 worker 首次被调度前读到"空闲"
    _INGEST_STATE["running"] = True
    global _INGEST_WORKER_TASK
    _INGEST_WORKER_TASK = asyncio.create_task(_ingest_worker())
    return True


async def _ingest_worker() -> None:
    """后台入库 worker：消化完所有排队请求后退出。

    ingest_documents 是同步 CPU/IO 密集函数，扔到线程池避免阻塞事件循环。
    """
    state = _INGEST_STATE
    loop = asyncio.get_running_loop()
    try:
        while state["pending_full"] or state["pending_files"]:
            if state["pending_full"]:
                # 全量重建覆盖一切增量请求
                state["pending_full"] = False
                state["pending_files"].clear()
                current: list[str] | None = None
                state["current_files"] = ["*"]
            else:
                current = sorted(state["pending_files"])
                state["pending_files"].clear()
                state["current_files"] = current

            # 每轮开始重置结果，避免 /ingest/status 读到上一轮的旧数据
            state.update(result=None, error=None, started_at=_now(), finished_at=None)
            try:
                result = await loop.run_in_executor(None, ingest_documents, current)
                state["result"] = result
            except Exception as exc:  # 后台任务：记录错误供状态接口返回，不向上抛
                state["error"] = str(exc)
    finally:
        state["running"] = False
        state["current_files"] = []
        state["finished_at"] = _now()


@router.post("/upload")
async def upload_files(
    files: list[UploadFile] = File(...),
    permission: str = Form(DEFAULT_ACCESS),
) -> dict:
    """批量上传文件到知识库目录，并记录可检索权限。

    只负责保存文件并调度后台增量入库（仅处理本次上传的文件），立即返回。
    """
    if not is_valid_access(permission):
        raise HTTPException(status_code=400, detail=f"不支持的权限：{permission}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    skipped = []

    for f in files:
        suffix = Path(f.filename or "").suffix.lower()
        if suffix not in ALLOWED_EXT:
            skipped.append(f"{f.filename}（不支持格式）")
            continue

        target = DATA_DIR / f.filename
        # 异步写入文件
        content = await f.read()
        target.write_bytes(content)
        # 同步记录该文件的可检索权限，入库时按此标签写入向量库
        save_file_access(f.filename, permission)
        saved.append(f.filename)

    # 保存成功后调度后台增量入库，只处理本次上传的文件，不让前端等待
    if saved:
        _schedule_ingest(saved)

    return {"saved": saved, "skipped": skipped, "permission": permission}


class IngestRequest(BaseModel):
    # 指定则增量入库这些文件；不传等价于全量重建
    files: list[str] | None = None


@router.post("/ingest", response_model=IngestAccepted)
async def trigger_ingest(payload: IngestRequest | None = None) -> IngestAccepted:
    """手动触发入库，立即返回；进度通过 GET /ingest/status 轮询。"""
    files = payload.files if payload else None
    started = _schedule_ingest(files)
    return IngestAccepted(started=started, files=files or [])


@router.get("/ingest/status", response_model=IngestStatus)
async def ingest_status() -> IngestStatus:
    """查询后台入库任务状态，前端据此轮询进度。"""
    state = _INGEST_STATE
    return IngestStatus(
        running=state["running"],
        pending=bool(state["pending_files"]) or state["pending_full"],
        current_files=list(state["current_files"]),
        started_at=state["started_at"],
        finished_at=state["finished_at"],
        error=state["error"],
        result=state["result"],
    )


@router.get("/files")
async def list_files() -> list[FileInfo]:
    """查看 data/knowledge 目录下的文件列表。"""
    if not DATA_DIR.exists():
        return []
    file_access = load_file_access()
    items = []
    for p in sorted(DATA_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
            stat = p.stat()
            items.append(
                FileInfo(
                    name=p.name,
                    size=stat.st_size,
                    modified=str(stat.st_mtime),
                    permission=file_access.get(p.name, DEFAULT_ACCESS),
                )
            )
    return items


@router.delete("/files/{name}")
async def delete_file(name: str) -> dict:
    """删除文件，并同步清理该文件在向量库里的全部片段。"""
    target = DATA_DIR / name
    if not target.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    target.unlink()
    remove_file_access(name)
    # 数据库删除是同步 IO，扔到线程池避免阻塞事件循环
    loop = asyncio.get_running_loop()
    removed = await loop.run_in_executor(None, delete_source_vectors, name)
    return {"deleted": name, "removed_chunks": removed}
