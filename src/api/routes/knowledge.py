"""知识库接口：文件上传、入库调度、状态查询、文件管理。"""

import asyncio
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.api.schemas.knowledge import (
    FileInfo,
    IngestAccepted,
    IngestRequest,
    IngestStatus,
)
from src.core.config import ALLOWED_EXT, DATA_DIR
from src.services.access import (
    DEFAULT_ACCESS,
    is_valid_access,
    load_file_access,
    remove_file_access,
    save_file_access,
)
from src.services.ingest_task import ingest_status_snapshot, schedule_ingest
from src.services.knowledge import delete_source_vectors

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])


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
        content = await f.read()
        target.write_bytes(content)
        # 同步记录该文件的可检索权限，入库时按此标签写入向量库
        save_file_access(f.filename, permission)
        saved.append(f.filename)

    # 保存成功后调度后台增量入库，只处理本次上传的文件，不让前端等待
    if saved:
        schedule_ingest(saved)

    return {"saved": saved, "skipped": skipped, "permission": permission}


@router.post("/ingest", response_model=IngestAccepted)
async def trigger_ingest(payload: IngestRequest | None = None) -> IngestAccepted:
    """手动触发入库，立即返回；进度通过 GET /ingest/status 轮询。"""
    files = payload.files if payload else None
    started = schedule_ingest(files)
    return IngestAccepted(started=started, files=files or [])


@router.get("/ingest/status", response_model=IngestStatus)
async def ingest_status() -> IngestStatus:
    """查询后台入库任务状态，前端据此轮询进度。"""
    return IngestStatus(**ingest_status_snapshot())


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
