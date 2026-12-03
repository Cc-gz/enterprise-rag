"""文件上传 & 知识入库接口 —— 独立模块，不改动原有逻辑。

提供：
  POST /api/v1/knowledge/upload      上传文件到 data/knowledge
  POST /api/v1/knowledge/ingest      触发入库（解析 + 向量化写入 PGVector）
  GET  /api/v1/knowledge/files       查看已上传文件列表
  DELETE /api/v1/knowledge/files/{name} 删除已上传文件（同步清理向量库）
"""

import asyncio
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


@router.post("/upload")
async def upload_files(
    files: list[UploadFile] = File(...),
    permission: str = Form(DEFAULT_ACCESS),
) -> dict:
    """批量上传文件到知识库目录，并记录可检索权限。"""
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

    return {"saved": saved, "skipped": skipped, "permission": permission}


@router.post("/ingest", response_model=IngestResult)
async def trigger_ingest() -> IngestResult:
    """触发全量知识入库（把 data/knowledge 里的文件解析切分写入向量库）。"""
    # ingest_documents 是同步 CPU/IO 密集函数，扔到线程池避免阻塞事件循环
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, ingest_documents)
    return IngestResult(**result)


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
