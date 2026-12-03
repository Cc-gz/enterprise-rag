"""文件上传 & 知识入库接口 —— 独立模块，不改动原有逻辑。

提供：
  POST /api/v1/knowledge/upload      上传文件到 data/knowledge
  POST /api/v1/knowledge/ingest      触发入库（解析 + 向量化写入 PGVector）
  GET  /api/v1/knowledge/files       查看已上传文件列表
  DELETE /api/v1/knowledge/files/{name} 删除已上传文件（不删向量库）
"""

import asyncio
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.knowledge import DATA_DIR, ingest_documents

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


@router.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)) -> dict:
    """批量上传文件到知识库目录。"""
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
        saved.append(f.filename)

    return {"saved": saved, "skipped": skipped}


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
    items = []
    for p in sorted(DATA_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
            stat = p.stat()
            items.append(
                FileInfo(
                    name=p.name,
                    size=stat.st_size,
                    modified=str(stat.st_mtime),
                )
            )
    return items


@router.delete("/files/{name}")
async def delete_file(name: str) -> dict:
    """从 data/knowledge 删除文件（注意：不会自动清掉向量库里已入库的片段）。"""
    target = DATA_DIR / name
    if not target.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    target.unlink()
    return {"deleted": name, "hint": "如需清理向量库，请手动操作"}
