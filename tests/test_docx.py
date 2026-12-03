"""DOCX 入库链路测试：正文解析 + 继承上传时记录的权限档位。"""

import importlib
import sys
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

DOCX_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>
</w:document>
"""


def make_docx(path: Path, text: str) -> None:
    """生成只含一个段落的最小 docx，供解析测试使用。"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", DOCX_XML.format(text=text))


@pytest.fixture
def knowledge_module(monkeypatch):
    """隔离向量库初始化，只验证文件加载与权限打标签。"""
    monkeypatch.setenv(
        "POSTGRES_URL",
        "postgresql+psycopg://user:pass@localhost:5432/test",
    )
    # 避免导入模块时真实连接 Postgres
    monkeypatch.setattr("langchain_postgres.PGEngine", MagicMock())
    monkeypatch.setattr("langchain_postgres.PGVectorStore", MagicMock())
    sys.modules.pop("src.services.knowledge", None)

    module = importlib.import_module("src.services.knowledge")
    yield module
    sys.modules.pop("src.services.knowledge", None)


def test_load_documents_reads_docx(knowledge_module, tmp_path, monkeypatch):
    make_docx(tmp_path / "制度.docx", "员工报销制度")
    monkeypatch.setattr(knowledge_module, "DATA_DIR", tmp_path)

    documents = knowledge_module.load_documents()

    assert len(documents) == 1
    assert "员工报销制度" in documents[0].page_content
    assert Path(documents[0].metadata["source"]).name == "制度.docx"


def test_ingest_docx_inherits_file_access(
    knowledge_module,
    tmp_path,
    monkeypatch,
):
    make_docx(tmp_path / "制度.docx", "员工报销制度")
    monkeypatch.setattr(knowledge_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(
        knowledge_module,
        "load_file_access",
        lambda: {"制度.docx": "regular"},
    )
    # 避免入库前清理旧向量时连接真实数据库
    monkeypatch.setattr(knowledge_module, "delete_source_vectors", lambda name: 0)

    vector_store = MagicMock()
    vector_store.add_documents.return_value = ["chunk-id"]
    # get_vector_store() 读取模块级 _vector_store 缓存，这里直接注入替身
    monkeypatch.setattr(knowledge_module, "_vector_store", vector_store)

    result = knowledge_module.ingest_documents()

    chunks = vector_store.add_documents.call_args.kwargs["documents"]
    assert result["inserted_count"] == 1
    assert chunks
    assert all(chunk.metadata["access_level"] == "regular" for chunk in chunks)
