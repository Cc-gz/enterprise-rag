import asyncio
import os
from pathlib import Path
from threading import Thread
from dotenv import load_dotenv

from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    DirectoryLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import create_async_engine

from src.access import access_level_for_source, build_access_filter, load_file_access

load_dotenv()

# 定义知识库文件夹位置
DATA_DIR = Path("data/knowledge")
# 定义数据库里面的表名字，向量和文字都存在这张表里
TABLE_NAME = "enterprise_knowledge"
# 定义向量的长度
VECTOR_SIZE = 768
# 拿到.env 里面写的 POSTGRES_URL，后面用来连数据库
POSTGRES_URL = os.environ["POSTGRES_URL"]

# LangChain 官方 Ollama Embeddings
embeddings = OllamaEmbeddings(
    # 先去.env 看有没有指定向量化模型；如果没写，默认就用 `nomic-embed-text`
    model=os.getenv(
        "OLLAMA_EMBEDDING_MODEL",
        "nomic-embed-text",
    ),
    # Ollama 服务的地址，默认就是本机 11434 端口（ollama 默认端口）
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ),
)


# asyncio.SelectorEventLoop()：创建一个 Selector 事件循环，避免使用 Windows 默认的 Proactor 事件循环
loop = asyncio.SelectorEventLoop()
# Thread(...).start()：在后台线程持续运行这个事件循环，不阻塞主线程
Thread(target=loop.run_forever, daemon=True).start()
# 创建数据库连接引擎，拿着刚才拿到的数据库地址，打通 Python 程序和 Postgres 数据库之间的通道
# 保留 async_engine 引用，向量清理时复用同一个连接池和事件循环
# connect_args 限制连接超时，端口/地址配错时快速失败而不是静默等几十秒
async_engine = create_async_engine(
    POSTGRES_URL,
    connect_args={"connect_timeout": 5},
)
engine = PGEngine.from_engine(
    async_engine,
    loop=loop,
)

# 向量库实例，由 init_vector_store() 懒加载后赋值；模块级不阻塞
_vector_store: PGVectorStore | None = None


def init_vector_store() -> PGVectorStore:
    """显式初始化向量库（建表 + 创建 PGVectorStore 实例）。

    由 FastAPI lifespan 启动事件调用，避免模块 import 时同步阻塞。
    外部依赖（PostgreSQL / pgvector / Ollama）任何一个不可用都会在这里
    抛明确的异常，而不是在导入阶段静默卡住。
    """
    global _vector_store

    if _vector_store is not None:
        return _vector_store

    # 初始化向量数据表
    try:
        engine.init_vectorstore_table(
            table_name=TABLE_NAME,
            # 建表的时候告诉它向量是 768 维
            vector_size=VECTOR_SIZE,
        )
    except ProgrammingError as exc:
        # 42P07 表示表已存在，直接复用；其他数据库错误继续抛出。
        if getattr(exc.orig, "sqlstate", None) != "42P07":
            raise

    _vector_store = PGVectorStore.create_sync(
        engine=engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
    )
    return _vector_store


def get_vector_store() -> PGVectorStore:
    """获取向量库实例；若尚未初始化则自动调用 init_vector_store()。

    供直接 import vector_store 的旧代码兼容。
    """
    if _vector_store is None:
        return init_vector_store()
    return _vector_store


# —— 模块级 __getattr__：把 `from src.knowledge import vector_store`
#    转发到 get_vector_store()，既保持旧代码不变，又实现懒加载。
def __getattr__(name: str):
    if name == "vector_store":
        return get_vector_store()
    raise AttributeError(f"module 'src.knowledge' has no attribute {name!r}")


# 各扩展名对应的解析器（增量入库时按文件逐个构造 loader）
_SUFFIX_LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".docx": Docx2txtLoader,
}


# 加载所有文档，并分别储存
def load_documents(file_names: list[str] | None = None) -> list[Document]:
    """加载知识库文档。

    file_names 为 None 时扫描 data/knowledge 全目录（全量重建，原有逻辑）；
    指定文件名列表时只解析这些文件（增量入库，避免每次全量重扫）。
    """
    if file_names is not None:
        docs: list[Document] = []
        for name in file_names:
            path = DATA_DIR / name
            suffix = path.suffix.lower()
            loader_cls = _SUFFIX_LOADERS.get(suffix)
            if loader_cls is None or not path.is_file():
                # 文件不存在或格式不支持则跳过（不抛异常，避免整批入库失败）
                continue
            # TextLoader 需要显式指定 utf-8 编码，避免中文乱码
            kwargs = {"encoding": "utf-8"} if suffix == ".txt" else {}
            docs.extend(loader_cls(str(path), **kwargs).load())
        return docs

    # —— 以下为全量扫描（原有逻辑不变）——
    # 在 data/knowledge 文件夹里，翻遍所有子文件夹，找出全部 PDF，准备读取
    pdf_loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,         # 读取的时候，控制台打印进度
    )
    
    # 在 data/knowledge 文件夹里，翻遍所有子文件夹，找出全部 TXT，用 utf8 编码打开，不乱码
    txt_loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={
            "encoding": "utf-8",
        },
        show_progress=True,
    )

    # Word 文档：用 docx2txt 提取正文，与其他格式一起入库
    docx_loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.docx",
        loader_cls=Docx2txtLoader,
        show_progress=True,
    )
    # 把所有 PDF 读完，内容存到 pdf_docs 里面
    pdf_docs = pdf_loader.load()
    # 把所有 TXT 读完，内容存到 txt_docs 里面
    txt_docs = txt_loader.load()
    # 把所有 DOCX 读完，内容存到 docx_docs 里面
    docx_docs = docx_loader.load()

    return pdf_docs + txt_docs + docx_docs

# 使用 RecursiveCharacterTextSplitter 切分文档
def split_documents(documents):
    # RecursiveCharacterTextSplitter：langchain 自带的分段工具，优先在句号、换行这些地方切开，不会硬把一句话从中间剪断
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,         # 每一小段（chunk）最多 800 个字符（汉字、字母、标点都算）
        chunk_overlap=150,      # 两段之间重叠 150 个字符
    )

    return splitter.split_documents(documents)


# 按文件名删除向量库中该文档的全部片段
# source 里存的是完整路径，先统一分隔符再取 basename，避免仅用后缀匹配误删同名文件
_DELETE_BY_SOURCE_SQL = text(
    f"DELETE FROM {TABLE_NAME} "
    "WHERE regexp_replace(replace(langchain_metadata->>'source', chr(92), '/'), '^.*/', '') = :name"
)


async def _adelete_source_vectors(file_name: str) -> int:
    async with async_engine.begin() as conn:
        result = await conn.execute(_DELETE_BY_SOURCE_SQL, {"name": file_name})
        return result.rowcount


def delete_source_vectors(file_name: str) -> int:
    """删除某文件在向量库中的全部片段，返回删除条数。"""
    # 复用后台事件循环执行，和 PGEngine 的所有数据库操作保持在同一个 loop 上
    return asyncio.run_coroutine_threadsafe(
        _adelete_source_vectors(file_name), loop
    ).result()


# 使用 LangChain PGVectorStore 完成知识入库
def ingest_documents(file_names: list[str] | None = None) -> dict:
    """知识入库。file_names 为 None 时全量重建，指定时只处理这些文件（增量）。"""

    documents = load_documents(file_names)

    if not documents:
        return {
            "document_count": 0,
            "chunk_count": 0,
            "inserted_count": 0,
        }

    # 切分前给原始文档打权限标签，切分后每个 chunk 都会继承 access_level
    file_access = load_file_access()
    for doc in documents:
        source = doc.metadata.get("source", "")
        # 权限来自上传时保存的元数据，未登记的文件回退默认权限
        doc.metadata["access_level"] = access_level_for_source(source, file_access)

    chunks = split_documents(documents)

    # 同一文件先删旧片段再写入，避免重复入库不断堆积（等价于覆盖更新）
    for source in {doc.metadata.get("source", "") for doc in documents}:
        if source:
            delete_source_vectors(Path(str(source)).name)

    # 向量化并存入向量数据库表（懒加载：首次调用时才连 PG）
    ids = get_vector_store().add_documents(
        documents=chunks,
    )

    return {
        "document_count": len(documents),       # 一共读到多少个原始文件
        "chunk_count": len(chunks),             # 一共切分成多少个小段
        "inserted_count": len(ids),             # 成功写入数据库多少条向量记录
    }