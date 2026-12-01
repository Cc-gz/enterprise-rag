import asyncio
import os
from pathlib import Path
from threading import Thread
from dotenv import load_dotenv

from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import create_async_engine

load_dotenv()

# 定义知识库文件夹位置
DATA_DIR = Path("data/knowledge")
# 定义数据库里面的表名字，向量和文字都存在这张表里
TABLE_NAME = "enterprise_knowledge"
# 定义向量的长度
VECTOR_SIZE = 768
# 拿到.env 里面写的 POSTGRES_URL，后面用来连数据库
POSTGRES_URL = os.environ["POSTGRES_URL"]

# 文档级权限表：文件名 -> 访问级别
DOCUMENT_ACCESS = {
    "财务制度.pdf": "admin",
    "出差报销.txt": "public",
}
# 未登记文档默认仅管理员可见，避免新增敏感文档被误暴露
DEFAULT_ACCESS = "admin"


def build_access_filter(user: str | None) -> dict | None:
    """根据接口传入的 user 生成向量库元数据过滤条件。"""
    if user == "admin":
        # 管理员不限制
        return None
    # 其他人只返回 public 文档片段
    return {"access_level": "public"}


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
engine = PGEngine.from_engine(
    create_async_engine(POSTGRES_URL),
    loop=loop,
)

# 初始化向量数据库
def initialize_vector_store():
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

    return PGVectorStore.create_sync(
        engine=engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
    )

vector_store = initialize_vector_store()


# 加载所有文档，并分别储存
def load_documents():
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
    # 把所有 PDF 读完，内容存到 pdf_docs 里面
    pdf_docs = pdf_loader.load()
    # 把所有 TXT 读完，内容存到 txt_docs 里面
    txt_docs = txt_loader.load()

    return pdf_docs + txt_docs

# 使用 RecursiveCharacterTextSplitter 切分文档
def split_documents(documents):
    # RecursiveCharacterTextSplitter：langchain 自带的分段工具，优先在句号、换行这些地方切开，不会硬把一句话从中间剪断
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,         # 每一小段（chunk）最多 800 个字符（汉字、字母、标点都算）
        chunk_overlap=150,      # 两段之间重叠 150 个字符
    )

    return splitter.split_documents(documents)


# 使用 LangChain PGVectorStore 完成知识入库
def ingest_documents():

    documents = load_documents()

    if not documents:
        return {
            "document_count": 0,
            "chunk_count": 0,
            "inserted_count": 0,
        }

    # 切分前给原始文档打权限标签，切分后每个 chunk 都会继承 access_level
    for doc in documents:
        source = doc.metadata.get("source", "")
        file_name = Path(str(source)).name
        # 给文件添加权限标签，找到对应的文件明映射出相应的权限
        doc.metadata["access_level"] = DOCUMENT_ACCESS.get(
            file_name,
            DEFAULT_ACCESS,
        )

    chunks = split_documents(documents)

    # 向量化并存入向量数据库表
    ids = vector_store.add_documents(
        documents=chunks,
    )

    return {
        "document_count": len(documents),       # 一共读到多少个原始文件
        "chunk_count": len(chunks),             # 一共切分成多少个小段
        "inserted_count": len(ids),             # 成功写入数据库多少条向量记录
    }