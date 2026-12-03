"""检索结果格式化：拼装上下文正文与结构化来源列表。"""

from pathlib import Path
from typing import Any

from langchain_core.documents import Document


def format_documents(
    documents: list[Document],
) -> tuple[str, list[dict[str, Any]]]:
    """把检索到的文档片段拼成带编号的上下文，并返回来源信息。"""

    context_list = []   # 正文的文本片段
    sources = []        # 结构化的来源信息

    for doc in documents:
        content = doc.page_content.strip()

        if not content:
            continue

        metadata = doc.metadata or {}

        source = (
            metadata.get("source")
            or metadata.get("file_path")
            or "未知来源"
        )

        # 只保留文件名，去掉长长的文件夹路径
        file_name = Path(str(source)).name

        page = metadata.get("page")

        # PyPDFLoader 的页码从 0 开始
        if isinstance(page, int):
            page_number = page + 1
        else:
            page_number = page

        source_text = f"来源：{file_name}"

        # 有页码：`来源：产品手册.pdf，第 3 页`；没有页码：`来源：产品手册.pdf`
        if page_number is not None:
            source_text += f"，第 {page_number} 页"

        context_item = (
            f"[{len(sources) + 1}] {source_text}\n"
            f"{content}"
        )

        context_list.append(context_item)

        sources.append(
            {
                "index": len(sources) + 1,
                "file_name": file_name,
                "source": str(source),
                "page": page_number,
            }
        )

    return "\n\n".join(context_list), sources
