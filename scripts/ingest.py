# uv run python -m scripts.ingest
from src.services.knowledge import ingest_documents


if __name__ == "__main__":

    result = ingest_documents()

    print("\n========== 知识入库完成 ==========")

    print(f"原始文档数量：{result['document_count']}")

    print(f"切分片段数量：{result['chunk_count']}")

    print(f"成功入库数量：{result['inserted_count']}")