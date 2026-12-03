"""RAG 主流程：LangGraph 编排、非流式问答与流式问答。"""

from typing import Any, NotRequired, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph

from src.core.llm import llm
from src.services.access import build_access_filter
from src.services.knowledge import get_vector_store
from src.services.rag.documents import format_documents
from src.services.rag.history import (
    build_general_llm_messages,
    build_llm_messages,
    build_retrieval_query,
    prepare_history,
    should_use_knowledge_base,
)
from src.services.rag.prompts import rag_prompt


# =========================
# 1. 定义 RAG State
# =========================
class RAGState(TypedDict):
    # 用户问题
    question: str
    # 调用方传入的用户身份，用于文档权限过滤
    user: NotRequired[str | None]
    # 知识库检索结果
    documents: NotRequired[list[Document]]
    # 知识库检索结果的正文
    context: NotRequired[str]
    # 知识库检索结果的文档来源
    sources: NotRequired[list[dict[str, Any]]]
    # 知识库生成的回答
    answer: NotRequired[str]


# =========================
# 2. Retriever Node：根据用户问题检索知识库
# =========================
async def retrieve_documents(state: RAGState) -> dict:
    question = state["question"]

    print(f"\n开始检索知识库：{question}")

    # 按 user 在向量库层过滤，无权限的文档不会进入召回结果
    documents = await get_vector_store().asimilarity_search(
        question,
        k=4,
        filter=build_access_filter(state.get("user")),
    )

    context, sources = format_documents(documents)

    print(f"检索完成，共检索到 {len(documents)} 个文档片段")

    return {
        "documents": documents,
        "context": context,
        "sources": sources,
    }


# =========================
# 3. Generate Answer Node：根据知识库生成回答
# =========================
async def generate_answer(state: RAGState) -> dict:
    question = state["question"]
    context = state.get("context", "")

    print("\n开始调用 DeepSeek 生成答案")

    rag_chain = rag_prompt | llm | StrOutputParser()

    try:
        answer = await rag_chain.ainvoke({"question": question, "context": context})
    except Exception as e:
        answer = f"生成回答失败：{str(e)}"

    return {"answer": answer}


# =========================
# 4. No Documents Node：知识库中没有检索到相关文档
# =========================
def no_documents(state: RAGState) -> dict:
    print("\n知识库中没有检索到相关文档")

    return {
        "answer": (
            "抱歉，当前企业知识库中没有检索到"
            "与该问题相关的资料。"
            "请尝试调整问题关键词，"
            "或者确认相关知识文档是否已经入库。"
        ),
        "sources": [],
    }


# =========================
# 5. Conditional Routing：条件路由
# =========================
def route_after_retrieval(state: RAGState) -> str:
    documents = state.get("documents", [])

    if not documents:
        return "no_documents"

    return "generate_answer"


# =========================
# 6. Build & Compile LangGraph
# =========================
def build_rag_graph():
    workflow = StateGraph(RAGState)

    workflow.add_node("retrieve_documents", retrieve_documents)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("no_documents", no_documents)

    workflow.add_edge(START, "retrieve_documents")

    workflow.add_conditional_edges(
        "retrieve_documents",
        route_after_retrieval,
        {
            "generate_answer": "generate_answer",
            "no_documents": "no_documents",
        },
    )

    workflow.add_edge("generate_answer", END)
    workflow.add_edge("no_documents", END)

    return workflow.compile()


rag_graph = build_rag_graph()


# =========================
# 7. Public RAG API
# =========================
async def ask_rag(
    question: str,
    user: str | None = None,
) -> dict:
    result = await rag_graph.ainvoke(
        {
            "question": question,
            "user": user,
        }
    )

    return {
        "question": question,
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
    }


# =========================
# 8. Streaming RAG API
# =========================
async def stream_rag(
    question: str,
    user: str | None = None,
    history: list[dict] | None = None,
):
    """流式生成回答事件，供 SSE 接口使用；不改变 ask_rag 的逻辑。

    history 为空时行为与单轮问答完全一致。
    """

    try:
        # 意图判断只看当前问题：上一轮的企业关键词不会污染本轮的分流
        # 纯追问（如「那病假呢」）才继承上一轮的企业意图
        if not should_use_knowledge_base(question, history):
            yield {
                "type": "sources",
                "sources": [],
            }

            # 通用问答同样支持多轮历史与摘要
            history, summary = await prepare_history(question, "", history)
            messages = build_general_llm_messages(question, history, summary)

            print(f"\n非企业问题，跳过知识库检索：{question}")

            async for chunk in llm.astream(messages):
                if chunk:
                    print(chunk.content, end="", flush=True)
                    yield {
                        "type": "token",
                        "content": chunk.content,
                    }

            print("\n", flush=True)

            yield {"type": "done"}
            return

        # 仅追问时拼接上一轮问题，独立新问题只用当前句检索
        retrieval_query = build_retrieval_query(question, history)

        # 复用检索节点，权限过滤与同步接口完全一致
        state = await retrieve_documents(
            {
                "question": retrieval_query,
                "user": user,
            }
        )

        yield {
            "type": "sources",
            "sources": state.get("sources", []),
        }

        if not state.get("documents"):
            yield {
                "type": "token",
                "content": no_documents(state)["answer"],
            }
        else:
            # 历史按 token 预算整理：正常保留 → 触发摘要 → 进一步裁剪
            # 当前问题仍使用原始 question
            context = state.get("context", "")
            history, summary = await prepare_history(question, context, history)

            messages = build_llm_messages(
                question,
                context,
                history,
                summary,
            )

            # 控制台打字机效果：逐 token 打印、不换行并立即刷新
            print("\n开始流式生成答案：", flush=True)

            async for chunk in llm.astream(messages):
                if chunk:
                    print(chunk.content, end="", flush=True)
                    yield {
                        "type": "token",
                        "content": chunk.content,
                    }

            print("\n", flush=True)
    except Exception as e:
        yield {
            "type": "error",
            "message": f"流式生成失败：{str(e)}",
        }

    # 这里不要放在 finally 里：客户端断开时 yield 会触发 GeneratorExit 异常
    yield {"type": "done"}
