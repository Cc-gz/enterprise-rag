import os
from contextvars import ContextVar

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from deepagents import create_deep_agent
from src.knowledge import vector_store, build_access_filter
from src.rag_graph import format_documents

load_dotenv()


# 当前请求的用户身份，供工具在检索时做权限过滤
current_user: ContextVar[str | None] = ContextVar("current_user", default=None)


# 记录本次 Agent 调用中检索到的来源，供接口返回
retrieved_sources: list[dict] = []


@tool
def search_enterprise_knowledge(query: str) -> str:
    """
    搜索企业知识库。

    当需要查询企业制度、产品资料、
    业务流程和内部知识时使用。

    参数:
        query: 企业知识检索问题
    """
    # 根据用户问题，按当前用户权限去向量库召回文档片段
    documents = vector_store.similarity_search(
        query,
        k=4,
        filter=build_access_filter(current_user.get()),
    )

    if not documents:
        return "知识库没有检索到相关内容。"

    context, sources = format_documents(documents)

    retrieved_sources.extend(sources)

    return context

# 创建 DeepAgents
agent = create_deep_agent(
    model=ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        temperature=0,
    ),
    tools=[
        search_enterprise_knowledge,
    ],
    system_prompt="""
你是企业知识分析 Agent。

你可以使用 search_enterprise_knowledge
工具查询企业知识库。

执行要求：

1. 涉及企业内部知识的问题必须检索知识库。
2. 复杂问题可以拆分为多个检索任务。
3. 对多个检索结果进行综合分析。
4. 不允许编造企业制度或业务事实。
5. 重要结论需要注明知识来源。
6. 如果知识库没有相关信息，
   明确告知用户缺少依据。
7. 最终回答应准确、清晰、有条理。
""",
)


def ask_deep_agent(question: str, user: str | None = None):

    retrieved_sources.clear()

    # 把当前用户放进上下文，工具检索时读取；结束后恢复，避免影响其他请求
    token = current_user.set(user)

    try:
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            }
        )
    finally:
        # 无论成功还是报错，强制清理上下文，避免影响其他请求
        current_user.reset(token)

    # 多次检索可能召回同一文档，按来源+页码去重后重新编号
    unique_sources = {
        # 文档来源, 页码 组合成唯一标识。如果多条检索结果，`source` 和 `page` 一模一样，后面的会覆盖前面的，最终只保留一条
        (item["source"], item["page"]): item
        for item in retrieved_sources
    }

    return {
        "question": question,
        "answer": result["messages"][-1].text,
        "sources": [
            {**item, "index": index}
            for index, item in enumerate(
                unique_sources.values(),
                start=1,
            )
        ],
    }