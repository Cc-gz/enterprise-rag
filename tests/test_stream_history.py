"""多轮流式问答测试：历史轮数、token 预算、摘要与检索 query 增强。"""

import asyncio
import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


@pytest.fixture
def rag_module(monkeypatch):
    """隔离向量库与真实 LLM，只验证消息拼装逻辑。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")

    # 用假的 knowledge 模块替代真实向量库，避免导入时连接 Postgres
    fake_knowledge = types.ModuleType("src.knowledge")
    fake_knowledge.vector_store = MagicMock()
    fake_knowledge.build_access_filter = lambda user: None
    monkeypatch.setitem(sys.modules, "src.knowledge", fake_knowledge)

    sys.modules.pop("src.rag_graph", None)
    module = importlib.import_module("src.rag_graph")
    yield module
    sys.modules.pop("src.rag_graph", None)


def test_build_history_messages_maps_roles(rag_module):
    history = [
        {"role": "user", "content": "报销标准是多少"},
        {"role": "assistant", "content": "按制度 [1] 执行"},
    ]

    messages = rag_module.build_history_messages(history)

    assert [type(message) for message in messages] == [HumanMessage, AIMessage]
    assert messages[0].content == "报销标准是多少"
    assert messages[1].content == "按制度 [1] 执行"


def test_build_history_messages_none_returns_empty(rag_module):
    assert rag_module.build_history_messages(None) == []


def test_build_history_messages_skips_blank_content(rag_module):
    history = [
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": "有效回答"},
    ]

    messages = rag_module.build_history_messages(history)

    assert [message.content for message in messages] == ["有效回答"]


def test_trim_history_rounds_limits_to_recent(rag_module):
    history = []
    for index in range(rag_module.MAX_HISTORY_ROUNDS + 2):
        history.append({"role": "user", "content": f"问题 {index}"})
        history.append({"role": "assistant", "content": f"回答 {index}"})

    trimmed = rag_module.trim_history_rounds(history)

    # 只保留最近 10 轮（20 条），最早的两轮被截掉
    assert len(trimmed) == rag_module.MAX_HISTORY_ROUNDS * 2
    assert trimmed[0]["content"] == "问题 2"
    assert trimmed[-1]["content"] == "回答 11"


def test_trim_history_rounds_keeps_round_intact(rag_module):
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]

    assert rag_module.trim_history_rounds(history, 1) == history[2:]


def test_estimate_tokens_grows_with_text(rag_module):
    assert rag_module.estimate_tokens("") == 0
    assert rag_module.estimate_tokens("中文" * 100) > rag_module.estimate_tokens("中文")


def test_build_llm_messages_merges_summary_into_system(rag_module):
    messages = rag_module.build_llm_messages(
        "当前问题",
        "上下文",
        [{"role": "user", "content": "上一轮问题"}],
        "历史摘要内容",
    )

    assert isinstance(messages[0], SystemMessage)
    assert "历史摘要内容" in messages[0].content
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "上一轮问题"


def test_build_llm_messages_inserts_history_between_system_and_question(rag_module):
    messages = rag_module.build_llm_messages(
        "那第二点呢",
        "[1] 来源：制度.pdf\n报销标准如下",
        [
            {"role": "user", "content": "报销标准"},
            {"role": "assistant", "content": "共有三点"},
        ],
    )

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "报销标准"
    assert isinstance(messages[2], AIMessage)
    assert messages[2].content == "共有三点"

    current = messages[-1]
    assert isinstance(current, HumanMessage)
    assert "那第二点呢" in current.content
    assert "[1] 来源：制度.pdf" in current.content


def test_build_llm_messages_without_history_is_single_turn(rag_module):
    messages = rag_module.build_llm_messages("问题", "上下文")

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


def test_build_retrieval_query_prepends_last_user_question(rag_module):
    history = [
        {"role": "user", "content": "报销标准"},
        {"role": "assistant", "content": "共有三点"},
    ]

    assert rag_module.build_retrieval_query("那第二点呢", history) == (
        "报销标准\n那第二点呢"
    )


def test_build_retrieval_query_without_history(rag_module):
    assert rag_module.build_retrieval_query("报销标准", []) == "报销标准"
    assert rag_module.build_retrieval_query("报销标准", None) == "报销标准"


def test_build_retrieval_query_ignores_repeated_question(rag_module):
    history = [{"role": "user", "content": "报销标准"}]

    assert rag_module.build_retrieval_query("报销标准", history) == "报销标准"


class FakeLLM:
    """只记录是否被调用，避免测试触发真实模型请求。"""

    def __init__(self):
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        return AIMessage(content="历史摘要：报销标准按制度 [1] 执行。")

    async def astream(self, messages):
        for content in ("通用", "回答"):
            yield AIMessage(content=content)


def make_history(rounds, chars):
    """构造指定轮数和消息长度的历史对话。"""

    history = []
    for index in range(rounds):
        history.append({"role": "user", "content": "问" * chars + f" {index}"})
        history.append({"role": "assistant", "content": "答" * chars + f" {index}"})
    return history


def test_prepare_history_under_limit_keeps_history(rag_module, monkeypatch):
    fake_llm = FakeLLM()
    monkeypatch.setattr(rag_module, "llm", fake_llm)

    history = [
        {"role": "user", "content": "报销标准"},
        {"role": "assistant", "content": "共有三点"},
    ]

    kept, summary = asyncio.run(
        rag_module.prepare_history("那第二点呢", "上下文", history)
    )

    assert kept == history
    assert summary is None
    # 未超过 10000，不触发摘要
    assert fake_llm.calls == 0


def test_prepare_history_over_limit_summarizes_and_keeps_two_rounds(
    rag_module, monkeypatch
):
    fake_llm = FakeLLM()
    monkeypatch.setattr(rag_module, "llm", fake_llm)

    history = make_history(rag_module.MAX_HISTORY_ROUNDS, 800)

    kept, summary = asyncio.run(rag_module.prepare_history("新问题", "", history))

    assert fake_llm.calls == 1
    assert summary.startswith("历史摘要")
    # 只保留最近两轮原文，较早内容进入摘要
    assert kept == history[-rag_module.KEEP_RECENT_ROUNDS * 2 :]


def test_prepare_history_over_trim_limit_keeps_one_round_and_truncates(
    rag_module, monkeypatch
):
    fake_llm = FakeLLM()
    monkeypatch.setattr(rag_module, "llm", fake_llm)

    history = make_history(rag_module.MAX_HISTORY_ROUNDS, 4000)

    kept, summary = asyncio.run(rag_module.prepare_history("新问题", "", history))

    assert summary
    # 超过 12000 后只保留最近 1 轮，并截断单条消息长度
    assert len(kept) == 2
    assert all(
        len(item["content"]) <= rag_module.HISTORY_MESSAGE_MAX_CHARS
        for item in kept
    )


def test_is_company_question_matches_keywords(rag_module):
    assert rag_module.is_company_question("报销标准是多少")
    assert rag_module.is_company_question("公司的请假流程")


def test_is_company_question_rejects_general_question(rag_module):
    assert not rag_module.is_company_question("今天天气怎么样")
    assert not rag_module.is_company_question("帮我写一首诗")


def test_build_general_llm_messages_uses_general_prompt(rag_module):
    messages = rag_module.build_general_llm_messages("今天天气怎么样")

    assert isinstance(messages[0], SystemMessage)
    assert "不涉及企业内部知识" in messages[0].content
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "今天天气怎么样"


def test_stream_rag_general_question_skips_retrieval(rag_module, monkeypatch):
    monkeypatch.setattr(rag_module, "llm", FakeLLM())

    async def fail_retrieve(state):
        raise AssertionError("通用问题不应触发知识库检索")

    monkeypatch.setattr(rag_module, "retrieve_documents", fail_retrieve)

    async def collect():
        return [
            event
            async for event in rag_module.stream_rag("今天天气怎么样", "admin")
        ]

    events = asyncio.run(collect())

    assert events[0] == {"type": "sources", "sources": []}
    assert [e["content"] for e in events if e["type"] == "token"] == ["通用", "回答"]
    assert events[-1] == {"type": "done"}


def test_stream_rag_company_question_uses_retrieval(rag_module, monkeypatch):
    calls = []

    async def fake_retrieve(state):
        calls.append(state)
        return {
            "documents": [object()],
            "context": "制度内容",
            "sources": [{"index": 1, "file_name": "制度.pdf", "source": "x"}],
        }

    monkeypatch.setattr(rag_module, "retrieve_documents", fake_retrieve)
    monkeypatch.setattr(rag_module, "llm", FakeLLM())

    async def collect():
        return [
            event
            async for event in rag_module.stream_rag("报销标准是多少", "admin")
        ]

    events = asyncio.run(collect())

    assert calls
    assert events[0]["type"] == "sources"
    assert events[0]["sources"]
    assert events[-1] == {"type": "done"}


def test_stream_rag_company_follow_up_uses_history_routing(rag_module, monkeypatch):
    calls = []

    async def fake_retrieve(state):
        calls.append(state)
        return {"documents": [object()], "context": "制度内容", "sources": []}

    monkeypatch.setattr(rag_module, "retrieve_documents", fake_retrieve)
    monkeypatch.setattr(rag_module, "llm", FakeLLM())

    history = [
        {"role": "user", "content": "报销标准是多少"},
        {"role": "assistant", "content": "共有三点"},
    ]

    async def collect():
        return [
            event
            async for event in rag_module.stream_rag("那第二点呢", "admin", history)
        ]

    events = asyncio.run(collect())

    # 当前问题没有关键词，但上一轮是企业问题，仍应走 RAG
    assert calls
    assert events[-1] == {"type": "done"}


def test_stream_rag_general_follow_up_skips_retrieval(rag_module, monkeypatch):
    monkeypatch.setattr(rag_module, "llm", FakeLLM())

    async def fail_retrieve(state):
        raise AssertionError("通用追问不应触发知识库检索")

    monkeypatch.setattr(rag_module, "retrieve_documents", fail_retrieve)

    history = [
        {"role": "user", "content": "今天天气怎么样"},
        {"role": "assistant", "content": "晴"},
    ]

    async def collect():
        return [
            event
            async for event in rag_module.stream_rag("那明天呢", "admin", history)
        ]

    events = asyncio.run(collect())

    assert events[0] == {"type": "sources", "sources": []}
    assert events[-1] == {"type": "done"}
