"""对话上下文管理：token 预算、历史裁剪、摘要与消息组装。"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from src.core.llm import llm
from src.services.rag.prompts import (
    SUMMARY_PROMPT,
    general_prompt,
    is_company_question,
    is_followup_question,
    is_smalltalk,
    rag_prompt,
)

# token 预算：≤8000 正常使用；>10000 触发历史摘要；>12000 裁剪较早历史
MAX_HISTORY_ROUNDS = 10           # 最多保留最近 10 轮对话
KEEP_RECENT_ROUNDS = 2            # 触发摘要后仍保留原文的最近轮数
TOKEN_SUMMARY_LIMIT = 10000       # 超过该值触发历史消息摘要
TOKEN_TRIM_LIMIT = 12000          # 超过该值进一步裁剪历史
HISTORY_MESSAGE_MAX_CHARS = 2000  # 裁剪阶段单条历史消息的最大字符数


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数：非 ASCII 字符按 1 个，ASCII 按 4 字符 1 个。"""

    if not text:
        return 0

    ascii_count = sum(1 for char in text if ord(char) < 128)

    return (len(text) - ascii_count) + ascii_count // 4 + 1


def estimate_messages_tokens(messages: list) -> int:
    """估算一次 LLM 调用的输入 token 总数，每条消息附加固定结构开销。"""

    return sum(
        estimate_tokens(getattr(message, "content", "") or "") + 4
        for message in messages
    )


def trim_history_rounds(
    history: list[dict] | None,
    max_rounds: int = MAX_HISTORY_ROUNDS,
) -> list[dict]:
    """只保留最近 max_rounds 轮对话，按 user 消息计数，避免从一轮中间截断。"""

    kept: list[dict] = []
    rounds = 0

    for item in reversed(history or []):
        if item.get("role") == "user":
            rounds += 1
            if rounds > max_rounds:
                break
        kept.append(item)

    kept.reverse()

    # 截断点可能落在 assistant 消息上，去掉不属于完整轮次的残留
    while kept and kept[0].get("role") != "user":
        kept.pop(0)

    return kept


def build_history_messages(
    history: list[dict] | None,
) -> list[HumanMessage | AIMessage]:
    """把前端传入的历史对话转成 LangChain 消息，空内容直接跳过。"""

    messages: list[HumanMessage | AIMessage] = []

    for item in history or []:
        content = (item.get("content") or "").strip()

        if not content:
            continue

        if item.get("role") == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))

    return messages


def _build_prompt_messages(
    prompt: ChatPromptTemplate,
    prompt_inputs: dict,
    history: list[dict] | None,
    summary: str | None,
) -> list:
    """统一的 system → 历史摘要 → 历史对话 → 当前问题组装逻辑。"""

    base_messages = prompt.format_messages(**prompt_inputs)

    system_message = base_messages[0]

    # 摘要并入 system，避免部分模型不接受多条 system 消息
    if summary:
        system_message = SystemMessage(
            content=(
                f"{system_message.content}\n\n"
                f"以下是更早对话的摘要，请结合它理解用户上下文：\n{summary}"
            )
        )

    return [
        system_message,
        *build_history_messages(history),
        base_messages[-1],
    ]


def build_llm_messages(
    question: str,
    context: str,
    history: list[dict] | None = None,
    summary: str | None = None,
) -> list:
    """组装企业知识问答消息。"""

    return _build_prompt_messages(
        rag_prompt,
        {"question": question, "context": context},
        history,
        summary,
    )


def build_general_llm_messages(
    question: str,
    history: list[dict] | None = None,
    summary: str | None = None,
) -> list:
    """组装通用问答消息，结构与知识问答一致，只是使用通用 prompt。"""

    return _build_prompt_messages(
        general_prompt,
        {"question": question},
        history,
        summary,
    )


def get_last_user_question(history: list[dict] | None = None) -> str:
    """取最近一轮用户提问，用于多轮上下文判断。"""

    for item in reversed(history or []):
        if item.get("role") == "user" and (item.get("content") or "").strip():
            return item["content"].strip()

    return ""


def build_retrieval_query(
    question: str,
    history: list[dict] | None = None,
) -> str:
    """仅在当前问题是追问时拼接上一轮问题，避免独立新问题被旧话题污染。"""

    if not is_followup_question(question):
        return question

    previous_question = get_last_user_question(history)

    if previous_question and previous_question != question:
        return f"{previous_question}\n{question}"

    return question


def should_use_knowledge_base(
    question: str,
    history: list[dict] | None = None,
) -> bool:
    """判断是否走知识库：只看当前问题，仅纯追问时继承上一轮的企业意图。"""

    if is_company_question(question):
        return True

    if is_smalltalk(question):
        return False

    if is_followup_question(question):
        return is_company_question(get_last_user_question(history))

    return False


async def summarize_history(history: list[dict]) -> str:
    """把较早的历史对话压缩成摘要；失败时返回空字符串，不影响主流程。"""

    dialogue = "\n".join(
        f"{'用户' if item.get('role') == 'user' else '助手'}：{item['content'].strip()}"
        for item in history
        if (item.get("content") or "").strip()
    )

    if not dialogue:
        return ""

    try:
        result = await llm.ainvoke(
            [
                SystemMessage(content=SUMMARY_PROMPT),
                HumanMessage(content=dialogue),
            ]
        )
    except Exception as e:
        print(f"\n历史摘要失败，跳过摘要：{e}")
        return ""

    return (result.content or "").strip()


async def prepare_history(
    question: str,
    context: str,
    history: list[dict] | None,
) -> tuple[list[dict], str | None]:
    """按 token 预算整理历史对话，返回 (保留的原文历史, 摘要)。

    ≤10000：保留最近 10 轮原文；
    >10000：摘要较早历史，最近 2 轮保留原文；
    >12000：只保留摘要和最近 1 轮，并截断过长消息。
    """

    history = trim_history_rounds(history)

    messages = build_llm_messages(question, context, history)

    if estimate_messages_tokens(messages) <= TOKEN_SUMMARY_LIMIT:
        return history, None

    recent = trim_history_rounds(history, KEEP_RECENT_ROUNDS)
    older = history[: len(history) - len(recent)]
    summary = await summarize_history(older)

    messages = build_llm_messages(question, context, recent, summary)

    if estimate_messages_tokens(messages) <= TOKEN_TRIM_LIMIT:
        return recent, summary

    trimmed = [
        {
            **item,
            "content": (item.get("content") or "")[:HISTORY_MESSAGE_MAX_CHARS],
        }
        for item in trim_history_rounds(history, 1)
    ]

    return trimmed, summary
