"""后台知识入库任务调度（单进程内存态，当前部署为单 worker）。"""

import asyncio
from datetime import datetime

from src.services.knowledge import ingest_documents

_INGEST_STATE: dict = {
    "running": False,
    "pending_files": set(),   # 排队中的增量文件名
    "pending_full": False,    # 是否排队了全量重建
    "current_files": [],
    "started_at": None,
    "finished_at": None,
    "error": None,
    "result": None,
}
_INGEST_WORKER_TASK: asyncio.Task | None = None


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def schedule_ingest(file_names: list[str] | None) -> bool:
    """调度一次入库任务；已有任务运行中则合并进队列，收尾时自动续跑。

    file_names 为 None 表示全量重建。返回是否新启动了 worker。
    """
    if file_names is None:
        _INGEST_STATE["pending_full"] = True
    else:
        _INGEST_STATE["pending_files"].update(file_names)

    if _INGEST_STATE["running"]:
        return False

    # 先同步标记 running，避免 /ingest/status 在 worker 首次被调度前读到"空闲"
    _INGEST_STATE["running"] = True
    global _INGEST_WORKER_TASK
    _INGEST_WORKER_TASK = asyncio.create_task(_ingest_worker())
    return True


async def _ingest_worker() -> None:
    """后台入库 worker：消化完所有排队请求后退出。

    ingest_documents 是同步 CPU/IO 密集函数，扔到线程池避免阻塞事件循环。
    """
    state = _INGEST_STATE
    loop = asyncio.get_running_loop()
    try:
        while state["pending_full"] or state["pending_files"]:
            if state["pending_full"]:
                # 全量重建覆盖一切增量请求
                state["pending_full"] = False
                state["pending_files"].clear()
                current: list[str] | None = None
                state["current_files"] = ["*"]
            else:
                current = sorted(state["pending_files"])
                state["pending_files"].clear()
                state["current_files"] = current

            # 每轮开始重置结果，避免 /ingest/status 读到上一轮的旧数据
            state.update(result=None, error=None, started_at=_now(), finished_at=None)
            try:
                result = await loop.run_in_executor(None, ingest_documents, current)
                state["result"] = result
            except Exception as exc:  # 后台任务：记录错误供状态接口返回，不向上抛
                state["error"] = str(exc)
    finally:
        state["running"] = False
        state["current_files"] = []
        state["finished_at"] = _now()


def ingest_status_snapshot() -> dict:
    """返回入库任务状态快照，供状态接口序列化。"""
    state = _INGEST_STATE
    return {
        "running": state["running"],
        "pending": bool(state["pending_files"]) or state["pending_full"],
        "current_files": list(state["current_files"]),
        "started_at": state["started_at"],
        "finished_at": state["finished_at"],
        "error": state["error"],
        "result": state["result"],
    }
