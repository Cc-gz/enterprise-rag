"""应用入口：创建 FastAPI 应用、注册路由与启动生命周期。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.router import api_router
from src.services.knowledge import init_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    # —— 启动阶段：显式初始化向量库，依赖不可用时给出明确提示，
    #    而不是在模块导入阶段静默卡住。
    print("\n[启动] 正在初始化向量库（PostgreSQL + pgvector + Ollama）...")
    try:
        init_vector_store()
        print("[启动] ✅ 向量库初始化完成，服务就绪")
    except Exception as exc:
        print(f"[启动] ❌ 向量库初始化失败：{exc}")
        print(
            "[启动] 请确认 PostgreSQL（含 pgvector 扩展）和 Ollama 已启动，"
            ".env 中 POSTGRES_URL / OLLAMA_BASE_URL 配置正确。"
        )
        # 启动失败仍让服务起来，等依赖恢复后首次检索会再次触发懒加载
    print()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Enterprise RAG API",
        description="企业 AI 知识库",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(api_router)
    return app


app = create_app()
