"""汇总所有路由，供 main.py 一次性注册。"""

from fastapi import APIRouter

from src.api.routes import knowledge, rag

api_router = APIRouter()


@api_router.get("/")
async def root():
    return {"msg": "服务正常，请访问 /docs 查看接口文档"}


api_router.include_router(rag.router)
api_router.include_router(knowledge.router)
