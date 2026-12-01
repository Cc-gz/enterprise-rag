依赖
uv add fastapi uvicorn python-dotenv
uv add langchain langchain-core langchain-community
uv add langchain-openai langchain-ollama
uv add langchain-postgres langchain-text-splitters
uv add langgraph deepagents langsmith
uv add pypdf psycopg[binary]
uv add tqdm

安装 Ollama Embedding 模型：ollama pull nomic-embed-text
启动 Ollama：ollama serve

启动数据库：docker compose up -d  启动数据库，要先打开 Docker （鲸鱼图标）

启动:uv run uvicorn src.main:app --reload --port 8000
接口地址：POST http://localhost:8000/api/v1/rag/ask
请求：
{
  "question": "公司员工出差报销需要满足哪些条件？"
}
Swagger：http://localhost:8000/docs