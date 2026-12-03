## 前置条件
- Postgres 数据库运行中（端口 5433 或 .env 里配置的端口）
- Ollama 服务运行中（默认端口 11434），且已拉取 embedding 模型：`ollama pull nomic-embed-text`

## 后端启动（端口 8001）
```powershell
uv run uvicorn src.main:app --host 0.0.0.0 --port 8001 --reload
```
启动后接口文档：http://localhost:8001/docs

## 前端启动（端口 5173）
前端工程在 `frontend/` 子目录，第一次运行需安装依赖：
```powershell
cd frontend
npm install        # 首次运行
npm run dev
```
浏览器打开 http://localhost:5173
Vite 已配好 `/api` 代理到后端 8000 端口，无需跨域。

## 完整启动顺序
1. 启动 Postgres
2. 启动 Ollama（确认 `ollama list` 里有 `nomic-embed-text`）
3. 启动后端（见上）
4. 启动前端（见上）
5. 浏览器打开前端页面 → 上传文件 → 触发入库 → 开始问答