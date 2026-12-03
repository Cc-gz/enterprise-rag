"""全局配置：环境变量加载、路径与业务常量。

其他模块统一从这里读取配置，避免散落的 os.getenv 与重复常量。
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# —— 路径 ——
DATA_DIR = Path("data/knowledge")

# —— 知识库文件 ——
ALLOWED_EXT = {".pdf", ".txt", ".docx"}

# —— 向量库 ——
TABLE_NAME = "enterprise_knowledge"
VECTOR_SIZE = 768
POSTGRES_URL = os.environ["POSTGRES_URL"]

# —— Ollama Embedding ——
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# —— DeepSeek LLM ——
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
