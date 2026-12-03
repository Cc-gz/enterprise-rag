FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# PyPI 源：默认官方源；国内网络可在 .env 里设置 UV_DEFAULT_INDEX 使用镜像源
ARG UV_DEFAULT_INDEX=https://pypi.org/simple
ENV UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX}

# 先只装依赖，利用 Docker 层缓存
COPY pyproject.toml uv.lock ./
# uv.lock 里的下载地址固定为 files.pythonhosted.org（国内访问很慢），
# 所以先按锁文件导出精确版本清单，再统一从可配置的镜像源安装；
# 版本与哈希仍以锁文件为准，不会漂移。
RUN uv export --frozen --no-dev -o requirements.txt \
    && uv pip install --system --no-cache -r requirements.txt --index-url ${UV_DEFAULT_INDEX} \
    && rm requirements.txt

COPY src ./src
COPY scripts ./scripts

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
