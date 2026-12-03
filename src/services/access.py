"""文档访问权限：档位定义、权限元数据持久化、检索过滤条件。

独立成模块，不依赖向量库/数据库，方便单元测试。
"""

import json
from pathlib import Path

# 可检索权限档位，后续新增档位只需在这里追加，并同步 ACCESS_VISIBILITY
ACCESS_LEVELS: tuple[str, ...] = ("admin", "regular")

# 上传时未指定权限的默认值（沿用原有安全策略：默认仅管理员可见）
DEFAULT_ACCESS = "admin"

# 用户身份无法匹配档位时，按最低权限处理
DEFAULT_USER_LEVEL = "regular"

# 每个权限档位能检索到哪些档位的文档
ACCESS_VISIBILITY: dict[str, tuple[str, ...]] = {
    "admin": ("admin", "regular", "public"),
    "regular": ("regular", "public"),
}

# 历史数据里使用过 public 档位，保留在可见集合中，避免旧向量对普通用户失效
LEGACY_ACCESS_LEVELS: tuple[str, ...] = ("public",)

# 文件权限元数据：{文件名: 权限档位}
ACCESS_FILE = Path("data") / "file_access.json"


def is_valid_access(level: str) -> bool:
    """判断权限档位是否合法（上传接口使用）。"""
    return level in ACCESS_LEVELS


def normalize_user_level(user: str | None) -> str:
    """把调用方传入的用户身份归一为权限档位。"""
    if user in ACCESS_LEVELS:
        return user
    return DEFAULT_USER_LEVEL


def build_access_filter(user: str | None) -> dict | None:
    """根据用户身份生成向量库元数据过滤条件。"""
    level = normalize_user_level(user)
    visible = ACCESS_VISIBILITY[level]

    # 能看全部档位时不过滤，减少一次 SQL 条件
    all_levels = set(ACCESS_LEVELS) | set(LEGACY_ACCESS_LEVELS)
    if set(visible) >= all_levels:
        return None
    return {"access_level": {"$in": list(visible)}}


def load_file_access() -> dict[str, str]:
    """读取文件权限元数据；文件不存在或损坏时返回空字典。"""
    if not ACCESS_FILE.exists():
        return {}
    try:
        data = json.loads(ACCESS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {str(name): str(level) for name, level in data.items()}


def save_file_access(name: str, level: str) -> None:
    """保存（覆盖）单个文件的权限。"""
    mapping = load_file_access()
    mapping[name] = level
    _write_file_access(mapping)


def remove_file_access(name: str) -> None:
    """删除单个文件的权限记录。"""
    mapping = load_file_access()
    if name in mapping:
        mapping.pop(name)
        _write_file_access(mapping)


def get_file_access(name: str) -> str:
    """读取单个文件的权限，未登记时回退默认权限。"""
    return load_file_access().get(name, DEFAULT_ACCESS)


def access_level_for_source(
    source: str,
    mapping: dict[str, str] | None = None,
) -> str:
    """按文档来源路径解析权限档位，未登记时回退默认权限。

    mapping 用于入库时传入已加载的权限映射，避免每个文件重复读盘。
    """
    if mapping is None:
        mapping = load_file_access()
    return mapping.get(Path(str(source)).name, DEFAULT_ACCESS)


def _write_file_access(mapping: dict[str, str]) -> None:
    ACCESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ACCESS_FILE.write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
