"""文档权限模块单元测试：档位校验、过滤条件、权限元数据读写。"""

import json

import pytest

from src.services import access
from src.services.access import (
    ACCESS_LEVELS,
    DEFAULT_ACCESS,
    access_level_for_source,
    build_access_filter,
    get_file_access,
    is_valid_access,
    load_file_access,
    normalize_user_level,
    remove_file_access,
    save_file_access,
)


def test_access_levels_contains_admin_and_regular():
    assert "admin" in ACCESS_LEVELS
    assert "regular" in ACCESS_LEVELS


@pytest.mark.parametrize("level", ["admin", "regular"])
def test_valid_access_levels(level):
    assert is_valid_access(level)


@pytest.mark.parametrize("level", ["public", "", "Admin", "super"])
def test_invalid_access_levels(level):
    assert not is_valid_access(level)


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        ("admin", "admin"),
        ("regular", "regular"),
        ("user1", "regular"),
        (None, "regular"),
    ],
)
def test_normalize_user_level(user, expected):
    assert normalize_user_level(user) == expected


def test_admin_can_retrieve_all_documents():
    # 管理员返回 None，表示不做元数据过滤
    assert build_access_filter("admin") is None


@pytest.mark.parametrize("user", ["regular", "user1", None])
def test_regular_user_only_sees_regular_documents(user):
    assert build_access_filter(user) == {
        "access_level": {"$in": ["regular", "public"]}
    }


def test_save_and_load_file_access(tmp_path, monkeypatch):
    monkeypatch.setattr(access, "ACCESS_FILE", tmp_path / "file_access.json")

    save_file_access("制度.pdf", "admin")
    save_file_access("手册.pdf", "regular")

    assert load_file_access() == {"制度.pdf": "admin", "手册.pdf": "regular"}
    assert get_file_access("制度.pdf") == "admin"


def test_save_file_access_overwrites_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(access, "ACCESS_FILE", tmp_path / "file_access.json")

    save_file_access("a.txt", "admin")
    save_file_access("a.txt", "regular")

    assert load_file_access() == {"a.txt": "regular"}


def test_get_file_access_falls_back_to_default(tmp_path, monkeypatch):
    monkeypatch.setattr(access, "ACCESS_FILE", tmp_path / "file_access.json")

    assert get_file_access("未登记.txt") == DEFAULT_ACCESS


def test_remove_file_access(tmp_path, monkeypatch):
    monkeypatch.setattr(access, "ACCESS_FILE", tmp_path / "file_access.json")

    save_file_access("a.txt", "admin")
    remove_file_access("a.txt")

    assert load_file_access() == {}


def test_load_file_access_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(access, "ACCESS_FILE", tmp_path / "not_exist.json")

    assert load_file_access() == {}


def test_load_file_access_corrupted_file(tmp_path, monkeypatch):
    path = tmp_path / "file_access.json"
    path.write_text("{ not json", encoding="utf-8")
    monkeypatch.setattr(access, "ACCESS_FILE", path)

    assert load_file_access() == {}


def test_file_access_is_valid_json(tmp_path, monkeypatch):
    path = tmp_path / "file_access.json"
    monkeypatch.setattr(access, "ACCESS_FILE", path)

    save_file_access("中文文件.pdf", "admin")

    assert json.loads(path.read_text(encoding="utf-8")) == {"中文文件.pdf": "admin"}


def test_access_level_for_source_uses_file_name():
    mapping = {"制度.docx": "regular"}

    assert access_level_for_source(r"data\knowledge\制度.docx", mapping) == "regular"


def test_access_level_for_source_falls_back_to_default():
    assert access_level_for_source("未登记.docx", {}) == DEFAULT_ACCESS
