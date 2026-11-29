"""Unit tests for the tools. They run on a small made-up project, without calling the model."""
from types import SimpleNamespace

import pytest

import tools


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A tiny project with a hidden file and a dependency folder the tools must ignore."""
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "util.py").write_text("GREETING = 'Hello'\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=hello\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.js").write_text("hello\n", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\xff\xfe hello")
    monkeypatch.setattr(tools, "ROOT", tmp_path.resolve())
    return tmp_path


def test_list_files_leaves_out_hidden_and_dependency_folders(project):
    assert tools.list_files().splitlines() == ["app.py", "logo.png", "src/util.py"]


def test_list_files_can_list_one_folder(project):
    assert tools.list_files("src") == "src/util.py"


def test_list_files_stops_at_the_limit(project, monkeypatch):
    monkeypatch.setattr(tools, "MAX_LISTED", 2)
    assert tools.list_files().splitlines() == ["app.py", "logo.png", "... and 1 more. List a subfolder to see them."]


def test_search_code_ignores_case_and_gives_path_and_line(project):
    # .env, node_modules and the binary logo.png also contain "hello" but must not show up.
    assert tools.search_code("HELLO").splitlines() == ["app.py:2: return 'hello'", "src/util.py:1: GREETING = 'Hello'"]


def test_search_code_says_when_nothing_matches(project):
    assert tools.search_code("goodbye") == "no matches for 'goodbye'"


def test_search_code_stops_at_the_limit(project, monkeypatch):
    monkeypatch.setattr(tools, "MAX_MATCHES", 1)
    assert tools.search_code("hello").splitlines()[-1].startswith("... more than 1 matches")


def test_read_file_numbers_every_line(project):
    assert tools.read_file("app.py") == "1: def greet():\n2:     return 'hello'"


def test_read_file_can_read_a_range(project):
    assert tools.read_file("app.py", start_line=2, end_line=99) == "2:     return 'hello'"


@pytest.mark.parametrize("path", [".env", "../outside.txt", "node_modules/lib.js", "missing.py", "src", "logo.png"])
def test_read_file_refuses_what_it_must_not_or_cannot_read(project, path):
    with pytest.raises(ValueError):
        tools.read_file(path)


def test_run_tool_turns_an_error_into_a_tool_result(project):
    block = SimpleNamespace(id="call_1", name="read_file", input={"path": ".env"})
    result = tools.run_tool(block)
    assert result["tool_use_id"] == "call_1"
    assert result["is_error"] is True
    assert result["content"].startswith("Error:")


def test_run_tool_rejects_an_unknown_tool(project):
    block = SimpleNamespace(id="call_1", name="delete_everything", input={})
    assert tools.run_tool(block)["content"] == "Error: unknown tool delete_everything"
