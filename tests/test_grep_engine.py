"""Tests for codescope.grep_engine: bundled bin/rg.exe parity with pure-Python regex fallback."""

from __future__ import annotations

from pathlib import Path

from codescope.grep_engine import grep_search, resolve_rg_binary


def test_bundled_rg_is_resolved() -> None:
    rg_bin, label = resolve_rg_binary()
    assert rg_bin is not None
    assert label == "bundled_rg"
    assert Path(rg_bin).is_file()


def test_rg_and_python_fallback_output_parity(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / ".gitignore").write_text("ignored_dir/\n", encoding="utf-8")
    (tmp_path / "ignored_dir").mkdir()

    (tmp_path / "src" / "auth.py").write_text(
        "def verify_token(tok):\n"
        "    # Token check\n"
        "    api_key = 'sk-live-1234567890abcdefghijklmnop'\n"
        "    return tok == 'VALID_TOKEN'\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "notes.md").write_text("Discuss verify_token and VALID_TOKEN.\n", encoding="utf-8")
    (tmp_path / "ignored_dir" / "skip.py").write_text("VALID_TOKEN = True\n", encoding="utf-8")
    (tmp_path / ".env").write_text("VALID_TOKEN=super_secret_env\n", encoding="utf-8")

    rg_res = grep_search(tmp_path, r"VALID_TOKEN", force_engine="rg")
    py_res = grep_search(tmp_path, r"VALID_TOKEN", force_engine="python")

    assert rg_res.engine == "bundled_rg"
    assert py_res.engine == "python_fallback"
    assert rg_res.matches == py_res.matches
    assert [(m.rel_path, m.line) for m in rg_res.matches] == [
        ("docs/notes.md", 1),
        ("src/auth.py", 4),
    ]

    # Case-insensitive + path_glob filter parity
    rg_ci = grep_search(tmp_path, "token", path_glob="*.py", case_sensitive=False, force_engine="rg")
    py_ci = grep_search(tmp_path, "token", path_glob="*.py", case_sensitive=False, force_engine="python")
    assert rg_ci.matches == py_ci.matches
    assert all(m.rel_path.endswith(".py") for m in rg_ci.matches)

    # Inline secrets redacted in both engines
    rg_sec = grep_search(tmp_path, "api_key", force_engine="rg")
    py_sec = grep_search(tmp_path, "api_key", force_engine="python")
    assert rg_sec.matches == py_sec.matches
    assert len(rg_sec.matches) == 1
    assert "sk-live-1234567890abcdefghijklmnop" not in rg_sec.matches[0].text
    assert "[REDACTED_SECRET]" in rg_sec.matches[0].text


def test_grep_truncates_huge_lines_and_falls_back_on_exec_error(tmp_path: Path, monkeypatch) -> None:
    import codescope.grep_engine as ge

    huge_line = "NEEDLE " + ("A" * 5000) + "\n"
    (tmp_path / "huge.txt").write_text(huge_line * 5, encoding="utf-8")

    rg_res = grep_search(tmp_path, "NEEDLE", max_results=2, force_engine="rg")
    py_res = grep_search(tmp_path, "NEEDLE", max_results=2, force_engine="python")

    assert rg_res.truncated is True
    assert py_res.truncated is True
    assert len(rg_res.matches) == 2
    assert len(py_res.matches) == 2
    assert all(len(m.text) <= 1100 for m in rg_res.matches)
    assert all(len(m.text) <= 1100 for m in py_res.matches)

    # Non-Windows must never pick Windows bin/rg.exe
    monkeypatch.setattr(ge, "_is_windows", lambda: False)
    monkeypatch.setattr(ge.shutil, "which", lambda _name: None)
    rg_bin, label = ge.resolve_rg_binary()
    assert rg_bin is None
    assert label == "python_fallback"

    # Auto mode gracefully falls back to python_fallback if rg execution raises OSError
    monkeypatch.setattr(ge, "resolve_rg_binary", lambda: ("/broken/rg", "bundled_rg"))

    def _boom(*args, **kwargs):
        raise OSError("Exec format error")

    monkeypatch.setattr(ge, "_run_rg_subprocess", _boom)
    fb_res = grep_search(tmp_path, "NEEDLE", max_results=2, force_engine="auto")
    assert fb_res.engine == "python_fallback"
    assert len(fb_res.matches) == 2
