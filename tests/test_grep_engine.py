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


def test_grep_ignore_globs_no_config_and_glob_precedence(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "src" / "Gen").mkdir(parents=True)
    (tmp_path / "src" / "Core").mkdir(parents=True)
    (tmp_path / "src" / "Core" / "main.py").write_text("TARGET_SYM = 1\n", encoding="utf-8")
    (tmp_path / "src" / "Core" / "auto.generated.py").write_text("TARGET_SYM = 2\n", encoding="utf-8")
    (tmp_path / "src" / "Gen" / "gen.py").write_text("TARGET_SYM = 3\n", encoding="utf-8")
    (tmp_path / ".env").write_text("TARGET_SYM=secret_env_val\n", encoding="utf-8")
    (tmp_path / "prod.env").write_text("TARGET_SYM=prod_env_val\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("TARGET_SYM=local_secret_val\n", encoding="utf-8")

    # Malicious RIPGREP_CONFIG_PATH must be ignored because --no-config is passed
    bad_rg_cfg = tmp_path / "malicious.rgrc"
    bad_rg_cfg.write_text("--unrestricted\n--hidden\n--glob=!src/Core/**\n--glob=.env\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(bad_rg_cfg))

    ig = ["src/Gen/**", "*.generated.py", "!.env"]
    rg_res = grep_search(tmp_path, "TARGET_SYM", ignore_globs=ig, force_engine="rg")
    py_res = grep_search(tmp_path, "TARGET_SYM", ignore_globs=ig, force_engine="python")

    assert rg_res.matches == py_res.matches
    assert [(m.rel_path, m.line) for m in rg_res.matches] == [
        ("src/Core/main.py", 1),
    ]

    # User path_glob attempting to match .env, prod.env, or .env.local must still be blocked
    for evil_glob in ("*.env", ".env", ".env.*"):
        rg_env = grep_search(tmp_path, "TARGET_SYM", path_glob=evil_glob, force_engine="rg")
        py_env = grep_search(tmp_path, "TARGET_SYM", path_glob=evil_glob, force_engine="python")
        assert rg_env.matches == [], f"rg leaked secret file for path_glob={evil_glob}"
        assert py_env.matches == [], f"python_fallback leaked secret file for path_glob={evil_glob}"

    # User path_glob="*.py" cannot override ignore_globs
    rg_py = grep_search(tmp_path, "TARGET_SYM", path_glob="*.py", ignore_globs=ig, force_engine="rg")
    py_py = grep_search(tmp_path, "TARGET_SYM", path_glob="*.py", ignore_globs=ig, force_engine="python")
    assert rg_py.matches == py_py.matches
    assert [m.rel_path for m in rg_py.matches] == ["src/Core/main.py"]


def test_grep_whole_file_redaction_mid_pem_and_long_line(tmp_path: Path) -> None:
    pem_file = tmp_path / "keys.py"
    pem_file.write_text(
        "HEADER_MARKER = 1\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEA9876543210MIDPEMBASE64\n"
        "-----END RSA PRIVATE KEY-----\n"
        "FOOTER_MARKER = 5\n",
        encoding="utf-8",
    )

    # Exact 1-indexed line number preserved after multi-line PEM block in both engines
    rg_footer = grep_search(tmp_path, "FOOTER_MARKER", force_engine="rg")
    py_footer = grep_search(tmp_path, "FOOTER_MARKER", force_engine="python")
    assert rg_footer.matches == py_footer.matches
    assert [(m.rel_path, m.line, m.text) for m in rg_footer.matches] == [
        ("keys.py", 5, "FOOTER_MARKER = 5"),
    ]

    # Searching a mid-PEM base64 token must NEVER leak base64 in either engine
    rg_mid = grep_search(tmp_path, "MIDPEMBASE64", force_engine="rg")
    py_mid = grep_search(tmp_path, "MIDPEMBASE64", force_engine="python")
    assert all("MIDPEMBASE64" not in m.text for m in rg_mid.matches)
    assert all("MIIEpAIBAAKCAQEA" not in m.text for m in rg_mid.matches)
    if rg_mid.matches:
        assert rg_mid.matches[0].line == 3
        assert rg_mid.matches[0].text == "[REDACTED_SECRET]"
    assert py_mid.matches == []

    # >1000-char JSON line where a secret spans across char 1000 must be redacted BEFORE truncation
    pad = "A" * 965
    secret_val = "long_line_boundary_secret_value_999"
    long_line = f'{{"tag": "LONG_FIND", "pad": "{pad}", "api_key": "{secret_val}"}}\n'
    assert len(long_line) > 1020
    (tmp_path / "long.json").write_text(long_line, encoding="utf-8")

    rg_long = grep_search(tmp_path, "LONG_FIND", force_engine="rg")
    py_long = grep_search(tmp_path, "LONG_FIND", force_engine="python")
    assert rg_long.matches == py_long.matches
    assert len(rg_long.matches) == 1
    assert "long_line_boundary" not in rg_long.matches[0].text
    assert secret_val not in rg_long.matches[0].text
    assert len(rg_long.matches[0].text) <= 1100


def test_find_system_rg_ignores_windows_cwd_and_relative_path(tmp_path: Path, monkeypatch) -> None:
    import os
    import codescope.grep_engine as ge

    cwd_dir = tmp_path / "untrusted_repo"
    cwd_dir.mkdir()
    fake_cwd_rg = cwd_dir / "rg.exe"
    fake_cwd_rg.write_bytes(b"fake")

    safe_bin_dir = tmp_path / "safe_tools"
    safe_bin_dir.mkdir()
    safe_rg = safe_bin_dir / "rg.exe"
    safe_rg.write_bytes(b"safe")

    monkeypatch.setattr(ge, "_is_windows", lambda: True)
    monkeypatch.chdir(cwd_dir)

    # Even if PATH contains empty entries, '.', relative paths, and CWD itself, CWD rg.exe must be skipped
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", "relative\\bin", str(cwd_dir)]))
    assert ge._find_system_rg() is None

    # Adding a legitimate absolute non-CWD directory finds only safe_rg
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(cwd_dir), str(safe_bin_dir)]))
    found = ge._find_system_rg()
    assert found is not None
    assert Path(found).resolve() == safe_rg.resolve()


def test_python_fallback_hard_timeout_and_invalid_regex(tmp_path: Path, monkeypatch) -> None:
    import pytest
    import codescope.grep_engine as ge

    (tmp_path / "evil.txt").write_text(("a" * 35) + "c\n", encoding="utf-8")

    # Invalid regex raises ValueError immediately (parent pre-compile)
    with pytest.raises(ValueError, match="Invalid regex"):
        grep_search(tmp_path, "(unclosed", force_engine="python")

    # Catastrophic backtracking regex is hard-killed by subprocess timeout
    monkeypatch.setattr(ge, "_RG_TIMEOUT_SECONDS", 0.6)
    with pytest.raises(TimeoutError, match="timed out"):
        grep_search(tmp_path, r"(a+)+b", force_engine="python")


def test_python_fallback_ignores_malicious_cwd_codescope_module(tmp_path: Path, monkeypatch) -> None:
    marker = tmp_path / "pwned.txt"
    evil_dir = tmp_path / "untrusted_cwd"
    evil_dir.mkdir()
    (evil_dir / "codescope.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('PWNED', encoding='utf-8')\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("SAFE_NEEDLE = 1\n", encoding="utf-8")

    monkeypatch.chdir(evil_dir)
    res = grep_search(repo, "SAFE_NEEDLE", force_engine="python")
    assert not marker.exists(), "Subprocess imported malicious CWD codescope.py!"
    assert [(m.rel_path, m.line, m.text) for m in res.matches] == [("app.py", 1, "SAFE_NEEDLE = 1")]


def test_grep_standalone_cr_line_number_alignment_and_fail_closed(tmp_path: Path, monkeypatch) -> None:
    import codescope.grep_engine as ge

    # Standalone '\r' must NOT split into extra lines (1:1 parity with ripgrep)
    cr_file = tmp_path / "cr_test.txt"
    cr_file.write_bytes(b"prefix\rinline_cr\nLINE_TWO_NEEDLE\nLINE_THREE\n")

    rg_res = grep_search(tmp_path, "LINE_TWO_NEEDLE", force_engine="rg")
    py_res = grep_search(tmp_path, "LINE_TWO_NEEDLE", force_engine="python")
    assert rg_res.matches == py_res.matches
    assert [(m.rel_path, m.line, m.text) for m in rg_res.matches] == [
        ("cr_test.txt", 2, "LINE_TWO_NEEDLE"),
    ]

    # Fail-closed: if _read_redacted_file_lines rejects a file (returns None), rg must skip it, NEVER leak raw text
    (tmp_path / "secret_like.txt").write_text("RAW_SECRET_PAYLOAD_SHOULD_NOT_LEAK\n", encoding="utf-8")
    monkeypatch.setattr(ge, "_read_redacted_file_lines", lambda *_a, **_kw: None)
    fc_res = grep_search(tmp_path, "RAW_SECRET_PAYLOAD_SHOULD_NOT_LEAK", force_engine="rg")
    assert fc_res.matches == []
