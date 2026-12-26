"""Tests for codescope.scanner: multi-language filters, .gitignore, secret blocking, redaction."""

from __future__ import annotations

from pathlib import Path

from codescope.scanner import (
    is_secret_file,
    read_sanitized_file,
    redact_secrets,
    scan_workspace,
)


def test_scanner_filters_noise_locks_binaries_and_gitignore(tmp_path: Path) -> None:
    # Valid source files
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    (tmp_path / "src" / "util.ts").write_text("export const x = 42;\n", encoding="utf-8")

    # Ignored multi-language dirs
    for d in ["node_modules/pkg", ".venv/lib", "__pycache__", "target/debug", ".godot/cache", ".serena/cache", "Library/Artifacts"]:
        p = tmp_path / d
        p.mkdir(parents=True)
        (p / "ignored.py").write_text("print('noise')\n", encoding="utf-8")
    (tmp_path / ".serena" / "project.yml").write_text("project_name: demo\n", encoding="utf-8")

    # Ignored lock files, minified bundles & Godot .uid sidecars
    (tmp_path / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")
    (tmp_path / "Cargo.lock").write_text("version = 3\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (tmp_path / "src" / "bundle.min.js").write_text("var a=1;\n", encoding="utf-8")
    (tmp_path / "src" / "app.cs.uid").write_text("uid://abcdef123456\n", encoding="utf-8")
    (tmp_path / ".codescope.json").write_text('{"sharding": {"target_tokens": 120000}}\n', encoding="utf-8")

    # Binary extension & null-byte file
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (tmp_path / "src" / "raw.txt").write_bytes(b"abc\x00def")

    # Root and nested .gitignore
    (tmp_path / ".gitignore").write_text("generated/\n*.log\n", encoding="utf-8")
    (tmp_path / "generated").mkdir()
    (tmp_path / "generated" / "gen.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "debug.log").write_text("log line\n", encoding="utf-8")

    (tmp_path / "src" / ".gitignore").write_text("local_only.py\n", encoding="utf-8")
    (tmp_path / "src" / "local_only.py").write_text("secret = 1\n", encoding="utf-8")

    result = scan_workspace(tmp_path)
    rels = [f.rel_path for f in result.files]

    assert "src/app.py" in rels
    assert "src/util.ts" in rels
    assert "package-lock.json" not in rels
    assert "Cargo.lock" not in rels
    assert "uv.lock" not in rels
    assert "src/bundle.min.js" not in rels
    assert "src/app.cs.uid" not in rels
    assert ".codescope.json" not in rels
    assert "logo.png" not in rels
    assert "src/raw.txt" not in rels
    assert "generated/gen.py" not in rels
    assert "debug.log" not in rels
    assert "src/local_only.py" not in rels
    assert not any("node_modules" in r or ".venv" in r or ".godot" in r or ".serena" in r for r in rels)


def test_scanner_extra_ignore_globs_and_sanitization(tmp_path: Path) -> None:
    (tmp_path / "src" / "Gen").mkdir(parents=True)
    (tmp_path / "src" / "Core").mkdir(parents=True)
    (tmp_path / "src" / "Core" / "Main.cs").write_text("class Main {}\n", encoding="utf-8")
    (tmp_path / "src" / "Core" / "Auto.generated.cs").write_text("class Auto {}\n", encoding="utf-8")
    (tmp_path / "src" / "Gen" / "ByteBuf.cs").write_text("class ByteBuf {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=123456\n", encoding="utf-8")

    scan = scan_workspace(
        tmp_path,
        ignore_globs=[
            "src/Gen/**",
            "*.generated.cs",
            "!.env",
            "/etc/passwd",
            "../escape/**",
            "# comment",
        ],
    )
    rels = [f.rel_path for f in scan.files]
    assert rels == ["src/Core/Main.cs"]
    assert ".env" in scan.skipped_secret_files


def test_secret_file_blocking_and_env_template_allowlist(tmp_path: Path) -> None:
    blocked = [
        ".env",
        ".env.local",
        ".env.production",
        "certs/server.pem",
        "certs/private.key",
        "ssh/id_rsa",
        "config/credentials.json",
        "config/service-account-prod.json",
    ]
    allowed = [
        ".env.example",
        ".env.sample",
        ".env.template",
        "src/secret_manager.py",
    ]

    for rel in blocked + allowed:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("KEY=value\n", encoding="utf-8")

    for rel in blocked:
        assert is_secret_file(rel), f"Expected secret file blocked: {rel}"
    for rel in allowed:
        assert not is_secret_file(rel), f"Expected file allowed: {rel}"

    scan = scan_workspace(tmp_path)
    rels = {f.rel_path for f in scan.files}
    assert set(allowed).issubset(rels)
    for rel in blocked:
        assert rel not in rels
        assert rel in scan.skipped_secret_files


def test_inline_credential_redaction(tmp_path: Path) -> None:
    sample = (
        'OPENAI_KEY = "sk-live-1234567890abcdefghijklmno"\n'
        'GH_TOKEN = "ghp_1234567890abcdefghijklmnop"\n'
        'AWS_ID = "AKIA1234567890ABCDEF"\n'
        'AUTH = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"\n'
        'DB_URL = "postgresql://admin:s3cr3tP@ss@db.internal:5432/app"\n'
        'api_key = "real_super_secret_token_999"\n'
        'example_password = "your_password"\n'
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEA1234567890\n"
        "-----END RSA PRIVATE KEY-----\n"
    )
    f = tmp_path / "settings.py"
    f.write_text(sample, encoding="utf-8")

    redacted, count = redact_secrets(sample)
    assert count >= 6
    assert "sk-live-1234567890abcdefghijklmno" not in redacted
    assert "ghp_1234567890abcdefghijklmnop" not in redacted
    assert "AKIA1234567890ABCDEF" not in redacted
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in redacted
    assert "real_super_secret_token_999" not in redacted
    assert "MIIEpAIBAAKCAQEA1234567890" not in redacted
    assert "[REDACTED_SECRET]" in redacted
    # Placeholder preserved
    assert 'example_password = "your_password"' in redacted

    sanitized_disk = read_sanitized_file(f)
    assert sanitized_disk == redacted


def test_scanner_blocks_ntfs_junction_and_symlinks(tmp_path: Path, monkeypatch) -> None:
    import os
    import subprocess

    outside = tmp_path / "outside_secrets"
    outside.mkdir()
    (outside / "host_secret.txt").write_text("OUTSIDE_HOST_DATA\n", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=123456\n", encoding="utf-8")

    if os.name == "nt":
        junc = repo / "linked_outside"
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc), str(outside)], capture_output=True, text=True)
        assert proc.returncode == 0
        scan = scan_workspace(repo)
        rels = [f.rel_path for f in scan.files]
        assert rels == ["app.py"]
        assert not any("host_secret" in r for r in rels)

    # Also verify symlinked file pointing to internal .env or external path is never ingested
    fake_link = repo / "innocent_link.txt"
    fake_link.write_text("placeholder\n", encoding="utf-8")
    orig_is_symlink = Path.is_symlink
    orig_resolve = Path.resolve

    def _fake_is_symlink(self: Path) -> bool:
        if self == fake_link:
            return True
        return orig_is_symlink(self)

    def _fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == fake_link:
            return (repo / ".env").resolve()
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
    monkeypatch.setattr(Path, "resolve", _fake_resolve)

    scan2 = scan_workspace(repo)
    assert [f.rel_path for f in scan2.files] == ["app.py"]
    assert "innocent_link.txt" in scan2.skipped_secret_files
