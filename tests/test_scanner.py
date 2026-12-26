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


def test_expanded_secret_files_dirs_and_allowlists(tmp_path: Path) -> None:
    blocked_files = [
        ".aws/credentials",
        "infra/.AWS/Credentials",
        ".kube/config",
        "clusters/.kube/config",
        ".docker/config.json",
        "ci/.docker/config.json",
        "terraform.tfstate",
        "infra/terraform.tfstate.backup",
        "prod.tfvars",
        "prod.env",
        ".envrc",
        ".dev.vars",
        "_netrc",
        ".pgpass",
        ".my.cnf",
        "oauth/client_secret_12345.json",
        "keys/demo-firebase-adminsdk-abcde.json",
        "keys/id_rsa_prod",
        "keys/id_ed25519_deploy",
        "keys/id_ecdsa_ci",
        "keys/id_dsa_legacy",
        "keys/server.ppk",
    ]
    allowed_files = [
        ".env.example",
        ".env.sample",
        ".env.template",
        ".env.dist",
        ".env.defaults",
        ".env.schema",
        "keys/id_rsa.pub",
        "keys/id_ed25519.pub",
        "src/app.py",
    ]

    for rel in blocked_files + allowed_files:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("DATA=1\n", encoding="utf-8")

    # Secret directories themselves must also be excluded from workspace scan
    for secret_dir in (".aws", ".ssh", ".gnupg", ".kube", ".docker"):
        d = tmp_path / secret_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "notes.txt").write_text("private dir content\n", encoding="utf-8")

    for rel in blocked_files:
        assert is_secret_file(rel), f"Expected secret file blocked: {rel}"
    for rel in allowed_files:
        assert not is_secret_file(rel), f"Expected file allowed: {rel}"

    scan = scan_workspace(tmp_path)
    rels = {f.rel_path for f in scan.files}
    assert set(allowed_files).issubset(rels)
    for rel in blocked_files:
        assert rel not in rels
    for secret_dir in (".aws", ".ssh", ".gnupg", ".kube", ".docker"):
        assert not any(r.startswith(secret_dir + "/") for r in rels)


def test_expanded_inline_redaction_and_code_non_false_positives() -> None:
    stripe1 = "sk_" + "live_" + "51AbCdEfGhIjKlMnOpQrStUv"
    stripe2 = "rk_" + "live_" + "98ZyXwVuTsRqPoNmLkJiHgFe"
    stripe3 = "whsec_" + "1234567890abcdef12345678"
    gitlab_tok = "glpat-" + "AbCdEf1234567890XyZw"
    npm_tok = "npm_" + "1234567890abcdefghijklmno"
    pypi_tok = "pypi-" + "AgEIcHlwaS5vcmcCJDEyMzQ1Njc4OTA"
    aws_temp = "ASIA" + "1234567890ABCDEF"
    sample = "\n".join(
        [
            '{"api_key": "json_secret_value_9988", "client_secret": "json_client_secret_77"}',
            'OPENAI_API_KEY = "prefixed_openai_secret_1234"',
            'POSTGRES_PASSWORD="prefixed_pg_password_5678"',
            "  - DB_PASSWORD=yaml_list_secret_9012 # comment",
            "  app_secret: yaml_unquoted_secret_3456",
            "export API_TOKEN=envrc_exported_token_7890",
            "ENV SERVICE_PASSWORD=dockerfile_secret_4321",
            "spring.datasource.password = ini_secret_value_8765",
            'REDIS_URL = "redis://:redisNoUserPass99@redis.internal:6379/0"',
            'REDISS_URL = "rediss://:redissPass99@redis.internal:6380/0"',
            'AMQPS_URL = "amqps://mq:amqpsPass99@mq.internal:5671/vhost"',
            'LDAPS_URL = "ldaps://admin:ldapsPass99@ldap.internal:636"',
            'SMTPS_URL = "smtps://mail:smtpsPass99@smtp.internal:465"',
            'SFTP_URL = "sftp://deploy:sftpPass99@sftp.internal:22"',
            'HDR1 = "bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"',
            'HDR2 = "Basic dXNlcjpzdXBlcl9zZWNyZXRfcGFzc3dvcmQ="',
            f'STRIPE1 = "{stripe1}"',
            f'STRIPE2 = "{stripe2}"',
            f'STRIPE3 = "{stripe3}"',
            f'GITLAB = "{gitlab_tok}"',
            f'NPM = "{npm_tok}"',
            f'PYPI = "{pypi_tok}"',
            f'AWS_TEMP = "{aws_temp}"',
            "-----BEGIN PGP PRIVATE KEY BLOCK-----",
            "Version: GnuPG v2",
            "",
            "lQOYBF1234567890abcdefghijklmnopqrstuvwxyz",
            "=AbCd",
            "-----END PGP PRIVATE KEY BLOCK-----",
            # Code expressions & placeholders that MUST NOT be redacted
            'example_password = "your_password"',
            'dummy_secret = "dummy_secret_value"',
            'template_key = "${MY_SECRET_KEY}"',
            "token: str",
            "token: string",
            'api_key: str = ""',
            "token: Optional[str]",
            "if tok == 'VALID_TOKEN':",
            "if token == 'ACTUAL_LONG_TOKEN_COMPARE':",
            "if token != 'ACTUAL_LONG_TOKEN_COMPARE':",
            "token := 'go_short_decl_value'",
            "password = self.password_hash",
            "api_key = config.api_key_value",
            "auth_token = os.environ.get('TOK')",
            "client_secret = process.env.CLIENT_SECRET",
            "db_password = get_db_password()",
        ]
    )

    redacted, count = redact_secrets(sample)
    assert count >= 24

    must_be_redacted = [
        "json_secret_value_9988",
        "json_client_secret_77",
        "prefixed_openai_secret_1234",
        "prefixed_pg_password_5678",
        "yaml_list_secret_9012",
        "yaml_unquoted_secret_3456",
        "envrc_exported_token_7890",
        "dockerfile_secret_4321",
        "ini_secret_value_8765",
        "redisNoUserPass99",
        "redissPass99",
        "amqpsPass99",
        "ldapsPass99",
        "smtpsPass99",
        "sftpPass99",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "dXNlcjpzdXBlcl9zZWNyZXRfcGFzc3dvcmQ=",
        stripe1,
        stripe2,
        stripe3,
        gitlab_tok,
        npm_tok,
        pypi_tok,
        aws_temp,
        "lQOYBF1234567890abcdefghijklmnopqrstuvwxyz",
    ]
    for secret in must_be_redacted:
        assert secret not in redacted, f"Secret leaked: {secret}"

    must_be_preserved = [
        'example_password = "your_password"',
        'dummy_secret = "dummy_secret_value"',
        'template_key = "${MY_SECRET_KEY}"',
        "token: str",
        "token: string",
        'api_key: str = ""',
        "token: Optional[str]",
        "if tok == 'VALID_TOKEN':",
        "if token == 'ACTUAL_LONG_TOKEN_COMPARE':",
        "if token != 'ACTUAL_LONG_TOKEN_COMPARE':",
        "token := 'go_short_decl_value'",
        "password = self.password_hash",
        "api_key = config.api_key_value",
        "auth_token = os.environ.get('TOK')",
        "client_secret = process.env.CLIENT_SECRET",
        "db_password = get_db_password()",
        " # comment",
    ]
    for preserved in must_be_preserved:
        assert preserved in redacted, f"False positive redaction on: {preserved}"


def test_pem_linear_performance_orphan_redaction_and_line_preservation() -> None:
    import time

    # 1. Strictly linear time on 2,000 unclosed PEM headers (no O(K*N) ReDoS)
    adversarial = "-----BEGIN PRIVATE KEY-----\n" * 2000
    t0 = time.perf_counter()
    redacted_adv, adv_count = redact_secrets(adversarial)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2, f"PEM scanner took too long ({elapsed:.3f}s) on 2,000 unclosed headers"
    assert adv_count == 2000
    assert "BEGIN PRIVATE KEY" not in redacted_adv

    # 2. Orphan/truncated PEM block redacts contiguous armor/base64 lines and stops before code
    orphan_doc = (
        "line1 = 'before'\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "Proc-Type: 4,ENCRYPTED\n"
        "DEK-Info: AES-128-CBC,0123456789ABCDEF\n"
        "\n"
        "MIIEpAIBAAKCAQEA1234567890abcdef\n"
        "aW5zaWRlX3RydW5jYXRlZF9rZXlfYm9keQ==\n"
        "\n"
        "def keep_function():\n"
        "    return 42\n"
    )
    red_compact, c1 = redact_secrets(orphan_doc, preserve_line_numbers=False)
    assert c1 == 1
    assert "BEGIN RSA PRIVATE KEY" not in red_compact
    assert "Proc-Type:" not in red_compact
    assert "MIIEpAIBAAKCAQEA1234567890abcdef" not in red_compact
    assert "aW5zaWRlX3RydW5jYXRlZF9rZXlfYm9keQ==" not in red_compact
    assert "def keep_function():" in red_compact
    assert "return 42" in red_compact

    # 3. preserve_line_numbers=True keeps 1:1 line index alignment for both closed & orphan blocks
    orig_lines = orphan_doc.splitlines()
    red_aligned, c2 = redact_secrets(orphan_doc, preserve_line_numbers=True)
    aligned_lines = red_aligned.splitlines()
    assert c2 == 1
    assert len(aligned_lines) == len(orig_lines)
    assert aligned_lines[0] == "line1 = 'before'"
    assert aligned_lines[1:7] == ["[REDACTED_SECRET]"] * 6
    assert aligned_lines[7] == ""
    assert aligned_lines[8] == "def keep_function():"
    assert aligned_lines[9] == "    return 42"

    closed_doc = (
        "first = 1\n"
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ==\n"
        "-----END OPENSSH PRIVATE KEY-----\n"
        "last = 5\n"
    )
    closed_aligned, c3 = redact_secrets(closed_doc, preserve_line_numbers=True)
    closed_lines = closed_aligned.splitlines()
    assert c3 == 1
    assert closed_lines == [
        "first = 1",
        "[REDACTED_SECRET]",
        "[REDACTED_SECRET]",
        "[REDACTED_SECRET]",
        "last = 5",
    ]


def test_closed_pem_non_base64_js_python_comment_and_orphan_variants() -> None:
    # Closed PEM with JS string concatenation, Python list, comments, and non-base64 body text
    js_pem = (
        "const key =\n"
        "  '-----BEGIN RSA PRIVATE KEY-----\\n' +\n"
        "  'NON-BASE64_KEY_BODY-LINE!' +\n"
        "  'MIIEpAIBAAKCAQEA1234567890\\n' +\n"
        "  '-----END RSA PRIVATE KEY-----';\n"
        "const after = 1;\n"
    )
    red_js, c_js = redact_secrets(js_pem, preserve_line_numbers=True)
    assert c_js == 1
    assert "NON-BASE64_KEY_BODY-LINE!" not in red_js
    assert "MIIEpAIBAAKCAQEA1234567890" not in red_js
    assert "const after = 1;" in red_js
    assert len(red_js.splitlines()) == len(js_pem.splitlines())

    py_list_pem = (
        "PEM_LINES = [\n"
        "    '-----BEGIN PRIVATE KEY-----',\n"
        "    'secret-body-with-hyphens-123',\n"
        "    '-----END PRIVATE KEY-----',\n"
        "]\n"
    )
    red_py, c_py = redact_secrets(py_list_pem)
    assert c_py == 1
    assert "secret-body-with-hyphens-123" not in red_py
    assert "PEM_LINES = [" in red_py

    commented_pem = (
        "# -----BEGIN EC PRIVATE KEY-----\n"
        "# custom-non-base64-payload-line\n"
        "# -----END EC PRIVATE KEY-----\n"
        "x = 42\n"
    )
    red_cmt, c_cmt = redact_secrets(commented_pem, preserve_line_numbers=True)
    assert c_cmt == 1
    assert "custom-non-base64-payload-line" not in red_cmt
    assert red_cmt.splitlines()[-1] == "x = 42"

    # Orphan commented / JS-concatenated PEM block redacts contiguous key lines and stops before code
    orphan_variants = (
        "// -----BEGIN RSA PRIVATE KEY-----\n"
        "// MIIEpAIBAAKCAQEA1234567890abcdef\n"
        "// const safeCode = 1;\n"
        "const k =\n"
        "  '-----BEGIN PRIVATE KEY-----\\n' +\n"
        "  'MIIEpAIBAAKCAQEA9876543210fedcba\\n' +\n"
        "  'end';\n"
        "return ok;\n"
    )
    red_orph, c_orph = redact_secrets(orphan_variants)
    assert c_orph == 2
    assert "MIIEpAIBAAKCAQEA1234567890abcdef" not in red_orph
    assert "MIIEpAIBAAKCAQEA9876543210fedcba" not in red_orph
    assert "// const safeCode = 1;" in red_orph
    assert "return ok;" in red_orph


def test_unquoted_kv_preserves_code_attr_and_snake_var_assignments() -> None:
    code_and_config = "\n".join(
        [
            # Must NOT be redacted (source code assignments & types)
            "    cfg.api.api_key = submitted_key",
            "    self.api_key = submitted_key",
            "    this.auth_token = incomingToken",
            "    cls.client_secret = defaultSecret",
            "    api_key = submitted_key",
            "    token: undefined",
            "    api_key: unknown",
            "    secret: object",
            # MUST still be redacted (ALL-CAPS env, YAML ':', INI/properties secrets)
            "OPENAI_API_KEY=lower_snake_env_secret",
            "  db_password: lower_snake_yaml_secret",
            "spring.datasource.password = MyMixedCasePass",
            "app.auth.token = prod_token_9988",
            "db.password = s3cr3t!pass",
        ]
    )
    redacted, count = redact_secrets(code_and_config)
    assert count == 5

    for preserved in (
        "    cfg.api.api_key = submitted_key",
        "    self.api_key = submitted_key",
        "    this.auth_token = incomingToken",
        "    cls.client_secret = defaultSecret",
        "    api_key = submitted_key",
        "    token: undefined",
        "    api_key: unknown",
        "    secret: object",
    ):
        assert preserved in redacted, f"False positive redaction on: {preserved}"

    for secret in (
        "lower_snake_env_secret",
        "lower_snake_yaml_secret",
        "MyMixedCasePass",
        "prod_token_9988",
        "s3cr3t!pass",
    ):
        assert secret not in redacted, f"Secret leaked: {secret}"
