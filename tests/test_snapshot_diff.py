"""Tests for frozen baseline snapshot, unified Git/difflib diff overlay, fallback, and auto-rebase."""

from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path

import httpx

from codescope.config import CodeScopeConfig, ContextConfig, ShardingConfig, load_config, save_config
from codescope.prompt_builder import assemble_module_prompt, inspect_workspace_shards
from codescope.scanner import scan_workspace
from codescope.sharder import ensure_shard_plan
from codescope.snapshot import (
    compute_module_diff_overlay,
    ensure_baseline_snapshot,
    evaluate_rebase_needed,
    get_snapshot_path,
    load_baseline_snapshot,
    prepare_workspace_context,
)
from codescope.web_dashboard import DashboardServerManager


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def _make_sample_repo(repo: Path) -> None:
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_b").mkdir(parents=True)
    (repo / "shared").mkdir(parents=True)

    (repo / "README.md").write_text("# Demo\nShared overview.\n", encoding="utf-8")
    (repo / "shared" / "types.py").write_text("CONTRACT_V = 1\n", encoding="utf-8")
    (repo / "mod_a" / "alpha.py").write_text(
        "def compute_alpha(x: int) -> int:\n"
        "    step1 = x + 1\n"
        "    step2 = step1 * 2\n"
        "    return step2\n\n"
        "def helper_alpha() -> str:\n"
        "    return 'OLD_HELPER'\n",
        encoding="utf-8",
    )
    (repo / "mod_a" / "legacy.py").write_text("LEGACY_FLAG = True\n", encoding="utf-8")
    (repo / "mod_b" / "beta.py").write_text("def compute_beta():\n    return 'BETA_1'\n" * 40, encoding="utf-8")


def test_non_git_snapshot_diff_overlay_byte_frozen_prefix_and_revert(tmp_path: Path) -> None:
    repo = tmp_path / "nongit_repo"
    data_dir = tmp_path / "data"
    _make_sample_repo(repo)

    sh_cfg = ShardingConfig(target_tokens=600, max_tokens=1500, shared_base_max_tokens=500, separate_tests=True)
    plan, scan0, rebuilt = ensure_shard_plan(repo, sh_cfg, data_dir=data_dir)
    assert rebuilt is True
    assert not (repo / ".git").exists()
    assert get_snapshot_path(repo, data_dir=data_dir).is_file()

    snap = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap is not None
    assert snap.baseline_git_commit == ""

    ctx_cfg = ContextConfig(
        update_mode="diff_overlay",
        diff_context_mode="function",
        diff_unified_lines=3,
        diff_max_function_lines=300,
    )
    mod_a = next(s.module_id for s in plan.shards if any("mod_a" in g for g in s.globs))
    p0 = assemble_module_prompt(plan, scan0, mod_a, "Q0", context_cfg=ctx_cfg, snapshot=snap)
    assert p0.update_mode == "diff_overlay"
    assert p0.hot_tokens == 0

    # 1. Modify alpha.py, modify shared/types.py, delete legacy.py, add new_feat.py
    alpha_path = repo / "mod_a" / "alpha.py"
    orig_alpha = alpha_path.read_text(encoding="utf-8")
    alpha_path.write_text(orig_alpha.replace("step2 = step1 * 2", "step2 = step1 * 9"), encoding="utf-8")
    (repo / "shared" / "types.py").write_text("CONTRACT_V = 2\n", encoding="utf-8")
    (repo / "mod_a" / "legacy.py").unlink()
    (repo / "mod_a" / "new_feat.py").write_text("def brand_new():\n    return 'NEW_OK'\n", encoding="utf-8")

    scan1 = scan_workspace(repo)
    p1 = assemble_module_prompt(plan, scan1, mod_a, "Q1", context_cfg=ctx_cfg, snapshot=snap)

    # Layer 1 + Layer 2 + Layer 3 MUST stay 100% byte-for-byte frozen!
    assert p1.prefix_1_2_3 == p0.prefix_1_2_3
    assert p1.diff_engine == "difflib"
    assert not (repo / ".git").exists()  # Never touches or creates .git in user repo
    assert "mod_a/alpha.py" in p1.modified_files
    assert "shared/types.py" in p1.modified_files
    assert "mod_a/new_feat.py" in p1.added_files
    assert "mod_a/legacy.py" in p1.deleted_files
    assert "def compute_alpha" in p1.layer4_hot  # function context included
    assert "+    step2 = step1 * 9" in p1.layer4_hot
    assert "NEW_OK" in p1.layer4_hot
    assert "mod_a/legacy.py (deleted" in p1.layer4_hot

    # 2. Revert alpha.py back to original content (even with newer mtime) -> disappears from diff!
    alpha_path.write_text(orig_alpha, encoding="utf-8")
    os.utime(alpha_path, ns=(plan.baseline_mtime_ns + 50_000_000_000, plan.baseline_mtime_ns + 50_000_000_000))
    scan2 = scan_workspace(repo)
    p2 = assemble_module_prompt(plan, scan2, mod_a, "Q2", context_cfg=ctx_cfg, snapshot=snap)
    assert p2.prefix_1_2_3 == p0.prefix_1_2_3
    assert "mod_a/alpha.py" not in p2.modified_files


def test_git_diff_survives_commit_and_falls_back_on_oversized_function(tmp_path: Path) -> None:
    repo = tmp_path / "git_repo"
    data_dir = tmp_path / "data"
    (repo / "src").mkdir(parents=True)

    # Create a giant 120-line function so we can trigger diff_max_function_lines=60 fallback
    big_lines = ["def giant_processor(val: int) -> int:"]
    for i in range(115):
        big_lines.append(f"    v_{i} = val + {i}")
    big_lines.append("    return v_114")
    big_file = repo / "src" / "giant.py"
    big_file.write_text("\n".join(big_lines) + "\n", encoding="utf-8")

    small_file = repo / "src" / "small.py"
    small_file.write_text(
        "def tiny_rule(n: int) -> int:\n    x = n + 1\n    return x * 2\n",
        encoding="utf-8",
    )
    _init_git_repo(repo)

    sh_cfg = ShardingConfig(target_tokens=5000, max_tokens=10000, shared_base_max_tokens=1000)
    plan, scan0, _ = ensure_shard_plan(repo, sh_cfg, data_dir=data_dir)
    snap = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap is not None
    assert len(snap.baseline_git_commit) == 40

    # Edit BOTH files AND git commit them -> diff MUST still be anchored to baseline_git_commit!
    big_file.write_text(
        big_file.read_text(encoding="utf-8").replace("v_60 = val + 60", "v_60 = val + 9999"),
        encoding="utf-8",
    )
    small_file.write_text(
        small_file.read_text(encoding="utf-8").replace("return x * 2", "return x * 7"),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "post-init commit"], cwd=repo, check=True, capture_output=True)

    ctx_cfg = ContextConfig(
        update_mode="diff_overlay",
        diff_context_mode="function",
        diff_unified_lines=3,
        diff_max_function_lines=60,
    )
    scan1 = scan_workspace(repo)
    mod_id = plan.shards[0].module_id
    overlay = compute_module_diff_overlay(plan, scan1, snap, mod_id, ctx_cfg)

    assert overlay.diff_engine == "git"
    assert "src/giant.py" in overlay.modified_files
    assert "src/small.py" in overlay.modified_files
    # Oversized giant.py fell back to -U3 while small.py kept full -W function context
    assert "src/giant.py" in overlay.fallback_files
    assert "src/small.py" not in overlay.fallback_files
    assert "v_60 = val + 9999" in overlay.layer4_text
    assert "v_0 = val + 0" not in overlay.layer4_text  # proves -U3 fallback trimmed giant function
    assert "def tiny_rule" in overlay.layer4_text  # proves small.py kept -W context


def test_secret_redaction_in_snapshot_and_diff(tmp_path: Path) -> None:
    repo = tmp_path / "secret_repo"
    data_dir = tmp_path / "data"
    (repo / "app").mkdir(parents=True)
    cfg_py = repo / "app" / "client.py"
    tok_old = "sk-" + "proj-" + "1234567890abcdefghijklmnop"
    tok_new = "sk-" + "proj-" + "zzzzzzzzzzzzzzzzzzzzzzzzzz"
    cfg_py.write_text(f'API_KEY = "{tok_old}"\nMODE = "v1"\n', encoding="utf-8")

    plan, _, _ = ensure_shard_plan(repo, ShardingConfig(), data_dir=data_dir)
    snap = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap is not None
    assert "1234567890abcdefghijklmnop" not in snap.files["app/client.py"].content
    assert "[REDACTED_SECRET]" in snap.files["app/client.py"].content

    # Edit file inserting a brand-new leaked token + create .env file
    cfg_py.write_text(f'API_KEY = "{tok_new}"\nMODE = "v2"\n', encoding="utf-8")
    (repo / ".env").write_text("SECRET_TOKEN=supersecret123456789\n", encoding="utf-8")

    scan1 = scan_workspace(repo)
    overlay = compute_module_diff_overlay(plan, scan1, snap, plan.shards[0].module_id, ContextConfig())
    assert "zzzzzzzzzzzzzzzzzzzzzzzzzz" not in overlay.layer4_text
    assert "supersecret123456789" not in overlay.layer4_text
    assert ".env" not in overlay.added_files
    assert 'MODE = "v2"' in overlay.layer4_text


def test_auto_rebase_triggers_on_token_and_ratio_thresholds_and_preserves_summaries(tmp_path: Path) -> None:
    repo = tmp_path / "rebase_repo"
    data_dir = tmp_path / "data"
    (repo / "core").mkdir(parents=True)
    target = repo / "core" / "service.py"
    target.write_text("\n".join(f"def fn_{i}(): return {i}" for i in range(60)) + "\n", encoding="utf-8")

    cfg = CodeScopeConfig(
        sharding=ShardingConfig(target_tokens=5000, max_tokens=10000, shared_base_max_tokens=500),
        context=ContextConfig(
            update_mode="diff_overlay",
            auto_rebase_enabled=True,
            auto_rebase_max_tokens=100,
            auto_rebase_max_ratio=0.15,
        ),
    )
    plan, scan0, _ = ensure_shard_plan(repo, cfg.sharding, data_dir=data_dir)
    # Attach a custom summary and verify auto-rebase preserves it
    plan.shards[0].summary = "自定义保留摘要"
    from codescope.sharder import save_shard_plan

    save_shard_plan(plan, data_dir=data_dir)
    old_baseline = plan.baseline_mtime_ns

    # Make a large edit exceeding auto_rebase_max_tokens=100
    target.write_text("\n".join(f"def fn_{i}(): return {i + 1000}" for i in range(60)) + "\n", encoding="utf-8")
    scan1 = scan_workspace(repo)

    # First verify evaluate_rebase_needed detects threshold breach
    snap0 = ensure_baseline_snapshot(repo, plan, scan0, data_dir=data_dir)
    rows_before = inspect_workspace_shards(plan, scan1, context_cfg=cfg.context, snapshot=snap0)
    assert rows_before[0]["needs_rebase"] is True
    assert rows_before[0]["diff_tokens"] > 100

    # prepare_workspace_context auto-rebases and resets diff to 0!
    new_plan, new_snap, rebased, reason = prepare_workspace_context(
        repo,
        plan,
        scan1,
        cfg,
        data_dir=data_dir,
        module_ids=[plan.shards[0].module_id],
        allow_auto_rebase=True,
    )
    assert rebased is True
    assert "diff=" in reason or "ratio=" in reason
    assert new_plan.baseline_mtime_ns >= old_baseline
    assert new_plan.shards[0].summary == "自定义保留摘要"
    assert new_snap is not None

    rows_after = inspect_workspace_shards(new_plan, scan1, context_cfg=cfg.context, snapshot=new_snap)
    assert rows_after[0]["diff_tokens"] == 0
    assert rows_after[0]["needs_rebase"] is False

    # Threshold evaluator respects disabled flag and 0-disabled individual thresholds
    assert evaluate_rebase_needed(10000, 1000, 5000, ContextConfig(auto_rebase_enabled=False))[0] is False
    assert (
        evaluate_rebase_needed(
            10000, 1000, 5000, ContextConfig(auto_rebase_max_tokens=0, auto_rebase_max_ratio=0.0)
        )[0]
        is False
    )


def test_context_config_workspace_override_and_dashboard_roundtrip(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    repo = tmp_path / "cfg_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    # Per-repo .codescope.json can safely override context section
    (repo / ".codescope.json").write_text(
        json.dumps(
            {
                "context": {
                    "update_mode": "diff_overlay",
                    "diff_context_mode": "unified",
                    "diff_unified_lines": 7,
                    "auto_rebase_max_tokens": 12000,
                    "auto_rebase_max_ratio": 0.25,
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(data_dir=data_dir, workspace_path=repo, apply_env=False)
    assert loaded.context.diff_context_mode == "unified"
    assert loaded.context.diff_unified_lines == 7
    assert loaded.context.auto_rebase_max_tokens == 12000
    assert loaded.context.auto_rebase_max_ratio == 0.25

    # Dashboard /api/config + /api/state round-trip
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    mgr = DashboardServerManager(data_dir=data_dir)
    url, _ = mgr.ensure_running(host="127.0.0.1", port=port)
    try:
        with httpx.Client(timeout=5.0, headers={"X-CodeScope-Token": mgr.auth_token or ""}) as client:
            r_save = client.post(
                f"{url}/api/config",
                json={
                    "context": {
                        "update_mode": "diff_overlay",
                        "diff_context_mode": "function",
                        "diff_unified_lines": 4,
                        "diff_max_function_lines": 250,
                        "auto_rebase_enabled": True,
                        "auto_rebase_max_tokens": 15000,
                        "auto_rebase_max_ratio": 0.2,
                    }
                },
            )
            assert r_save.status_code == 200
            saved_ctx = r_save.json()["config"]["context"]
            assert saved_ctx["diff_unified_lines"] == 4
            assert saved_ctx["diff_max_function_lines"] == 250
            assert saved_ctx["auto_rebase_max_tokens"] == 15000
            assert saved_ctx["auto_rebase_max_ratio"] == 0.2

            r_init = client.post(
                f"{url}/api/workspaces/init",
                json={"workspace_path": str(repo), "generate_summaries": False},
            )
            assert r_init.status_code == 200

            (repo / "src" / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
            r_state = client.get(f"{url}/api/state")
            assert r_state.status_code == 200
            ws_info = r_state.json()["shards_by_workspace"][str(repo.resolve())]
            assert ws_info["update_mode"] == "diff_overlay"
            sh0 = ws_info["shards"][0]
            assert sh0["update_mode"] == "diff_overlay"
            assert sh0["diff_tokens"] > 0
            assert sh0["modified_files"] == ["src/app.py"]

            # Switching to legacy cold_hot via config works cleanly
            save_config({"context": {"update_mode": "cold_hot"}}, data_dir=data_dir)
            r_state2 = client.get(f"{url}/api/state")
            # Remove workspace override to observe global cold_hot
            (repo / ".codescope.json").unlink()
            r_state3 = client.get(f"{url}/api/state")
            assert r_state3.json()["shards_by_workspace"][str(repo.resolve())]["update_mode"] == "cold_hot"
    finally:
        mgr.stop()


def test_mega_repo_bounded_tree_fast_scan_and_indexed_shard_matching(tmp_path: Path) -> None:
    from codescope.prompt_builder import build_compact_repo_tree
    from codescope.scanner import ScannedFile, ScanResult
    from codescope.sharder import ShardPlan, ShardSpec, _match_glob_specificity, resolve_shard_files
    from codescope.snapshot import snapshot_known_files
    from codescope.tokenizer import estimate_tokens

    # 1. Bounded repo tree caps massive directory counts strictly within max_tokens
    fake_files = [
        ScannedFile(
            rel_path=f"pkg_{i // 40:02d}/sub_{(i // 8) % 5:02d}/leaf_{i % 8}/module_{i:04d}.py",
            abs_path=tmp_path / f"f_{i}.py",
            size=100,
            mtime_ns=1_700_000_000_000_000_000,
            tokens=30,
            is_test=False,
        )
        for i in range(1200)
    ]
    big_scan = ScanResult(workspace_root=tmp_path, files=fake_files, total_tokens=36000)
    bounded = build_compact_repo_tree(big_scan, max_tokens=1200)
    assert estimate_tokens(bounded) <= 1200
    assert "[REPOSITORY TREE (COMPACT" in bounded

    # 2. Fast snapshot-cached scan_workspace skips unchanged files and matches cold scan identically
    repo = tmp_path / "fast_scan_repo"
    data_dir = tmp_path / "fast_data"
    (repo / "alpha").mkdir(parents=True)
    for i in range(15):
        (repo / "alpha" / f"f_{i}.py").write_text(f"VAL_{i} = {i}\n" * 10, encoding="utf-8")

    plan, scan_cold, _ = ensure_shard_plan(repo, ShardingConfig(), data_dir=data_dir)
    snap = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap is not None
    scan_fast = scan_workspace(repo, known_files=snapshot_known_files(snap))
    assert [(f.rel_path, f.tokens) for f in scan_fast.files] == [(f.rel_path, f.tokens) for f in scan_cold.files]

    # Modify 1 file -> fast scan must detect updated token count
    mod_file = repo / "alpha" / "f_0.py"
    mod_file.write_text("VAL_0 = 999\n" * 100, encoding="utf-8")
    scan_updated = scan_workspace(repo, known_files=snapshot_known_files(snap))
    old_tok = next(f.tokens for f in scan_cold.files if f.rel_path == "alpha/f_0.py")
    new_tok = next(f.tokens for f in scan_updated.files if f.rel_path == "alpha/f_0.py")
    assert new_tok > old_tok

    # 3. Indexed resolve_shard_files matches linear _match_glob_specificity 100% identically
    shards = [
        ShardSpec(module_id="exact_mod", name="E", dirs=["pkg_00"], globs=["pkg_00/sub_00/leaf_0/module_0000.py", "pkg_00/sub_00/*"]),
        ShardSpec(module_id="prefix_mod", name="P", dirs=["pkg_00"], globs=["pkg_00/**", "pkg_01/sub_01/**"]),
        ShardSpec(module_id="wild_mod", name="W", dirs=["."], globs=["*module_0123.py"]),
        ShardSpec(module_id="catchall", name="C", dirs=["."], globs=["**"], is_catchall=True),
    ]
    test_plan = ShardPlan(
        workspace_path=str(tmp_path),
        repo_hash="abc",
        baseline_mtime_ns=0,
        created_at="",
        target_tokens=180000,
        max_tokens=260000,
        shared_base_max_tokens=20000,
        separate_tests=False,
        shards=shards,
    )
    indexed_res = resolve_shard_files(test_plan, big_scan)
    for sid, flist in indexed_res.items():
        for sf in flist:
            best_s, best_sc = shards[-1].module_id, 0
            for s in shards:
                for g in s.globs:
                    sc = _match_glob_specificity(sf.rel_path, g)
                    if sc > best_sc:
                        best_sc = sc
                        best_s = s.module_id
            assert sid == best_s, f"Mismatch on {sf.rel_path}: indexed={sid} linear={best_s}"


def test_c1_python_function_diff_single_line_edit_and_eof_append(tmp_path: Path) -> None:
    from codescope.snapshot import _python_function_context_diff

    # 16-line function with a 1-line edit in the middle -> must NOT delete the whole function
    old_lines = ["def calculate_pipeline(x: int) -> int:"]
    for i in range(1, 15):
        old_lines.append(f"    step_{i} = x + {i}")
    old_lines.append("    return step_14")
    old_text = "\n".join(old_lines) + "\n"
    new_text = old_text.replace("step_10 = x + 10", "step_10 = x + 1000")

    diff_text, fell_back = _python_function_context_diff(
        "src/pipe.py",
        old_text,
        new_text,
        fallback_context_lines=3,
        max_function_lines=200,
    )
    assert fell_back is False
    body_lines = [ln for ln in diff_text.splitlines() if not ln.startswith(("---", "+++", "@@"))]
    minus_lines = [ln for ln in body_lines if ln.startswith("-")]
    plus_lines = [ln for ln in body_lines if ln.startswith("+")]
    context_lines = [ln for ln in body_lines if ln.startswith(" ")]

    assert minus_lines == ["-    step_10 = x + 10"]
    assert plus_lines == ["+    step_10 = x + 1000"]
    assert len(context_lines) == 15
    assert " def calculate_pipeline(x: int) -> int:" in context_lines

    # Appending a new function at EOF -> MUST appear in diff (both n=3 and pure-insert n=0)
    appended_text = old_text + "\ndef appended_at_eof(y: int) -> int:\n    return y * 42\n"
    eof_diff, _ = _python_function_context_diff(
        "src/pipe.py",
        old_text,
        appended_text,
        fallback_context_lines=3,
        max_function_lines=200,
    )
    assert "+def appended_at_eof(y: int) -> int:" in eof_diff
    assert "+    return y * 42" in eof_diff

    eof_diff_n0, _ = _python_function_context_diff(
        "src/pipe.py",
        old_text,
        appended_text,
        fallback_context_lines=0,
        max_function_lines=200,
    )
    assert "+def appended_at_eof(y: int) -> int:" in eof_diff_n0
    assert "+    return y * 42" in eof_diff_n0

    # End-to-end non-git Layer 4 overlay check for EOF function append
    repo = tmp_path / "eof_repo"
    data_dir = tmp_path / "eof_data"
    (repo / "pkg").mkdir(parents=True)
    target = repo / "pkg" / "pipe.py"
    target.write_text(old_text, encoding="utf-8")

    plan, _, _ = ensure_shard_plan(repo, ShardingConfig(), data_dir=data_dir)
    snap = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap is not None

    target.write_text(appended_text, encoding="utf-8")
    scan1 = scan_workspace(repo)
    overlay = compute_module_diff_overlay(plan, scan1, snap, plan.shards[0].module_id, ContextConfig())
    assert overlay.diff_engine == "difflib"
    assert "+def appended_at_eof(y: int) -> int:" in overlay.layer4_text
    assert "+    return y * 42" in overlay.layer4_text


def test_c2_git_safe_flags_batching_and_non_ascii_chinese_filename(
    tmp_path: Path, monkeypatch
) -> None:
    from codescope import snapshot as snapshot_mod

    repo = tmp_path / "c2_git_repo"
    data_dir = tmp_path / "c2_data"
    zh_dir = repo / "模块"
    zh_dir.mkdir(parents=True)
    zh_file = zh_dir / "中文计算.py"
    zh_file.write_text("def 计算总量(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    _init_git_repo(repo)

    # Enable hostile git configs that would break unsafe git invocations
    subprocess.run(["git", "config", "core.quotepath", "true"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "diff.noprefix", "true"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "diff.mnemonicPrefix", "true"], cwd=repo, check=True, capture_output=True)

    plan, _, _ = ensure_shard_plan(repo, ShardingConfig(), data_dir=data_dir)
    snap = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap is not None and len(snap.baseline_git_commit) == 40

    zh_file.write_text("def 计算总量(x: int) -> int:\n    return x + 999\n", encoding="utf-8")
    scan1 = scan_workspace(repo)

    recorded_cmds: list[list[str]] = []
    real_run = snapshot_mod.subprocess.run

    def _spy_run(cmd, *args, **kwargs):
        recorded_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(snapshot_mod.subprocess, "run", _spy_run)

    overlay = compute_module_diff_overlay(plan, scan1, snap, plan.shards[0].module_id, ContextConfig())
    assert overlay.diff_engine == "git"
    assert "模块/中文计算.py" in overlay.modified_files
    assert "+    return x + 999" in overlay.layer4_text

    assert recorded_cmds
    diff_cmd = recorded_cmds[0]
    assert diff_cmd[0] == "git"
    joined = " ".join(diff_cmd)
    for expected in (
        "-c core.fsmonitor=false",
        "-c core.quotepath=false",
        "-c diff.external=",
        "-c diff.noprefix=false",
        "-c diff.mnemonicPrefix=false",
        "--literal-pathspecs",
        "--no-ext-diff",
        "--no-textconv",
    ):
        assert expected in joined, f"Missing safe git flag {expected!r} in {diff_cmd}"

    # Verify batching respects both max_paths=80 and max_chars=12_000
    many_paths = [f"dir/file_{i:03d}.py" for i in range(185)]
    batches = snapshot_mod._batch_rel_paths(many_paths)
    assert len(batches) == 3
    assert [len(b) for b in batches] == [80, 80, 25]

    long_paths = [f"{'a' * 200}/file_{i:03d}.py" for i in range(80)]
    char_batches = snapshot_mod._batch_rel_paths(long_paths)
    assert len(char_batches) >= 2
    assert all(sum(len(p) + 3 for p in b) <= 12_000 for b in char_batches)


def test_h5_secret_bearing_file_skips_raw_git_diff(tmp_path: Path, monkeypatch) -> None:
    from codescope import snapshot as snapshot_mod

    repo = tmp_path / "h5_git_repo"
    data_dir = tmp_path / "h5_data"
    (repo / "app").mkdir(parents=True)

    normal_file = repo / "app" / "normal.py"
    normal_file.write_text("def normal_fn():\n    return 1\n", encoding="utf-8")

    pem_file = repo / "app" / "pem_holder.py"
    pem_lines = [
        'PEM_KEY = """',
        "-----BEGIN RSA PRIVATE KEY-----",
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC1111111111111",
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC2222222222222",
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC3333333333333",
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC4444444444444",
        "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC5555555555555",
        "-----END RSA PRIVATE KEY-----",
        '"""',
        "def helper():",
        "    return 'v1'",
        "",
    ]
    pem_file.write_text("\n".join(pem_lines), encoding="utf-8")

    partial_pem = repo / "app" / "partial_pem.py"
    partial_pem.write_text(
        'HEADER = "-----BEGIN PRIVATE KEY-----"\nVAL = 1\n',
        encoding="utf-8",
    )
    _init_git_repo(repo)

    plan, _, _ = ensure_shard_plan(repo, ShardingConfig(), data_dir=data_dir)
    snap = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap is not None and len(snap.baseline_git_commit) == 40
    assert "[REDACTED_SECRET]" in snap.files["app/pem_holder.py"].content

    # Modify all three files
    normal_file.write_text("def normal_fn():\n    return 2\n", encoding="utf-8")
    pem_file.write_text(
        "\n".join(pem_lines).replace("return 'v1'", "return 'v2'"),
        encoding="utf-8",
    )
    partial_pem.write_text(
        'HEADER = "-----BEGIN PRIVATE KEY-----"\nVAL = 2\n',
        encoding="utf-8",
    )

    git_diff_paths_seen: list[list[str]] = []
    real_git_diff = snapshot_mod._git_diff_for_files

    def _spy_git_diff(workspace_root, baseline_commit, rel_paths, context_cfg):
        git_diff_paths_seen.append(list(rel_paths))
        return real_git_diff(workspace_root, baseline_commit, rel_paths, context_cfg)

    monkeypatch.setattr(snapshot_mod, "_git_diff_for_files", _spy_git_diff)

    scan1 = scan_workspace(repo)
    overlay = compute_module_diff_overlay(plan, scan1, snap, plan.shards[0].module_id, ContextConfig())

    assert git_diff_paths_seen == [["app/normal.py"]]
    assert overlay.diff_engine == "mixed"
    assert "oIBAQC1111111111111" not in overlay.layer4_text
    assert "oIBAQC5555555555555" not in overlay.layer4_text
    assert "+    return 'v2'" in overlay.layer4_text
    assert "+VAL = 2" in overlay.layer4_text


def test_h10_auto_rebase_preserves_module_ids_globs_and_snapshot_first_write_order(
    tmp_path: Path, monkeypatch
) -> None:
    from codescope import snapshot as snapshot_mod

    repo = tmp_path / "h10_rebase_repo"
    data_dir = tmp_path / "h10_data"
    (repo / "core" / "sub_a").mkdir(parents=True)
    (repo / "core" / "sub_b").mkdir(parents=True)
    (repo / "core" / "sub_a" / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
    (repo / "core" / "sub_b" / "b.py").write_text("def b(): return 2\n", encoding="utf-8")

    cfg = CodeScopeConfig(
        sharding=ShardingConfig(target_tokens=300, max_tokens=500, shared_base_max_tokens=200),
        context=ContextConfig(
            update_mode="diff_overlay",
            auto_rebase_enabled=True,
            auto_rebase_max_tokens=80,
            auto_rebase_max_ratio=0.10,
        ),
    )
    plan, _, _ = ensure_shard_plan(repo, cfg.sharding, data_dir=data_dir)
    assert len(plan.shards) == 1
    orig_id = plan.shards[0].module_id
    orig_globs = list(plan.shards[0].globs)
    orig_dirs = list(plan.shards[0].dirs)
    plan.shards[0].summary = "稳定模块摘要"
    from codescope.sharder import save_shard_plan as _save_plan

    _save_plan(plan, data_dir=data_dir)

    # Grow both subdirs WAY past target_tokens=300 / max_tokens=500 (full bin-pack would split/rename!)
    (repo / "core" / "sub_a" / "a.py").write_text(
        "\n".join(f"def sub_a_fn_{i}(v): return v + {i}" for i in range(120)) + "\n",
        encoding="utf-8",
    )
    (repo / "core" / "sub_b" / "b.py").write_text(
        "\n".join(f"def sub_b_fn_{i}(v): return v + {i}" for i in range(120)) + "\n",
        encoding="utf-8",
    )

    write_order: list[str] = []
    real_save_snap = snapshot_mod.save_baseline_snapshot
    real_save_plan = snapshot_mod.save_shard_plan

    def _spy_save_snap(*args, **kwargs):
        write_order.append("snapshot")
        return real_save_snap(*args, **kwargs)

    def _spy_save_plan(*args, **kwargs):
        write_order.append("shards")
        return real_save_plan(*args, **kwargs)

    monkeypatch.setattr(snapshot_mod, "save_baseline_snapshot", _spy_save_snap)
    monkeypatch.setattr(snapshot_mod, "save_shard_plan", _spy_save_plan)

    scan1 = scan_workspace(repo)
    new_plan, new_snap, rebased, _ = prepare_workspace_context(
        repo,
        plan,
        scan1,
        cfg,
        data_dir=data_dir,
        module_ids=[orig_id],
        allow_auto_rebase=True,
    )
    assert rebased is True
    assert new_snap is not None
    assert [s.module_id for s in new_plan.shards] == [orig_id]
    assert new_plan.shards[0].globs == orig_globs
    assert new_plan.shards[0].dirs == orig_dirs
    assert new_plan.shards[0].summary == "稳定模块摘要"
    assert new_plan.baseline_mtime_ns > plan.baseline_mtime_ns
    assert new_plan.shards[0].baseline_tokens > plan.shards[0].baseline_tokens
    assert write_order == ["snapshot", "shards"]


def test_h14_func_header_regex_linear_on_4000_space_line() -> None:
    import time

    from codescope.snapshot import _FUNC_HEADER_RE, _find_enclosing_function_bounds

    hostile_lines = [
        " " * 4000,
        " " * 4000 + "x",
        "public " * 500 + "SomeReturnType someMethod",
    ]
    t0 = time.perf_counter()
    for line in hostile_lines:
        assert _FUNC_HEADER_RE.match(line) is None

    lines = [" " * 4000 + "\n", "def safe_fn():\n", "    return 1\n"]
    start, end = _find_enclosing_function_bounds(lines, 1, 2)
    elapsed = time.perf_counter() - t0

    assert (start, end) == (1, 3)
    assert elapsed < 0.05, f"Regex / bounds scan took too long: {elapsed:.4f}s"
    assert _FUNC_HEADER_RE.match("    public static async Task<int> RunAsync(string arg)") is not None


def test_local_auto_rebase_preserves_unrebased_module_prefix_and_git_diff_base(tmp_path: Path) -> None:
    from codescope.snapshot import BaselineSnapshot

    repo = tmp_path / "local_rebase_git_repo"
    data_dir = tmp_path / "data"
    _make_sample_repo(repo)
    _init_git_repo(repo)

    cfg = CodeScopeConfig(
        sharding=ShardingConfig(target_tokens=300, max_tokens=600, shared_base_max_tokens=500, separate_tests=True),
        context=ContextConfig(
            update_mode="diff_overlay",
            diff_context_mode="unified",
            diff_unified_lines=3,
            auto_rebase_enabled=True,
            auto_rebase_max_tokens=90,
            auto_rebase_max_ratio=0.15,
        ),
    )
    plan0, scan0, _ = ensure_shard_plan(repo, cfg.sharding, data_dir=data_dir)
    snap0 = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap0 is not None and len(snap0.baseline_git_commit) == 40

    mod_a = next(s.module_id for s in plan0.shards if any("mod_a" in g for g in s.globs))
    mod_b = next(s.module_id for s in plan0.shards if any("mod_b" in g for g in s.globs))
    assert mod_a != mod_b

    p_b0 = assemble_module_prompt(plan0, scan0, mod_b, "Q_b0", context_cfg=cfg.context, snapshot=snap0)

    # Large dirty edit + add + delete in mod_a (exceeds threshold), plus tiny edit in mod_b (below threshold)
    (repo / "mod_a" / "alpha.py").write_text(
        "\n".join(f"def rewritten_alpha_{i}(): return {i}" for i in range(45)) + "\n",
        encoding="utf-8",
    )
    (repo / "mod_a" / "added_feature.py").write_text("def added_in_a():\n    return 'A_NEW'\n", encoding="utf-8")
    (repo / "mod_a" / "legacy.py").unlink()
    beta_path = repo / "mod_b" / "beta.py"
    beta_orig = beta_path.read_text(encoding="utf-8")
    beta_path.write_text(beta_orig.replace("BETA_1", "BETA_2", 1), encoding="utf-8")

    scan1 = scan_workspace(repo)
    plan1, snap1, rebased, reason = prepare_workspace_context(
        repo,
        plan0,
        scan1,
        cfg,
        data_dir=data_dir,
        module_ids=[mod_a],
        allow_auto_rebase=True,
    )
    assert rebased is True
    assert "local rebase" in reason
    assert snap1 is not None
    assert snap1.baseline_mtime_ns == plan1.baseline_mtime_ns
    assert snap1.baseline_git_commit == snap0.baseline_git_commit
    # mod_a was rebased on a dirty worktree -> recorded as "" so git diff won't re-emit absorbed edits
    assert snap1.module_git_commits.get(mod_a) == ""
    assert mod_b not in snap1.module_git_commits
    assert "mod_a/added_feature.py" in snap1.files
    assert "mod_a/legacy.py" not in snap1.files

    # 1. Rebased mod_a now has 0 diff tokens
    overlay_a1 = compute_module_diff_overlay(plan1, scan1, snap1, mod_a, cfg.context)
    assert overlay_a1.layer4_tokens == 0

    # 2. Unrebased mod_b keeps Layer 1-3 (prefix_1_2_3) 100% byte-for-byte identical!
    p_b1 = assemble_module_prompt(plan1, scan1, mod_b, "Q_b1", context_cfg=cfg.context, snapshot=snap1)
    assert p_b1.prefix_1_2_3 == p_b0.prefix_1_2_3
    assert p_b1.diff_engine == "git"
    assert "mod_b/beta.py" in p_b1.modified_files
    assert "+    return 'BETA_2'" in p_b1.layer4_hot

    # 3. Subsequent tiny edit to mod_a diffs ONLY against its new snapshot content (via difflib), NOT old git HEAD
    (repo / "mod_a" / "added_feature.py").write_text("def added_in_a():\n    return 'A_V2'\n", encoding="utf-8")
    scan2 = scan_workspace(repo)
    overlay_a2 = compute_module_diff_overlay(plan1, scan2, snap1, mod_a, cfg.context)
    assert overlay_a2.diff_engine == "difflib"
    assert overlay_a2.modified_files == ["mod_a/added_feature.py"]
    assert "rewritten_alpha_0" not in overlay_a2.layer4_text
    assert "+    return 'A_V2'" in overlay_a2.layer4_text

    # 4. Backward compatibility: legacy snapshot dict without `module_git_commits` loads cleanly
    legacy_dict = snap1.to_dict()
    legacy_dict.pop("module_git_commits", None)
    loaded_legacy = BaselineSnapshot.from_dict(legacy_dict)
    assert loaded_legacy.module_git_commits == {}


def test_local_auto_rebase_batch_multi_module_and_shared_base_escalation(tmp_path: Path) -> None:
    repo = tmp_path / "batch_and_shared_repo"
    data_dir = tmp_path / "data"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_b").mkdir(parents=True)
    (repo / "mod_c").mkdir(parents=True)
    (repo / "shared").mkdir(parents=True)

    (repo / "shared" / "types.py").write_text("SHARED_VER = 1\n", encoding="utf-8")
    (repo / "mod_a" / "a.py").write_text("def a(): return 1\n" * 40, encoding="utf-8")
    (repo / "mod_b" / "b.py").write_text("def b(): return 2\n" * 40, encoding="utf-8")
    (repo / "mod_c" / "c.py").write_text("def c(): return 3\n" * 40, encoding="utf-8")

    cfg = CodeScopeConfig(
        sharding=ShardingConfig(target_tokens=300, max_tokens=500, shared_base_max_tokens=500, separate_tests=True),
        context=ContextConfig(
            update_mode="diff_overlay",
            diff_context_mode="unified",
            diff_unified_lines=3,
            auto_rebase_enabled=True,
            auto_rebase_max_tokens=90,
            auto_rebase_max_ratio=0.15,
        ),
    )
    plan0, scan0, _ = ensure_shard_plan(repo, cfg.sharding, data_dir=data_dir)
    snap0 = load_baseline_snapshot(repo, data_dir=data_dir)
    assert snap0 is not None
    assert "shared/types.py" in snap0.shared_base_files

    mod_a = next(s.module_id for s in plan0.shards if any("mod_a" in g for g in s.globs))
    mod_b = next(s.module_id for s in plan0.shards if any("mod_b" in g for g in s.globs))
    mod_c = next(s.module_id for s in plan0.shards if any("mod_c" in g for g in s.globs))
    p_c0 = assemble_module_prompt(plan0, scan0, mod_c, "Q_c0", context_cfg=cfg.context, snapshot=snap0)

    # 1. Both mod_a and mod_b breach threshold -> single prepare_workspace_context rebases BOTH locally, preserving mod_c
    (repo / "mod_a" / "a.py").write_text("\n".join(f"def a_{i}(): return {i}" for i in range(45)) + "\n", encoding="utf-8")
    (repo / "mod_b" / "b.py").write_text("\n".join(f"def b_{i}(): return {i}" for i in range(45)) + "\n", encoding="utf-8")
    scan1 = scan_workspace(repo)

    plan1, snap1, rebased1, reason1 = prepare_workspace_context(
        repo,
        plan0,
        scan1,
        cfg,
        data_dir=data_dir,
        module_ids=[mod_a, mod_b],
        allow_auto_rebase=True,
    )
    assert rebased1 is True
    assert "local rebase" in reason1
    assert snap1 is not None
    assert compute_module_diff_overlay(plan1, scan1, snap1, mod_a, cfg.context).layer4_tokens == 0
    assert compute_module_diff_overlay(plan1, scan1, snap1, mod_b, cfg.context).layer4_tokens == 0
    p_c1 = assemble_module_prompt(plan1, scan1, mod_c, "Q_c1", context_cfg=cfg.context, snapshot=snap1)
    assert p_c1.prefix_1_2_3 == p_c0.prefix_1_2_3

    # 2. Large modification to shared_base file itself -> MUST escalate to full rebase!
    (repo / "shared" / "types.py").write_text(
        "\n".join(f"SHARED_CONST_{i} = 'value_{i}'" for i in range(50)) + "\n",
        encoding="utf-8",
    )
    scan2 = scan_workspace(repo)
    plan2, snap2, rebased2, reason2 = prepare_workspace_context(
        repo,
        plan1,
        scan2,
        cfg,
        data_dir=data_dir,
        module_ids=[mod_a],
        allow_auto_rebase=True,
    )
    assert rebased2 is True
    assert "full rebase" in reason2
    assert snap2 is not None
    assert "SHARED_CONST_49" in snap2.files["shared/types.py"].content
    assert compute_module_diff_overlay(plan2, scan2, snap2, mod_a, cfg.context).layer4_tokens == 0
    assert compute_module_diff_overlay(plan2, scan2, snap2, mod_c, cfg.context).layer4_tokens == 0


def test_concurrent_prepare_workspace_context_double_checked_locking(tmp_path: Path, monkeypatch) -> None:
    import threading

    from codescope import snapshot as snapshot_mod
    from codescope.sharder import load_shard_plan

    repo = tmp_path / "concurrent_rebase_repo"
    data_dir = tmp_path / "data"
    (repo / "svc").mkdir(parents=True)
    target = repo / "svc" / "worker.py"
    target.write_text("def work(): return 1\n" * 20, encoding="utf-8")

    cfg = CodeScopeConfig(
        sharding=ShardingConfig(target_tokens=3000, max_tokens=6000),
        context=ContextConfig(
            update_mode="diff_overlay",
            auto_rebase_enabled=True,
            auto_rebase_max_tokens=80,
            auto_rebase_max_ratio=0.10,
        ),
    )
    plan0, _, _ = ensure_shard_plan(repo, cfg.sharding, data_dir=data_dir)
    mod_id = plan0.shards[0].module_id

    target.write_text("\n".join(f"def work_{i}(): return {i + 500}" for i in range(60)) + "\n", encoding="utf-8")
    scan1 = scan_workspace(repo)

    rebase_calls = 0
    count_lock = threading.Lock()
    real_local_rebase = snapshot_mod._rebase_modules_preserving_others

    def _spy_local_rebase(*args, **kwargs):
        nonlocal rebase_calls
        with count_lock:
            rebase_calls += 1
        return real_local_rebase(*args, **kwargs)

    monkeypatch.setattr(snapshot_mod, "_rebase_modules_preserving_others", _spy_local_rebase)

    barrier = threading.Barrier(6)
    results: list[tuple[int, int, bool]] = []
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            barrier.wait()
            p, s, did_rebase, _ = prepare_workspace_context(
                repo,
                plan0,
                scan1,
                cfg,
                data_dir=data_dir,
                module_ids=[mod_id],
                allow_auto_rebase=True,
            )
            assert s is not None
            with count_lock:
                results.append((p.baseline_mtime_ns, s.baseline_mtime_ns, did_rebase))
        except Exception as exc:
            with count_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert errors == []
    assert len(results) == 6
    assert rebase_calls == 1
    assert sum(1 for _, _, did in results if did) == 1
    # All threads converge on the exact same baseline_mtime_ns matching persisted disk state
    disk_plan = load_shard_plan(repo, data_dir=data_dir)
    disk_snap = load_baseline_snapshot(repo, data_dir=data_dir, bypass_cache=True)
    assert disk_plan is not None and disk_snap is not None
    assert disk_plan.baseline_mtime_ns == disk_snap.baseline_mtime_ns
    assert all(p_ns == disk_plan.baseline_mtime_ns and s_ns == disk_snap.baseline_mtime_ns for p_ns, s_ns, _ in results)


