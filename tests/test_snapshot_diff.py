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
        with httpx.Client(timeout=5.0) as client:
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
