"""Tests for codescope.prompt_builder: 4-layer deduplication and byte-for-byte prefix cache stability."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from codescope.config import ShardingConfig
from codescope.prompt_builder import assemble_module_prompt
from codescope.scanner import scan_workspace
from codescope.sharder import build_shard_plan


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "mod_a").mkdir(parents=True)
    (repo / "mod_b").mkdir(parents=True)
    (repo / "shared").mkdir(parents=True)

    (repo / "README.md").write_text("# Demo\nShared root overview.\n", encoding="utf-8")
    (repo / "shared" / "types.py").write_text("CONTRACT_VERSION = 1\n", encoding="utf-8")

    # Create multiple files in mod_a and mod_b with deterministic mtimes
    for idx in range(3):
        p_a = repo / "mod_a" / f"file_{idx}.py"
        p_a.write_text(f"def a_{idx}():\n    return {idx}\n" * 60, encoding="utf-8")
        p_b = repo / "mod_b" / f"file_{idx}.py"
        p_b.write_text(f"def b_{idx}():\n    return {idx}\n" * 60, encoding="utf-8")
    return repo


def test_four_layer_deduplication_and_prefix_stability(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    # Set stable historical mtimes on all initial files
    base_ns = 1_700_000_000_000_000_000
    for idx, p in enumerate(sorted(repo.rglob("*"))):
        if p.is_file():
            t = base_ns + idx * 1_000_000_000
            os.utime(p, ns=(t, t))

    scan1 = scan_workspace(repo)
    cfg = ShardingConfig(target_tokens=1200, max_tokens=2000, shared_base_max_tokens=1000, separate_tests=True)
    plan = build_shard_plan(scan1, cfg, baseline_mtime_ns=base_ns + 50_000_000_000)

    mod_a = next(s.module_id for s in plan.shards if any("mod_a" in g for g in s.globs))
    mod_b = next(s.module_id for s in plan.shards if any("mod_b" in g for g in s.globs))
    assert mod_a != mod_b

    # Make mod_a/file_2.py a hot file (mtime > baseline)
    hot_file = repo / "mod_a" / "file_2.py"
    hot_t1 = plan.baseline_mtime_ns + 10_000_000_000
    hot_file.write_text("def a_2():\n    return 'hot_v1'\n", encoding="utf-8")
    os.utime(hot_file, ns=(hot_t1, hot_t1))

    scan_hot1 = scan_workspace(repo)
    p1 = assemble_module_prompt(plan, scan_hot1, mod_a, "How does mod_a work?", dirty_files=set())

    # 1. Strict 4-layer single-copy deduplication
    cold_set = set(p1.cold_files)
    shared_set = set(p1.shared_base_files)
    hot_set = set(p1.hot_files)
    assert cold_set.isdisjoint(shared_set)
    assert cold_set.isdisjoint(hot_set)
    assert shared_set.isdisjoint(hot_set)
    assert "mod_a/file_2.py" in hot_set
    assert "mod_a/file_0.py" in cold_set
    assert "shared/types.py" in shared_set or "shared/types.py" in cold_set
    assert "## 跨模块线索" in p1.layer1_system

    # 2. Modify the hot file -> Layer 1 + Layer 2 + Layer 3 MUST be byte-for-byte identical
    hot_t2 = plan.baseline_mtime_ns + 20_000_000_000
    hot_file.write_text("def a_2():\n    return 'hot_v2_modified'\n", encoding="utf-8")
    os.utime(hot_file, ns=(hot_t2, hot_t2))

    scan_hot2 = scan_workspace(repo)
    p2 = assemble_module_prompt(plan, scan_hot2, mod_a, "Different question about mod_a", dirty_files=set())
    assert p1.prefix_1_2_3 == p2.prefix_1_2_3
    assert "hot_v2_modified" in p2.layer4_hot
    assert p1.layer4_hot != p2.layer4_hot

    # 3. Modify a shared_base file -> Other module's Layer 1 + Layer 2 MUST be byte-for-byte identical
    shared_file = repo / "shared" / "types.py"
    p_b_before = assemble_module_prompt(plan, scan_hot2, mod_b, "Check mod_b", dirty_files=set())
    shared_t = plan.baseline_mtime_ns + 30_000_000_000
    shared_file.write_text("CONTRACT_VERSION = 2\nNEW_FIELD = True\n", encoding="utf-8")
    os.utime(shared_file, ns=(shared_t, shared_t))

    scan_shared_mod = scan_workspace(repo)
    p_b_after = assemble_module_prompt(plan, scan_shared_mod, mod_b, "Check mod_b again", dirty_files=set())
    assert p_b_before.prefix_1_2 == p_b_after.prefix_1_2
    assert "CONTRACT_VERSION = 2" in p_b_after.layer3_shared_base
    assert p_b_before.layer3_shared_base != p_b_after.layer3_shared_base


def test_git_dirty_file_routed_to_hot_zone(tmp_path: Path) -> None:
    repo = tmp_path / "gitrepo"
    (repo / "src").mkdir(parents=True)
    f1 = repo / "src" / "clean.py"
    f2 = repo / "src" / "dirty.py"
    f1.write_text("X = 1\n", encoding="utf-8")
    f2.write_text("Y = 1\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    scan = scan_workspace(repo)
    plan = build_shard_plan(scan, ShardingConfig(), baseline_mtime_ns=scan.files[0].mtime_ns + 10**12)

    # Modify f2 while setting an OLD mtime (<= baseline) -> git dirty must still place it in Hot Zone
    old_ns = plan.baseline_mtime_ns - 10**9
    f2.write_text("Y = 999\n", encoding="utf-8")
    os.utime(f2, ns=(old_ns, old_ns))

    scan2 = scan_workspace(repo)
    mod_id = plan.shards[0].module_id
    prompt = assemble_module_prompt(plan, scan2, mod_id, "Check dirty routing")
    assert "src/dirty.py" in prompt.hot_files
    assert "src/clean.py" in prompt.cold_files


def test_m6_and_c2_git_dirty_files_preserves_dotfiles_and_uses_safe_flags(
    tmp_path: Path, monkeypatch
) -> None:
    from codescope import prompt_builder as pb_mod
    from codescope.prompt_builder import get_git_dirty_files

    repo = tmp_path / "dotfile_repo"
    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / ".config").mkdir(parents=True)

    ci_yml = repo / ".github" / "workflows" / "ci.yml"
    eslint = repo / ".eslintrc.json"
    old_cfg = repo / ".config" / "old.json"
    ci_yml.write_text("name: ci\n", encoding="utf-8")
    eslint.write_text('{"root": true}\n', encoding="utf-8")
    old_cfg.write_text('{"v": 1}\n', encoding="utf-8")

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Modify .github/workflows/ci.yml, modify .eslintrc.json, and git mv .config/old.json -> .config/new.json
    ci_yml.write_text("name: ci-updated\n", encoding="utf-8")
    eslint.write_text('{"root": false}\n', encoding="utf-8")
    subprocess.run(
        ["git", "mv", ".config/old.json", ".config/new.json"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    recorded_cmds: list[list[str]] = []
    real_run = pb_mod.subprocess.run

    def _spy_run(cmd, *args, **kwargs):
        recorded_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(pb_mod.subprocess, "run", _spy_run)

    dirty = get_git_dirty_files(repo)
    assert ".github/workflows/ci.yml" in dirty
    assert ".eslintrc.json" in dirty
    assert ".config/new.json" in dirty
    assert ".config/old.json" in dirty
    assert "github/workflows/ci.yml" not in dirty
    assert "eslintrc.json" not in dirty
    assert "config/old.json" not in dirty

    assert recorded_cmds
    joined = " ".join(recorded_cmds[0])
    for expected in (
        "-c core.fsmonitor=false",
        "-c core.quotepath=false",
        "-c diff.external=",
        "-c diff.noprefix=false",
        "-c diff.mnemonicPrefix=false",
        "--literal-pathspecs",
        "status --porcelain -z -uall",
    ):
        assert expected in joined

