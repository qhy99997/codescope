"""Tests for codescope.sharder: bin-packing, recursive splitting, test shard, shared base, dynamic globs."""

from __future__ import annotations

from pathlib import Path

from codescope.config import ShardingConfig
from codescope.scanner import scan_workspace
from codescope.sharder import (
    build_shard_plan,
    ensure_shard_plan,
    resolve_shard_files,
)


def _write_sized_file(path: Path, approx_words: int, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # ~1.5 tokens per "word_xxxx " segment
    body = "\n".join(f"def {label}_fn_{i}(arg_{i}): return '{label}_value_{i}'" for i in range(approx_words))
    path.write_text(body + "\n", encoding="utf-8")


def test_bin_packing_recursive_split_and_separate_tests(tmp_path: Path) -> None:
    # Shared base candidates
    (tmp_path / "README.md").write_text("# Demo Repo\nArchitecture overview.\n", encoding="utf-8")
    (tmp_path / "shared" / "types.py").parent.mkdir(parents=True)
    (tmp_path / "shared" / "types.py").write_text("class UserContract:\n    id: str\n", encoding="utf-8")

    # Oversized parent directory `services/` with 3 large subdirs -> must split recursively
    _write_sized_file(tmp_path / "services" / "auth" / "handler.py", 160, "auth")
    _write_sized_file(tmp_path / "services" / "billing" / "invoice.py", 160, "billing")
    _write_sized_file(tmp_path / "services" / "search" / "index.py", 160, "search")

    # Test files -> separate `tests` shard
    _write_sized_file(tmp_path / "tests" / "test_auth.py", 60, "test_auth")
    _write_sized_file(tmp_path / "services" / "billing" / "billing_test.py", 40, "test_bill")

    scan = scan_workspace(tmp_path)
    cfg = ShardingConfig(
        target_tokens=3000,
        max_tokens=4500,
        shared_base_max_tokens=1000,
        separate_tests=True,
    )
    plan = build_shard_plan(scan, cfg)

    # Shared base picked up README.md and shared/types.py within budget
    assert "README.md" in plan.shared_base_files
    assert "shared/types.py" in plan.shared_base_files
    assert plan.shared_base_tokens <= cfg.shared_base_max_tokens

    # Separate test shard exists and contains both test files
    test_shards = [s for s in plan.shards if s.is_test]
    prod_shards = [s for s in plan.shards if not s.is_test]
    assert len(test_shards) == 1
    assert len(prod_shards) >= 2, f"Expected recursive split of services/, got {prod_shards}"

    resolved = resolve_shard_files(plan, scan)
    test_rels = {f.rel_path for f in resolved[test_shards[0].module_id]}
    assert test_rels == {"tests/test_auth.py", "services/billing/billing_test.py"}

    # Every non-test file assigned exactly once
    prod_rels: list[str] = []
    for s in prod_shards:
        prod_rels.extend(f.rel_path for f in resolved[s.module_id])
    assert len(prod_rels) == len(set(prod_rels))
    assert "services/auth/handler.py" in prod_rels
    assert "services/billing/invoice.py" in prod_rels
    assert "services/search/index.py" in prod_rels


def test_dynamic_glob_pickup_and_catchall_without_repo_pollution(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    data_dir = tmp_path / "plugin_data"
    repo.mkdir()

    _write_sized_file(repo / "alpha" / "a.py", 120, "alpha")
    _write_sized_file(repo / "beta" / "b.py", 120, "beta")

    cfg = ShardingConfig(target_tokens=1500, max_tokens=2500, shared_base_max_tokens=500, separate_tests=True)
    plan, scan, rebuilt = ensure_shard_plan(repo, cfg, data_dir=data_dir)
    assert rebuilt is True
    # Target repo has no CodeScope metadata files written into it
    assert not (repo / ".codescope").exists()
    assert not (repo / "shards.json").exists()
    assert (data_dir / "state" / plan.repo_hash / "shards.json").is_file()

    # Add a new file inside existing alpha/ and a brand-new top-level directory gamma/
    (repo / "alpha" / "new_feature.py").write_text("def new_fn(): return 1\n", encoding="utf-8")
    (repo / "gamma").mkdir()
    (repo / "gamma" / "brand_new.py").write_text("def gamma_fn(): return 2\n", encoding="utf-8")

    plan2, scan2, rebuilt2 = ensure_shard_plan(repo, cfg, data_dir=data_dir, refresh=False)
    assert rebuilt2 is False
    resolved = resolve_shard_files(plan2, scan2)

    alpha_shard = next(s for s in plan2.shards if "alpha" in s.dirs or "alpha/**" in s.globs)
    catchall_shard = next(s for s in plan2.shards if s.is_catchall)

    assert "alpha/new_feature.py" in {f.rel_path for f in resolved[alpha_shard.module_id]}
    assert "gamma/brand_new.py" in {f.rel_path for f in resolved[catchall_shard.module_id]}
