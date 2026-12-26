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


def test_m5_bracket_and_question_mark_filenames_match_exact_shard_over_dir_star(tmp_path: Path) -> None:
    from codescope.scanner import ScannedFile, ScanResult
    from codescope.sharder import ShardPlan, ShardSpec, _match_glob_specificity

    files = [
        ScannedFile("app/posts/[id].tsx", tmp_path / "a", 10, 1, 10, False),
        ScannedFile("app/posts/index.tsx", tmp_path / "b", 10, 1, 10, False),
        ScannedFile("app/docs/[...slug].tsx", tmp_path / "c", 10, 1, 10, False),
        ScannedFile("app/faq/q?.tsx", tmp_path / "d", 10, 1, 10, False),
    ]
    scan = ScanResult(workspace_root=tmp_path, files=files, total_tokens=40)
    shards = [
        ShardSpec(
            module_id="posts_exact",
            name="Exact",
            dirs=["app/posts"],
            globs=["app/posts/[id].tsx", "app/docs/[...slug].tsx", "app/faq/q?.tsx"],
        ),
        ShardSpec(
            module_id="posts_dir_star",
            name="Sibling",
            dirs=["app/posts"],
            globs=["app/posts/*", "app/docs/*", "app/faq/*"],
        ),
        ShardSpec(
            module_id="catchall",
            name="Catchall",
            dirs=["."],
            globs=["**"],
            is_catchall=True,
        ),
    ]
    plan = ShardPlan(
        workspace_path=str(tmp_path),
        repo_hash="m5test",
        baseline_mtime_ns=1,
        created_at="",
        target_tokens=180000,
        max_tokens=260000,
        shared_base_max_tokens=20000,
        separate_tests=False,
        shards=shards,
    )

    resolved = resolve_shard_files(plan, scan)
    exact_rels = {f.rel_path for f in resolved["posts_exact"]}
    sibling_rels = {f.rel_path for f in resolved["posts_dir_star"]}

    assert exact_rels == {"app/posts/[id].tsx", "app/docs/[...slug].tsx", "app/faq/q?.tsx"}
    assert sibling_rels == {"app/posts/index.tsx"}

    # Confirm 100% parity with linear _match_glob_specificity
    for sid, flist in resolved.items():
        for sf in flist:
            best_s, best_sc = "catchall", 0
            for s in shards:
                for g in s.globs:
                    sc = _match_glob_specificity(sf.rel_path, g)
                    if sc > best_sc:
                        best_sc = sc
                        best_s = s.module_id
            assert sid == best_s


def test_h10_ensure_shard_plan_writes_snapshot_before_shards(tmp_path: Path, monkeypatch) -> None:
    from codescope import sharder as sharder_mod
    from codescope import snapshot as snapshot_mod

    repo = tmp_path / "order_repo"
    data_dir = tmp_path / "order_data"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "main.py").write_text("X = 1\n", encoding="utf-8")

    order: list[str] = []
    real_save_snap = snapshot_mod.save_baseline_snapshot
    real_save_plan = sharder_mod.save_shard_plan

    def _spy_snap(*args, **kwargs):
        order.append("snapshot")
        return real_save_snap(*args, **kwargs)

    def _spy_plan(*args, **kwargs):
        order.append("shards")
        return real_save_plan(*args, **kwargs)

    monkeypatch.setattr(snapshot_mod, "save_baseline_snapshot", _spy_snap)
    monkeypatch.setattr(sharder_mod, "save_shard_plan", _spy_plan)

    ensure_shard_plan(repo, ShardingConfig(), data_dir=data_dir)
    assert order == ["snapshot", "shards"]


def test_h11_fs_atomic_retry_lock_and_load_shard_plan_propagates_permission_error(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    import pytest

    from codescope import fs_atomic, sharder as sharder_mod
    from codescope.sharder import get_shards_state_path, load_shard_plan

    # 1. atomic_write_bytes retries transient PermissionError on os.replace & leaves no temp files
    target = tmp_path / "state" / "data.bin"
    lock_path = target.parent / ".state.lock"
    replace_calls = {"n": 0}
    real_replace = fs_atomic.os.replace

    def _flaky_replace(src, dst):
        replace_calls["n"] += 1
        if replace_calls["n"] < 3:
            raise PermissionError("simulated sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(fs_atomic.os, "replace", _flaky_replace)
    fs_atomic.atomic_write_bytes(target, b"hello-atomic", lock_path=lock_path, retries=5)
    assert target.read_bytes() == b"hello-atomic"
    assert replace_calls["n"] == 3
    assert [p.name for p in target.parent.glob("*.tmp")] == []

    # 2. read_bytes_with_retry immediately propagates FileNotFoundError and retries transient PermissionError
    with pytest.raises(FileNotFoundError):
        fs_atomic.read_bytes_with_retry(tmp_path / "state" / "missing.bin", lock_path=lock_path)

    read_calls = {"n": 0}
    real_read_bytes = Path.read_bytes

    def _flaky_read_bytes(self: Path) -> bytes:
        if self == target:
            read_calls["n"] += 1
            if read_calls["n"] < 3:
                raise PermissionError("simulated transient lock")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _flaky_read_bytes)
    assert fs_atomic.read_bytes_with_retry(target, lock_path=lock_path, retries=5) == b"hello-atomic"
    assert read_calls["n"] == 3

    # 3. repo_file_lock is re-entrant in the same thread and mutually exclusive across threads
    counter_file = tmp_path / "state" / "counter.txt"
    counter_file.write_text("0", encoding="utf-8")
    with fs_atomic.repo_file_lock(lock_path):
        with fs_atomic.repo_file_lock(lock_path):
            assert counter_file.read_text(encoding="utf-8") == "0"

    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(15):
                with fs_atomic.repo_file_lock(lock_path):
                    val = int(counter_file.read_text(encoding="utf-8"))
                    fs_atomic.atomic_write_text(counter_file, str(val + 1), lock_path=lock_path)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert int(counter_file.read_text(encoding="utf-8")) == 60

    # 4. load_shard_plan re-raises PermissionError instead of swallowing it into None
    repo = tmp_path / "perm_repo"
    data_dir = tmp_path / "perm_data"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    ensure_shard_plan(repo, ShardingConfig(), data_dir=data_dir)
    shards_path = get_shards_state_path(repo, data_dir=data_dir)
    assert shards_path.is_file()

    def _always_denied(*args, **kwargs):
        raise PermissionError("access denied")

    monkeypatch.setattr(sharder_mod, "read_text_with_retry", _always_denied)
    with pytest.raises(PermissionError, match="access denied"):
        load_shard_plan(repo, data_dir=data_dir)


def test_h11_multiprocess_first_lock_creation_and_corrupt_non_utf8_shards_plan(
    tmp_path: Path,
) -> None:
    import os
    import subprocess
    import sys

    from codescope.sharder import get_shards_state_path, load_shard_plan

    # 1. Corrupt non-UTF-8 shards.json safely returns None instead of raising UnicodeDecodeError
    corrupt_repo = tmp_path / "corrupt_repo"
    corrupt_data = tmp_path / "corrupt_data"
    corrupt_repo.mkdir()
    corrupt_shards = get_shards_state_path(corrupt_repo, data_dir=corrupt_data)
    corrupt_shards.parent.mkdir(parents=True, exist_ok=True)
    corrupt_shards.write_bytes(b"\xff\xfe\x00\x80invalid-utf8")
    assert load_shard_plan(corrupt_repo, data_dir=corrupt_data) is None

    # 2. 4 processes racing to create a brand-new .state.lock file simultaneously (no WinError 33)
    lock_dir = tmp_path / "mp_state"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = lock_dir / ".state.lock"
    counter_file = lock_dir / "counter.txt"
    go_flag = lock_dir / "go.flag"
    counter_file.write_text("0", encoding="utf-8")

    worker_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from codescope.fs_atomic import atomic_write_text, read_text_with_retry, repo_file_lock\n"
        "lock_path = Path(sys.argv[1])\n"
        "counter_path = Path(sys.argv[2])\n"
        "go_path = Path(sys.argv[3])\n"
        "ready_path = Path(sys.argv[4])\n"
        "ready_path.write_text('ready', encoding='utf-8')\n"
        "while not go_path.exists():\n"
        "    time.sleep(0.002)\n"
        "for _ in range(10):\n"
        "    with repo_file_lock(lock_path, timeout=20.0):\n"
        "        cur = int(read_text_with_retry(counter_path, lock_path=lock_path).strip())\n"
        "        atomic_write_text(counter_path, str(cur + 1), lock_path=lock_path)\n"
    )

    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root

    ready_files = [lock_dir / f"ready_{i}.flag" for i in range(4)]
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                worker_code,
                str(lock_file),
                str(counter_file),
                str(go_flag),
                str(ready_files[i]),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for i in range(4)
    ]
    import time

    deadline = time.monotonic() + 15.0
    while not all(rf.exists() for rf in ready_files) and time.monotonic() < deadline:
        time.sleep(0.01)
    # Release all 4 processes simultaneously onto the non-existent lock file
    go_flag.write_text("go", encoding="utf-8")

    failures: list[str] = []
    for idx, proc in enumerate(procs):
        out, err = proc.communicate(timeout=30)
        if proc.returncode != 0:
            failures.append(f"worker {idx} rc={proc.returncode}: {err or out}")

    assert failures == [], f"Multiprocess lock race failed: {failures}"
    assert int(counter_file.read_text(encoding="utf-8").strip()) == 40


