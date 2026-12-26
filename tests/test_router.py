"""Comprehensive unit tests for codescope.router (BM25F local module routing & incremental sync)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from codescope import router
from codescope.config import ShardingConfig, load_config
from codescope.router import (
    clear_index_cache,
    extract_cjk_terms,
    extract_symbols,
    get_router_index_path,
    load_repo_index,
    query_has_test_intent,
    rank_files,
    route_workspace_modules,
    split_identifier,
    sync_repo_index,
)
from codescope.scanner import scan_workspace
from codescope.sharder import ShardPlan, ShardSpec, build_shard_plan
from codescope.snapshot import build_baseline_snapshot


def test_tokenizer_camel_snake_acronym_and_cjk() -> None:
    parts = split_identifier("parseHTTPResponse", include_whole=False)
    assert parts == ["parse", "http", "response"]

    parts_whole = split_identifier("parseHTTPResponse", include_whole=True)
    assert "parsehttpresponse" in parts_whole
    assert {"parse", "http", "response"}.issubset(parts_whole)

    xml_parts = split_identifier("XMLHttpRequest", include_whole=False)
    assert xml_parts == ["xml", "http", "request"]

    snake_parts = split_identifier("refresh_oauth2_token", include_whole=True)
    assert "refresh_oauth2_token" in snake_parts
    assert {"refresh", "oauth2", "oauth", "token"}.issubset(snake_parts)

    cjk = extract_cjk_terms("用户登录时的鉴权与刷新令牌流程")
    assert "鉴权" in cjk
    assert "刷新" in cjk
    assert "令牌" in cjk
    assert "登录" in cjk


def test_multilang_symbol_extraction() -> None:
    py_code = """
MAX_RETRY_COUNT = 5
class TokenValidator:
    async def verify_jwt_signature(self, token: str) -> bool:
        return True
def rotate_signing_key():
    pass
"""
    py_syms = extract_symbols(py_code, ".py")
    assert {"TokenValidator", "verify_jwt_signature", "rotate_signing_key", "MAX_RETRY_COUNT"}.issubset(py_syms)

    ts_code = """
export interface AuthSession { userId: string; }
export type TokenPair = { access: string; refresh: string };
export class JwtMiddleware {
    async validateRequest(req: Request): Promise<boolean> {
        return true;
    }
}
export const parseRefreshToken = async (raw: string) => raw;
export function buildCookieHeader(token: string) { return token; }
"""
    ts_syms = extract_symbols(ts_code, ".ts")
    assert {"AuthSession", "TokenPair", "JwtMiddleware", "validateRequest", "parseRefreshToken", "buildCookieHeader"}.issubset(ts_syms)

    rs_code = """
pub struct LedgerEngine { balance: i64 }
pub enum SettlementStatus { Pending, Settled }
pub trait PaymentGateway { fn charge(&self); }
impl LedgerEngine {
    pub async fn settle_invoice(&mut self) -> bool { true }
}
"""
    rs_syms = extract_symbols(rs_code, ".rs")
    assert {"LedgerEngine", "SettlementStatus", "PaymentGateway", "settle_invoice"}.issubset(rs_syms)

    cs_code = """
namespace Billing.Core {
    public interface IRefundProcessor { }
    public sealed class StripeRefundService : IRefundProcessor {
        public async Task<bool> ProcessRefundAsync(string chargeId) { return true; }
    }
}
"""
    cs_syms = extract_symbols(cs_code, ".cs")
    assert {"IRefundProcessor", "StripeRefundService", "ProcessRefundAsync"}.issubset(cs_syms)

    gd_code = """
class_name InventoryController
signal item_equipped(slot_id)
enum EquipSlot { HEAD, CHEST }
func calculate_armor_mitigation(damage: float) -> float:
    return damage
"""
    gd_syms = extract_symbols(gd_code, ".gd")
    assert {"InventoryController", "item_equipped", "EquipSlot", "calculate_armor_mitigation"}.issubset(gd_syms)


def test_bm25f_anti_cheating_big_vs_small_and_needle_in_haystack(tmp_path: Path) -> None:
    clear_index_cache()
    repo = tmp_path / "adversarial_repo"
    data_dir = tmp_path / "data"

    # Big noisy module (200 files mentioning generic 'token' lightly)
    big_dir = repo / "catalog"
    big_dir.mkdir(parents=True)
    for i in range(200):
        (big_dir / f"item_{i:03d}.py").write_text(
            f"# catalog product entry {i}\ndef render_item_{i}(sku, token):\n    return sku\n",
            encoding="utf-8",
        )

    # Small focused auth module (6 files)
    auth_dir = repo / "auth"
    auth_dir.mkdir(parents=True)
    (auth_dir / "refresh_token.py").write_text(
        '"""JWT 刷新令牌与用户鉴权服务."""\n'
        "class RefreshTokenManager:\n"
        "    def rotate_refresh_token(self, user_id, jwt_token):\n"
        "        return 'rotated'\n",
        encoding="utf-8",
    )
    for i in range(5):
        (auth_dir / f"helper_{i}.py").write_text(f"def auth_helper_{i}():\n    return {i}\n", encoding="utf-8")

    # Needle-in-haystack: 1 core billing file hidden inside big module
    (big_dir / "vat_calculator.py").write_text(
        "class EuropeanVatCalculator:\n"
        "    def compute_reverse_charge_vat(self, net_cents, country_iso):\n"
        "        return net_cents\n",
        encoding="utf-8",
    )

    scan = scan_workspace(repo)
    plan = ShardPlan(
        workspace_path=str(repo.resolve()),
        repo_hash="adversarial",
        baseline_mtime_ns=1,
        created_at="2026-01-01T00:00:00Z",
        target_tokens=180000,
        max_tokens=260000,
        shared_base_max_tokens=20000,
        separate_tests=True,
        shards=[
            ShardSpec(module_id="catalog", name="catalog", dirs=["catalog"], globs=["catalog/**"], summary="商品目录与税务"),
            ShardSpec(module_id="auth", name="auth", dirs=["auth"], globs=["auth/**"], summary="用户鉴权与JWT令牌刷新"),
        ],
    )
    index, _ = sync_repo_index(repo, scan, data_dir=data_dir)

    # Case 1: Small focused module beats 200-file noisy module
    res_auth = route_workspace_modules(plan, scan, index, "auth refresh token jwt 鉴权 刷新令牌")
    assert res_auth.candidates
    assert res_auth.low_confidence is False
    assert res_auth.candidates[0].module_id == "auth"
    assert res_auth.candidates[0].top_files[0].rel_path == "auth/refresh_token.py"
    assert any(
        sym in res_auth.candidates[0].top_files[0].matched_symbols
        for sym in ("RefreshTokenManager", "rotate_refresh_token")
    )

    # Case 2: 1 needle file inside 201-file module is NOT diluted
    res_vat = route_workspace_modules(plan, scan, index, "EuropeanVatCalculator reverse charge vat")
    assert res_vat.candidates
    assert res_vat.low_confidence is False
    assert res_vat.candidates[0].module_id == "catalog"
    assert res_vat.candidates[0].top_files[0].rel_path == "catalog/vat_calculator.py"
    assert "compute_reverse_charge_vat" in res_vat.candidates[0].top_files[0].matched_symbols or "EuropeanVatCalculator" in res_vat.candidates[0].top_files[0].matched_symbols


def test_realtime_sync_add_modify_delete_move_and_ignore(tmp_path: Path) -> None:
    clear_index_cache()
    repo = tmp_path / "live_repo"
    data_dir = tmp_path / "data"
    (repo / "billing").mkdir(parents=True)
    (repo / "shipping").mkdir(parents=True)
    (repo / "billing" / "invoice.py").write_text("def export_legacy_voucher():\n    return 'voucher'\n", encoding="utf-8")
    (repo / "shipping" / "tracker.py").write_text("def track_parcel_waybill():\n    return 'ok'\n", encoding="utf-8")

    scan1 = scan_workspace(repo)
    plan = ShardPlan(
        workspace_path=str(repo.resolve()),
        repo_hash="live",
        baseline_mtime_ns=1,
        created_at="2026-01-01T00:00:00Z",
        target_tokens=180000,
        max_tokens=260000,
        shared_base_max_tokens=20000,
        separate_tests=True,
        shards=[
            ShardSpec(module_id="billing", name="billing", dirs=["billing"], globs=["billing/**"]),
            ShardSpec(module_id="shipping", name="shipping", dirs=["shipping"], globs=["shipping/**"]),
        ],
    )
    idx1, st1 = sync_repo_index(repo, scan1, data_dir=data_dir)
    assert st1.updated == 2 and st1.removed == 0
    assert get_router_index_path(repo, data_dir=data_dir).is_file()
    # Never write anything into target repo
    assert not (repo / "module_index.json.gz").exists()

    # Step 1: Add an uncommitted new file
    new_file = repo / "shipping" / "customs_clearance.py"
    new_file.write_text("def declare_customs_tariff():\n    return 'tariff'\n", encoding="utf-8")
    scan2 = scan_workspace(repo)
    idx2, st2 = sync_repo_index(repo, scan2, data_dir=data_dir)
    assert st2.updated == 1 and st2.reused == 2
    r_add = route_workspace_modules(plan, scan2, idx2, "declare_customs_tariff")
    assert r_add.candidates[0].module_id == "shipping"
    assert r_add.candidates[0].top_files[0].rel_path == "shipping/customs_clearance.py"

    # Step 2: Modify existing function name
    inv_file = repo / "billing" / "invoice.py"
    inv_file.write_text("def render_einvoice_xml_receipt(payload):\n    return payload\n", encoding="utf-8")
    os.utime(inv_file, ns=(inv_file.stat().st_atime_ns, inv_file.stat().st_mtime_ns + 1_000_000_000))
    scan3 = scan_workspace(repo)
    idx3, st3 = sync_repo_index(repo, scan3, data_dir=data_dir)
    assert st3.updated == 1
    assert route_workspace_modules(plan, scan3, idx3, "render_einvoice_xml_receipt").candidates[0].module_id == "billing"
    assert "export_legacy_voucher" not in idx3.files["billing/invoice.py"].all_unique_terms()
    assert route_workspace_modules(plan, scan3, idx3, "export_legacy_voucher").candidates == []

    # Step 3: Move/rename file across directories (shipping -> billing)
    moved_target = repo / "billing" / "tariff_audit.py"
    new_file.rename(moved_target)
    scan4 = scan_workspace(repo)
    idx4, st4 = sync_repo_index(repo, scan4, data_dir=data_dir)
    assert st4.removed == 1 and st4.updated == 1
    assert "shipping/customs_clearance.py" not in idx4.files
    r_move = route_workspace_modules(plan, scan4, idx4, "declare_customs_tariff")
    assert r_move.candidates[0].module_id == "billing"
    assert r_move.candidates[0].top_files[0].rel_path == "billing/tariff_audit.py"

    # Step 4: Delete old file -> zero ghost files
    moved_target.unlink()
    scan5 = scan_workspace(repo)
    idx5, st5 = sync_repo_index(repo, scan5, data_dir=data_dir)
    assert st5.removed == 1
    assert "billing/tariff_audit.py" not in idx5.files
    assert route_workspace_modules(plan, scan5, idx5, "declare_customs_tariff").candidates == []

    # Step 5: Add new ignore rule in .codescope.json -> ignored file purged immediately
    (repo / ".codescope.json").write_text(
        json.dumps({"scanner": {"ignore_globs": ["shipping/**"]}}),
        encoding="utf-8",
    )
    cfg = load_config(data_dir=data_dir, workspace_path=repo, apply_env=False)
    scan6 = scan_workspace(repo, ignore_globs=cfg.scanner.ignore_globs)
    idx6, st6 = sync_repo_index(repo, scan6, data_dir=data_dir)
    assert st6.removed == 1
    assert "shipping/tracker.py" not in idx6.files
    assert route_workspace_modules(plan, scan6, idx6, "track_parcel_waybill").candidates == []


def test_reshard_zero_reread_snapshot_reuse_and_secret_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_index_cache()
    repo = tmp_path / "secret_repo"
    data_dir = tmp_path / "data"
    (repo / "core").mkdir(parents=True)
    (repo / "ui").mkdir(parents=True)
    (repo / "core" / "engine.py").write_text(
        "API_KEY = 'sk-live-secret123456789012345678901234'\n"
        "def run_simulation_step():\n    return 42\n",
        encoding="utf-8",
    )
    (repo / "ui" / "panel.ts").write_text("export function renderDashboardPanel() { return 1; }\n", encoding="utf-8")
    (repo / ".env").write_text("STRIPE_LIVE_SECRET=super_secret_env_token_xyz\n", encoding="utf-8")
    (repo / "private.pem").write_text("-----BEGIN PRIVATE KEY-----\nSECRET_PEM_BODY\n-----END PRIVATE KEY-----\n", encoding="utf-8")

    scan = scan_workspace(repo)
    plan1 = build_shard_plan(scan, ShardingConfig(target_tokens=5000, max_tokens=10000))
    snapshot = build_baseline_snapshot(plan1, scan)

    # Build index reusing snapshot memory -> zero disk reads via read_sanitized_file
    disk_reads: list[Path] = []
    orig_read = router.read_sanitized_file

    def _spy_read(abs_path: Path) -> str:
        disk_reads.append(abs_path)
        return orig_read(abs_path)

    monkeypatch.setattr(router, "read_sanitized_file", _spy_read)

    idx1, st1 = sync_repo_index(repo, scan, data_dir=data_dir, snapshot=snapshot)
    assert st1.from_snapshot == len(scan.files)
    assert st1.from_disk == 0
    assert disk_reads == []

    # Secret files never enter index; inline secrets never indexed
    assert ".env" not in idx1.files
    assert "private.pem" not in idx1.files
    all_indexed_terms = set().union(*(e.all_unique_terms() for e in idx1.files.values()))
    assert "super_secret_env_token_xyz" not in all_indexed_terms
    assert "sk-live-secret123456789012345678901234" not in all_indexed_terms

    # Resharding into completely different module boundaries requires ZERO disk re-reads
    plan2 = ShardPlan(
        workspace_path=plan1.workspace_path,
        repo_hash=plan1.repo_hash,
        baseline_mtime_ns=plan1.baseline_mtime_ns + 1,
        created_at=plan1.created_at,
        target_tokens=plan1.target_tokens,
        max_tokens=plan1.max_tokens,
        shared_base_max_tokens=plan1.shared_base_max_tokens,
        separate_tests=True,
        shards=[
            ShardSpec(module_id="mod-core-new", name="core", dirs=["core"], globs=["core/**"]),
            ShardSpec(module_id="mod-ui-new", name="ui", dirs=["ui"], globs=["ui/**"]),
        ],
    )
    clear_index_cache()  # Also test cold load from gzipped disk index
    idx2, st2 = sync_repo_index(repo, scan, data_dir=data_dir)
    assert st2.reused == len(scan.files)
    assert st2.updated == 0
    assert st2.from_disk == 0
    assert disk_reads == []

    res_new = route_workspace_modules(plan2, scan, idx2, "renderDashboardPanel")
    assert res_new.candidates[0].module_id == "mod-ui-new"


def test_weak_match_protection_and_test_shard_filtering(tmp_path: Path) -> None:
    clear_index_cache()
    repo = tmp_path / "filter_repo"
    data_dir = tmp_path / "data"
    (repo / "orders").mkdir(parents=True)
    (repo / "inventory").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    # Populate enough files so a shared word like 'handler' has low IDF
    for i in range(15):
        (repo / "orders" / f"ord_{i}.py").write_text(
            f"def order_handler_{i}(payload):\n    return payload\n", encoding="utf-8"
        )
        (repo / "inventory" / f"inv_{i}.py").write_text(
            f"def stock_handler_{i}(payload):\n    return payload\n", encoding="utf-8"
        )
    (repo / "orders" / "checkout.py").write_text(
        "class CheckoutOrchestrator:\n    def execute_order_checkout(self, cart):\n        return cart\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_checkout.py").write_text(
        "def test_execute_order_checkout_mock():\n"
        "    # CheckoutOrchestrator execute_order_checkout pytest fixture\n"
        "    assert True\n",
        encoding="utf-8",
    )

    scan = scan_workspace(repo)
    plan = ShardPlan(
        workspace_path=str(repo.resolve()),
        repo_hash="filter",
        baseline_mtime_ns=1,
        created_at="2026-01-01T00:00:00Z",
        target_tokens=180000,
        max_tokens=260000,
        shared_base_max_tokens=20000,
        separate_tests=True,
        shards=[
            ShardSpec(module_id="orders", name="orders", dirs=["orders"], globs=["orders/**"], is_test=False),
            ShardSpec(module_id="inventory", name="inventory", dirs=["inventory"], globs=["inventory/**"], is_test=False),
            ShardSpec(module_id="tests", name="Tests", dirs=["tests"], globs=["tests/**"], is_test=True),
        ],
    )
    index, _ = sync_repo_index(repo, scan, data_dir=data_dir)

    # Default excludes test shards even though test_checkout.py repeats checkout terms
    assert query_has_test_intent("CheckoutOrchestrator checkout") is False
    res_prod = route_workspace_modules(plan, scan, index, "CheckoutOrchestrator execute_order_checkout")
    assert res_prod.include_tests is False
    assert res_prod.skipped_test_modules == 1
    assert all(not c.is_test for c in res_prod.candidates)
    assert res_prod.candidates[0].module_id == "orders"

    # Explicit test keyword in query (English or Chinese) automatically includes test shard
    assert query_has_test_intent("checkout 单测 mock") is True
    res_auto_test = route_workspace_modules(plan, scan, index, "checkout pytest 测试")
    assert res_auto_test.include_tests is True
    assert res_auto_test.skipped_test_modules == 0
    assert any(c.module_id == "tests" for c in res_auto_test.candidates)

    # Explicit include_tests=True includes tests even without test keywords
    res_explicit = route_workspace_modules(plan, scan, index, "CheckoutOrchestrator", include_tests=True)
    assert res_explicit.include_tests is True
    assert any(c.module_id == "tests" for c in res_explicit.candidates)

    # Weak-match protection: completely nonexistent query
    res_empty = route_workspace_modules(plan, scan, index, "quantum_warp_hyperdrive")
    assert res_empty.low_confidence is True
    assert res_empty.candidates == []

    # Weak-match protection: mostly nonexistent terms + one ubiquitous low-IDF word ('payload')
    res_weak = route_workspace_modules(plan, scan, index, "quantum_warp blockchain payload")
    assert res_weak.low_confidence is True
    assert res_weak.low_confidence_reason != ""


def test_rank_files_and_lru_cache_persistence(tmp_path: Path) -> None:
    clear_index_cache()
    repo = tmp_path / "cache_repo"
    data_dir = tmp_path / "data"
    (repo / "net").mkdir(parents=True)
    (repo / "net" / "websocket.py").write_text("class WebSocketHub:\n    pass\n", encoding="utf-8")

    scan = scan_workspace(repo)
    idx, _ = sync_repo_index(repo, scan, data_dir=data_dir)
    loaded1 = load_repo_index(repo, data_dir=data_dir)
    assert loaded1 is idx  # LRU hit right after save

    clear_index_cache()
    loaded2 = load_repo_index(repo, data_dir=data_dir)
    assert loaded2 is not None and loaded2 is not idx
    matches, _, _ = rank_files(loaded2, "WebSocketHub")
    assert matches and matches[0].rel_path == "net/websocket.py"

    # Real-time summary update on ShardPlan takes effect immediately without re-indexing files
    plan = ShardPlan(
        workspace_path=str(repo.resolve()),
        repo_hash="cache",
        baseline_mtime_ns=1,
        created_at="2026-01-01T00:00:00Z",
        target_tokens=180000,
        max_tokens=260000,
        shared_base_max_tokens=20000,
        separate_tests=True,
        shards=[
            ShardSpec(module_id="net", name="net", dirs=["net"], globs=["net/**"], summary="负责实时长连接推送与心跳保活"),
        ],
    )
    res_zh = route_workspace_modules(plan, scan, loaded2, "长连接 心跳保活")
    assert res_zh.candidates
    assert res_zh.candidates[0].module_id == "net"
    assert res_zh.low_confidence is False


def test_h11_concurrent_sync_repo_index_keeps_len_totals_exact(tmp_path: Path) -> None:
    import threading

    clear_index_cache()
    repo = tmp_path / "concurrent_repo"
    data_dir = tmp_path / "concurrent_data"
    (repo / "svc").mkdir(parents=True)
    for i in range(6):
        (repo / "svc" / f"mod_{i}.py").write_text(
            f"def handler_{i}(payload):\n    return payload + {i}\n",
            encoding="utf-8",
        )

    initial_scan = scan_workspace(repo)
    sync_repo_index(repo, initial_scan, data_dir=data_dir)

    write_lock = threading.Lock()
    errors: list[BaseException] = []

    def _writer(tid: int) -> None:
        try:
            for step in range(8):
                with write_lock:
                    target = repo / "svc" / f"mod_{(tid + step) % 6}.py"
                    target.write_text(
                        f"class Worker_{tid}_{step}:\n"
                        f"    def compute_metric_{tid}_{step}(self, value):\n"
                        f"        return value * {step + 1}\n",
                        encoding="utf-8",
                    )
                    os.utime(
                        target,
                        ns=(
                            target.stat().st_atime_ns,
                            target.stat().st_mtime_ns + (step + 1) * 1_000_000_000,
                        ),
                    )
                    scan_now = scan_workspace(repo)
                idx_now, _ = sync_repo_index(repo, scan_now, data_dir=data_dir)
                # Every returned index snapshot must have exact _len_totals with 0 drift
                idx_now._ensure_memory_structures()
                expected = [
                    sum(len(e.path_terms) for e in idx_now.files.values()),
                    sum(len(e.symbol_terms) for e in idx_now.files.values()),
                    sum(len(e.comment_terms) for e in idx_now.files.values()),
                    sum(sum(e.term_counts.get(t, 1) for t in e.body_terms) for e in idx_now.files.values()),
                ]
                assert idx_now._len_totals == expected
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _reader() -> None:
        try:
            for _ in range(25):
                loaded = load_repo_index(repo, data_dir=data_dir)
                if loaded is None:
                    continue
                rank_files(loaded, "compute_metric payload handler")
                payload = loaded.to_dict()
                assert isinstance(payload["files"], dict)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        *[threading.Thread(target=_writer, args=(i,)) for i in range(4)],
        *[threading.Thread(target=_reader) for _ in range(4)],
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []

    final_scan = scan_workspace(repo)
    final_idx, _ = sync_repo_index(repo, final_scan, data_dir=data_dir)
    final_idx._ensure_memory_structures()
    expected_final = [
        sum(len(e.path_terms) for e in final_idx.files.values()),
        sum(len(e.symbol_terms) for e in final_idx.files.values()),
        sum(len(e.comment_terms) for e in final_idx.files.values()),
        sum(sum(e.term_counts.get(t, 1) for t in e.body_terms) for e in final_idx.files.values()),
    ]
    assert final_idx._len_totals == expected_final


def test_h14_markdown_heading_regex_linear_on_40kb_line() -> None:
    import time

    from codescope.router import _extract_comment_text, extract_file_features

    # Normal heading with trailing hashes must still strip trailing `#` and whitespace (both LF and CRLF)
    normal_md = "## PaymentGatewayService ###   \nBody text.\n"
    assert "PaymentGatewayService" in extract_symbols(normal_md, ".md")
    assert _extract_comment_text(normal_md, ".md") == "PaymentGatewayService"

    crlf_md = "## PaymentGatewayService ###   \r\n### RetryPolicyHandler ##\r\nBody text.\r\n"
    assert {"PaymentGatewayService", "RetryPolicyHandler"}.issubset(extract_symbols(crlf_md, ".md"))
    assert _extract_comment_text(crlf_md, ".md") == "PaymentGatewayService\nRetryPolicyHandler"

    # Malicious 40KB Markdown lines that previously caused catastrophic backtracking
    hostile_docs = [
        "# " + (" " * 40_000) + "x\n",
        "# " + "a" + (" " * 40_000) + "!\n",
        "# " + ("#" * 40_000) + "!\n",
        (" " * 40_000) + "\n",
    ]
    t0 = time.perf_counter()
    for doc in hostile_docs:
        extract_symbols(doc, ".md")
        _extract_comment_text(doc, ".md")
        extract_file_features("docs/hostile.md", 1, len(doc), doc)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, f"Markdown heading regex took too long: {elapsed:.4f}s"


