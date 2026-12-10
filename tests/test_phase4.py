"""Phase 4 comprehensive async verification suite for app/session.py and app/main.py."""

from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from app.evaluator import CompiledRule, CompiledRuleset, RuleOutcome
from app.main import create_app
from app.models import BD_TZ
from app.session import CompilationError

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_T = datetime(2026, 12, 10, 22, 30, 0, tzinfo=BD_TZ)


def _ts(offset_sec: int) -> str:
    return (BASE_T + timedelta(seconds=offset_sec)).strftime("%Y-%m-%dT%H:%M:%S+06:00")


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": 30000,
        "home_geo": "Dhaka",
    }


def _env(session_id: str, seq: int, evt_type: str, offset_sec: int) -> dict[str, Any]:
    t = _ts(offset_sec)
    return {
        "session_id": session_id,
        "seq": seq,
        "type": evt_type,
        "ts": t,
        "received_at": t,
    }


def _session_start(
    session_id: str = "S-1",
    *,
    accounts: list[dict[str, Any]] | None = None,
    gap_timeout_ms: int = 1500,
    hold_capacity: int = 5,
    version: str = "R-EMPTY",
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
    rules_list: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        **_env(session_id, 1, "SESSION_START", 0),
        "config": {
            "night_start": _ts(0),
            "night_end": _ts(21600),
            "hold_capacity_per_hour": hold_capacity,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts
            or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 50000},
            ],
            "rules": {
                "version": version,
                "default": {"decision": default_decision, "reason": default_reason},
                "rules": rules_list if rules_list is not None else [],
            },
        },
    }


def _transfer(
    session_id: str,
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    account_id: str = "A-1",
    amount: int = 10000,
    rail: str = "NPSB",
    cp_acct: str = "X-900",
    first_seen: str | None = None,
    memo: str | None = "ok",
) -> dict[str, Any]:
    return {
        **_env(session_id, seq, "TRANSFER", offset_sec),
        "customer": _cust(cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_acct,
            "bank": "Byte City Bank" if rail == "INTERNAL" else "Eastern Bank",
            "name": "Payee",
            "first_seen": first_seen,
        },
        "memo": memo,
    }


def _login(
    session_id: str,
    seq: int,
    offset_sec: int,
    *,
    cid: str = "C-1",
    success: bool = True,
) -> dict[str, Any]:
    return {
        **_env(session_id, seq, "LOGIN", offset_sec),
        "customer": _cust(cid),
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": success,
    }


class MockRuleCompiler:
    """Deterministic mock compiler supporting version mapping, delays, gates, and failures."""

    def __init__(
        self,
        rulesets_by_version: dict[str, CompiledRuleset] | None = None,
        *,
        fail_versions: set[str] | None = None,
        delay_by_version: dict[str, float] | None = None,
        gate_by_version: dict[str, asyncio.Event] | None = None,
    ) -> None:
        self.rulesets_by_version = rulesets_by_version or {}
        self.fail_versions = fail_versions or set()
        self.delay_by_version = delay_by_version or {}
        self.gate_by_version = gate_by_version or {}
        self.started_by_version: dict[str, asyncio.Event] = {}
        self.calls: list[str] = []
        self.warmed_up = False
        self.closed = False

    async def compile_ruleset(
        self, rules_payload: dict[str, Any], deadline_sec: float
    ) -> CompiledRuleset:
        version = rules_payload["version"]
        self.calls.append(version)
        if version in self.started_by_version:
            self.started_by_version[version].set()

        if version in self.gate_by_version:
            await self.gate_by_version[version].wait()

        delay = self.delay_by_version.get(version, 0.0)
        if delay > 0:
            await asyncio.sleep(delay)

        if version in self.fail_versions:
            raise CompilationError(f"Forced compile failure for {version}")

        if version in self.rulesets_by_version:
            return self.rulesets_by_version[version]

        default_raw = rules_payload["default"]
        return CompiledRuleset(
            version=version,
            default=RuleOutcome(
                decision=default_raw["decision"],
                reason=default_raw["reason"],
                freeze=False,
            ),
            rules=[],
        )

    async def warmup(self) -> None:
        self.warmed_up = True

    async def close(self) -> None:
        self.closed = True


def _night0_rulesets() -> dict[str, CompiledRuleset]:
    r_ato_02 = CompiledRule(
        id="R-ATO-02",
        priority=10,
        enabled=True,
        when={
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                    ]
                },
            ]
        },
        then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
        stop=True,
    )
    r_ato_03 = CompiledRule(
        id="R-ATO-03",
        priority=20,
        enabled=True,
        when={
            "all": [
                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            ]
        },
        then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False),
        stop=False,
    )
    return {
        "R-1": CompiledRuleset("R-1", RuleOutcome("APPROVE", "NONE"), [r_ato_02]),
        "R-2": CompiledRuleset("R-2", RuleOutcome("APPROVE", "NONE"), [r_ato_02, r_ato_03]),
    }


async def _post(client: httpx.AsyncClient, payload: dict[str, Any]) -> httpx.Response:
    return await client.post(
        "/decide",
        content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"content-type": "application/json"},
    )


# ---------------------------------------------------------------------------
# 1. Health Endpoint & Lifespan Hooks
# ---------------------------------------------------------------------------


def test_health_get_head_and_lifespan() -> None:
    async def run() -> None:
        compiler = MockRuleCompiler()
        app = create_app(compiler=compiler)
        assert compiler.warmed_up is False
        assert compiler.closed is False

        async with app.router.lifespan_context(app):
            assert compiler.warmed_up is True
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_get = await client.get("/health")
                assert r_get.status_code == 200
                assert r_get.json() == {"status": "ok"}

                r_head = await client.head("/health")
                assert r_head.status_code == 200
                assert r_head.content == b""

        assert compiler.closed is True

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 2. Manual Raw Parsing: All 400 Error Codes (Never FastAPI 422)
# ---------------------------------------------------------------------------


def test_raw_parsing_returns_exact_400_codes_never_fastapi_422() -> None:
    async def run() -> None:
        app = create_app(compiler=MockRuleCompiler())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # MALFORMED_JSON
                r = await client.post("/decide", content=b"{bad json")
                assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

                r = await client.post("/decide", content=b"[]")
                assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

                # MISSING_FIELD
                r = await _post(client, {"session_id": "S-ERR", "seq": 1})
                assert r.status_code == 400 and r.json() == {"error": "MISSING_FIELD"}

                # INVALID_FIELD
                r = await _post(client, {"session_id": "S-ERR", "seq": True, "type": "SESSION_END"})
                assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

                # UNKNOWN_TYPE
                r = await _post(client, _env("S-ERR", 1, "CRYPTO_SWAP", 0))
                assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

                # UNKNOWN_SESSION
                r = await _post(client, _login("S-NEVER-STARTED", 2, 10))
                assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

                # UNKNOWN_ACCOUNT (Stage 2)
                r_start = await _post(client, _session_start("S-ERR"))
                assert r_start.status_code == 200
                r_bad_acct = await _post(client, _transfer("S-ERR", 2, 10, account_id="A-999"))
                assert r_bad_acct.status_code == 400 and r_bad_acct.json() == {"error": "UNKNOWN_ACCOUNT"}

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 3. Exact Night 0 HTTP Replay with Concurrent Out-of-Order Wave [4, 3]
# ---------------------------------------------------------------------------


def test_night_0_http_replay_with_concurrent_ooo_wave() -> None:
    async def run() -> None:
        candidates = [
            REPO_ROOT / "Night_Watch_Night_0.json",
            REPO_ROOT / "docs" / "problem_set" / "Night_Watch_Night_0.json",
        ]
        night0_path = next((p for p in candidates if p.exists()), None)
        assert night0_path is not None
        night0 = json.loads(night0_path.read_text(encoding="utf-8"))
        by_seq = {d["event"]["seq"]: d for d in night0["deliveries"]}

        app = create_app(compiler=MockRuleCompiler(_night0_rulesets()))
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # seq 1, seq 2 sequentially
                for seq in (1, 2):
                    r = await _post(client, by_seq[seq]["event"])
                    assert r.status_code == by_seq[seq]["status"]
                    assert r.json() == by_seq[seq]["body"]

                # Out-of-order wave [4, 3]: send seq 4 FIRST, then seq 3 50ms later
                task_4 = asyncio.create_task(_post(client, by_seq[4]["event"]))
                await asyncio.sleep(0.05)
                assert not task_4.done()  # seq 4 must wait for seq 3!
                task_3 = asyncio.create_task(_post(client, by_seq[3]["event"]))

                r3, r4 = await asyncio.gather(task_3, task_4)
                assert r3.status_code == by_seq[3]["status"] and r3.json() == by_seq[3]["body"]
                assert r4.status_code == by_seq[4]["status"] and r4.json() == by_seq[4]["body"]

                # seq 5, 6, 7 sequentially
                for seq in (5, 6, 7):
                    r = await _post(client, by_seq[seq]["event"])
                    assert r.status_code == by_seq[seq]["status"]
                    actual = r.json()
                    expected = by_seq[seq]["body"]
                    for k in ("decision", "reason_codes", "matched_rules", "actions"):
                        assert actual[k] == expected[k]
                    if "balance_after" in expected:
                        assert actual["balance_after"] == expected["balance_after"]
                    if "facts" in expected:
                        assert actual["facts"] == expected["facts"]
                    if "explanation" in expected:
                        assert isinstance(actual["explanation"], str) and actual["explanation"]

    asyncio.run(run())


def test_http_response_preserves_null_inside_facts() -> None:
    async def run() -> None:
        rs = CompiledRuleset(
            version="R-NULL",
            default=RuleOutcome("APPROVE", "NONE"),
            rules=[
                CompiledRule(
                    id="R-1",
                    priority=10,
                    enabled=True,
                    when={"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                    then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER"),
                    stop=False,
                )
            ],
        )
        app = create_app(compiler=MockRuleCompiler({"R-NULL": rs}))
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await _post(client, _session_start("S-NULL", version="R-NULL"))
                r = await _post(client, _transfer("S-NULL", 2, 10))
                assert r.status_code == 200
                body = r.json()
                assert "facts" in body
                assert "f.mins_since_sim_swap" in body["facts"]
                assert body["facts"]["f.mins_since_sim_swap"] is None

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 4. Gap Timeout & STALE_SEQ
# ---------------------------------------------------------------------------


def test_gap_timeout_advances_and_late_arrival_gets_stale_seq() -> None:
    async def run() -> None:
        app = create_app(compiler=MockRuleCompiler())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await _post(client, _session_start("S-GAP", gap_timeout_ms=150))
                assert r1.status_code == 200

                # Send seq 3 without seq 2 -> resolves after ~150ms gap timeout
                t0 = time.monotonic()
                r3 = await _post(client, _login("S-GAP", 3, 20))
                elapsed = time.monotonic() - t0
                assert r3.status_code == 200
                assert r3.json()["decision"] == "ACK"
                assert elapsed >= 0.12

                # Late arrival of dropped seq 2 -> 409 STALE_SEQ
                r2_late = await _post(client, _login("S-GAP", 2, 10))
                assert r2_late.status_code == 409
                assert r2_late.json() == {"error": "STALE_SEQ"}

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 5. Idempotency, PAYLOAD_MISMATCH & In-Flight asyncio.shield Cancellation Safety
# ---------------------------------------------------------------------------


def test_idempotency_payload_mismatch_and_in_flight_shield_cancel_safety() -> None:
    async def run() -> None:
        gate_r2 = asyncio.Event()
        started_r2 = asyncio.Event()
        rs_decline = CompiledRuleset(
            version="R-DEC",
            default=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER"),
            rules=[],
        )
        compiler = MockRuleCompiler(
            {"R-DEC": rs_decline},
            gate_by_version={"R-DEC": gate_r2},
        )
        compiler.started_by_version["R-DEC"] = started_r2

        app = create_app(compiler=compiler)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await _post(client, _session_start("S-IDEM", version="R-INIT"))

                # seq 2 APPROVED under R-INIT
                t2 = _transfer("S-IDEM", 2, 10, amount=10000)
                r2 = await _post(client, t2)
                assert r2.status_code == 200
                first_body = r2.json()
                assert first_body["decision"] == "APPROVE"
                assert first_body["balance_after"] == 90000

                # Start RULES_UPDATE (seq 3) gated in-flight during compilation
                upd = {
                    **_env("S-IDEM", 3, "RULES_UPDATE", 20),
                    "rules": {
                        "version": "R-DEC",
                        "default": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER"},
                        "rules": [],
                    },
                }
                orig_task = asyncio.create_task(_post(client, upd))
                await started_r2.wait()

                # Conflicting payload while seq 3 is in-flight -> 409 PAYLOAD_MISMATCH
                # (even with bogus type, verifying Step 2 runs BEFORE Stage 1!)
                conflict = {"session_id": "S-IDEM", "seq": 3, "type": "BOGUS_TYPE"}
                r_conflict = await _post(client, conflict)
                assert r_conflict.status_code == 409
                assert r_conflict.json() == {"error": "PAYLOAD_MISMATCH"}

                # Identical duplicate attaches to in-flight via asyncio.shield;
                # cancelling the duplicate caller MUST NOT cancel orig_task or compilation!
                dup_task = asyncio.create_task(_post(client, upd))
                await asyncio.sleep(0.02)
                dup_task.cancel()
                try:
                    await dup_task
                except asyncio.CancelledError:
                    pass

                # Release compiler gate -> original caller completes cleanly, compiler called ONCE for R-DEC
                gate_r2.set()
                r3 = await orig_task
                assert r3.status_code == 200
                assert compiler.calls.count("R-DEC") == 1

                # Duplicate of seq 2 AFTER RULES_UPDATE STILL returns exact cached APPROVE response!
                r2_dup = await _post(client, t2)
                assert r2_dup.status_code == 200
                assert r2_dup.json() == first_body

                # Conflicting duplicate of committed seq 2 -> 409 PAYLOAD_MISMATCH
                t2_mod = {**t2, "amount": 9999}
                r2_mismatch = await _post(client, t2_mod)
                assert r2_mismatch.status_code == 409
                assert r2_mismatch.json() == {"error": "PAYLOAD_MISMATCH"}

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 6. seq 2 Arriving While seq 1 (SESSION_START) Is Compiling
# ---------------------------------------------------------------------------


def test_seq2_arriving_while_session_start_compiling_waits_cleanly() -> None:
    async def run() -> None:
        gate_start = asyncio.Event()
        started_start = asyncio.Event()
        compiler = MockRuleCompiler(gate_by_version={"R-SLOW": gate_start})
        compiler.started_by_version["R-SLOW"] = started_start

        app = create_app(compiler=compiler)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                t1 = asyncio.create_task(
                    _post(client, _session_start("S-RACE", version="R-SLOW", gap_timeout_ms=100))
                )
                await started_start.wait()

                # seq 2 arrives while seq 1 is still compiling -> MUST wait, NEVER UNKNOWN_SESSION
                t2 = asyncio.create_task(_post(client, _transfer("S-RACE", 2, 10, amount=5000)))
                await asyncio.sleep(0.05)
                assert not t2.done()

                gate_start.set()
                r1, r2 = await asyncio.gather(t1, t2)
                assert r1.status_code == 200
                assert r2.status_code == 200
                assert r2.json()["decision"] == "APPROVE"
                assert r2.json()["balance_after"] == 95000

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 7. Stage 2 400 Rejections Do Not Consume seq (Corrected Retry Succeeds)
# ---------------------------------------------------------------------------


def test_stage2_400_rejections_do_not_consume_seq() -> None:
    async def run() -> None:
        app = create_app(compiler=MockRuleCompiler())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await _post(client, _session_start("S-S2"))

                # 1) UNKNOWN_ACCOUNT
                r = await _post(client, _transfer("S-S2", 2, 10, account_id="A-NOPE"))
                assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

                # 2) Wrong customer owner (A-1 belongs to C-1, not C-2)
                r = await _post(client, _transfer("S-S2", 2, 10, cid="C-2", account_id="A-1"))
                assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

                # 3) INTERNAL self-transfer (A-1 -> A-1)
                r = await _post(client, _transfer("S-S2", 2, 10, account_id="A-1", rail="INTERNAL", cp_acct="A-1"))
                assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

                # 4) INTERNAL unknown receiver (A-1 -> A-NOPE)
                r = await _post(client, _transfer("S-S2", 2, 10, account_id="A-1", rail="INTERNAL", cp_acct="A-NOPE"))
                assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

                # 5) Non-monotonic ts (seq 2 ts == seq 1 ts == offset 0)
                r = await _post(client, _transfer("S-S2", 2, 0, account_id="A-1"))
                assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

                # Corrected retry with the SAME seq=2 succeeds!
                r_ok = await _post(client, _transfer("S-S2", 2, 10, account_id="A-1", amount=10000))
                assert r_ok.status_code == 200
                assert r_ok.json()["decision"] == "APPROVE"
                assert r_ok.json()["balance_after"] == 90000

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 8. 30-Request Concurrent Rush Hour (Zero Double-Spend)
# ---------------------------------------------------------------------------


def test_30_request_concurrent_rush_hour_zero_double_spend() -> None:
    async def run() -> None:
        app = create_app(compiler=MockRuleCompiler())
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await _post(
                    client,
                    _session_start(
                        "S-RUSH",
                        accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}],
                    ),
                )
                assert r1.status_code == 200

                # 30 concurrent 10,000 Taka debits (seq 2..31) dispatched in shuffled order
                seqs = list(range(2, 32))
                rng = random.Random(42)
                rng.shuffle(seqs)

                tasks = [
                    asyncio.create_task(
                        _post(client, _transfer("S-RUSH", seq, seq * 2, amount=10000))
                    )
                    for seq in seqs
                ]
                responses = await asyncio.gather(*tasks)
                by_seq = {seq: resp.json() for seq, resp in zip(seqs, responses)}
                assert all(resp.status_code == 200 for resp in responses)

                approves = [b for b in by_seq.values() if b["decision"] == "APPROVE"]
                declines = [b for b in by_seq.values() if b["decision"] == "DECLINE"]
                assert len(approves) == 10
                assert len(declines) == 20
                assert all(b["reason_codes"] == ["INSUFFICIENT_FUNDS"] for b in declines)
                # Strict sequential balance trace: 90k -> 80k -> ... -> 0, then 0 for seq 12..31
                for seq in range(2, 12):
                    assert by_seq[seq]["decision"] == "APPROVE"
                    assert by_seq[seq]["balance_after"] == 100000 - (seq - 1) * 10000
                for seq in range(12, 32):
                    assert by_seq[seq]["decision"] == "DECLINE"
                    assert by_seq[seq]["balance_after"] == 0

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 9. Session Lifecycle: 422 Start/Update & SESSION_END Pending/Post-End Rules
# ---------------------------------------------------------------------------


def test_session_lifecycle_422_and_session_end_retention() -> None:
    async def run() -> None:
        r_good = CompiledRuleset(
            version="R-GOOD",
            default=RuleOutcome("APPROVE", "NONE"),
            rules=[
                CompiledRule(
                    id="R-1",
                    priority=10,
                    enabled=True,
                    when={"fact": "event.amount", "op": "gte", "value": 5000},
                    then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER"),
                    stop=True,
                )
            ],
        )
        compiler = MockRuleCompiler(
            {"R-GOOD": r_good},
            fail_versions={"R-FAIL-START", "R-FAIL-UPD"},
        )
        app = create_app(compiler=compiler)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1) SESSION_START fails compilation -> 422, ACTIVE_NO_RULES falls back to default (HOLD)
                start_evt = _session_start(
                    "S-LIFE",
                    version="R-FAIL-START",
                    default_decision="HOLD",
                    default_reason="MULE_ACTIVITY",
                )
                r1 = await _post(client, start_evt)
                assert r1.status_code == 422 and r1.json() == {"error": "COMPILATION_FAILED"}

                # Duplicate of failed SESSION_START returns same 422
                r1_dup = await _post(client, start_evt)
                assert r1_dup.status_code == 422 and r1_dup.json() == {"error": "COMPILATION_FAILED"}

                # seq 2 gets default HOLD (ACTIVE_NO_RULES)
                t2 = _transfer("S-LIFE", 2, 10, amount=1000)
                r2 = await _post(client, t2)
                assert r2.status_code == 200
                assert r2.json()["decision"] == "HOLD"
                assert r2.json()["reason_codes"] == ["MULE_ACTIVITY"]

                # seq 3 valid RULES_UPDATE transitions session to ACTIVE
                r3 = await _post(
                    client,
                    {
                        **_env("S-LIFE", 3, "RULES_UPDATE", 20),
                        "rules": {
                            "version": "R-GOOD",
                            "default": {"decision": "APPROVE", "reason": "NONE"},
                            "rules": [],
                        },
                    },
                )
                assert r3.status_code == 200

                # seq 4 failing RULES_UPDATE -> 422, keeps R-GOOD active
                r4 = await _post(
                    client,
                    {
                        **_env("S-LIFE", 4, "RULES_UPDATE", 30),
                        "rules": {
                            "version": "R-FAIL-UPD",
                            "default": {"decision": "APPROVE", "reason": "NONE"},
                            "rules": [],
                        },
                    },
                )
                assert r4.status_code == 422 and r4.json() == {"error": "COMPILATION_FAILED"}

                # seq 5 triggers R-GOOD (amount 5000 -> DECLINE) proving R-GOOD stayed active
                r5 = await _post(client, _transfer("S-LIFE", 5, 40, amount=5000))
                assert r5.status_code == 200 and r5.json()["decision"] == "DECLINE"

                # Enqueue seq 7 (higher than SESSION_END at seq 6) BEFORE sending seq 6!
                task_7 = asyncio.create_task(_post(client, _login("S-LIFE", 7, 60)))
                await asyncio.sleep(0.03)
                assert not task_7.done()

                # Send SESSION_END at seq 6 -> commits 200 ACK and rejects pending seq 7 with 409 STALE_SEQ
                r6 = await _post(client, _env("S-LIFE", 6, "SESSION_END", 50))
                assert r6.status_code == 200 and r6.json()["decision"] == "ACK"
                r7 = await task_7
                assert r7.status_code == 409 and r7.json() == {"error": "STALE_SEQ"}

                # Post-end seq > N -> 409 STALE_SEQ
                r8 = await _post(client, _login("S-LIFE", 8, 70))
                assert r8.status_code == 409 and r8.json() == {"error": "STALE_SEQ"}

                # Post-end duplicate of processed seq 2 -> still replays cached 200 response forever!
                r2_replay = await _post(client, t2)
                assert r2_replay.status_code == 200 and r2_replay.json() == r2.json()

                # Post-end conflicting duplicate of seq 2 -> 409 PAYLOAD_MISMATCH
                r2_bad = await _post(client, {**t2, "amount": 999})
                assert r2_bad.status_code == 409 and r2_bad.json() == {"error": "PAYLOAD_MISMATCH"}

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 10. Session Isolation Across Concurrent Nights With Identical Account/Customer IDs
# ---------------------------------------------------------------------------


def test_session_isolation_concurrent_nights_same_ids() -> None:
    async def run() -> None:
        rs_freeze = CompiledRuleset(
            version="R-FRZ",
            default=RuleOutcome("APPROVE", "NONE"),
            rules=[
                CompiledRule(
                    id="R-F",
                    priority=1,
                    enabled=True,
                    when={"fact": "event.amount", "op": "gte", "value": 20000},
                    then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                    stop=True,
                )
            ],
        )
        app = create_app(compiler=MockRuleCompiler({"R-FRZ": rs_freeze}))
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Start two sessions with identical account_id="A-1", customer_id="C-1", balance=100000
                await asyncio.gather(
                    _post(client, _session_start("S-ISO-1", version="R-FRZ")),
                    _post(client, _session_start("S-ISO-2", version="R-OK")),
                )

                # Freeze A-1 in S-ISO-1 and record failed login; spend 30000 in S-ISO-2
                r_s1_frz = await _post(client, _transfer("S-ISO-1", 2, 10, amount=25000))
                assert r_s1_frz.json()["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

                r_s2_ok = await _post(client, _transfer("S-ISO-2", 2, 10, amount=30000))
                assert r_s2_ok.json()["decision"] == "APPROVE"
                assert r_s2_ok.json()["balance_after"] == 70000

                # S-ISO-1 A-1 is frozen (ACCOUNT_FROZEN, balance still 100000)
                r_s1_next = await _post(client, _transfer("S-ISO-1", 3, 20, amount=1000))
                assert r_s1_next.json()["decision"] == "DECLINE"
                assert r_s1_next.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
                assert r_s1_next.json()["balance_after"] == 100000

                # S-ISO-2 A-1 is NOT frozen and has completely independent balance (70000 - 10000 = 60000)
                r_s2_next = await _post(client, _transfer("S-ISO-2", 3, 20, amount=10000))
                assert r_s2_next.json()["decision"] == "APPROVE"
                assert r_s2_next.json()["balance_after"] == 60000

    asyncio.run(run())
