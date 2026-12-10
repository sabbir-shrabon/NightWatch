"""Live end-to-end HTTP verification script for a running Night Watch deployment.

Usage:
    python scripts/verify_live.py --url https://<your-deployed-url>
    python scripts/verify_live.py  # defaults to http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
BD_TZ = timezone(timedelta(hours=6))


def _load_night0() -> dict[str, Any]:
    candidates = [
        REPO_ROOT / "Night_Watch_Night_0.json",
        REPO_ROOT / "docs" / "problem_set" / "Night_Watch_Night_0.json",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Night_Watch_Night_0.json not found in workspace")
    return json.loads(path.read_text(encoding="utf-8"))


async def _post_json(
    client: httpx.AsyncClient, payload: dict[str, Any]
) -> tuple[httpx.Response, float]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    t0 = time.monotonic()
    resp = await client.post(
        "/decide",
        content=raw,
        headers={"content-type": "application/json"},
    )
    return resp, time.monotonic() - t0


def _check_delivery_body(actual: dict[str, Any], expected: dict[str, Any]) -> str | None:
    for key in ("decision", "reason_codes", "matched_rules", "actions"):
        if actual.get(key) != expected.get(key):
            return f"{key} mismatch: got {actual.get(key)!r}, expected {expected.get(key)!r}"
    if "balance_after" in expected and actual.get("balance_after") != expected["balance_after"]:
        return f"balance_after mismatch: got {actual.get('balance_after')!r}, expected {expected['balance_after']!r}"
    if "facts" in expected:
        actual_facts = actual.get("facts")
        exp_facts = expected["facts"]
        if not isinstance(actual_facts, dict) or set(actual_facts.keys()) != set(exp_facts.keys()):
            return f"facts keys mismatch: got {actual_facts!r}, expected {exp_facts!r}"
        for fk, fv in exp_facts.items():
            av = actual_facts[fk]
            if av != fv or type(av) is not type(fv):
                return f"facts[{fk!r}] mismatch: got {av!r} ({type(av).__name__}), expected {fv!r} ({type(fv).__name__})"
    if "explanation" in expected:
        expl = actual.get("explanation")
        if not isinstance(expl, str) or not expl.strip():
            return f"missing/empty explanation: {expl!r}"
    return None


async def run_verification(base_url: str) -> int:
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))

    base_url = base_url.rstrip("/")
    print(f"Verifying Night Watch live service at: {base_url}\n")

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=10.0,
    ) as client:
        # ------------------------------------------------------------------
        # 1. GET /health and HEAD /health
        # ------------------------------------------------------------------
        try:
            t0 = time.monotonic()
            r_get = await client.get("/health")
            r_head = await client.head("/health")
            dt = time.monotonic() - t0
            ok = (
                r_get.status_code == 200
                and r_get.json() == {"status": "ok"}
                and r_head.status_code == 200
            )
            record(
                "Health (GET & HEAD /health)",
                ok,
                f"GET={r_get.status_code} HEAD={r_head.status_code} ({dt*1000:.0f}ms)",
            )
        except Exception as exc:
            record("Health (GET & HEAD /health)", False, f"exception: {exc}")

        # ------------------------------------------------------------------
        # 2. Night 0 Full Replay (Unique session_id + Concurrent OOO [4, 3])
        # ------------------------------------------------------------------
        n0_sid = f"LIVE-{uuid.uuid4().hex[:8]}"
        seq6_event: dict[str, Any] | None = None
        seq6_cached_body: dict[str, Any] | None = None
        try:
            night0 = _load_night0()
            by_seq: dict[int, dict[str, Any]] = {}
            for d in night0["deliveries"]:
                d_copy = copy.deepcopy(d)
                d_copy["event"]["session_id"] = n0_sid
                by_seq[d_copy["event"]["seq"]] = d_copy

            n0_errors: list[str] = []
            start_latency = 0.0
            update_latency = 0.0
            transfer_latency = 0.0

            # seq 1 & seq 2
            for seq in (1, 2):
                resp, dt = await _post_json(client, by_seq[seq]["event"])
                if seq == 1:
                    start_latency = dt
                if resp.status_code != by_seq[seq]["status"]:
                    n0_errors.append(f"seq {seq}: status {resp.status_code} != {by_seq[seq]['status']} ({resp.text[:160]})")
                else:
                    err = _check_delivery_body(resp.json(), by_seq[seq]["body"])
                    if err:
                        n0_errors.append(f"seq {seq}: {err}")

            # Concurrent OOO wave [4, 3]: send seq 4 first, then seq 3 50ms later
            task_4 = asyncio.create_task(_post_json(client, by_seq[4]["event"]))
            await asyncio.sleep(0.05)
            task_3 = asyncio.create_task(_post_json(client, by_seq[3]["event"]))
            (r3, _), (r4, _) = await asyncio.gather(task_3, task_4)

            for seq, resp in ((3, r3), (4, r4)):
                if resp.status_code != by_seq[seq]["status"]:
                    n0_errors.append(f"seq {seq}: status {resp.status_code} != {by_seq[seq]['status']}")
                else:
                    err = _check_delivery_body(resp.json(), by_seq[seq]["body"])
                    if err:
                        n0_errors.append(f"seq {seq}: {err}")

            # seq 5, 6, 7
            for seq in (5, 6, 7):
                resp, dt = await _post_json(client, by_seq[seq]["event"])
                if seq == 5:
                    update_latency = dt
                elif seq == 6:
                    transfer_latency = dt
                if resp.status_code != by_seq[seq]["status"]:
                    n0_errors.append(f"seq {seq}: status {resp.status_code} != {by_seq[seq]['status']} ({resp.text[:160]})")
                else:
                    body = resp.json()
                    if seq == 6:
                        seq6_event = by_seq[6]["event"]
                        seq6_cached_body = body
                    err = _check_delivery_body(body, by_seq[seq]["body"])
                    if err:
                        n0_errors.append(f"seq {seq}: {err}")

            record(
                "Night 0 Replay (OOO [4,3])",
                len(n0_errors) == 0,
                (
                    f"sid={n0_sid}, START={start_latency*1000:.0f}ms, "
                    f"UPDATE={update_latency*1000:.0f}ms, TRANSFER={transfer_latency*1000:.0f}ms"
                    if not n0_errors
                    else "; ".join(n0_errors)
                ),
            )
        except Exception as exc:
            record("Night 0 Replay (OOO [4,3])", False, f"exception: {exc}")

        # ------------------------------------------------------------------
        # 3. Duplicate Replay & PAYLOAD_MISMATCH on seq 6
        # ------------------------------------------------------------------
        if seq6_event is not None and seq6_cached_body is not None:
            try:
                r_dup, dt_dup = await _post_json(client, seq6_event)
                dup_ok = r_dup.status_code == 200 and r_dup.json() == seq6_cached_body

                mutated = copy.deepcopy(seq6_event)
                mutated["amount"] = mutated["amount"] + 1
                r_mis, _ = await _post_json(client, mutated)
                mis_ok = r_mis.status_code == 409 and r_mis.json() == {"error": "PAYLOAD_MISMATCH"}

                record(
                    "Idempotency & PAYLOAD_MISMATCH",
                    dup_ok and mis_ok,
                    f"dup={r_dup.status_code} ({dt_dup*1000:.0f}ms), mismatch={r_mis.status_code} {r_mis.text}",
                )
            except Exception as exc:
                record("Idempotency & PAYLOAD_MISMATCH", False, f"exception: {exc}")
        else:
            record("Idempotency & PAYLOAD_MISMATCH", False, "skipped because Night 0 seq 6 failed")

        # ------------------------------------------------------------------
        # 4. Error Code Spot-Checks
        # ------------------------------------------------------------------
        try:
            r_bad_json = await client.post(
                "/decide", content=b"{not-valid-json", headers={"content-type": "application/json"}
            )
            ok_malformed = (
                r_bad_json.status_code == 400
                and r_bad_json.json() == {"error": "MALFORMED_JSON"}
            )

            unk_sid = f"S-UNK-{uuid.uuid4().hex[:8]}"
            r_unk, _ = await _post_json(
                client,
                {
                    "session_id": unk_sid,
                    "seq": 2,
                    "type": "SESSION_END",
                    "ts": "2026-12-10T22:31:00+06:00",
                    "received_at": "2026-12-10T22:31:00+06:00",
                },
            )
            ok_unknown = (
                r_unk.status_code == 400
                and r_unk.json() == {"error": "UNKNOWN_SESSION"}
            )

            r_stale, _ = await _post_json(
                client,
                {
                    "session_id": n0_sid,
                    "seq": 8,
                    "type": "SESSION_END",
                    "ts": "2026-12-10T23:40:00+06:00",
                    "received_at": "2026-12-10T23:40:00+06:00",
                },
            )
            ok_stale = (
                r_stale.status_code == 409
                and r_stale.json() == {"error": "STALE_SEQ"}
            )

            record(
                "Error Code Spot-Checks",
                ok_malformed and ok_unknown and ok_stale,
                f"MALFORMED={r_bad_json.status_code}, UNKNOWN_SESSION={r_unk.status_code}, STALE_SEQ={r_stale.status_code}",
            )
        except Exception as exc:
            record("Error Code Spot-Checks", False, f"exception: {exc}")

        # ------------------------------------------------------------------
        # 5. 30-Request Concurrent Rush Hour
        # ------------------------------------------------------------------
        rush_sid = f"S-LIVE-RUSH-{uuid.uuid4().hex[:8]}"
        try:
            base_t = datetime(2026, 12, 10, 22, 0, 0, tzinfo=BD_TZ)

            def _fmt(sec: int) -> str:
                return (base_t + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%S+06:00")

            start_payload = {
                "session_id": rush_sid,
                "seq": 1,
                "type": "SESSION_START",
                "ts": _fmt(0),
                "received_at": _fmt(0),
                "config": {
                    "night_start": _fmt(0),
                    "night_end": _fmt(21600),
                    "hold_capacity_per_hour": 5,
                    "gap_timeout_ms": 1500,
                    "accounts": [
                        {"account_id": "A-RUSH", "customer_id": "C-RUSH", "balance": 100000}
                    ],
                    "rules": {
                        "version": "R-RUSH-1",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [
                            {
                                "id": "R-RUSH-HIGH",
                                "priority": 10,
                                "enabled": True,
                                "text": "If the amount is 50000 Taka or more, hold it for the analysts as mule activity, and keep checking the rest.",
                            }
                        ],
                    },
                },
            }
            r_start, rush_start_dt = await _post_json(client, start_payload)
            assert r_start.status_code == 200, f"Rush SESSION_START failed: {r_start.status_code} {r_start.text}"

            seqs = list(range(2, 32))
            random.Random(1337).shuffle(seqs)

            def _make_transfer(seq: int) -> dict[str, Any]:
                t = _fmt(seq * 2)
                return {
                    "session_id": rush_sid,
                    "seq": seq,
                    "type": "TRANSFER",
                    "ts": t,
                    "received_at": t,
                    "customer": {
                        "id": "C-RUSH",
                        "segment": "SALARIED",
                        "age_band": "26-35",
                        "account_age_days": 400,
                        "last_active_days": 1,
                        "avg_monthly_out": 30000,
                        "home_geo": "Dhaka",
                    },
                    "account_id": "A-RUSH",
                    "amount": 10000,
                    "rail": "NPSB",
                    "device_id": "D-RUSH",
                    "geo": "Dhaka",
                    "counterparty": {
                        "account_id": "X-RUSH",
                        "bank": "Eastern Bank",
                        "name": "Rush Payee",
                        "first_seen": None,
                    },
                    "memo": f"rush-{seq}",
                }

            rush_results = await asyncio.gather(
                *(_post_json(client, _make_transfer(s)) for s in seqs)
            )
            max_lat = max(rush_start_dt, *(dt for _, dt in rush_results))
            statuses_ok = all(resp.status_code == 200 for resp, _ in rush_results)
            bodies = [resp.json() for resp, _ in rush_results]
            approves = [b for b in bodies if b.get("decision") == "APPROVE"]
            declines = [
                b
                for b in bodies
                if b.get("decision") == "DECLINE"
                and b.get("reason_codes") == ["INSUFFICIENT_FUNDS"]
            ]
            # Verify final balance_after == 0 (for seq 31, the last processed transfer)
            seq_to_body = {s: resp.json() for s, (resp, _) in zip(seqs, rush_results)}
            final_balance = seq_to_body[31].get("balance_after", -1)
            min_balance = min(b.get("balance_after", -1) for b in bodies)

            # Close rush session cleanly
            await _post_json(
                client,
                {
                    "session_id": rush_sid,
                    "seq": 32,
                    "type": "SESSION_END",
                    "ts": _fmt(100),
                    "received_at": _fmt(100),
                },
            )

            rush_ok = (
                statuses_ok
                and len(approves) == 10
                and len(declines) == 20
                and final_balance == 0
                and min_balance == 0
                and max_lat < 8.0
            )
            record(
                "30-Req Concurrent Rush Hour",
                rush_ok,
                f"START={rush_start_dt*1000:.0f}ms, APPROVE={len(approves)}/10, INSUFFICIENT_FUNDS={len(declines)}/20, final_bal={final_balance}, max_lat={max_lat*1000:.0f}ms",
            )
        except Exception as exc:
            record("30-Req Concurrent Rush Hour", False, f"exception: {exc}")

    # Summary Table
    print("=== Night Watch Live Verification Summary ===")
    print(f"{'Check':<32} {'Result':<8} Details")
    print("-" * 88)
    all_passed = True
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"{name:<32} {tag:<8} {detail}")

    print("-" * 88)
    print(f"OVERALL: {'ALL CHECKS PASSED' if all_passed else 'FAILED'}")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a live Night Watch deployment.")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Base URL of the deployed Night Watch service (default: http://127.0.0.1:8000)",
    )
    args = parser.parse_args()
    return asyncio.run(run_verification(args.url))


if __name__ == "__main__":
    raise SystemExit(main())
