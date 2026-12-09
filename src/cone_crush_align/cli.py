from __future__ import annotations

import argparse
import json
from typing import Sequence

from cone_crush_align.coordinator import CrusherPipelineCoordinator
from cone_crush_align.crush_parity_cli.service import (
    generate_synthetic_crusher_readings,
    run_fault_replay,
    run_linear_benchmark,
    verify_five_way_parity,
)
from cone_crush_align.http_api import make_http_server
from cone_crush_align.shadow_trial.demo import run_shadow_canary_demo


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Execute end-to-end quarry cone crusher alignment pipeline with diagnostics."""
    coord = CrusherPipelineCoordinator(db_path=db_path)
    try:
        readings = generate_synthetic_crusher_readings(48, seed=101)
        payload = {
            "batch_id": "demo-shift-01",
            "idempotency_key": "idem-demo-shift-01",
            "window_start_ms": 1_700_000_000_000,
            "window_end_ms": 1_700_000_060_000,
            "batch_size": 16,
            "pad_to_multiple": True,
            "readings": [r.to_dict() for r in readings],
        }
        status, result = coord.submit_batch(payload)
        parity = verify_five_way_parity(readings, coord.repo.get_policy_state(), micro_batch_size=11)
        return {
            "http_status": status,
            "commit_result": result,
            "five_way_parity": parity.to_dict(),
        }
    finally:
        coord.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cone_crush_align",
        description="Open-pit cone crusher CSS and amperage sharded micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end quarry alignment demo")
    demo_p.add_argument("--db", default=":memory:", help="Optional SQLite DB path")

    bench_p = sub.add_parser("bench", help="Run O(N) runtime and tracemalloc peak memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Total telemetry items")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")
    bench_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Replay numerical and policy fault scenarios")

    shadow_p = sub.add_parser("shadow-demo", help="Run multi-crusher shadow-trial canary cutover demo")
    shadow_p.add_argument("--batches", type=int, default=8, help="Batches driven per crusher")
    shadow_p.add_argument("--readings", type=int, default=240, help="Readings per batch")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db", default=None, help="SQLite WAL ledger file path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        out = run_demo(db_path=args.db)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        metrics = run_linear_benchmark(
            items=args.items,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))
        return 0 if metrics.linear_budget_ok else 1

    if args.command in {"fault-replay", "fuzz"}:
        outcome = run_fault_replay()
        print(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2))
        return 0 if outcome.all_passed else 1

    if args.command == "shadow-demo":
        report = run_shadow_canary_demo(
            batches_per_crusher=args.batches, readings_per_batch=args.readings
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        server, coord = make_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
