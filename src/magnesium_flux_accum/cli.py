"""Command-line entry point supporting demo, bench, fault-replay/fuzz, and serve."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .alloy_equiv_probe import AlloyEquivProbeService
from .coordinator import SmeltingCoordinator
from .http_api import create_http_server


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the magnesium_flux_accum CLI."""
    parser = argparse.ArgumentParser(
        prog="magnesium_flux_accum",
        description="Magnesium alloy holding-furnace refining flux numeric alignment CLI",
    )
    parser.add_argument(
        "--db-path",
        default=":memory:",
        help="SQLite database path (default: :memory:)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run synthetic refining alignment demo and emit JSON")
    sub.add_parser("run", help="Alias for demo")

    bench_p = sub.add_parser("bench", help="Measure throughput, P95 latency, and O(N) peak memory")
    bench_p.add_argument("--items", type=int, default=400, help="Total tap items to process")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of streaming batches")

    sub.add_parser(
        "fault-replay",
        help="Verify five-mode parity, late retraction, idempotency, and rollback isolation",
    )
    sub.add_parser("fuzz", help="Alias for fault-replay")

    serve_p = sub.add_parser("serve", help="Start HTTP service")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def execute_command(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    """Execute a parsed CLI command and return (exit_code, optional_json_payload)."""
    if args.command in ("demo", "run"):
        coord = SmeltingCoordinator(db_path=args.db_path)
        try:
            return (0, coord.run_demo())
        finally:
            coord.close()

    if args.command == "bench":
        probe = AlloyEquivProbeService()
        report = probe.run_memory_throughput_bench(
            total_items=max(40, int(args.items)),
            batch_count=max(2, int(args.batches)),
        )
        return (0 if report.linear_memory_ok else 2, report.to_dict())

    if args.command in ("fault-replay", "fuzz"):
        coord = SmeltingCoordinator(db_path=args.db_path)
        try:
            report = coord.run_fault_replay()
            return (0 if report["passed"] else 1, report)
        finally:
            coord.close()

    if args.command == "serve":
        coord = SmeltingCoordinator(db_path=args.db_path)
        server = create_http_server(args.host, int(args.port), coordinator=coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return (0, None)

    raise ValueError(f"Unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main function returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    exit_code, payload = execute_command(args)
    if payload is not None:
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
