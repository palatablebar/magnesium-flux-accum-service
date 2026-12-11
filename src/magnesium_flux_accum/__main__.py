"""Package entry point supporting `python3 -m magnesium_flux_accum <command>`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main as cli_main

MIN_PYTHON_VERSION: tuple[int, int] = (3, 11)


def validate_runtime_version(version_info: tuple[int, int] | None = None) -> None:
    """Verify the interpreter satisfies the Python 3.11+ pure-stdlib contract."""
    actual = version_info if version_info is not None else (sys.version_info.major, sys.version_info.minor)
    if actual < MIN_PYTHON_VERSION:
        raise RuntimeError(
            f"magnesium_flux_accum requires Python {MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}+, "
            f"detected {actual[0]}.{actual[1]}"
        )


def resolve_default_argv(argv: Sequence[str] | None = None) -> list[str]:
    """Normalize CLI arguments and default to `demo` when invoked without subcommand."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        default_cmd = os.environ.get("MAGNESIUM_FLUX_DEFAULT_CMD", "demo").strip() or "demo"
        return [default_cmd]
    return raw


def run_package_entry(argv: Sequence[str] | None = None) -> int:
    """Validate runtime compatibility and dispatch the package CLI."""
    validate_runtime_version()
    normalized = resolve_default_argv(argv)
    return cli_main(normalized)


if __name__ == "__main__":
    raise SystemExit(run_package_entry())
