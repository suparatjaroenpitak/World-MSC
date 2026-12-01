"""CLI environment verification script called by Setup.bat."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from msc_studio.core.compatibility import (
    check_blender_compatibility,
    check_python_compatibility,
    run_full_compatibility_check,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pre-install",
        action="store_true",
        help="Verify only Python and Blender before creating venv",
    )
    args = parser.parse_args()

    if args.pre_install:
        items = [check_python_compatibility(), check_blender_compatibility()]
        has_err = False
        for item in items:
            print(f"[{item.status.upper()}] {item.component}: {item.version} — {item.detail}")
            if item.status == "error":
                has_err = True
        return 1 if has_err else 0

    report = run_full_compatibility_check()
    print(report.format_summary())
    return 1 if report.has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
