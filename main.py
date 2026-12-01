"""Entry point for MSC AI 3D Studio Desktop Application."""

from __future__ import annotations

import argparse
import sys

from msc_studio.core.compatibility import run_full_compatibility_check
from msc_studio.core.config import AppConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="MSC AI 3D Studio")
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Run Python, PyTorch CUDA, PySide6, and Blender 5.x compatibility check and exit",
    )
    args = parser.parse_args()

    cfg = AppConfig()
    if args.check_env:
        report = run_full_compatibility_check(cfg.blender_path)
        print(report.format_summary())
        return 1 if report.has_errors else 0

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            "[ERROR] ไม่พบ PySide6 กรุณารัน Setup.bat เพื่อสร้าง Virtual Environment และติดตั้ง Dependencies",
            file=sys.stderr,
        )
        return 1

    from msc_studio.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow(cfg)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
