"""Structured logging setup for MSC AI 3D Studio."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional


class CallbackLogHandler(logging.Handler):
    """Forward log records to a GUI callback without requiring Qt in core."""

    def __init__(self, callback: Callable[[str, str], None]) -> None:
        super().__init__()
        self._callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._callback(record.levelname, msg)
        except Exception:
            pass


def setup_logging(
    log_dir: Path,
    level: int = logging.INFO,
    gui_callback: Optional[Callable[[str, str], None]] = None,
) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("msc_studio")
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_dir / "msc_studio.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if gui_callback is not None:
        cb_handler = CallbackLogHandler(gui_callback)
        cb_handler.setFormatter(fmt)
        logger.addHandler(cb_handler)

    return logger
