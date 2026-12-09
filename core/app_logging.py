from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional

from .io_utils import get_app_dir

LOGGER_NAME = "vtdl"


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def log_dir() -> Path:
    # VTDL_LOG_DIR lets tests keep their output out of the real log
    env = os.environ.get("VTDL_LOG_DIR")
    return Path(env) if env else get_app_dir() / "logs"


def setup_logging(on_unhandled: Optional[Callable[[str, str], None]] = None) -> Path:
    """
    Log to logs/vtdl.log (rotating, UTF-8) and route every uncaught exception — main thread,
    Qt slots and Python threads — to the log plus an optional UI callback(summary, log_path).
    Returns the log file path.
    """
    log_path = log_dir() / "vtdl.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = get_logger()
    if not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(threadName)s: %(message)s"))
        logger.addHandler(fh)
        logger.setLevel(logging.INFO)

    def _report(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logger.error("Lỗi không mong muốn", exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)
        if on_unhandled is not None:
            try:
                on_unhandled(f"{exc_type.__name__}: {exc}", str(log_path))
            except Exception:
                pass

    sys.excepthook = _report
    threading.excepthook = lambda args: _report(args.exc_type, args.exc_value, args.exc_traceback)
    return log_path
