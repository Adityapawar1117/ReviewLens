"""Logging setup for the application."""
from __future__ import annotations

import logging
from typing import Optional


def setup_logging(log_level: Optional[str] = "INFO") -> logging.Logger:
    """Configure standard application logging.

    Adheres to Golden Rule 7: raw review text must never be logged above DEBUG.
    """
    level_name = (log_level or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logger = logging.getLogger("review_report_kit")
    logger.setLevel(level)
    return logger
