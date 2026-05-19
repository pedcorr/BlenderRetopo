"""Structured logging for Meliora Retopo.

Two layers exist by design:

* ``get_logger(name)`` returns a Python ``logging.Logger`` used by every
  module in the pipeline. This is the developer/audit channel.
* Operators additionally use ``self.report({'INFO'|'WARNING'|'ERROR'}, msg)``
  so users see the same events in Blender's status bar without having to
  open the system console.

A rotating file handler is attached on first use so a long session does
not balloon the log file. The audit log lives next to the addon under
``logs/meliora_retopo.log`` when Blender is available, otherwise it
falls back to the user's temp dir so unit tests can import freely.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from logging.handlers import RotatingFileHandler
from typing import Optional

from . import constants

_LOG_NAME_ROOT = constants.ADDON_NAME
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_MAX_BYTES = 1_000_000
_LOG_BACKUP_COUNT = 3

def _resolve_log_dir() -> str:
    """Return a writable log directory, preferring the addon directory."""
    try:
        import bpy  # type: ignore

        addon_dir = os.path.dirname(os.path.abspath(__file__))
        log_dir = os.path.join(addon_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        return log_dir
    except Exception:
        log_dir = os.path.join(tempfile.gettempdir(), constants.ADDON_NAME, "logs")
        os.makedirs(log_dir, exist_ok=True)
        return log_dir


def _configure_root_logger() -> None:
    logger = logging.getLogger(_LOG_NAME_ROOT)
    # Guard against reload stacking: if handlers already exist, don't add more.
    # A module-level _configured flag resets to False on every importlib.reload(),
    # causing each reload to append another set of handlers and multiply every
    # log message by the number of reloads.
    if logger.handlers:
        return

    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT)

    stream_handler = logging.StreamHandler(stream=sys.stderr)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    try:
        log_path = os.path.join(_resolve_log_dir(), f"{constants.ADDON_NAME}.log")
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=_LOG_MAX_BYTES,
            backupCount=_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as exc:
        logger.warning("Could not attach file handler: %s", exc)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a namespaced logger under the addon root."""
    _configure_root_logger()
    if not name:
        return logging.getLogger(_LOG_NAME_ROOT)
    return logging.getLogger(f"{_LOG_NAME_ROOT}.{name}")


def set_log_level(level: int) -> None:
    """Adjust verbosity for the entire addon."""
    _configure_root_logger()
    logging.getLogger(_LOG_NAME_ROOT).setLevel(level)
