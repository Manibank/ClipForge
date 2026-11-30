"""
Logging setup: rotating app.log + JSONL side-logs for LLM calls and tool calls.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


_llm_log_path: Optional[Path] = None
_tools_log_path: Optional[Path] = None


def setup_logging(
    app_log: str,
    llm_log: str,
    tools_log: str,
    log_level: str = "INFO",
    rotate_mb: int = 20,
    rotate_count: int = 5,
    root: Optional[Path] = None,
) -> None:
    """Configure rotating file logger + console logger."""
    global _llm_log_path, _tools_log_path

    if root is None:
        from clipforge.config import ROOT
        root = ROOT

    app_path = (root / app_log).resolve()
    _llm_log_path = (root / llm_log).resolve()
    _tools_log_path = (root / tools_log).resolve()

    for p in [app_path, _llm_log_path, _tools_log_path]:
        p.parent.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, log_level.upper(), logging.INFO)

    # Root logger
    root_logger = logging.getLogger("clipforge")
    root_logger.setLevel(level)

    if not root_logger.handlers:
        # Rotating file handler
        fh = logging.handlers.RotatingFileHandler(
            app_path,
            maxBytes=rotate_mb * 1024 * 1024,
            backupCount=rotate_count,
            encoding="utf-8",
        )
        fmt = logging.Formatter(
            "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"clipforge.{name}")


def _append_jsonl(path: Optional[Path], record: Dict[str, Any]) -> None:
    if path is None:
        return
    record["ts"] = datetime.now(timezone.utc).isoformat()
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def log_llm_call(
    prompt_version: str,
    mode: str,
    tokens_in: int,
    tokens_out: int,
    latency_ms: float,
    valid: bool,
    retries: int = 0,
    truncated: bool = False,
    error: Optional[str] = None,
) -> None:
    _append_jsonl(_llm_log_path, {
        "prompt_version": prompt_version,
        "mode": mode,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_ms": latency_ms,
        "valid": valid,
        "retries": retries,
        "truncated": truncated,
        "error": error,
    })


def log_tool_call(
    tool: str,
    args: Dict[str, Any],
    result: Any,
    ok: bool,
    error: Optional[str] = None,
) -> None:
    _append_jsonl(_tools_log_path, {
        "tool": tool,
        "args": args,
        "result": result if ok else None,
        "ok": ok,
        "error": error,
    })
