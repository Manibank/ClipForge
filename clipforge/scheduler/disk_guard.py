"""
Disk guard: monitors free disk space and protects against running out of disk during jobs.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from clipforge.config import ClipForgeConfig, ROOT, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("scheduler.disk_guard")


class DiskGuardError(Exception):
    pass


class DiskGuard:
    def __init__(self, cfg: ClipForgeConfig) -> None:
        self.cfg = cfg
        self.min_free_gb = cfg.disk.min_free_gb
        self.temp_dir = resolve(cfg.disk.temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def get_free_gb(self, target_path: Optional[Path] = None) -> float:
        check_path = target_path or ROOT
        drive = str(check_path.resolve())[:3]
        usage = shutil.disk_usage(drive)
        return usage.free / 1e9

    def check_space(self, estimated_needed_gb: float = 1.0, target_path: Optional[Path] = None) -> bool:
        free = self.get_free_gb(target_path)
        if (free - estimated_needed_gb) < self.min_free_gb:
            msg = (
                f"Disk space too low: {free:.2f} GB free, estimated job requires {estimated_needed_gb:.2f} GB, "
                f"minimum required reserve is {self.min_free_gb:.2f} GB"
            )
            log.warning(msg)
            return False
        return True

    def assert_space(self, estimated_needed_gb: float = 1.0, target_path: Optional[Path] = None) -> None:
        if not self.check_space(estimated_needed_gb, target_path):
            free = self.get_free_gb(target_path)
            raise DiskGuardError(
                f"Cannot run job: insufficient free space ({free:.1f} GB free < {self.min_free_gb} GB reserve + {estimated_needed_gb:.1f} GB needed)"
            )

    def cleanup_temp(self) -> int:
        """Clean orphan temp files in temp_dir. Returns freed bytes."""
        freed = 0
        if not self.temp_dir.exists():
            return 0
        for item in self.temp_dir.iterdir():
            try:
                if item.is_file():
                    freed += item.stat().st_size
                    item.unlink(missing_ok=True)
                elif item.is_dir():
                    freed += sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
                    shutil.rmtree(item, ignore_errors=True)
            except Exception as e:
                log.warning("Could not delete temp item %s: %e", item, e)
        return freed
