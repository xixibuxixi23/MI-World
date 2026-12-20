"""Host-level bounds for video postprocessing in multi-worker collection."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import subprocess
import time
from typing import Sequence


def run_ffmpeg(arguments: Sequence[str], *, slots: int | None = None) -> None:
    """Run ffmpeg while holding one of a bounded set of cross-process slots."""
    count = max(1, slots or int(os.environ.get("MIWORLD_FFMPEG_SLOTS", "8")))
    lock_root = Path(os.environ.get(
        "MIWORLD_FFMPEG_LOCK_DIR", "/tmp/miworld-ffmpeg-slots"))
    lock_root.mkdir(parents=True, exist_ok=True)
    handles = [open(lock_root / f"slot-{index}.lock", "a+b")
               for index in range(count)]
    acquired = None
    try:
        while acquired is None:
            for handle in handles:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                acquired = handle
                break
            if acquired is None:
                time.sleep(0.1)
        # Collection workers are commonly launched in background job-control
        # groups. FFmpeg probes stdin unless told otherwise and can receive
        # SIGTTIN, silently suspending an otherwise healthy episode worker.
        subprocess.run(["ffmpeg", "-nostdin", *arguments], check=True)
    finally:
        if acquired is not None:
            fcntl.flock(acquired, fcntl.LOCK_UN)
        for handle in handles:
            handle.close()
