"""Run a command that may hang, fork or eat memory, and leave nothing behind."""
from __future__ import annotations

import itertools
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

_n = itertools.count()


def _scope_name() -> str:
    return f"localmotive-{os.getpid()}-{next(_n)}"


def _bounded(cmd: list[str], mem: str | None, unit: str) -> list[str]:
    """A systemd scope gives a memory limit and a handle on every process the command starts."""
    limits = ["-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"] if mem else []
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}", *limits, "--", *cmd]


def run(cmd: list[str], cwd: Path, timeout_s: float, mem: str | None = None,
        env: dict | None = None) -> tuple[int | None, str, str]:
    """Run to completion or kill it. Returns (exit code, or None on timeout; stdout; stderr).

    Whatever the command left running (background jobs, detached children) is killed too.
    Output goes through files, not pipes: a leftover child holding a pipe open would
    otherwise keep the caller waiting long after the command itself has finished.
    """
    unit = _scope_name() if shutil.which("systemd-run") else None
    with tempfile.TemporaryFile("w+", errors="replace") as fo, tempfile.TemporaryFile("w+", errors="replace") as fe:
        p = subprocess.Popen(_bounded(cmd, mem, unit) if unit else cmd, cwd=cwd, stdout=fo, stderr=fe,
                             stdin=subprocess.DEVNULL, start_new_session=True,
                             env={**os.environ, **env} if env else None)
        try:
            code: int | None = p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            _kill(p, unit)
        fo.seek(0)
        fe.seek(0)
        return code, fo.read(), fe.read()


def _kill(p: subprocess.Popen, unit: str | None) -> None:
    if unit:
        subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", unit + ".scope"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
