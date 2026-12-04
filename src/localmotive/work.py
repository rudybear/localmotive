"""Task runner: carry a plan through a local model one small, checked task at a time.

Local models are fast on short contexts and unreliable on long unattended runs. So each task
runs in a fresh agent session that sees only the project's context files and its own
instructions, and counts as done only when its check command passes. A failed check starts
another fresh session that is given the failure output. Progress lives in the files and in
git, not in a conversation.

Plan file (TOML):

    [project]
    dir = "."                      # relative to the plan file
    model = "localmotive/coder"
    context = ["SPEC.md"]          # files given to every task
    check = "uv run pytest -q"     # default check
    attempts = 3
    timeout_s = 1800               # per agent session
    check_timeout_s = 600
    map = false                    # true: give every session a generated outline of the project
    memory_max = "8G"              # agent and checks run in a memory-limited systemd scope
    rules = "extra standing instructions"

    [[task]]
    id = "lexer"
    prompt = "Implement ..."
    check = "uv run pytest -q tests/test_lexer.py"
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .codemap import build_map
from .scripts import compile_project

_RULES = """Rules for this task:
- Work only inside the current directory. Read the files you need before changing them.
- Do exactly this task; do not start later tasks or rewrite unrelated files.
- Work in small steps: write a little, run it, fix it, then go on. When something fails, read the
  error and the code it points to before changing anything, and change one thing at a time.
- Do not change, delete or skip existing tests to make them pass. Fix the code.
- Keep each file you write under about 250 lines per write: create a long file with its first part,
  then add the rest with further edits. One very long reply can be cut off and lose the work.
- A program you just wrote can hang or eat memory. Run tests with `-x` so the first failure stops the
  run, and if a command is killed or times out, suspect an endless loop or unbounded recursion in your code.
- The task is finished only when this command succeeds: `{check}`.
  The run_check tool runs exactly that command; use it before you stop.
- When it passes, reply with a two-line summary of what you changed and stop."""


@dataclass
class Task:
    id: str
    prompt: str
    check: str
    attempts: int
    timeout_s: float


def _ext_path() -> str:
    env = os.environ.get("LOCALMOTIVE_PI_EXT")
    if env:
        return env
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pi" / "index.ts").exists():
            return str(parent / "pi" / "index.ts")
    raise FileNotFoundError("pi extension not found; set LOCALMOTIVE_PI_EXT to pi/index.ts")


def _bounded(cmd: list[str], mem: str | None) -> list[str]:
    """Run under a memory-limited systemd scope when possible: a looping program must not eat the machine."""
    if mem and shutil.which("systemd-run"):
        return ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", "--", *cmd]
    return cmd


def _run(cmd: list[str], cwd: Path, timeout_s: float, mem: str | None,
         env: dict | None = None) -> tuple[int | None, str, str]:
    """Run to completion or kill the whole process group. Returns (exit code or None on timeout, out, err)."""
    p = subprocess.Popen(_bounded(cmd, mem), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         stdin=subprocess.DEVNULL, text=True, start_new_session=True,
                         env={**os.environ, **env} if env else None)
    try:
        out, err = p.communicate(timeout=timeout_s)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        return None, *_kill_group(p)
    except BaseException:
        _kill_group(p)
        raise


def _kill_group(p: subprocess.Popen) -> tuple[str, str]:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        try:
            return p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            continue
    return "", ""


def _run_check(cmd: str, cwd: Path, timeout_s: float = 900, mem: str | None = None) -> tuple[bool, str]:
    code, out, err = _run(["bash", "-c", cmd], cwd, timeout_s, mem)
    if code is None:
        return False, (out + err)[-5000:] + f"\n[check killed: still running after {timeout_s:.0f}s; look for an endless loop]"
    text = (out + err)[-6000:]
    if code in (137, -9):
        text += ("\n[check killed, most likely for exceeding the memory limit: look for unbounded recursion "
                 "or a loop that allocates without end]")
    return code == 0, text


def _tokens_since(project: Path, offset: int) -> tuple[dict, int]:
    trace = project / ".localmotive" / "trace.jsonl"
    tot = {"llm_calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "tool_calls": 0}
    if not trace.exists():
        return tot, 0
    data = trace.read_bytes()
    for line in data[offset:].splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("type") == "llm":
            tot["llm_calls"] += 1
            tot["prompt_tokens"] += (row.get("input") or 0) + (row.get("cache_read") or 0)
            tot["cached_tokens"] += row.get("cache_read") or 0
            tot["output_tokens"] += row.get("output") or 0
        elif row.get("type") == "tool":
            tot["tool_calls"] += 1
    return tot, len(data)


def _git(project: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=project, capture_output=True)


def load_plan(path: Path) -> tuple[Path, dict, list[Task]]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    proj = data.get("project", {})
    root = (path.parent / proj.get("dir", ".")).resolve()
    tasks = []
    for t in data.get("task", []):
        check = t.get("check", proj.get("check"))
        if not check:
            raise ValueError(f"task {t.get('id')}: no check command (set one on the task or the project)")
        tasks.append(Task(str(t["id"]), t["prompt"].strip(), check, int(t.get("attempts", proj.get("attempts", 3))),
                          float(t.get("timeout_s", proj.get("timeout_s", 1800)))))
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("task ids must be unique")
    return root, proj, tasks


def run_plan(path: Path, only: str | None = None, pi_bin: str | None = None, log=print) -> int:
    root, proj, tasks = load_plan(path)
    root.mkdir(parents=True, exist_ok=True)
    pi_bin = pi_bin or shutil.which("pi") or str(Path.home() / ".npm-global/bin/pi")
    state_dir = root / ".localmotive"
    state_dir.mkdir(exist_ok=True)
    journal = state_dir / "work.jsonl"
    done = set()
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            if row.get("ok"):
                done.add(row["task"])
    if not (root / ".git").exists():
        _git(root, "init", "-q")
        gi = root / ".gitignore"
        if not gi.exists():
            gi.write_text(".localmotive/out/\n.venv/\n__pycache__/\n")
    model = proj.get("model", "localmotive/coder")
    mem = proj.get("memory_max", "8G") or None
    check_timeout = float(proj.get("check_timeout_s", 600))
    use_map = bool(proj.get("map", False))
    context = [f"@{c}" for c in proj.get("context", []) if (root / c).exists()]
    failed = 0
    for task in tasks:
        if only and task.id != only:
            continue
        if task.id in done and not only:
            log(f"[{task.id}] already done")
            continue
        _, offset = _tokens_since(root, 0)
        t0 = time.monotonic()
        ok, out, attempt = False, "", 0
        # Unfinished work from an interrupted run: tell the first attempt how its check fails.
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!.localmotive"], cwd=root,
                               capture_output=True, text=True).stdout.strip()
        leftover = _run_check(task.check, root, check_timeout, mem)[1] if dirty else ""
        # A task whose check already passes (resumed run) still gets one attempt: checks can be loose.
        for attempt in range(1, task.attempts + 1):
            prompt = f"Task `{task.id}`:\n{task.prompt}\n\n" + _RULES.format(check=task.check)
            if proj.get("rules"):
                prompt += "\n" + proj["rules"].strip()
            note = state_dir / "handoff.md"
            if attempt == 1 and not leftover:
                note.unlink(missing_ok=True)
            if note.exists():
                prompt += ("\n\nNote left by the previous session on this task (it may be wrong; verify before "
                           f"relying on it):\n```\n{note.read_text()[-3000:]}\n```")
            if attempt > 1 or leftover:
                prompt += (f"\n\nA previous attempt at this task left the check failing. Its work is in the "
                           f"files. End of the check output:\n```\n{(out or leftover)[-3500:]}\n```\n"
                           f"Find the cause and fix it.")
            log(f"[{task.id}] attempt {attempt}/{task.attempts}")
            attach = list(context)
            if use_map:
                (state_dir / "MAP.md").write_text(build_map(root) + "\n")
                attach.append("@.localmotive/MAP.md")
            code, pout, perr = _run([pi_bin, "-e", _ext_path(), "--model", model, "--no-session", "-nc",
                                     "-p", *attach, prompt], root, task.timeout_s, mem,
                                    env={"LOCALMOTIVE_CHECK": task.check,
                                         "LOCALMOTIVE_CHECK_TIMEOUT": str(int(check_timeout))})
            (state_dir / f"last-{task.id}.txt").write_text(pout[-8000:] + "\n--- stderr ---\n" + perr[-4000:])
            if code is None:
                log(f"[{task.id}] agent stopped after {task.timeout_s:.0f}s")
            ok, out = _run_check(task.check, root, check_timeout, mem)
            if ok:
                break
            log(f"[{task.id}] check failed")
        usage, _ = _tokens_since(root, offset)
        row = {"task": task.id, "ok": ok, "attempts": attempt, "seconds": round(time.monotonic() - t0, 1),
               "ts": int(time.time()), **usage}
        with journal.open("a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"[{task.id}] {'done' if ok else 'FAILED'} in {row['seconds']}s, {attempt} attempt(s), "
            f"{usage['prompt_tokens']} prompt / {usage['output_tokens']} output tokens, {usage['tool_calls']} tool calls")
        if not ok:
            failed += 1
            log(f"[{task.id}] stopping: later tasks build on this one. Check output:\n{out[-1500:]}")
            break
        _git(root, "add", "-A")
        _git(root, "-c", "user.name=localmotive", "-c", "user.email=localmotive@localhost",
             "commit", "-q", "-m", f"{task.id}: done by {model} in {attempt} attempt(s)")
        for rep in compile_project(root, min_count=int(proj.get("script_min_count", 3))):
            log(f"[scripts] {rep['name']}: {'registered' if rep['registered'] else 'rejected'} "
                f"({rep['note']}; seen {rep['seen']}x) {rep['commands']}")
    return 1 if failed else 0


def report(path: Path) -> str:
    root, _, tasks = load_plan(path)
    journal = root / ".localmotive" / "work.jsonl"
    rows = [json.loads(x) for x in journal.read_text().splitlines()] if journal.exists() else []
    last = {r["task"]: r for r in rows}
    lines = [f"{'task':<22}{'ok':<5}{'tries':>5}{'sec':>8}{'calls':>7}{'prompt':>10}{'cached':>10}{'output':>9}{'tools':>7}"]
    tot = dict.fromkeys(("seconds", "llm_calls", "prompt_tokens", "cached_tokens", "output_tokens", "tool_calls"), 0)
    for t in tasks:
        r = last.get(t.id)
        if not r:
            lines.append(f"{t.id:<22}-")
            continue
        rs = [x for x in rows if x["task"] == t.id]
        agg = {k: sum(x.get(k, 0) for x in rs) for k in tot}
        for k in tot:
            tot[k] += agg[k]
        lines.append(f"{t.id:<22}{'yes' if r['ok'] else 'NO':<5}{sum(x['attempts'] for x in rs):>5}{agg['seconds']:>8.0f}"
                     f"{agg['llm_calls']:>7}{agg['prompt_tokens']:>10}{agg['cached_tokens']:>10}"
                     f"{agg['output_tokens']:>9}{agg['tool_calls']:>7}")
    lines.append(f"{'total':<22}{'':<5}{'':>5}{tot['seconds']:>8.0f}{tot['llm_calls']:>7}{tot['prompt_tokens']:>10}"
                 f"{tot['cached_tokens']:>10}{tot['output_tokens']:>9}{tot['tool_calls']:>7}")
    return "\n".join(lines)
