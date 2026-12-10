"""Repeatable evaluation: build finished tasks of a project again, each from the commit just before
it was accepted, and report what that cost. Run it once per configuration (a model, a fleet, a
runner version) under a label, then compare the labels: tokens and wall-clock per solved task."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .work import run_plan


def _commit_of(project: Path, task: str) -> str:
    out = subprocess.run(["git", "log", "--format=%H", "--fixed-strings", f"--grep={task}: done by", "-1"],
                         cwd=project, capture_output=True, text=True).stdout.strip()
    return out


def replay(project: Path, tasks: list[str], out: Path, label: str, plan: str = "plan.toml",
           pi_bin: str | None = None, log=print) -> list[dict]:
    """One clone per task under out/label/task, at the parent of the commit that accepted the task;
    the runner builds only that task there. Returns the journal row of each (ok, attempts, seconds, tokens)."""
    rows = []
    for task in tasks:
        commit = _commit_of(project, task)
        if not commit:
            log(f"[replay] no accepting commit for `{task}` in {project}; skipped")
            continue
        dest = out / label / task
        if dest.exists():
            log(f"[replay] {dest} exists: this task was already run under this label; skipped")
            continue
        if subprocess.run(["git", "rev-parse", "-q", "--verify", commit + "^"], cwd=project, capture_output=True).returncode:
            log(f"[replay] `{task}` was accepted in the project's first commit: there is no state before it; skipped")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        for cmd in (["git", "clone", "-q", str(project), str(dest)], ["git", "-C", str(dest), "checkout", "-q", commit + "^"]):
            subprocess.run(cmd, check=True, capture_output=True)
        journal = dest / ".localmotive" / "work.jsonl"
        before = len(journal.read_text().splitlines()) if journal.exists() else 0
        try:
            run_plan(dest / plan, only=task, pi_bin=pi_bin, log=log)
        except SystemExit as stop:
            log(f"[replay] {task}: {stop}")
        mine = [json.loads(x) for x in journal.read_text().splitlines()[before:]] if journal.exists() else []
        mine = [r for r in mine if r.get("task") == task]
        row = {"task": task, "ok": bool(mine and mine[-1].get("ok")), **{
            k: sum(r.get(k, 0) for r in mine) for k in ("attempts", "seconds", "prompt_tokens", "output_tokens", "llm_calls")}}
        # Tokens of every lane count, not only the winner's: racing buys time with them.
        row["prompt_tokens"] += sum(r.get("lane_prompt_tokens", 0) for r in mine)
        row["output_tokens"] += sum(r.get("lane_output_tokens", 0) for r in mine)
        (dest.parent / f"{task}.json").write_text(json.dumps(row))
        rows.append(row)
    return rows


def report(out: Path) -> str:
    """A table of every label under `out`: per task and in total, and per solved task."""
    lines = []
    for label in sorted(p for p in out.iterdir() if p.is_dir()):
        rows = [json.loads(f.read_text()) for f in sorted(label.glob("*.json"))]
        if not rows:
            continue
        lines.append(f"{label.name}")
        lines.append(f"  {'task':<28}{'ok':<5}{'tries':>5}{'sec':>8}{'prompt':>12}{'output':>10}")
        for r in rows:
            lines.append(f"  {r['task']:<28}{'yes' if r['ok'] else 'NO':<5}{r['attempts']:>5}{r['seconds']:>8.0f}"
                         f"{r['prompt_tokens']:>12}{r['output_tokens']:>10}")
        solved = sum(1 for r in rows if r["ok"])
        tot = {k: sum(r[k] for r in rows) for k in ("attempts", "seconds", "prompt_tokens", "output_tokens")}
        lines.append(f"  {'total':<28}{f'{solved}/{len(rows)}':<5}{tot['attempts']:>5}{tot['seconds']:>8.0f}"
                     f"{tot['prompt_tokens']:>12}{tot['output_tokens']:>10}")
        if solved:
            lines.append(f"  per solved task: {tot['seconds'] / solved:.0f} s, {tot['prompt_tokens'] // solved} prompt "
                         f"and {tot['output_tokens'] // solved} output tokens (failed tasks' cost included)")
    return "\n".join(lines) or "nothing has been replayed under " + str(out)
