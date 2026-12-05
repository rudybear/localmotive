"""Script compiler: turn shell commands an agent keeps repeating into one deterministic tool.

Reads .localmotive/trace.jsonl (written by the pi extension), finds commands and command
sequences that recur, and writes .localmotive/scripts/<name>.sh plus a manifest. The pi
extension registers each manifest as a tool that returns only the exit code and the end
of the output, so a repeated build-and-test loop costs one short call instead of several
long ones.

The script body is built from the recorded commands, never written by a model, so it does
exactly what the agent already did.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .proc import run

# Looking around is not a pipeline, and these are too cheap or too varied to be worth a tool.
_EXPLORE = {"ls", "cat", "cd", "pwd", "echo", "grep", "rg", "find", "head", "tail", "sed", "wc", "mkdir",
            "tree", "which", "file", "stat", "diff", "sleep", "touch", "true", "printf", "awk", "sort"}
# Never replay these automatically.
_UNSAFE = {"rm", "mv", "sudo", "kill", "pkill", "dd", "shutdown", "reboot", "chmod", "chown", "curl", "wget",
           "ssh", "scp", "docker", "systemctl", "pip", "npm", "uv", "cargo", "apt", "git"}
_SAFE_PREFIXES = (("uv", "run"), ("cargo", "test"), ("cargo", "build"), ("cargo", "check"), ("cargo", "clippy"),
                  ("npm", "test"), ("npm", "run"), ("git", "status"), ("git", "diff"), ("git", "log"))


@dataclass
class Candidate:
    commands: list[str]
    count: int
    sessions: int
    params: list[str] = field(default_factory=list)

    @property
    def score(self) -> int:
        return self.count * len(self.commands)


def _first_words(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return []


def eligible(cmd: str) -> bool:
    if "\n" in cmd or "<<" in cmd or len(cmd) > 300:
        return False
    if re.search(r"(^|[\s=])(/tmp/|/var/tmp/|~/|\$HOME/)", cmd):
        return False        # scratch files outside the project are not part of its workflow
    # Every part of a compound command has to pass on its own.
    for part in re.split(r"&&|\|\||;|\|", cmd):
        words = [w for w in _first_words(part) if "=" not in w or not re.match(r"^\w+=", w)]
        if not words:
            return False
        if any(tuple(words[:2]) == p for p in _SAFE_PREFIXES):
            continue
        if words[0] in _UNSAFE or ">" in part:
            return False
    lead = _first_words(re.split(r"&&|\|\||;|\|", cmd)[0])
    return bool(lead) and lead[0] not in _EXPLORE


def normalise(cmd: str, root: str) -> str:
    """Reduce the ways agents wrap the same command to one form.

    `cd <project> && timeout 60 uv run pytest -q 2>&1 | tail -20` and `uv run pytest -q` are the
    same pipeline step: scripts already run in the project directory, set their own limits and
    digest their own output.
    """
    cmd = " ".join(cmd.split())
    m = re.match(r"^cd\s+(\S+)\s*(?:&&|;)\s*(.+)$", cmd)
    if m and root and Path(m.group(1)).expanduser().resolve() == Path(root).resolve():
        cmd = m.group(2).strip()
    cmd = re.sub(r"^timeout\s+(?:-\S+\s+)*\d+[smh]?\s+", "", cmd)
    cmd = re.sub(r"(?:\s*2>&1)?\s*\|\s*(?:tail|head)(?:\s+-n?\s*\d+)?\s*$", "", cmd)
    cmd = re.sub(r"\s*2>&1\s*$", "", cmd)
    return cmd.strip()


def load_runs(project: Path) -> dict[str, list[str]]:
    """Session id -> the eligible shell commands it ran, in order."""
    runs: dict[str, list[str]] = defaultdict(list)
    trace = project / ".localmotive" / "trace.jsonl"
    if not trace.exists():
        return runs
    for line in trace.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("type") != "tool" or row.get("tool") != "bash":
            continue
        raw = str((row.get("args") or {}).get("command", ""))
        cmd = "" if "\n" in raw.strip() else normalise(raw, str(project))
        # A non-eligible command breaks a sequence, so sequences are truly consecutive.
        runs[row.get("session", "?")].append(cmd if eligible(cmd) else "")
    return runs


def mine(project: Path, min_count: int = 3, max_len: int = 3) -> list[Candidate]:
    runs = load_runs(project)
    counts: Counter[tuple[str, ...]] = Counter()
    seen_in: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for sess, cmds in runs.items():
        for n in range(1, max_len + 1):
            for i in range(len(cmds) - n + 1):
                gram = tuple(cmds[i:i + n])
                if all(gram) and len(set(gram)) == n:
                    counts[gram] += 1
                    seen_in[gram].add(sess)
    picked: list[Candidate] = []
    for gram, c in sorted(counts.items(), key=lambda kv: (-kv[1] * len(kv[0]), -len(kv[0]), kv[0])):
        if c < min_count:
            continue
        # Skip a shorter candidate that only ever occurs as part of one already picked.
        if any(set(gram) <= set(p.commands) and c <= p.count for p in picked):
            continue
        picked.append(Candidate(list(gram), c, len(seen_in[gram])))
    picked += _templates(runs, min_count, {c for p in picked for c in p.commands})
    return picked


def _templates(runs: dict[str, list[str]], min_count: int, taken: set[str]) -> list[Candidate]:
    """Single commands that differ in exactly one word become one script with a parameter."""
    groups: dict[tuple, Counter[str]] = defaultdict(Counter)
    for cmds in runs.values():
        for cmd in cmds:
            words = _first_words(cmd) if cmd and not re.search(r"[|&;<>$`]", cmd) else []
            for i in range(1, len(words)):
                groups[(len(words), i, tuple(words[:i] + words[i + 1:]))][cmd] += 1
    out = []
    for (n, i, rest), variants in groups.items():
        if len(variants) < 2 or sum(variants.values()) < min_count or set(variants) & taken:
            continue
        # The varying word must look like a name or a path, never like code or a whole command.
        if not all(re.fullmatch(r"[\w./:@=,+-]+", _first_words(v)[i]) for v in variants):
            continue
        words = list(rest[:i]) + ['"$1"'] + list(rest[i:])
        out.append(Candidate([" ".join(shlex.quote(w) if w != '"$1"' else w for w in words)],
                             sum(variants.values()), 1, params=["arg"]))
        taken |= set(variants)
    return out


def _slug(commands: list[str]) -> str:
    words: list[str] = []
    for c in commands:
        for w in _first_words(c):
            w = Path(w).stem if "/" in w else w
            w = re.sub(r"[^a-z0-9]+", "", w.lower())
            if w and w not in {"uv", "run", "python", "python3", "m", "q", "arg"} and w not in words:
                words.append(w)
    return "_".join(words[:4])[:40] or "task"


def write_script(project: Path, cand: Candidate, name: str | None = None, description: str | None = None) -> dict:
    sdir = project / ".localmotive" / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-z0-9_]+", "_", (name or _slug(cand.commands)).lower()).strip("_") or "task"
    body = ["#!/usr/bin/env bash",
            "# Generated by `localmotive scripts compile` from recorded agent commands. Safe to edit.",
            "set -o pipefail"]
    for c in cand.commands:
        body.append(f"{c} || exit $?")
    script = sdir / f"{name}.sh"
    script.write_text("\n".join(body) + "\n")
    script.chmod(0o755)
    manifest = {"name": name,
                "description": description or ("Run " + " then ".join(cand.commands) + " and report the result."),
                "commands": cand.commands, "params": cand.params,
                "digest": {"ok_lines": 15, "fail_lines": 80},
                "seen": cand.count, "created": int(time.time()), "stale": False}
    (sdir / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate(project: Path, manifest: dict, timeout_s: float = 120.0) -> tuple[bool, str]:
    """Replay once. A script is valid if it runs to an ordinary pass or fail, not if it cannot start."""
    if manifest["params"]:
        return True, "takes a parameter; not replayed"
    script = project / ".localmotive" / "scripts" / f"{manifest['name']}.sh"
    code, out, err = run(["bash", str(script)], project, timeout_s, "8G")
    if code is None:
        return False, f"timed out after {timeout_s:.0f}s"
    if code in (126, 127):
        return False, f"could not run (exit {code}): {(err or out)[-200:].strip()}"
    return True, f"exit {code}"


def compile_project(project: Path, min_count: int = 3, do_validate: bool = True) -> list[dict]:
    """Mine, write and validate. Returns one report per candidate."""
    sdir = project / ".localmotive" / "scripts"
    known = {}
    if sdir.exists():
        for f in sdir.glob("*.json"):
            try:
                m = json.loads(f.read_text())
                known[tuple(m["commands"])] = m
            except (ValueError, KeyError, TypeError):      # rejected.json is a list, not a manifest
                pass
    rejected_file = sdir / "rejected.json"     # not tried again: a script that hung once will hang again
    try:
        rejected = {tuple(c) for c in json.loads(rejected_file.read_text())}
    except (OSError, ValueError):
        rejected = set()
    reports = []
    for cand in mine(project, min_count):
        if tuple(cand.commands) in known or tuple(cand.commands) in rejected:
            continue
        m = write_script(project, cand)
        ok, why = validate(project, m) if do_validate else (True, "not validated")
        if not ok:
            for ext in ("sh", "json"):
                (sdir / f"{m['name']}.{ext}").unlink(missing_ok=True)
            rejected.add(tuple(cand.commands))
            rejected_file.write_text(json.dumps(sorted(map(list, rejected))))
        reports.append({"name": m["name"], "commands": cand.commands, "seen": cand.count,
                        "registered": ok, "note": why})
    return reports
