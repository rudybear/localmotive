"""Where a build's time went. Joins the runner's journal (work.jsonl), the agent trace (trace.jsonl)
and the gateway's decision log, and names the waste it can see. Read-only."""
from __future__ import annotations

import collections
import json
import sqlite3
import statistics
import time
from pathlib import Path

DB = Path.home() / ".local/share/localmotive/decisions.sqlite"
_PLANNING = ("expectations", "feasibility", "stages", "spec", "tests", "plan")


def _kind(tool: str, args: dict) -> str:
    if tool != "bash":
        return "run_check (test suite)" if tool == "run_check" else tool
    cmd = str(args.get("command", ""))
    return "pytest" if "pytest" in cmd else "build" if ("cmake" in cmd or "build.sh" in cmd) else "shell"


def _lines(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def report(root: Path, prefix: str = "", db: Path = DB) -> str:
    lm = root / ".localmotive"
    every = [w for w in _lines(lm / "work.jsonl") if "seconds" in w]
    work = [w for w in every if w.get("task", "").startswith(prefix)]
    if not work:
        return "no finished tasks" + (f" starting with {prefix!r}" if prefix else "")
    ends = sorted(w["ts"] for w in every)
    first = min(w["ts"] for w in work)
    start = min([w["ts"] - w["seconds"] for w in work] + [e for e in ends if e < first][-1:])
    trace = [t for t in _lines(lm / "trace.jsonl") if t.get("ts", 0) / 1000 >= start - 1]
    dec = []
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        dec = con.execute("select ts,target,chosen,actual_s,prompt_tokens,completion_tokens from decisions "
                          "where ts>=? and actual_s is not null order by ts", (start - 1,)).fetchall()
    hm = lambda t: time.strftime("%H:%M", time.localtime(t))  # noqa: E731
    rows, notes, prev_end = [], [], start
    tot = collections.Counter()
    for w in work:
        b = w["ts"]
        # a task interrupted and resumed journals only its last run: count from the end of the task before
        # A task interrupted and resumed journals only its last run: it began when the task before it
        # (any task, not only the listed ones) ended, unless that is more than a day back.
        before = max((e for e in ends if e < b), default=None)
        a = b - w["seconds"]
        if before is not None and before < a and a - before < 86_400:
            a = before
        prev_end = b
        d = [r for r in dec if a <= r[0] + r[3] and r[0] < b]
        llm = sum(r[3] for r in d)
        ctx = sorted(r[4] for r in d if r[4])
        out = sum(r[5] or 0 for r in d)
        ev = [t for t in trace if a <= t["ts"] / 1000 <= b + 1]
        tools = collections.Counter()
        sessions: dict = collections.OrderedDict()
        for t in ev:
            s = sessions.setdefault(t.get("session"), {"edits": 0, "src": 0, "maxctx": 0})
            if t["type"] == "llm":
                s["maxctx"] = max(s["maxctx"], t.get("input", 0))
            elif t["type"] == "tool":
                tools[_kind(t["tool"], t.get("args") or {})] += (t.get("ms") or 0) / 1000
                if t["tool"] in ("edit", "write"):
                    s["edits"] += 1
                    path = str((t.get("args") or {}).get("path", ""))
                    s["src"] += "/src/" in "/" + path or path.startswith("src/")
        tool_s = sum(tools.values())
        wall = b - a
        runner = max(wall - llm - tool_s, 0)
        suite = tools["run_check (test suite)"] + tools["pytest"]
        tot.update(wall=wall, llm=llm, tools=tool_s, runner=runner, suite=suite, out=out, prompt=sum(ctx), calls=len(d))
        rows.append(f"{w['task'][:30]:30s} {hm(a)} {wall:6.0f}s  model {llm:5.0f}s  tools {tool_s:5.0f}s  other {runner:5.0f}s"
                    f"  | {len(sessions)} sess, {len(d)} calls, ctx med {statistics.median(ctx) if ctx else 0:,.0f} max {ctx[-1] if ctx else 0:,}"
                    f", out {out:,} ({out / llm if llm else 0:.0f} tok/s)")
        name = w["task"]
        idle = sum(1 for s in sessions.values() if not s["edits"])
        if any(k in name for k in _PLANNING) and "-s" not in name.replace("-spec-s", "").replace("-tests-s", "") \
                and sum(s["src"] for s in sessions.values()):
            notes.append(f"{name}: a planning task edited source files ({sum(s['src'] for s in sessions.values())} edits); "
                         "that work is then audited and tested under another task's name")
        if len(sessions) >= 4:
            notes.append(f"{name}: {len(sessions)} sessions, {idle} of them changed no file; "
                         f"{suite:.0f}s of test runs inside sessions and {runner:.0f}s in the runner "
                         f"(its own check, audit, probes) against {llm:.0f}s of model time")
        full = sum(1 for s in sessions.values() if s["maxctx"] > 95_000)
        if full >= 2:
            notes.append(f"{name}: {full} sessions ran into the context limit and handed off")
    slow = collections.defaultdict(list)
    for r in dec:
        if r[0] <= prev_end and r[1] not in ("coder",):
            slow[(r[1], r[2])].append(r[3])
    for (role, host), v in slow.items():
        if sum(v) > 120:
            notes.append(f"role {role} on {host}: {len(v)} calls, {sum(v):.0f}s, slowest {max(v):.0f}s")
    w = tot["wall"] or 1
    head = (f"{prefix or 'all'}: {tot['wall'] / 60:.0f} min wall | model {tot['llm'] / w:.0%} | tools in sessions "
            f"{tot['tools'] / w:.0%} (test runs {tot['suite'] / w:.0%}) | other (runner's checks, probes, waiting between runs) {tot['runner'] / w:.0%} | "
            f"{tot['calls']} calls, {tot['prompt']:,} prompt and {tot['out']:,} output tokens, "
            f"{tot['out'] / tot['llm'] if tot['llm'] else 0:.0f} output tok/s while the model works")
    return "\n".join([head, ""] + rows + ["", "Worth a look:"] + ["- " + n for n in notes or ["nothing stands out"]])
