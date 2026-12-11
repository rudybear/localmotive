"""Hostile checks of a finished program. The acceptance tests and the code come from the same plan, so
what the plan did not think of is in neither. Here sessions that are told to break the program work
from the owner's goal alone: each hands in commands the program fails. A command counts only when two
reviewers, reading the goal, agree that the program is wrong and not the command; those become probes
(which every later build must pass) and the text of a change request."""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import time
import tomllib
from pathlib import Path

from . import work
from .work import _run_check, run_plan

# Two briefs, so that two hunters do not hand in the same thing. Both are fresh sessions of the coder
# model by default: on the first real run the fleet's other model worked 37 minutes on the same brief
# and handed in nothing, the coder 4 minutes and five defects. The other models are the judges.
FOCUS = {
    "forms": ("what the program accepts. Take every kind of input, command, option and syntax the goal names and "
              "use them together, two and three at a time (a program that does A and does B often refuses A with "
              "B). Use the negated and alternate forms a user of such a program takes for granted once the plain "
              "form is there (NOT, ranges, lists, aliases, short names, other letter case, extra whitespace, "
              "quoting). Use boundary values: empty, one item, zero, negative, very long, non-ASCII."),
    "state": ("what the program keeps and how it fails. Whatever the goal promises about stored data, order, time, "
              "limits or recovery must hold after every sequence of operations: repeat them, interleave them, let "
              "time pass, stop the program (also with kill -9, at any moment) and start it again, then ask whether "
              "everything promised still holds - including promises about time, such as things that must have "
              "ended while the program was not running. Give it wrong, cut-off and oversized input and compare "
              "how it reports that with what the goal says. If the program keeps no state, go after its output "
              "instead: exact format, order, rounding, exit codes, what goes to which stream."),
}

_HUNT = """The program in this directory is finished: its acceptance tests pass. `GOAL.md` is what its owner
asked for. Your work is to find where the program does not do what the goal says. You are not here to
repair anything, and passing tests prove nothing to you.

Your ground: {focus}

How to work:
- Read GOAL.md, build the program the way the project does, and use it. Try things; read the source
  only to find where it is likely to be weak.
- Before anything else create `{out}` with the one line `tried = ""`. The moment you can reproduce a
  defect, add its entry to the file and go on; do not collect findings for the end. A session that
  runs out of room with nothing in the file has found nothing. An entry looks like this:

  [[challenge]]
  id = "short-name"
  claim = "what the goal promises here, in its own words, and what the program does instead"
  run = '''a shell command that exits 0 only when the program behaves as the goal says'''

- `run` is executed with bash in the project directory. It must build the program first if it needs
  building, start and stop whatever it starts, use a port and a temporary directory of its own
  (mktemp -d), clean up, and finish within 60 seconds. It may use files under `samples/` and
  write its own input files into its temporary directory.
- The value `run` compares against must not come from the program. Compute it in the command from
  the same input with python3, awk or sort, or write it as a constant that follows from the goal's
  words. On a mismatch the command prints both: `echo "got: $got"; echo "want: $want"`.
- Compare only what the claim is about. A command about a wrong number must not also fail over the
  letter case of a header or the wording of a message that the goal leaves open: cut those away
  before comparing.
- Read large source files in parts, with grep; do not read a whole file of thousands of lines.
- Hand in only what fails now, at most 8 entries, the most serious first. No entry for a feature
  the goal does not ask for and that is not a plain combination or form of what it asks for. No
  entry that depends on timing so tight that it sometimes passes.
- At the end set `tried = "..."` to 300 characters or more on what you tried; it is required when
  the file has no entry.
{others}- Change no file of the project. `{out}` is the only file you write; keep scratch files in /tmp.
"""

_JUDGE = """A program was built from its owner's goal. A tester handed in a command that the program
fails, as proof of a defect. Decide who is wrong. Answer verdict=program when the goal asks for the
behaviour the command checks, or a person who asked for that goal would plainly expect it (a plain
combination, negation or alternate form of features the goal names; a promise that must still hold
after a restart). Answer verdict=command when the command itself is faulty: the expected value is
miscalculated, it tests something other than it claims, it can fail for reasons of timing or setup,
or its output shows that it did not run as intended. Answer verdict=beyond when the command needs
a feature the goal does not ask for. When you cannot tell from what you are given, answer command:
a defect is recorded only when it is certain."""

_SCHEMA = {"type": "object", "required": ["why", "verdict"], "properties": {
    "why": {"type": "string"}, "verdict": {"type": "string", "enum": ["program", "command", "beyond"]}}}


def _hunt_file(focus: str) -> str:
    return f".localmotive/hunt-{focus}.toml"


def load_hunt(path: Path) -> tuple[list[dict], str]:
    """The entries of a hunter's file and its `tried` note. Raises ValueError with what is wrong."""
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{path.name} cannot be read as TOML: {e}") from e
    return list(data.get("challenge", [])), str(data.get("tried", ""))


def verify_hunt(project: Path, file: str, timeout_s: float = 90) -> list[str]:
    """Mechanical check of a hunter's file: well formed, and every command fails on the program as it is."""
    try:
        items, tried = load_hunt(project / file)
    except ValueError as e:
        return [str(e)]
    if not items:
        return [] if len(tried) >= 300 else [f"{file} has no [[challenge]] entry; then it needs `tried = \"...\"` "
                                             "of 300 characters or more saying what was tried"]
    bad, seen = [], set()
    if len(items) > 8:
        bad.append(f"{file} has {len(items)} entries; keep the 8 most serious")
    for c in items[:8]:
        cid = str(c.get("id", ""))
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,40}", cid) or cid in seen:
            bad.append(f"entry id `{cid}` must be unique, lower case letters, digits and dashes")
            continue
        seen.add(cid)
        if len(str(c.get("claim", ""))) < 40 or not str(c.get("run", "")).strip():
            bad.append(f"{cid}: needs a `claim` of a sentence or more and a `run` command")
            continue
        if "want" not in c["run"] or "got" not in c["run"]:
            bad.append(f"{cid}: on a mismatch `run` must print `got: ...` and `want: ...`")
            continue
        ok, out = _run_check(c["run"], project, timeout_s)
        if ok:
            bad.append(f"{cid}: the command passes on the program as it is, so it shows no defect; "
                       "sharpen it or remove the entry")
        elif "check killed" in out:
            bad.append(f"{cid}: the command did not finish in {timeout_s:.0f}s")
        elif re.search(r"syntax error|command not found|No such file or directory", out):
            bad.append(f"{cid}: the command itself breaks ({out.strip().splitlines()[-1][:160]}); it must fail "
                       "because of the program, not because of the command")
    return bad


def write_hunt(project: Path, focus: str, model: str) -> Path:
    out = _hunt_file(focus)
    (project / out).unlink(missing_ok=True)
    done = [_hunt_file(f) for f in FOCUS if f != focus and (project / _hunt_file(f)).exists()]
    others = "".join(f"- `{d}` holds what another tester has handed in already. Do not hand in the same "
                     "defects again; find others.\n" for d in done)
    tag = f"hunt-{focus}-{time.strftime('%m%d%H%M')}"
    plan = ('[project]\ndir = ".."\nmodel = "%s"\ncontext = ["GOAL.md"]\nattempts = 2\ntimeout_s = 1500\n'
            'check_timeout_s = 900\nmemory_max = "16G"\nrecover = false\nextra_rounds = 0\n\n'
            '[[task]]\nid = "%s"\nfree_tests = true\nonly = ["%s"]\n'
            'check = "localmotive verify challenges --dir . --file %s"\nprompt = %s\n') % (
                model, tag, out, out, json.dumps(_HUNT.format(focus=FOCUS[focus], out=out, others=others), ensure_ascii=False))
    path = project / ".localmotive" / f"hunt-{focus}-plan.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(plan)
    return path


def _judges() -> list[str]:
    roles = [r.strip() for r in os.environ.get("LOCALMOTIVE_REVIEWERS", "review").split(",") if r.strip()]
    return list(dict.fromkeys(roles + ["coder"]))


def judge(goal: str, item: dict, output: str, log=print, since: str = "") -> tuple[bool, str]:
    """Two reviewers must both find the program at fault. A reviewer that does not answer is replaced
    by the next; with fewer than two answers nothing is confirmed."""
    text = (f"# The owner's goal\n\n{goal[:24000]}\n\n# The tester's claim\n\n{item['claim']}\n\n# The command "
            f"(exit 0 = the program is right)\n\n{item['run']}\n\n# What it printed when it failed\n\n{output[-2500:]}{since}")
    def ask(role: str):
        reply = work.ask_model(role, _JUDGE, text, schema=_SCHEMA, max_tokens=2000, fallback=False)
        try:
            ans = json.loads(reply)
            return role, ans["verdict"], str(ans.get("why", ""))
        except (ValueError, KeyError, TypeError):
            return None

    # The first two reviewers are asked at once (they are different machines); a reviewer that does
    # not answer is replaced by the next, one at a time.
    roles = _judges()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        votes = [v for v in pool.map(ask, roles[:2]) if v]
    for role in roles[2:]:
        if len(votes) >= 2 or any(v[1] != "program" for v in votes):
            break
        got = ask(role)
        if got:
            votes.append(got)
    for role, verdict, why in votes:
        log(f"[challenge {item['id']}] {role}: {verdict} - {why[:200]}")
    if len(votes) < 2:
        return False, votes[0][2] if votes else "no reviewer answered"
    return all(v == "program" for _, v, _ in votes), votes[-1][2]


def _probe_text(item: dict) -> str:
    claim = " ".join(item["claim"].split())
    run = item["run"].strip()
    run = json.dumps(run, ensure_ascii=False) if "'''" in run else f"'''{run}'''"
    return (f"\n# Found by `localmotive challenge` and confirmed by two reviewers: {claim}\n"
            f"[[probe]]\nid = \"found-{item['id']}\"\nrun = {run}\n")


def challenge(project: Path, hunters: list[tuple[str, str]] | None = None, log=print,
              pi_bin: str | None = None) -> list[dict]:
    """Run the hunters, judge what they hand in, record what is confirmed. Returns the confirmed entries.
    `hunters`: (focus, model) pairs."""
    hunters = hunters or [("forms", os.environ.get("LOCALMOTIVE_HUNTER", "localmotive/coder")),
                          ("state", "localmotive/coder")]
    goal = (project / "GOAL.md").read_text(errors="replace") if (project / "GOAL.md").exists() else ""
    if not goal.strip():
        log("[challenge] no GOAL.md in this project: nothing to hold the program against")
        return []
    handed: list[dict] = []
    for focus, _ in hunters:                    # an earlier run's files are not this run's findings
        (project / _hunt_file(focus)).unlink(missing_ok=True)
    for focus, model in hunters:
        for who in dict.fromkeys((model, "localmotive/coder")):     # the other model is off: the coder hunts
            try:
                code = run_plan(write_hunt(project, focus, who), pi_bin=pi_bin, log=log)
            except SystemExit as stop:
                code = int(stop.code) if isinstance(stop.code, int) else 1
            if code == 0:
                break
            log(f"[challenge] the `{focus}` hunt by {who} gave no usable file")
        # A hunter that ran out of room before its file passed the check may still have written findings.
        # Each is run twice and judged below, so whatever is well formed is taken.
        try:
            items, _ = load_hunt(project / _hunt_file(focus))
        except ValueError:
            items = []
        items = [c for c in items if isinstance(c, dict) and re.fullmatch(r"[a-z0-9][a-z0-9-]{2,40}", str(c.get("id", "")))
                 and len(str(c.get("claim", ""))) >= 40 and str(c.get("run", "")).strip()]
        log(f"[challenge] `{focus}` ({who}): {len(items)} failing command(s) handed in")
        known = {h["id"].split("-", 1)[1] for h in handed} | {" ".join(h["run"].split()) for h in handed}
        handed += [dict(c, id=f"{focus}-{c['id']}") for c in items[:8]
                   if c["id"] not in known and " ".join(c["run"].split()) not in known]
    have = (project / "probes.toml").read_text() if (project / "probes.toml").exists() else ""
    found = []
    for item in handed:
        if f'id = "found-{item["id"]}"' in have:
            continue
        # Twice: a command that fails only sometimes is about timing, not about the program.
        runs = [_run_check(item["run"], project, 120) for _ in range(2)]
        if any(ok for ok, _ in runs):
            log(f"[challenge {item['id']}] passes on a second run; dropped")
            continue
        sure, why = judge(goal, item, runs[-1][1], log)
        if sure:
            out = runs[-1][1]
            at = out.rfind("got:")                      # what the command reports, not the noise before it
            found.append(dict(item, why=why, output=(out[at:] if at >= 0 else out[-600:])[:600]))
    request = project / ".localmotive" / "challenge-request.txt"
    if not found:
        request.unlink(missing_ok=True)
        log(f"[challenge] {len(handed)} handed in, none confirmed")
        return []
    head = "" if have else "# The owner's checks. Sessions do not write or edit this file; the runner restores it before use.\n"
    (project / "probes.toml").write_text(head + have.rstrip("\n") + "\n" + "".join(_probe_text(c) for c in found))
    request.write_text(
        "The finished program was tried out against what was asked for, and it does the following wrong. Each "
        "point was reproduced with a command and confirmed by two reviewers. Repair each of them in the program, "
        "with tests on the program's real behaviour. Where one point is an instance of a wider gap (a form that "
        "is refused in one place is usually refused in others), close the gap, not only the instance.\n\n"
        + "\n".join(f"- {' '.join(c['claim'].split())}\n  Shown by: {c['output'].strip()[:400]}" for c in found) + "\n")
    log(f"[challenge] {len(found)} of {len(handed)} confirmed; added to probes.toml as found-*; "
        f"change request in {request}")
    return found


def _blocks(text: str) -> dict[str, tuple[int, int, str]]:
    """The found-* probes of a probes.toml: id -> (first line, line after the last, claim)."""
    lines = text.split("\n")
    heads = [i for i, ln in enumerate(lines) if ln.strip() == "[[probe]]"]
    starts = [i - 1 if i and lines[i - 1].startswith("# Found by") else i for i in heads]
    out = {}
    for n, i in enumerate(heads):
        end = starts[n + 1] if n + 1 < len(heads) else len(lines)
        m = re.search(r'^id = "(found-[^"]+)"', "\n".join(lines[i:end]), re.M)
        if m:
            claim = lines[starts[n]].split("reviewers:", 1)[-1].strip() if starts[n] != i else ""
            out[m.group(1)] = (starts[n], end, claim)
    return out


def recheck(project: Path, failed: list[dict], log=print) -> set[str]:
    """After a repair, found-* probes that still fail are judged again, now with the other confirmed
    defects beside them. Two findings can ask for opposite things in a detail neither is about (one
    command compared a header in the letter case the other finding had declared wrong); such a probe
    could never pass. A probe the reviewers no longer hold against the program is moved out of
    probes.toml into .localmotive/probes-dropped.toml. Returns the ids dropped."""
    f = project / "probes.toml"
    goal = (project / "GOAL.md").read_text(errors="replace") if (project / "GOAL.md").exists() else ""
    if not f.exists() or not goal.strip():
        return set()
    text = f.read_text()
    blocks, runs = _blocks(text), {p["id"]: p.get("run", "") for p in work.load_probes(project)}
    gone: set[str] = set()
    for r in failed:
        pid = r["id"]
        if pid not in blocks or not blocks[pid][2] or not runs.get(pid):
            continue
        others = "\n".join(f"- {c}" for i, (_, _, c) in blocks.items() if i != pid and c)
        since = ("\n\n# Since then\n\nThe program was repaired for this and for the other confirmed defects below, "
                 "and the command still fails with the output above. Answer verdict=program only when the "
                 "program still does not do what this claim is about. When the command now fails over "
                 "something else - a detail its claim is not about, or one that another confirmed defect "
                 "required the program to change - the command is at fault.\n\n" + others)
        sure, why = judge(goal, {"id": pid, "claim": blocks[pid][2], "run": runs[pid]}, r["why"], log, since)
        if not sure:
            gone.add(pid)
            log(f"[challenge] `{pid}` still fails after the repair and the reviewers no longer hold it against "
                f"the program ({why[:200]}); moved to .localmotive/probes-dropped.toml")
    if gone:
        lines, keep, dropped = text.split("\n"), [], []
        cut = sorted((blocks[i][0], blocks[i][1]) for i in gone)
        for n, ln in enumerate(lines):
            (dropped if any(a <= n < b for a, b in cut) else keep).append(ln)
        f.write_text("\n".join(keep).rstrip("\n") + "\n")
        with (project / ".localmotive" / "probes-dropped.toml").open("a") as out:
            out.write("\n".join(dropped).rstrip("\n") + "\n\n")
    return gone
