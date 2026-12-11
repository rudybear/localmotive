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
    check_timeout_s = 300
    map = false                    # true: give every session a generated outline of the project
    memory_max = "8G"              # agent and checks run in a memory-limited systemd scope
    rules = "extra standing instructions"
    racers = ["localmotive/alt1"]  # other models that attempt each task at the same time on a copy;
                                   # the first passing check wins (default: $LOCALMOTIVE_RACERS)

    [[task]]
    id = "lexer"
    prompt = "Implement ..."
    check = "uv run pytest -q tests/test_lexer.py"
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .codemap import build_map
from .proc import run as _run
from .scripts import compile_project

_RULES = """Rules for this task:
- Work only inside the current directory. Read the files you need before changing them.
- Do exactly this task; do not start later tasks or rewrite unrelated files.
- Work in small steps: write a little, run it, fix it, then go on. When something fails, read the
  error and the code it points to before changing anything, and change one thing at a time.
- Do not change, delete or skip existing tests to make them pass. Fix the code.
- If a test is itself wrong, so that no correct program could pass it (it compares something that
  must differ, expects a miscalculated value, contradicts the task), do not work around it and do not
  spend the session on it: write `.localmotive/test-fault.md` naming the test, the line and the exact
  reason, leave your correct work in the files, and stop. Reviewers decide at once whether the test is repaired.
- What the program prints and reports must be what it really does. Never output a value the
  code does not compute or describe a structure the code does not use; a test that passes on such
  a value is a failure, and a reviewer compares your changes with the task after the check passes.
- Keep each file you write under about 250 lines per write: create a long file with its first part,
  then add the rest with further edits. One very long reply can be cut off and lose the work.
- Build and run early and often: after reading what you need, make the smallest change that
  compiles or runs, check it, and grow from there. Never write more than about 150 new lines
  without building or running them. Ending a session with code that does not build is the worst outcome.
- When unsure how an API or library is meant to be used, look it up rather than guess: read its
  headers or source in the project, or fetch its documentation or a public example with `curl`.
- `.localmotive/notes.md` is the project's shared memory across sessions. When you establish a fact
  that cost effort and a later session will need (a verified API usage, a build quirk, a decision),
  append one or two lines to it. Do not use it for progress reports.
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
    critique: dict | None = None      # {files: [...], ask: "..."}: a second model reads them first
    free_tests: bool = False          # this task may change tests (planning and test repair)
    context: list | None = None       # files attached to this task instead of the project's list
    only: list | None = None          # the only paths this task may change (git pathspecs); others are put back
    audit: bool = False               # audit this task although it may change tests (test repair tasks)
    parallel: bool = False            # independent of its neighbours with this mark: they are built side by side


def _ext_path() -> str:
    env = os.environ.get("LOCALMOTIVE_PI_EXT")
    if env:
        return env
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pi" / "index.ts").exists():
            return str(parent / "pi" / "index.ts")
    raise FileNotFoundError("pi extension not found; set LOCALMOTIVE_PI_EXT to pi/index.ts")


def _env(display: str | None = None) -> dict:
    """Sessions and checks can call `localmotive` (for example `localmotive verify plan`). `display`:
    the X display this command draws on, when it is not the runner's own (a racing lane)."""
    env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
    if display:
        env["DISPLAY"] = display
        tmp = Path("/tmp") / f"localmotive-lane{display.strip(':')}"      # and temporary files of its own
        tmp.mkdir(exist_ok=True)
        env["TMPDIR"] = str(tmp)
    return env


def _run_check(cmd: str, cwd: Path, timeout_s: float = 900, mem: str | None = None,
               display: str | None = None) -> tuple[bool, str]:
    code, out, err = _run(["bash", "-c", cmd], cwd, timeout_s, mem, env=_env(display))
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


_PRUNE = """Below are the notes that work sessions on one software project left for the sessions after
them. They have grown too long to hand to a session. Rewrite them as the notes a new session needs,
in at most 1200 words, as Markdown bullets under a few headings.

Keep: how to build, run and test; pitfalls and what fixes them; decisions and their reasons; limits
of the machine or the tools; measured numbers that later work depends on. Keep commands, file names,
identifiers and numbers exactly as written. Where a later note corrects an earlier one, keep only the
correction.

Leave out: the story of how each task went, what was done and is now simply in the code, repeated
statements, and anything about a single attempt. Add nothing that is not in the notes. Answer with
the rewritten notes only."""

_PYTEST = r"(?<![\w./-])pytest(?![\w-])"


def _fail_fast(check: str) -> str:
    """A pytest check stops at the first failure and runs the tests that failed last time, then the
    new test files, before the rest: a failing run ends in seconds instead of after the whole suite.
    A passing run still runs everything."""
    word = r"(?<![\w./-])pytest(?![\w-])"
    if not re.search(word, check) or "--ff" in check or "--lf" in check:
        return check
    flags = "pytest --ff --nf" + ("" if re.search(r"\s(-x|--exitfirst|-\w*x\w*)(\s|$)", check) else " -x")
    return re.sub(word, flags, check, count=1)


def load_plan(path: Path) -> tuple[Path, dict, list[Task]]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    proj = data.get("project", {})
    root = (path.parent / proj.get("dir", ".")).resolve()
    tasks = []
    for n, t in enumerate(data.get("task", []), 1):
        if not isinstance(t, dict) or "id" not in t:
            raise ValueError(f"task number {n} has no `id`")
        if not isinstance(t.get("prompt"), str) or not t["prompt"].strip():
            raise ValueError(f"task `{t['id']}` (number {n}) has no `prompt` string; every [[task]] needs "
                             "id, check and prompt, and keys written after a sub-table such as "
                             "[task.critique] belong to that sub-table, not to the task")
        check = t.get("check", proj.get("check"))
        if not check:
            raise ValueError(f"task {t.get('id')}: no check command (set one on the task or the project)")
        check = _fail_fast(check)
        tasks.append(Task(str(t["id"]), t["prompt"].strip(), check, int(t.get("attempts", proj.get("attempts", 3))),
                          float(t.get("timeout_s", proj.get("timeout_s", 1800))), t.get("critique"),
                          bool(t.get("free_tests", False)), t.get("context"), t.get("only"),
                          bool(t.get("audit", False)), bool(t.get("parallel", False))))
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("task ids must be unique")
    return root, proj, tasks


_TEST_EDIT = """A programmer was given a build task and, besides or instead of changing the program, changed
existing acceptance tests. Tests are the contract and may only be changed when a test is itself wrong:
it contradicts the task or specification, expects a miscalculated value, or cannot be passed by any
correct program (for example it calls a helper wrongly). Loosening a tolerance, deleting an assertion,
skipping a test or changing an expected value to what the program happens to produce is not justified
unless the old value was demonstrably wrong. Answer justified=true only if every change in the diff
is of the justified kind, and give the reason in under 80 words."""

_ACCEPTED_BUT = "The task's check passes, but"
_FULL_FAILS = _ACCEPTED_BUT + " the full check"      # an earlier test fails: that test may be the faulty part

_NO_CHANGE = ("The check passes, but no file was changed, and this check already passed before the task "
              "began: it does not measure this task. Build what the task text describes.")


def _fingerprint(root: Path) -> str:
    """A hash of the project's own files, to tell whether a session changed anything."""
    skip = {".git", ".localmotive", "build", ".venv", "target", "__pycache__", "third_party", ".pytest_cache",
            "node_modules"}
    h = hashlib.sha1()
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for name in sorted(files):
            f = Path(dirpath) / name
            if name in ("plan.toml", "out.png", "report.json") or name.endswith(".lock"):
                continue
            try:
                if f.stat().st_size < 4_000_000:
                    h.update(str(f.relative_to(root)).encode() + b"\0" + hashlib.sha1(f.read_bytes()).digest())
            except OSError:
                pass
    return h.hexdigest()


_AUDIT = """You audit one step of a software build. You get the task that was given to a programmer and
the diff of what they changed. The automatic tests for the step pass. Decide whether the changes
really build what the task describes, or whether the tests pass because the program only reports,
hard-codes or stubs what it should compute or do (for example a report field set to a constant
where the task asks for a real data structure, or a function that returns the expected answer).
Leaving out something the task itself assigns to a later step is fine, and so are small omissions.
Where the task asks to measure, run or verify something, the evidence is what the programmer added
to `.localmotive/notes.md` (shown after the diff when there is any); you cannot see commands that
were run, so do not call a run or a measurement missing when the notes record its result.
Answer done=false only when a substantial part of the task is absent or faked, and say in under
150 words exactly what is missing."""


def _spec_stages(spec: str, keep: set[int]) -> str:
    """SPEC.md with only the given stages' subsections and acceptance criteria (general sections stay)."""
    out, on, in_ac = [], True, False
    for line in spec.splitlines():
        h = re.match(r"### S(\d+)\b", line)
        if h:
            on = int(h.group(1)) in keep
        elif line.startswith("## "):
            on, in_ac = True, line.startswith("## Acceptance criteria")
        elif in_ac:
            a = re.match(r"- AC-\d+ \[S(\d+)\]", line)
            if a:
                on = int(a.group(1)) in keep
        if on:
            out.append(line)
    return "\n".join(out) + "\n"


def _stage_extract(cwd: Path, task_id: str) -> str:
    """For a large SPEC.md with per-stage subsections (`### S9 — ...`) and a task of one stage: a file
    with the general sections plus that stage's and the previous stage's subsections and criteria."""
    spec = (cwd / "SPEC.md").read_text(errors="replace")
    m = re.search(r"(?:^|-)s(\d+)(?:-|$)", task_id)
    if len(spec) < 40_000 or not m or not re.search(r"^### S\d+\b", spec, re.M):
        return "SPEC.md"
    k = int(m.group(1))
    keep, out, on = {k - 1, k}, [], True
    in_ac = False
    for line in spec.splitlines():
        h = re.match(r"### S(\d+)\b", line)
        if h:
            on = int(h.group(1)) in keep
        elif line.startswith("## "):
            on, in_ac = True, line.startswith("## Acceptance criteria")
        elif in_ac:
            a = re.match(r"- AC-\d+ \[S(\d+)\]", line)
            if a:
                on = int(a.group(1)) in keep
        if on:
            out.append(line)
    if not re.search(rf"^### S{k}\b", spec, re.M):
        return "SPEC.md"
    path = cwd / ".localmotive" / "spec-stage.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"<!-- Extract of SPEC.md for build stage S{k}: the general sections, the subsections and "
                    f"acceptance criteria of S{k - 1} and S{k}. Other stages are in SPEC.md; read them there "
                    "(grep `### S`) only when you need them. -->\n" + "\n".join(out) + "\n")
    return ".localmotive/spec-stage.md"


# --- probes: the owner's own checks, which the coding models neither write nor edit -----------------
_JUDGE = """You are shown a picture produced by a program, and a description by the program's owner of what
the picture must show. Look at the picture itself and decide whether it matches. Say first, in one or two
plain sentences, what you actually see; then answer. Answer matches=false when something the owner
describes is absent, or when something the owner rules out is there. Do not be generous: an empty,
nearly uniform, wrongly oriented or garbled picture does not match."""


def load_probes(root: Path) -> list[dict]:
    f = root / "probes.toml"
    return tomllib.loads(f.read_text()).get("probe", []) if f.exists() else []


def _vision_roles() -> list[str]:
    return [r.strip() for r in os.environ.get("LOCALMOTIVE_VISION", "coder,alt1").split(",") if r.strip()]


def _png(image: Path, side: int) -> bytes:
    data = image.read_bytes()
    try:                                              # a smaller picture is read faster and as well
        from PIL import Image
        import io
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        data = buf.getvalue()
    except Exception:
        pass
    return data


def _look(role: str, image: Path, expect: str, side: int = 768) -> tuple[bool, str] | None:
    """One vision model's judgement of the picture, or None when it gave no usable answer."""
    import base64
    content = [{"type": "text", "text": "The owner's description of what this picture must show:\n" + expect},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                                   + base64.b64encode(_png(image, side)).decode()}}]
    schema = {"type": "object", "required": ["sees", "matches"],
              "properties": {"sees": {"type": "string"}, "matches": {"type": "boolean"}}}
    try:
        v = json.loads(ask_model(role, _JUDGE, content, schema, 800, fallback=False,
                                 timeout_s=min(_ask_timeout(), 300)))
        return v["matches"] is True, str(v.get("sees", ""))[:500]
    except (ValueError, KeyError, TypeError):
        return None


def _judge_image(image: Path, expect: str, strict: bool = False) -> tuple[bool | None, str]:
    """Vision models compare the picture with the owner's description. None: nobody could look.

    One judge alone has been wrong in both directions, so neither answer is taken from one model when
    a second can look. Ordinary use (a probe that passed before, re-run after a task): the first
    judge's "matches" stands; its "does not match" stands only when a second judge agrees. `strict`
    (the final probes, where a pass is recorded): "matches" also needs the second judge. When two
    judges disagree, the first looks again at the picture in full size and that settles it."""
    roles = _vision_roles()
    first = next(((r, v) for r in roles for v in [_look(r, image, expect)] if v is not None), None)
    if first is None:
        return None, "no vision model answered"
    role, (good, sees) = first
    if good and not strict:
        return True, sees
    second = next((v for r in roles if r != role for v in [_look(r, image, expect)] if v is not None), None)
    if second is None:                                # nobody else can look: one opinion is all there is
        return good, sees + " (one judge; no second vision model answered)"
    if second[0] == good:
        return good, sees
    again = _look(role, image, expect, side=1536)
    settled = again[0] if again is not None else False
    return settled, (f"two judges disagreed. One sees: {sees} The other sees: {second[1]} "
                     f"A second look at the full-size picture says it {'matches' if settled else 'does not match'}"
                     + (f": {again[1]}" if again is not None else "."))


def run_probes(root: Path, only: set[str] | None = None, timeout_s: float = 600, strict: bool = False) -> list[dict]:
    """Run the owner's probes. Each result: id, ok (None when it could not be judged), why."""
    out_dir = root / ".localmotive" / "out" / "probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for p in load_probes(root):
        if only is not None and p["id"] not in only:
            continue
        for f in out_dir.glob(p["id"] + ".*"):
            f.unlink()
        fill = lambda t: t.replace("{out}", str(out_dir)).replace("{id}", p["id"])  # noqa: E731
        if p.get("window"):
            # A screen probe: the runner starts the program and looks at its window on the display.
            from .screen import capture_window
            shot = out_dir / (p["id"] + ".png")
            if p.get("run"):
                ok, text = _run_check(fill(p["run"]), root, float(p.get("timeout_s", timeout_s)))
                if not ok:
                    results.append({"id": p["id"], "ok": False, "why": "the command failed:\n" + text[-800:]})
                    continue
            why = capture_window(fill(p["start"]), p["window"], shot, root, float(p.get("settle_s", 6)),
                                 p.get("drag"), int(p.get("button", 1)))
            if why:
                results.append({"id": p["id"], "ok": None if why.startswith("no display") else False, "why": why})
                continue
            good, sees = _judge_image(shot, "This is a capture of the screen area of the program's window. "
                                      + p["expect"], strict)
            results.append({"id": p["id"], "ok": good, "why": "" if good else (
                f"the program's window on the screen must show: {p['expect'].strip()}\nA reviewer who looked "
                f"at a capture of the screen sees: {sees}\n(The capture is of the display itself, not of "
                "the program's own buffer or saved file.)")})
            continue
        cmd = fill(p["run"])
        ok, text = _run_check(cmd, root, float(p.get("timeout_s", timeout_s)))
        res: dict = {"id": p["id"], "ok": ok, "why": "" if ok else "the command failed:\n" + text[-800:]}
        if ok and p.get("image"):
            img = Path(p["image"].replace("{out}", str(out_dir)).replace("{id}", p["id"]))
            img = img if img.is_absolute() else root / img
            if not img.exists():
                res.update(ok=False, why=f"the command did not write {p['image']}")
            else:
                good, sees = _judge_image(img, p["expect"], strict)
                res.update(ok=good, why=("" if good else f"the picture must show: {p['expect'].strip()}\n"
                                         f"A reviewer who looked at it sees: {sees}"))
        results.append(res)
    _keep_failed(out_dir, results)
    return results


def _keep_failed(out_dir: Path, results: list[dict]) -> None:
    """Keep the picture a probe failed on: the next run of the probe overwrites it, and without it
    nobody can tell a wrong picture from a wrong judgement."""
    import shutil
    keep = out_dir / "failed"
    for r in results:
        shot = out_dir / (r["id"] + ".png")
        if r["ok"] is False and shot.exists():
            keep.mkdir(exist_ok=True)
            stamp = time.strftime("%m%d-%H%M%S")
            shutil.copy(shot, keep / f"{r['id']}-{stamp}.png")
            (keep / f"{r['id']}-{stamp}.txt").write_text(r["why"])


def _ask_timeout() -> float:
    """How long one question to a reviewer or judge may take. A reviewer that has not answered by then
    counts as not having answered: the run goes on with the others instead of waiting half an hour."""
    try:
        return float(os.environ.get("LOCALMOTIVE_ASK_TIMEOUT", "600"))
    except ValueError:
        return 600.0


def ask_model(role: str, system: str, text: str | list, schema: dict | None = None, max_tokens: int = 3000,
              fallback: bool = True, timeout_s: float | None = None) -> str:
    """One question to a role through the gateway. Returns the reply text ('' if nobody can answer)."""
    wait = timeout_s or _ask_timeout()
    url = os.environ.get("LOCALMOTIVE_URL", "http://127.0.0.1:8200").rstrip("/")
    body: dict = {"model": role, "max_tokens": max_tokens,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LOCALMOTIVE_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LOCALMOTIVE_API_KEY"]
    for target in dict.fromkeys((role, "coder") if fallback else (role,)):   # no reviewer: the coder reviews itself
        body["model"] = target
        for room in (max_tokens, max_tokens * 3):     # a thinking model can spend the first budget on thought
            body["max_tokens"] = room
            try:
                req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
                with urllib.request.urlopen(req, timeout=wait) as r:
                    choice = json.load(r)["choices"][0]
            except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError):
                break
            text = choice["message"].get("content") or ""
            if text.strip() or choice.get("finish_reason") != "length":
                return text
    return ""


def _read_files(root: Path, patterns: list[str], budget: int = 110_000, stages: list[int] | None = None) -> str:
    """The files for a reviewer. With `stages`, SPEC.md is cut to those build stages, so that the
    reviewer reads what is under review and not the first pages of a long document. The budget is
    given to small files first: one large file must not leave the reviewer without the others."""
    files = [f for pat in patterns for f in sorted(root.glob(pat)) if f.is_file()]
    texts = {}
    for f in files:
        t = f.read_text(errors="replace")
        if stages and f.name == "SPEC.md":
            t = (f"<!-- Extract: the general sections and build stages {', '.join(f'S{k}' for k in stages)} "
                 "only; the other stages exist and are not shown. -->\n" + _spec_stages(t, set(stages)))
        texts[f] = t
    left, take = budget, {}
    for n, f in enumerate(sorted(texts, key=lambda f: len(texts[f]))):
        share = left // (len(texts) - n)
        take[f] = texts[f] if len(texts[f]) <= share else texts[f][:share] + "\n... (cut: the file is longer) ..."
        left -= min(len(texts[f]), share)
    return "\n\n".join(f"===== {f.relative_to(root)} =====\n{take[f]}" for f in dict.fromkeys(files))


def _critique(root: Path, task: Task, log) -> str:
    """Notes from every reviewing role, asked at the same time (they run on different machines)."""
    c = task.critique or {}
    text = _read_files(root, list(c.get("files", [])), stages=c.get("stages"))
    if not text:
        return ""
    ask = c.get("ask", "Review these files and list concrete problems, most serious first.")
    roles = c.get("roles") or [x.strip() for x in os.environ.get("LOCALMOTIVE_REVIEWERS", "review").split(",")
                               if x.strip()]
    # Two reviewers read; roles listed after the second stand in for one that does not answer.
    roles, spare = roles[:2], roles[2:]
    lock = threading.Lock()

    def one(role: str) -> str:
        # The reviewers are thinking models: with the default budget both spent it on thought and were
        # asked a second time (measured: 89 s + 141 s for one review). A stand-in is asked as soon as
        # its reviewer fails, beside the other reviewer, not after it.
        while True:
            reply = ask_model(role, ask, text, fallback=False, max_tokens=9000).strip()
            with lock:
                if reply or not spare:
                    return reply
                role = spare.pop(0)
    with concurrent.futures.ThreadPoolExecutor(len(roles)) as pool:
        replies = list(pool.map(one, roles))
    notes = [f"--- reviewer {n} ---\n{r[:int(9000 / len(roles))]}" for n, r in enumerate(replies, 1) if r]
    log(f"[{task.id}] {len(notes)} of {len(roles)} reviewers answered")
    return "\n\n".join(notes)


def _files_in_check(root: Path, check: str) -> list[str]:
    return [w for w in dict.fromkeys(re.findall(r"[\w./-]+\.\w+", check)) if (root / w).is_file()]


_DISPUTE = ("An implementation keeps failing its acceptance check. Decide where the fault "
            "is. Answer 'tests' only if a test contradicts the specification, expects a value "
            "that is miscalculated, cannot pass for any correct implementation, or demands that "
            "something the specification adds in a later stage is absent; name the test "
            "and say exactly what is wrong. Otherwise answer 'code'.")

_VERDICT = {"type": "object", "required": ["fault", "reason"],
            "properties": {"fault": {"type": "string", "enum": ["tests", "code"]}, "reason": {"type": "string"}}}


class _Run:
    """One plan run: sessions, checks, journal."""

    def __init__(self, path: Path, pi_bin: str | None, log):
        self.path, self.log = path, log
        self.root, self.proj, self.tasks = load_plan(path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pi = pi_bin or os.environ.get("LOCALMOTIVE_PI") or shutil.which("pi") or str(Path.home() / ".npm-global/bin/pi")
        self.state = self.root / ".localmotive"
        self.state.mkdir(exist_ok=True)
        self.base_print = ""
        self.journal = self.state / "work.jsonl"
        # $LOCALMOTIVE_MODEL: the same plan built by another model (an evaluation run), not a project setting.
        self.model = os.environ.get("LOCALMOTIVE_MODEL") or self.proj.get("model", "localmotive/coder")
        self.lane_usage = {"lane_prompt_tokens": 0, "lane_output_tokens": 0}    # what racing lanes spent
        self.mem = self.proj.get("memory_max", "8G") or None
        self.check_timeout = float(self.proj.get("check_timeout_s", 300))
        self.last_winner = self.model

    def rows(self) -> list[dict]:
        return [json.loads(x) for x in self.journal.read_text().splitlines()] if self.journal.exists() else []

    display = None

    def ensure_display(self) -> None:
        """The private display must be there before anything is run on it: a check that finds no
        display skips or fails its window tests, and that says nothing about the program."""
        if self.display is None or self.display.poll() is None:
            return
        self.log("the private display was gone; starting another")
        _close_display(None if self.display.poll() is not None else self.display)
        self.display = _own_display(self.proj, self.log)

    def limit(self) -> float:
        """Time limit for a check: the configured one, or more when checks of this project are known
        to take longer (twice the longest passing run so far, plus two minutes)."""
        f = self.state / "check-times.json"
        try:
            longest = max(json.loads(f.read_text()).values(), default=0)
        except (OSError, ValueError):
            longest = 0
        return max(self.check_timeout, 2 * longest + 120)

    def _test_files(self, cmd: str, cwd: Path) -> list[str]:
        named = [w for w in re.findall(r"[\w./*?\[\]-]+\.py", cmd)]
        found = [str(f.relative_to(cwd)) for w in named for f in cwd.glob(w)] if named else [
            str(f.relative_to(cwd)) for f in cwd.rglob("test_*.py")
            if not {".venv", "third_party", ".localmotive", "build"} & set(f.relative_to(cwd).parts)]
        return sorted(set(found))

    def _passed_once(self, cmd: str, cwd: Path, seconds: float) -> None:
        if cwd != self.root:
            return
        f = self.state / "check-times.json"
        try:
            times = json.loads(f.read_text())
        except (OSError, ValueError):
            times = {}
        times[hashlib.sha1(cmd.encode()).hexdigest()[:12]] = round(seconds, 1)
        f.write_text(json.dumps(times))
        if "pytest" in cmd:
            g = self.state / "green.txt"
            known = set(g.read_text().split()) if g.exists() else set()
            g.write_text("\n".join(sorted(known | set(self._test_files(cmd, cwd)))) + "\n")

    def check(self, task: Task, cwd: Path | None = None, cmd: str | None = None,
              display: str | None = None) -> tuple[bool, str]:
        """Run the check. A failing test gets a second look only when its file has passed in an earlier
        check (it guards old behaviour, it is not what this task is building): then the check is run
        twice more and must pass both times. One pass out of two is not a pass."""
        cwd, cmd = cwd or self.root, cmd or task.check
        if not display:
            self.ensure_display()
        began = time.monotonic()
        ok, out = _run_check(cmd, cwd, self.limit(), self.mem, display)
        if ok:
            self._passed_once(cmd, cwd, time.monotonic() - began)
            return ok, out
        if "pytest" not in cmd or "[check killed" in out:
            return ok, out
        names = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M)))
        green = self.state / "green.txt"
        known = set(green.read_text().split()) if green.exists() else set()
        if not names or not all(n.split("::")[0] in known for n in names):
            return ok, out
        for _ in range(2):
            ok2, out2 = _run_check(cmd, cwd, self.limit(), self.mem, display)
            if not ok2:
                return False, out2
        self.log(f"[{task.id}] unreliable test: failed once, then passed twice on the same files: {', '.join(names)}")
        f = self.state / "flaky.txt"
        seen = set(f.read_text().split()) if f.exists() else set()
        with f.open("a") as fh:
            fh.write("".join(n + "\n" for n in names if n not in seen))
        return True, out2

    def _collect(self, check: str) -> set[str]:
        """The test ids a pytest check selects (its file arguments and -k expression included)."""
        part = next((seg for seg in check.split("&&") if re.search(_PYTEST, seg)), "")
        if not part:
            return set()
        # One -q prints the ids; a second (the check's own) would print only counts per file.
        cmd = re.sub(_PYTEST, "pytest --collect-only -q", re.sub(r"\s-q+(?=\s|$)", " ", part), count=1)
        ok, out = _run_check(cmd, self.root, 120, self.mem)
        return {ln.strip() for ln in out.splitlines() if "::" in ln and " " not in ln.strip()}

    def without_pending(self, task: Task, regress: str) -> str:
        """The full check without the tests of tasks that are still to be built: the suite already
        holds them (tests are written before the code), and no work on this task can make them pass."""
        if not re.search(_PYTEST, regress):
            return regress
        done = {r["task"] for r in self.rows() if r.get("ok")}
        after = self.tasks[next((i for i, t in enumerate(self.tasks) if t.id == task.id), len(self.tasks)) + 1:]
        later = [t for t in after if not t.free_tests and t.id not in done and t.check != task.check]
        if not later:
            return regress
        pending = set().union(*(self._collect(t.check) for t in later)) - self._collect(task.check)
        if not pending:
            return regress
        self.log(f"[{task.id}] the full check leaves out {len(pending)} test(s) that later tasks build")
        import shlex
        return re.sub(_PYTEST, "pytest " + " ".join("--deselect " + shlex.quote(t) for t in sorted(pending)),
                      regress, count=1)

    def _changed_since(self, base: str, paths: list[str], filt: str = "") -> list[str]:
        """Files under `paths` that differ from `base`, in the work tree or in commits made since."""
        cmd = ["git", "diff", "--name-only", "-z", *([f"--diff-filter={filt}"] if filt else []), base, "--", *paths]
        out = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True).stdout
        return [n for n in out.split("\0") if n]

    def _untracked(self, paths: list[str]) -> list[str]:
        out = subprocess.run(["git", "ls-files", "-z", "--others", "--exclude-standard", "--", *paths],
                             cwd=self.root, capture_output=True, text=True).stdout
        return [n for n in out.split("\0") if n]

    def _put_back(self, base: str, names: list[str], untracked: list[str], where: str) -> None:
        """Restore files to their state at `base`; what is removed or overwritten is kept under out/."""
        keep = self.state / "out" / where
        for name in names + untracked:
            src = self.root / name
            if src.is_file():
                (keep / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, keep / name)
        for name in names:
            had = subprocess.run(["git", "cat-file", "-e", f"{base}:{name}"], cwd=self.root, capture_output=True).returncode == 0
            if had:
                subprocess.run(["git", "checkout", "-q", base, "--", name], cwd=self.root, capture_output=True)
            else:
                subprocess.run(["git", "rm", "-q", "-f", "--cached", "--", name], cwd=self.root, capture_output=True)
                (self.root / name).unlink(missing_ok=True)
        for name in untracked:
            (self.root / name).unlink(missing_ok=True)

    def confine(self, task: Task) -> None:
        """A task that may only change certain paths: whatever else its sessions changed, staged or
        committed is put back, so that source written by a planning session is not later judged
        under another task's name."""
        if not task.only:
            return
        scope = [".", ":!.localmotive", *[f":!{p}" for p in task.only]]
        base = self.base(task)
        names, new = self._changed_since(base, scope), self._untracked(scope)
        if names or new:
            self._put_back(base, names, new, "stray")
            self.log(f"[{task.id}] put back files this task may not change: {', '.join((names + new)[:12])}")

    def guard_tests(self, task: Task) -> str:
        """A build task that changed or deleted existing tests: two reviewers must both find each change
        justified, otherwise the tests are put back. Returns what to tell the next session, or ''."""
        dirs = [d for d in self.proj.get("tests", ["tests"]) if (self.root / d).exists()]
        base = self.base(task)
        if task.free_tests or not dirs:
            return ""
        names = self._changed_since(base, dirs, "MDR")
        if not names:
            return ""
        diff = subprocess.run(["git", "diff", base, "--", *names], cwd=self.root, capture_output=True,
                              text=True, errors="replace").stdout[:40_000]
        key = hashlib.sha1(diff.encode()).hexdigest()
        cache = getattr(self, "_test_edits", {})
        self._test_edits = cache
        if key not in cache:
            roles = ["review"] + ([self.second_reviewer()] if self.second_reviewer() else [])
            schema = {"type": "object", "required": ["justified", "reason"],
                      "properties": {"justified": {"type": "boolean"}, "reason": {"type": "string"}}}
            votes = []
            for role in roles:
                try:
                    votes.append(json.loads(self._ask(
                        role, _TEST_EDIT, f"## Task\n{task.prompt[:6000]}\n\n## Changes to the tests\n```diff\n{diff}\n```",
                        schema, 1200)))
                except ValueError:
                    votes.append({"justified": False, "reason": "this reviewer did not answer"})
            cache[key] = (len(votes) >= 2 and all(v.get("justified") is True for v in votes),
                          " / ".join(str(v.get("reason", ""))[:300] for v in votes))
        fine, why = cache[key]
        if fine:
            self.log(f"[{task.id}] changed tests ({', '.join(names[:6])}); two reviewers find it justified: {why[:200]}")
            return ""
        self._put_back(base, names, [], "test-edits")
        self.log(f"[{task.id}] changed tests ({', '.join(names[:6])}); not justified, put back: {why[:300]}")
        return ("You changed existing tests (" + ", ".join(names[:8]) + "). Reviewers did not find that justified, "
                "and the tests were put back: " + why[:600] + "\nTests are the contract. Make the program satisfy "
                "them; if a test truly cannot be passed by any correct program, say exactly why in your last message.")

    def prune_notes(self, limit: int = 16_000) -> bool:
        """The notes only grow, and past `limit` a session would get just their recent end - without the
        early facts (how to build, what failed and why), which age least. Between tasks a model rewrites
        them to what a later session needs; everything it leaves out stays in notes-archive.md."""
        f = self.state / "notes.md"
        text = f.read_text(errors="replace") if f.exists() else ""
        if len(text) <= limit:
            return False
        reply = ask_model("coder", _PRUNE, text[-120_000:], max_tokens=6000).strip()
        # A reply that is not a shorter set of notes (empty, cut off, a refusal, a copy) changes nothing.
        if not 1500 <= len(reply) <= limit * 0.75 or not re.search(r"^\s*[-#]", reply, re.M):
            self.log(f"notes not condensed: the rewrite was unusable ({len(reply)} characters)")
            return False
        with (self.state / "notes-archive.md").open("a") as arch:
            arch.write(f"\n<!-- notes as they were on {time.strftime('%Y-%m-%d %H:%M')} -->\n{text}")
        f.write_text("<!-- Condensed by the runner. The full earlier notes are in .localmotive/notes-archive.md: "
                     "grep there. -->\n" + reply + "\n")
        self.log(f"notes condensed from {len(text)} to {len(reply)} characters (the rest is in notes-archive.md)")
        return True

    def notes_since(self, task: Task) -> str:
        """What was appended to the notes since the task began (the notes only grow). Kept as a length
        on disk, not read from git: a project may not track the file."""
        f, mark = self.state / "notes.md", self.state / f"base-{task.id}.notes"
        text = f.read_text(errors="replace") if f.exists() else ""
        try:
            start = int(mark.read_text())
        except (OSError, ValueError):
            return text[-3000:]              # a task begun by an older runner: the recent end
        return text[start:] if start <= len(text) else text[-3000:]

    def base(self, task: Task) -> str:
        """The commit at which work on this task began; kept across restarts, so the audit sees all of
        the task's work, including what its sessions committed themselves."""
        f = self.state / f"base-{task.id}.txt"
        first = task.id not in getattr(self, "_based", set())
        self._based = getattr(self, "_based", set()) | {task.id}
        if f.exists() and first:
            # Once per run: commits made since by the acceptance of other tasks, or by the owner, are
            # not this task's work. The base moves past the last of them.
            log = subprocess.run(["git", "log", "--format=%H %s", f"{f.read_text().strip()}..HEAD"],
                                 cwd=self.root, capture_output=True, text=True).stdout.splitlines()
            other = [ln.split(" ", 1)[0] for ln in log if re.match(r"\S+ (owner: |(?!" + re.escape(task.id)
                                                                 + r":)[\w.-]+: done by )", ln)]
            if other:
                f.write_text(other[0])
        mark = self.state / f"base-{task.id}.notes"
        if not f.exists() or not mark.exists():
            notes = self.state / "notes.md"
            mark.write_text(str(len(notes.read_text(errors="replace")) if notes.exists() else 0)
                            if not f.exists() else "x")
        if not f.exists():
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True).stdout.strip()
            if not head:
                return "HEAD"
            f.write_text(head)
        return f.read_text().strip() or "HEAD"

    def session(self, task: Task, prompt: str, cwd: Path | None = None, model: str | None = None,
                cancel: threading.Event | None = None, display: str | None = None) -> str:
        """Run one agent session. Returns the error when the model never answered, else ""."""
        cwd = cwd or self.root
        own = task.context is not None
        names = [_stage_extract(cwd, task.id) if c == "SPEC.md" else c
                 for c in (task.context if own else self.proj.get("context", [])) if (cwd / c).exists()]
        # A file that would fill a quarter of the model's context is not attached: the session starts
        # nearly full, writes a handoff and ends. It is told where the file is instead.
        room = int(os.environ.get("LOCALMOTIVE_CONTEXT", "110000"))
        large = [c for c in names if (cwd / c).stat().st_size > room]        # ~4 characters per token
        for c in large:
            lines = (cwd / c).read_text(errors="replace").count("\n")
            prompt += (f"\n\n`{c}` is too large to attach ({lines} lines). It is in the project directory: "
                       "find what you need with grep and read only those line ranges.")
        attach = [f"@{c}" for c in names if c not in large]
        notes = cwd / ".localmotive" / "notes.md"
        if notes.exists() and not own:
            # The notes only grow; a session gets the recent end, and is told where the rest is.
            text = notes.read_text(errors="replace")
            if len(text) > 16_000:
                cut = text[-14_000:]
                (cwd / ".localmotive" / "notes-recent.md").write_text(
                    "<!-- The most recent notes. Older ones are in .localmotive/notes.md: grep there. -->\n"
                    + cut[cut.find("\n") + 1:])
                attach.append("@.localmotive/notes-recent.md")
            else:
                attach.append("@.localmotive/notes.md")
        if self.proj.get("map", False):
            (cwd / ".localmotive" / "MAP.md").write_text(build_map(cwd) + "\n")
            attach.append("@.localmotive/MAP.md")
        if not display:
            self.ensure_display()
        began = time.monotonic()
        code, pout, perr = _run([self.pi, "-e", _ext_path(), "--model", model or self.model, "--no-session", "-nc",
                                 "-p", *attach, prompt], cwd, task.timeout_s, self.mem,
                                env={**_env(display), "LOCALMOTIVE_CHECK": task.check,
                                     "LOCALMOTIVE_CHECK_TIMEOUT": str(int(self.limit()))}, cancel=cancel)
        (cwd / ".localmotive").mkdir(exist_ok=True)
        (cwd / ".localmotive" / f"last-{task.id}.txt").write_text(pout[-8000:] + "\n--- stderr ---\n" + perr[-4000:])
        if code is None and not (cancel and cancel.is_set()):
            self.log(f"[{task.id}] agent stopped after {task.timeout_s:.0f}s ({model or self.model})")
        # The agent ended at once, printed nothing and left an error: the model never answered (bad
        # request, endpoint down). A session cut off after long work is an ordinary failed attempt. Retrying the task cannot help, and its check must not be read as the model's result.
        if code not in (0, None) and not pout.strip() and perr.strip() and time.monotonic() - began < 90:
            return perr.strip().splitlines()[-1][:300]
        return ""

    # --- racing: the same attempt on several models at once, first passing check wins ----
    def racers(self, task: Task) -> list[str]:
        if task.free_tests:
            return []
        # Reviewers sent this task back although its check passes: from here on "first passing check"
        # is won by whichever lane does least. The main model works alone on what the reviewers named.
        if (self.state / f"rejected-{task.id}.txt").exists():
            return []
        names = self.proj.get("racers")
        if names is None:
            names = [x for x in os.environ.get("LOCALMOTIVE_RACERS", "").split(",") if x.strip()]
        names = [n.strip() for n in names] if shutil.which("rsync") else []
        # A project that is checked on the display: lanes that open the program's window on one screen
        # look at one another's windows, so each lane gets a display of its own. That alone was measured
        # not to be enough for a program that renders on the GPU: with three lanes at once, two of three
        # runs of 38 window tests failed on timing (one alone passes), so such a project has one lane
        # unless `screen_lanes` in [project] (or $LOCALMOTIVE_SCREEN_LANES) allows more.
        if names and self.on_screen():
            lanes = int(self.proj.get("screen_lanes", os.environ.get("LOCALMOTIVE_SCREEN_LANES", "1")))
            if self.display is None or lanes < 2:
                if not getattr(self, "_screen_note", False):
                    self._screen_note = True
                    self.log("not racing: this project is checked on the screen" + (
                        ", and lanes have no displays of their own" if self.display is None
                        else " (set screen_lanes to race on separate displays)"))
                return []
            names = names[:lanes - 1]
        return names

    def on_screen(self) -> bool:
        return any(p.get("window") for p in load_probes(self.root))

    def race(self, task: Task, prompt: str, others: list[str]) -> tuple[bool, str]:
        """Main model works in the project; each other model works on a copy. Returns the project's check."""
        skip = [f"--exclude={x}" for x in (".git", ".localmotive/race", *self.proj.get(
            "race_exclude", ["build", ".venv", "target", "__pycache__"]))]
        lanes = [(self.model, self.root)]
        shown: dict[Path, tuple] = {}       # lane -> (display process, display name)
        for n, model in enumerate(others, 1):
            lane = self.state / "race" / str(n)
            lane.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", "--no-times", "--checksum", "--delete", *skip, f"{self.root}/", f"{lane}/"], check=False)
            if self.on_screen():
                from .screen import private_display
                got = private_display(host=os.environ.get("LOCALMOTIVE_REAL_DISPLAY"))
                if not got:
                    self.log(f"[{task.id}] no display for a lane of {model}; it does not take part")
                    continue
                shown[lane] = got
            lanes.append((model, lane))
        marks = {lane: _tokens_since(lane, 0)[1] for _, lane in lanes[1:]}      # a lane's trace starts as a copy
        try:
            return self._race(task, lanes, prompt, skip, {d: v[1] for d, v in shown.items()})
        finally:
            for lane, mark in marks.items():
                spent, _ = _tokens_since(lane, mark)
                self.lane_usage["lane_prompt_tokens"] += spent["prompt_tokens"]
                self.lane_usage["lane_output_tokens"] += spent["output_tokens"]
            for proc, _ in shown.values():
                proc.terminate()

    def _race(self, task: Task, lanes: list, prompt: str, skip: list[str], shown: dict) -> tuple[bool, str]:
        stop = threading.Event()

        def lap(model: str, cwd: Path) -> tuple[bool, str]:
            self.session(task, prompt, cwd, model, stop, shown.get(cwd))
            return (False, "") if stop.is_set() else self.checked(task, cwd, shown.get(cwd))

        main_out, winner = "", None
        t0 = time.monotonic()
        deadline = None                 # set when the main lane has failed: stragglers get a bounded grace
        with concurrent.futures.ThreadPoolExecutor(len(lanes)) as pool:
            futures = {pool.submit(lap, m, d): (m, d) for m, d in lanes}
            pending = set(futures)
            while pending:
                wait = None if deadline is None else max(0.0, deadline - time.monotonic())
                finished, pending = concurrent.futures.wait(pending, timeout=wait,
                                                            return_when=concurrent.futures.FIRST_COMPLETED)
                if not finished:        # grace used up
                    self.log(f"[{task.id}] not waiting for {len(pending)} slower lane(s)")
                    stop.set()
                    break
                for fut in finished:
                    model, cwd = futures[fut]
                    try:
                        ok, out = fut.result()
                    except Exception as e:      # one lane failing must not lose the others
                        ok, out = False, f"{type(e).__name__}: {e}"
                    if cwd == self.root:
                        main_out = out
                        if not ok:
                            took = time.monotonic() - t0
                            grace = float(self.proj.get("race_grace_s", max(180.0, took)))
                            deadline = time.monotonic() + grace
                    if ok and winner is None:
                        winner = (model, cwd)
                        stop.set()
                if winner:
                    break
        if winner is None:
            return False, main_out
        model, cwd = winner
        if cwd != self.root:
            subprocess.run(["rsync", "-a", "--no-times", "--checksum", "--delete", "--exclude=.localmotive", *skip, f"{cwd}/", f"{self.root}/"],
                           check=False)
            if (cwd / ".localmotive" / "notes.md").exists():
                shutil.copyfile(cwd / ".localmotive" / "notes.md", self.state / "notes.md")
        self.log(f"[{task.id}] first to pass: {model}")
        self.last_winner = model
        self.confine(task)                  # the winner's files are in the project now
        return self.checked(task)

    def checked(self, task: Task, cwd: Path | None = None, display: str | None = None) -> tuple[bool, str]:
        """The check, plus: when it already passed before the task began, a tree with no change is not a pass."""
        if cwd is None:
            self.protect()
        ok, out = self.check(task, cwd, display=display)
        if ok and self.base_print and _fingerprint(cwd or self.root) == self.base_print and not (
                cwd is None and self._changed_since(self.base(task), [".", ":!.localmotive", ":!*.lock", ":!*.png"])):
            return False, _NO_CHANGE
        return ok, out

    def probe_state(self) -> dict:
        f = self.state / "probes.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def regressions(self) -> str:
        """Owner's probes that passed before and fail now. '' when nothing broke."""
        was = {k for k, v in self.probe_state().items() if v}
        if not was or not load_probes(self.root):
            return ""
        self.protect()
        self.ensure_display()
        results = run_probes(self.root, only=was)
        blind = [r for r in results if r["ok"] is None]
        if blind:
            raise SystemExit("stopped: the owner's check `" + blind[0]["id"] + "` could not be judged ("
                             + blind[0]["why"][:200] + "). Nothing is accepted unseen; fix that and rerun.")
        bad = [r for r in results if r["ok"] is False]
        return "\n\n".join(f"Probe `{r['id']}`: {r['why']}" for r in bad)

    def protect(self) -> None:
        """What the owner supplied is put back as committed: sessions must not adjust it to pass."""
        ref = self.state / "owner-ref"
        at = ref.read_text().strip() if ref.exists() else "HEAD"
        for name in ("probes.toml", "samples", "probes"):
            if (self.root / name).exists():
                subprocess.run(["git", "checkout", "-q", at, "--", name], cwd=self.root, capture_output=True)

    def final_probes(self) -> list[dict]:
        """All probes, at the end of a build; remembers which pass so that later tasks may not break them."""
        if not load_probes(self.root):
            return []
        self.protect()
        mine, real = os.environ.get("DISPLAY"), os.environ.get("LOCALMOTIVE_REAL_DISPLAY")
        if real:                       # the last look is at the screen the owner looks at
            os.environ["DISPLAY"] = real
        try:
            results = run_probes(self.root, strict=True)
        finally:
            if real and mine:
                os.environ["DISPLAY"] = mine
        state = self.probe_state()
        state.update({r["id"]: True for r in results if r["ok"]})
        state.update({r["id"]: False for r in results if r["ok"] is False})
        (self.state / "probes.json").write_text(json.dumps(state))
        return results

    def second_reviewers(self) -> list[str]:
        roles = [r.strip() for r in os.environ.get("LOCALMOTIVE_REVIEWERS", "review").split(",") if r.strip()]
        return [r for r in roles if r not in ("review", "coder")]

    def second_reviewer(self) -> str:
        return next(iter(self.second_reviewers()), "")

    def ask_second(self, system: str, text: str, schema: dict, max_tokens: int) -> str:
        """The second opinion: the first of the other reviewers that answers (a machine that is off or
        busy must not turn every two-reviewer rule into a refusal). '' when none does."""
        for role in self.second_reviewers():
            reply = ask_model(role, system, text, schema=schema, max_tokens=max_tokens, fallback=False)
            if reply.strip():
                return reply
        return ""

    def _ask(self, role: str, system: str, text: str, schema: dict, max_tokens: int) -> str:
        if role == self.second_reviewer():
            return self.ask_second(system, text, schema, max_tokens)
        return ask_model(role, system, text, schema=schema, max_tokens=max_tokens, fallback=False)

    def audit_text(self, task: Task) -> tuple[str, str]:
        """What a reviewer of this task reads: ("", the changes) or ("unjudged", why there is nothing to read)."""
        _git(self.root, "add", "-A", "-N", "--", ".", ":!.localmotive")
        r = subprocess.run(["git", "diff", self.base(task), "--", ".", ":!.localmotive", ":!*.lock", ":!third_party",
                            ":!*.png", f":!{os.path.relpath(self.path, self.root)}"],
                           cwd=self.root, capture_output=True, text=True, errors="replace")
        diff = r.stdout
        if r.returncode != 0:
            return "unjudged", "git diff failed: " + r.stderr[-200:]
        if not diff.strip():
            return "unjudged", "the task changed no file since it began"
        # What a task measured or verified leaves no code: it is written to the notes, and a reviewer
        # who cannot see them reports every such step as missing.
        notes = self.notes_since(task)
        if notes.strip():
            diff += ("\n```\n\n## Added to .localmotive/notes.md during this task\n```\n" + notes[-8000:])
        if len(diff) > 60_000:
            diff = diff[:45_000] + "\n... (diff cut) ...\n" + diff[-15_000:]
        return "", diff

    def audit(self, task: Task, role: str = "review", text: str | None = None) -> tuple[str, str]:
        """After the check passes: does the change build what the task asks, or only satisfy the tests?
        Returns ("done", ""), ("missing", what) or ("unjudged", why). The same diff is not asked twice.
        `text`: the changes as read earlier (an audit made while the next task is being built)."""
        if text is None:
            state, text = self.audit_text(task)
            if state:
                return state, text
        diff = text
        if not role:
            return "unjudged", "no second reviewer is configured"
        key = role + hashlib.sha1((task.prompt + diff).encode()).hexdigest()
        cache = getattr(self, "_audits", {})
        self._audits = cache
        if key in cache:
            return cache[key]
        reply = self._ask(role, _AUDIT, f"## Task\n{task.prompt}\n\n## Changes\n```diff\n{diff}\n```",
                          {"type": "object", "required": ["done", "missing"],
                           "properties": {"done": {"type": "boolean"}, "missing": {"type": "string"}}}, 6000)
        try:
            verdict = json.loads(reply)
            done = verdict["done"]
        except (ValueError, KeyError, TypeError):
            return "unjudged", f"reviewer `{role}` gave no usable answer"
        cache[key] = ("done", "") if done is True else ("missing", str(verdict.get("missing", "")).strip()[:1500])
        return cache[key]

    def verdict(self, task: Task, text: str | None = None) -> tuple[str, str, str]:
        """The audit with its rule: a finding goes back to the programmer only when two reviewers share it
        (one reviewer alone was wrong often enough to cost hours). Returns (finding, line for the log,
        line for the notes); writes nothing, so it can run beside a session."""
        state, missing = self.audit(task, text=text)
        if state == "unjudged":
            return "", f"[{task.id}] not audited: {missing}", ""
        if state == "done":
            return "", "", ""
        state2, second = self.audit(task, role=self.second_reviewer(), text=text)
        if state2 == "missing":
            return missing + "\nSecond reviewer: " + second, "", ""
        return "", (f"[{task.id}] one reviewer finds the work incomplete, " + (
            "the second does not" if state2 == "done" else f"and no second opinion could be had ({second})")
            + f"; accepted. The finding: {missing[:300]}"), (
            f"- {time.strftime('%Y-%m-%d')}: runner: task `{task.id}` was accepted although one reviewer "
            f"found it incomplete: {missing[:400]}\n")

    def _settled(self, got: tuple[str, str, str]) -> str:
        finding, line, note = got
        if line:
            self.log(line)
        if note:
            with (self.state / "notes.md").open("a") as f:
                f.write(note)
        return finding

    def audited(self, task: Task) -> str:
        """The audit, waited for. Returns the finding two reviewers share, or ''."""
        return self._settled(self.verdict(task))

    # --- the audit beside the next task ---------------------------------------------------
    # Waiting for the reviewers after every task was 17 of the 60 minutes of coding in a measured
    # build: they are other machines and slower ones. The check and the whole suite have passed when
    # the audit begins, so the next task starts on the work as it is and the reviewers read meanwhile.
    # What two of them find missing is built by a task of its own, straight after the one in progress.
    late = None                         # (task, future) of the audit in progress
    fixes: list = []                    # repair tasks waiting to be put into the run
    later = False                       # this run puts audits beside the next task

    def audit_later(self, task: Task) -> None:
        """Begin the audit of a task whose check has passed; the one begun before it is settled first."""
        state, text = self.audit_text(task)
        self.settle_audit()
        if state:
            self.log(f"[{task.id}] not audited: {text}")
            return
        (self.state / "audit-pending.json").write_text(json.dumps(
            {"id": task.id, "prompt": task.prompt, "check": task.check, "timeout_s": task.timeout_s, "text": text}))
        pool = concurrent.futures.ThreadPoolExecutor(1)
        self.late = (task, pool.submit(self.verdict, task, text))
        pool.shutdown(wait=False)

    def resume_audit(self) -> None:
        """An audit that a stopped run left unfinished is asked again; repairs it had ordered are taken up."""
        f, done = self.state / "audit-pending.json", {r["task"] for r in self.rows() if r.get("ok")}
        self.fixes = [self._fix(d) for d in self._fix_file() if d["id"] not in done]
        if f.exists():
            d = json.loads(f.read_text())
            task = Task(d["id"], d["prompt"], d["check"], 1, float(d["timeout_s"]))
            pool = concurrent.futures.ThreadPoolExecutor(1)
            self.late = (task, pool.submit(self.verdict, task, d["text"]))
            pool.shutdown(wait=False)

    def _fix_file(self) -> list[dict]:
        f = self.state / "audit-fixes.json"
        return json.loads(f.read_text()) if f.exists() else []

    @staticmethod
    def _fix(d: dict) -> Task:
        return Task(d["id"], d["prompt"], d["check"], 3, float(d["timeout_s"]))

    def settle_audit(self) -> None:
        """Wait for the audit in progress. A finding becomes a repair task in `fixes`."""
        if not self.late:
            return
        (task, future), self.late = self.late, None
        try:
            got = future.result()
            finding = self._settled(got)
            if not got[1] and not finding:
                self.log(f"[{task.id}] audited beside the next task")
        except Exception as e:  # noqa: BLE001 - a reviewer that broke must not stop the build
            finding = ""
            self.log(f"[{task.id}] not audited: {e}")
        (self.state / "audit-pending.json").unlink(missing_ok=True)
        if not finding:
            return
        self.log(f"[{task.id}] its check passed and later work was begun, but two reviewers find the work "
                 f"incomplete; a repair task follows: {finding[:300]}")
        d = {"id": task.id + "-audit", "check": task.check, "timeout_s": task.timeout_s, "prompt": (
            f"The task below was accepted when its tests passed, and later tasks have been built on it since. "
            "Two reviewers who compared its changes with its text found that the work is not really done:\n\n"
            f"{finding}\n\nBuild what is missing, in the code as it is now; do not merely report it, and do "
            "not redo what is there. If, after reading the code, a point is in fact built, say where.\n\n"
            f"The task was:\n{task.prompt}")}
        (self.state / "audit-fixes.json").write_text(json.dumps(self._fix_file() + [d]))
        self.fixes.append(self._fix(d))

    def attempt_task(self, task: Task, extra: str = "") -> tuple[bool, str, int]:
        """Fresh sessions until the check passes or attempts run out. Returns (ok, check output, attempts)."""
        ok, out, attempt = False, "", 0
        self.claim = ""
        fault = self.state / "test-fault.md"
        fault.unlink(missing_ok=True)
        self.base(task)
        # Unfinished work from an interrupted run: tell the first attempt how its check fails.
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!.localmotive"], cwd=self.root,
                               capture_output=True, text=True).stdout.strip()
        l_ok, l_out = self.check(task) if dirty else (True, "")
        leftover = "" if l_ok else l_out
        sent_back = self.state / f"rejected-{task.id}.txt"
        if l_ok and sent_back.exists():          # an earlier run ended with the reviewers' finding
            leftover = sent_back.read_text(errors="replace")
        review = _critique(self.root, task, self.log) if task.critique else ""
        rules = _RULES if not task.free_tests else re.sub(
            r"- Do not change, delete or skip existing tests.*?(?=\n- What the program prints)", "", _RULES, flags=re.S).replace("\n\n-", "\n-")
        # A check that passes before any work measures nothing about this task (groundwork steps, loose
        # checks): then an unchanged tree is not accepted, except on the last attempt.
        prepass = not task.free_tests and not dirty and self.check(task)[0]
        before_print = ""
        for attempt in range(1, task.attempts + 1):
            # One session may be sent back for changing nothing; a second one that also finds nothing to
            # do is believed (a stage whose work an earlier stage already did).
            self.base_print = _fingerprint(self.root) if prepass and attempt < min(task.attempts, 2) else ""
            prompt = f"Task `{task.id}`:\n{task.prompt}\n\n" + rules.format(check=task.check)
            if prepass:
                prompt += ("\n\nThe check for this task already passes before any work: it only guards against "
                           "breaking what exists. The task is done when the code contains what the task text "
                           "describes; a reviewer compares your changes with that text. If, after reading the "
                           "code, everything described is truly there already, say where each part is.")
            if self.proj.get("rules") and not task.free_tests:
                prompt += "\n" + self.proj["rules"].strip()
            if extra:
                prompt += "\n\n" + extra
            if review:
                prompt += ("\n\nReviewers (other models) read the files and wrote the notes below. A "
                           "reviewer can be wrong: check each point against the files, act on the ones that "
                           f"hold, and ignore the rest.\n```\n{review[:9500]}\n```")
            note = self.state / "handoff.md"
            mine = note.exists() and task.id in note.read_text()[:400]     # left by an earlier run of this task
            if attempt == 1 and not leftover and not mine:
                note.unlink(missing_ok=True)
            idle = (attempt > 1 and bool(before_print) and before_print == _fingerprint(self.root)) or (
                attempt == 1 and mine and not dirty)
            if note.exists() and idle:
                prompt += ("\n\nThe previous session on this task used its whole budget on reading and analysis "
                           "and changed no file. Do not repeat that: its note below is your analysis. Trust it, "
                           "make your first edit within your first five tool calls, read only the lines you are "
                           "about to change, and build early so that errors correct the note where it is wrong."
                           f"\n```\n{note.read_text()[:7000]}\n```")
            elif note.exists():
                prompt += ("\n\nNote left by the previous session on this task (it may be wrong; verify before "
                           f"relying on it):\n```\n{note.read_text()[-3000:]}\n```")
            before_print = _fingerprint(self.root)
            if (out or leftover).startswith(_ACCEPTED_BUT):
                prompt += ("\n\nA previous attempt at this task was sent back. Its work is in the files:"
                           f"\n```\n{(out or leftover)[-3500:]}\n```")
            elif attempt > 1 or leftover:
                prompt += (f"\n\nA previous attempt at this task left the check failing. Its work is in the "
                           f"files. End of the check output:\n```\n{(out or leftover)[-3500:]}\n```\n"
                           f"Find the cause and fix it.")
            others = self.racers(task)
            self.log(f"[{task.id}] attempt {attempt}/{task.attempts}"
                     + (f" (racing {self.model} against {', '.join(others)})" if others else ""))
            if others:
                ok, out = self.race(task, prompt, others)
            else:
                dead = self.session(task, prompt)
                if dead:
                    self.log(f"[{task.id}] the model did not answer: {dead}")
                    raise SystemExit(f"stopped: {self.model} did not answer ({dead}). Fix the endpoint and rerun.")
                self.confine(task)
                ok, out = self.checked(task)
            edits = self.guard_tests(task)
            if edits:
                ok, out = self.checked(task)
                if not ok:
                    out = edits + "\n\nEnd of the check output with the tests as they were:\n" + out[-3000:]
            regress = self.proj.get("regress")
            if ok and regress and not task.free_tests and _fail_fast(regress) != task.check:
                # The task's own check is narrow and fast; everything else is run once, here.
                ok, rout = self.check(task, cmd=self.without_pending(task, _fail_fast(regress)))
                if not ok:
                    failed = ", ".join(sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", rout, re.M)))[:6])
                    self.log(f"[{task.id}] its own check passes, but the full check fails: {failed or rout[-300:]}")
                    out = (f"{_FULL_FAILS} of the project (`{regress}`) fails: this task broke something "
                           "that worked. If the failing test demands what the specification no longer wants "
                           "once this task is built (for example that something this task adds is absent), "
                           "do not work around it and do not edit it: report it in `.localmotive/test-fault.md` "
                           f"as the rules say. End of its output:\n{rout[-3500:]}")
                    if fault.exists():
                        self.claim = fault.read_text(errors="replace")[:3000]
                        self.log(f"[{task.id}] the session reports a faulty test; reviewers decide now: {self.claim[:300]}")
                        break
                    if attempt >= task.attempts:
                        break
                    continue
            due = ok and (task.audit or not task.free_tests) and self.proj.get("audit", True)
            late = due and self.later and not task.id.endswith("-audit")
            if due and not late:
                missing = self.audited(task)
                if missing:
                    self.log(f"[{task.id}] check passes, but two reviewers find the work incomplete: {missing[:300]}")
                    ok, out = False, (f"{_ACCEPTED_BUT} reviewers who compared the task with the changes "
                                      "found that the work is not really done:\n" + missing +
                                      "\nBuild what is missing; do not merely report it.")
                    (self.state / f"rejected-{task.id}.txt").write_text(out)    # kept across restarts
                    if attempt >= task.attempts:
                        break
                    continue
            if ok and not task.free_tests:
                broken = self.regressions()
                if broken:
                    self.log(f"[{task.id}] check passes, but it broke what worked before: {broken[:1500]}")
                    ok, out = False, (f"{_ACCEPTED_BUT} the program no longer does something it did "
                                      "before this task, as the owner's own checks show. These are run "
                                      "outside the tests and cannot be edited. Find what your change broke "
                                      "and repair it:\n" + broken)
                    if attempt >= task.attempts:
                        break
                    continue
            if ok:
                if not task.free_tests and not subprocess.run(
                        ["git", "status", "--porcelain", "--", ".", ":!.localmotive"], cwd=self.root,
                        capture_output=True, text=True).stdout.strip():
                    self.log(f"[{task.id}] passed without changing any file")
                    with (self.state / "notes.md").open("a") as f:
                        f.write(f"- {time.strftime('%Y-%m-%d')}: runner: task `{task.id}` was accepted although "
                                "its session changed no file (its check already passed). If what it was meant "
                                "to build is missing, a later task has to build it.\n")
                if late:
                    self.audit_later(task)
                break
            self.log(f"[{task.id}] check failed")
            if fault.exists() and not task.free_tests:
                # The session says a test is wrong. More attempts cannot settle that; reviewers can.
                self.claim = fault.read_text(errors="replace")[:3000]
                self.log(f"[{task.id}] the session reports a faulty test; reviewers decide now: {self.claim[:300]}")
                break
        return ok, out, attempt

    # --- recovery: when a task has used all its attempts ---------------------------------
    def dispute(self, task: Task, out: str) -> bool:
        """Ask the reviewer whether the tests or the code are at fault; repair the tests if it is them."""
        broke = out.startswith(_FULL_FAILS)
        if (out.startswith(_ACCEPTED_BUT) and not broke) or out == _NO_CHANGE:
            return False                 # the tests pass: they are not what stands in the way
        files = _files_in_check(self.root, task.check)
        check = task.check
        if broke:                        # the tests that fail are an earlier task's: those are the ones in question
            files += [f for f in dict.fromkeys(n.split("::")[0] for n in re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M))
                      if f not in files and (self.root / f).is_file()]
            check = f"({task.check}) && ({self.without_pending(task, _fail_fast(self.proj.get('regress', 'true')))})"
        claim = getattr(self, "claim", "")
        text = (f"Task:\n{task.prompt}\n\nCheck command: {check}\n\nEnd of its output after "
                f"failed attempts:\n{out[-5000:]}\n\n" + (
                    "The programmer claims a test is at fault (verify it against the test's text below; "
                    f"a programmer can be wrong or lazy):\n{claim}\n\n" if claim else "")
                + _read_files(self.root, [*self.proj.get("context", []), *files], 90_000))
        raw = ask_model("review", _DISPUTE, text, _VERDICT, 1500)
        try:
            verdict = json.loads(raw)
        except ValueError:
            return False
        self.log(f"[{task.id}] reviewer verdict: {verdict.get('fault')}: {str(verdict.get('reason'))[:300]}")
        if verdict.get("fault") != "tests":
            return False
        try:                                    # tests are the contract: one opinion does not change them
            second = json.loads(self.ask_second(_DISPUTE, text, _VERDICT, 1500))
        except ValueError:
            second = {}
        if second.get("fault") != "tests":
            self.log(f"[{task.id}] a second reviewer does not find the tests at fault; they stay as they are")
            return False
        fix = Task(task.id, task.prompt, check, 2, task.timeout_s, None, True)
        ok, _, _ = self.attempt_task(fix, extra=(
            "This task failed repeatedly and a reviewer believes the acceptance tests are at fault:\n"
            f"{verdict.get('reason')}\n" + (f"The programmer who hit it wrote:\n{claim}\n" if claim else "") +
            "\nCheck that claim against the specification. If a test really "
            "contradicts the specification or expects a miscalculated value, correct that test and say so "
            "in a comment next to it. Change nothing else in the tests and never weaken a test that agrees "
            "with the specification. Then finish the task."))
        if ok and (self.audited(task) or self.regressions()):
            self.log(f"[{task.id}] the tests were corrected, but the work does not pass the audit or the owner's checks")
            return False
        return ok

    def split(self, task: Task, out: str) -> bool:
        """Have a session write smaller tasks that replace the failed one; splice them into the plan."""
        before = self.path.read_text()
        rel = os.path.relpath(self.path, self.root)
        part = self.state / "split.toml"
        part.unlink(missing_ok=True)
        entry = _task_block(before, task.id)[2]
        job = Task(f"split-{task.id}", (
            f"Task `{task.id}` of the build plan failed {task.attempts} attempts; it is too large or too vague "
            "for one session. Its work so far is in the files. Write `.localmotive/split.toml` containing "
            f"only 2 to 4 `[[task]]` entries with ids `{task.id}-1`, `{task.id}-2`, ... that reach the same "
            "result in steps; they will replace the failed entry in the plan automatically, so do not edit "
            f"`{rel}` and do not copy other tasks. Look at the code and at the failing check output first, so "
            "the steps start from what already works; if the failing task turned out to rest on groundwork "
            "that earlier tasks never really built, the first steps build that groundwork. Each entry has "
            "`id`, `check` and `prompt`, in the same form as the failed entry below. Each needs its own "
            "narrower `check`: selected tests with `pytest -k`, or, for groundwork that no test covers yet, "
            "the build plus the test files that pass today (so nothing regresses). After such a check passes "
            "a reviewer compares the changes with the task text, so the text must say exactly what has to "
            "exist in the code afterwards. The last entry must keep the original check exactly. Give each a "
            "prompt that says precisely what to do and what the likely cause of the earlier failure is. Do "
            "not change code or tests in this session. Write the file early; a session that only plans "
            f"leaves nothing behind.\n\nThe failed entry:\n```toml\n{entry[:7000]}\n```\n\n"
            f"End of the failing check output:\n```\n{out[-3000:]}\n```"),
            f"localmotive verify split --dir . --plan {rel} --replaced {task.id}", 2, 900, None, True)
        ok, _, _ = self.attempt_task(job)
        if ok and part.exists():
            self.path.write_text(splice_plan(self.path.read_text(), task.id, part.read_text()))
            part.unlink()
        elif not ok:
            self.path.write_text(before)
        return ok


def _passed(check_output: str) -> int:
    m = re.findall(r"(\d+) passed", check_output or "")
    return int(m[-1]) if m else 0


def _task_block(plan: str, task_id: str) -> tuple[int, int, str]:
    """(start, end, text) of the `[[task]]` entry with this id in the plan text."""
    starts = [m.start() for m in re.finditer(r"^\[\[task\]\]", plan, re.M)] + [len(plan)]
    for a, b in zip(starts, starts[1:]):
        if re.search(rf'^id\s*=\s*"{re.escape(task_id)}"\s*$', plan[a:b], re.M):
            return a, b, plan[a:b]
    return len(plan), len(plan), ""


def splice_plan(plan: str, task_id: str, new_entries: str) -> str:
    a, b, _ = _task_block(plan, task_id)
    return plan[:a] + new_entries.strip() + "\n\n" + plan[b:]


def run_plan(path: Path, only: str | None = None, pi_bin: str | None = None, log=print) -> int:
    run = _Run(path, pi_bin, log)
    root, proj = run.root, run.proj
    if not (root / ".git").exists():
        _git(root, "init", "-q")
        gi = root / ".gitignore"
        if not gi.exists():
            gi.write_text(".localmotive/out/\n.venv/\n__pycache__/\n")
    recover = bool(proj.get("recover", True))
    owned = [n for n in ("probes.toml", "samples", "probes") if (root / n).exists()]
    if owned and (root / ".git").exists():         # the owner's files as they are now are the reference
        _git(root, "add", "--", *owned)
        _git(root, "-c", "user.name=localmotive", "-c", "user.email=localmotive@localhost", "commit", "-q",
             "-m", "owner: probes and samples", "--", *owned)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        if head:
            (run.state / "owner-ref").write_text(head)
    # Stopping the runner (systemctl stop, a kill) must also end the session it is waiting for.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    _sweep_orphans(log)
    run.display = _own_display(proj, log)
    try:
        return _run_tasks(run, path, only, recover, log)
    finally:
        _close_display(run.display)
        run.display = None


def _close_display(proc) -> None:
    """End the private display and point DISPLAY back at the owner's: the next plan of the same
    process must not inherit the name of a display that is gone."""
    if proc:
        proc.terminate()
    real = os.environ.pop("LOCALMOTIVE_REAL_DISPLAY", "")
    if proc and real:
        os.environ["DISPLAY"] = real


def _sweep_orphans(log) -> None:
    """Sessions of a runner that no longer exists keep running in their scopes (and keep opening
    windows and editing files). End them before starting."""
    out = subprocess.run(["systemctl", "--user", "list-units", "--type=scope", "--no-legend", "--plain",
                          "localmotive-*.scope"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        unit = line.split()[0] if line.split() else ""
        m = re.match(r"localmotive-(\d+)-\d+\.scope$", unit)
        if m and int(m.group(1)) != os.getpid() and not Path(f"/proc/{m.group(1)}").exists():
            subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", unit], capture_output=True)
            log(f"ended a session left behind by an earlier run ({unit})")


def _own_display(proj: dict, log):
    """Tests, checks and sessions get a display of their own, so that they neither depend on nor
    disturb the desktop the owner is working on. `display = "real"` in [project] turns that off."""
    if proj.get("display", "private") == "real" or os.environ.get("LOCALMOTIVE_DISPLAY") == "real":
        return None
    from .screen import private_display
    if os.environ.get("LOCALMOTIVE_REAL_DISPLAY"):          # never nest a private display in a private one
        os.environ["DISPLAY"] = os.environ.pop("LOCALMOTIVE_REAL_DISPLAY")
    got = private_display()
    if not got:
        if os.environ.get("DISPLAY") and shutil.which("Xephyr"):
            log("could not start a private display; tests and sessions use the owner's screen")
        return None
    os.environ["LOCALMOTIVE_REAL_DISPLAY"] = os.environ.get("DISPLAY", "")
    os.environ["DISPLAY"] = got[1]
    log(f"tests and sessions use their own display {got[1]} (a nested X server, no window manager); "
        "the owner's screen is only used for the final probes")
    return got[0]


def _lanes(proj: dict) -> int:
    try:
        return max(1, int(proj.get("lanes", os.environ.get("LOCALMOTIVE_LANES", "3"))))
    except ValueError:
        return 1


def _run_group(run: "_Run", path: Path, group: list[Task], log) -> None:
    """Tasks that do not depend on one another (the test files of different stages), each built by a
    runner of its own in a copy of the project, as many at once as the main model's host serves well.
    Racing spends those slots on one task done several times over and was measured to save no time;
    here each slot does different work. A task whose copy fails, or whose change does not apply
    beside the others', is simply left for the ordinary loop, which then builds it in the project."""
    root = run.root
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=localmotive", "-c", "user.email=localmotive@localhost", "commit", "-q", "-m",
         "before tasks built side by side")
    start = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    if not start or not shutil.which("rsync"):
        return
    skip = [f"--exclude={x}" for x in (".localmotive/race", ".localmotive/lanes", ".localmotive/out",
                                       ".localmotive/trace.jsonl", ".localmotive/work.jsonl",
                                       *run.proj.get("race_exclude", ["build", ".venv", "target", "__pycache__"]))]
    notes = run.state / "notes.md"
    had = len(notes.read_text(errors="replace")) if notes.exists() else 0
    exe = str(Path(sys.executable).parent / "localmotive")
    rel = path.resolve().relative_to(root)

    def lap(task: Task) -> tuple[Task, Path, int, float]:
        lane = run.state / "lanes" / task.id
        lane.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", "--delete", *skip, f"{root}/", f"{lane}/"], check=False)
        began = time.monotonic()
        env = dict(os.environ, LOCALMOTIVE_LANES="1", LOCALMOTIVE_PI=run.pi)
        if env.get("LOCALMOTIVE_REAL_DISPLAY"):                 # the lane opens a display of its own
            env["DISPLAY"] = env.pop("LOCALMOTIVE_REAL_DISPLAY")
        with (lane / ".localmotive" / "lane.log").open("w") as out:
            code = subprocess.run([exe, "work", str(lane / rel), "--only", task.id], stdout=out,
                                  stderr=subprocess.STDOUT, env=env).returncode
        return task, lane, code, time.monotonic() - began

    log(f"building side by side, {min(_lanes(run.proj), len(group))} at a time: {', '.join(t.id for t in group)}")
    with concurrent.futures.ThreadPoolExecutor(_lanes(run.proj)) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(lap, t) for t in group]):
            task, lane, code, took = fut.result()
            rows = [json.loads(x) for x in (lane / ".localmotive" / "work.jsonl").read_text().splitlines()] \
                if (lane / ".localmotive" / "work.jsonl").exists() else []
            rows = [r for r in rows if r.get("task") == task.id]
            if code or not rows or not rows[-1].get("ok"):
                log(f"[{task.id}] not done in its copy ({took:.0f}s); it will be built in the project")
                continue
            diff = subprocess.run(["git", "diff", "--binary", start, "HEAD", "--", ".", ":!.localmotive"],
                                  cwd=lane, capture_output=True).stdout
            if diff.strip():
                put = subprocess.run(["git", "apply", "--3way", "--index", "-"], cwd=root, input=diff, capture_output=True)
                if put.returncode:
                    subprocess.run(["git", "reset", "-q", "--hard", "HEAD"], cwd=root, capture_output=True)
                    log(f"[{task.id}] its change does not fit beside the others'; it will be built in the project")
                    continue
            _git(root, "-c", "user.name=localmotive", "-c", "user.email=localmotive@localhost", "commit", "-q",
                 "--allow-empty", "-m", f"{task.id}: done by {rows[-1].get('model', run.model)} in "
                 f"{rows[-1].get('attempts', 1)} attempt(s), beside other tasks")
            with run.journal.open("a") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            trace = lane / ".localmotive" / "trace.jsonl"
            if trace.exists():
                with (run.state / "trace.jsonl").open("ab") as f:
                    f.write(trace.read_bytes())
            mine = lane / ".localmotive" / "notes.md"
            more = mine.read_text(errors="replace")[had:] if mine.exists() else ""
            if more.strip():
                with notes.open("a") as f:
                    f.write(more if more.startswith("\n") else "\n" + more)
            log(f"[{task.id}] done in {rows[-1].get('seconds', took):.0f}s beside other tasks, "
                f"{rows[-1].get('attempts', 1)} attempt(s)")


def _run_tasks(run: "_Run", path: Path, only: str | None, recover: bool, log) -> int:
    root, proj = run.root, run.proj
    i = 0
    tried_beside: set[str] = set()
    run.later = not only and bool(proj.get("audit_later", True))
    if run.later:
        run.resume_audit()
    while True:
        if i >= len(run.tasks):
            run.settle_audit()          # the last task's audit is waited for: nothing is left to build meanwhile
        while run.fixes:
            run.tasks.insert(i, run.fixes.pop())
        if i >= len(run.tasks):
            break
        task = run.tasks[i]
        i += 1
        if only and task.id != only:
            continue
        rows = run.rows()
        if any(r["task"] == task.id and r.get("ok") for r in rows) and not only:
            log(f"[{task.id}] already done")
            continue
        if task.parallel and not only and _lanes(proj) > 1 and task.id not in tried_beside:
            done = {r["task"] for r in rows if r.get("ok")}
            group = []
            for t in run.tasks[i - 1:]:
                if not t.parallel:
                    break
                if t.id not in done:
                    group.append(t)
            tried_beside.update(t.id for t in group)
            if len(group) > 1:
                _run_group(run, path, group, log)
                i -= 1                  # what is done is skipped as done; the rest is built here, in order
                continue
        _, offset = _tokens_since(root, 0)
        t0 = time.monotonic()
        run.last_winner = run.model
        run.lane_usage = dict.fromkeys(run.lane_usage, 0)
        before = _fingerprint(root)
        ok, out, attempt = run.attempt_task(task)
        # A planning step whose sessions wrote part of the document and ran out goes on from what is there.
        for _ in range(int(proj.get("extra_rounds", 3)) if task.free_tests else 0):
            now_print = _fingerprint(root)
            if ok or now_print == before:
                break
            before = now_print
            log(f"[{task.id}] not accepted yet, but the files moved; another round on the work so far")
            ok, out, more = run.attempt_task(task)
            attempt += more
        # A large step that is visibly converging gets further rounds: its work stays in the files, and
        # stopping would only make a person restart the same command.
        best = _passed(out)
        for _ in range(int(proj.get("extra_rounds", 3))):
            if ok or task.free_tests or getattr(run, "claim", ""):
                break
            before = _fingerprint(root)
            log(f"[{task.id}] not passing yet ({best} tests pass); another round on the work so far")
            ok, out, more = run.attempt_task(task)
            attempt += more
            now = _passed(out)
            if not ok and now <= best and _fingerprint(root) == before:
                break
            if not ok and now < best:
                break
            best = max(best, now)
        how = ""
        if not ok and recover and not task.free_tests:
            claimed = getattr(run, "claim", "")
            if run.dispute(task, out):
                ok, how = True, " after the tests were corrected"
            elif claimed:
                # The claim was examined and not shared: the task goes on, and the session is told so.
                log(f"[{task.id}] reviewers do not share the claim of a faulty test; the task goes on")
                ok, out, more = run.attempt_task(task, extra=(
                    "An earlier session on this task stopped with the claim that a test is at fault:\n"
                    f"{claimed[:1500]}\nReviewers examined it and did not agree; the tests stand as they "
                    "are. Make the program pass them."))
                attempt += more
        if not ok and recover and not task.free_tests:
            if not out.startswith(_ACCEPTED_BUT) and out != _NO_CHANGE \
                    and sum(1 for r in rows if r.get("split") and task.id.startswith(r["task"] + "-")) < 3 \
                    and not task.id.endswith("-audit") and run.split(task, out):
                usage, _ = _tokens_since(root, offset)
                with run.journal.open("a") as f:
                    f.write(json.dumps({"task": task.id, "ok": False, "split": True, "attempts": attempt,
                                        "seconds": round(time.monotonic() - t0, 1), "ts": int(time.time()),
                                        **usage}) + "\n")
                _, _, run.tasks = load_plan(path)
                log(f"[{task.id}] split into smaller tasks: "
                    f"{', '.join(t.id for t in run.tasks if t.id.startswith(task.id + '-'))}")
                i = next((k for k, t in enumerate(run.tasks) if t.id.startswith(task.id + "-")), len(run.tasks))
                continue
        usage, _ = _tokens_since(root, offset)
        row = {"task": task.id, "ok": ok, "attempts": attempt, "seconds": round(time.monotonic() - t0, 1),
               "ts": int(time.time()), "model": run.last_winner, **usage,
               **{k: v for k, v in run.lane_usage.items() if v}}
        with run.journal.open("a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"[{task.id}] {'done' if ok else 'FAILED'}{how} in {row['seconds']}s, {attempt} attempt(s), "
            f"{usage['prompt_tokens']} prompt / {usage['output_tokens']} output tokens, {usage['tool_calls']} tool calls")
        if not ok:
            log(f"[{task.id}] stopping: later tasks build on this one. Check output:\n{out[-1500:]}")
            return 1
        _git(root, "add", "-A")
        _git(root, "-c", "user.name=localmotive", "-c", "user.email=localmotive@localhost",
             "commit", "-q", "-m", f"{task.id}: done by {run.last_winner} in {attempt} attempt(s){how}")
        (run.state / f"base-{task.id}.txt").unlink(missing_ok=True)
        (run.state / f"base-{task.id}.notes").unlink(missing_ok=True)
        (run.state / f"rejected-{task.id}.txt").unlink(missing_ok=True)
        run.prune_notes()
        for rep in compile_project(root, min_count=int(proj.get("script_min_count", 3))):
            log(f"[scripts] {rep['name']}: {'registered' if rep['registered'] else 'rejected'} "
                f"({rep['note']}; seen {rep['seen']}x) {rep['commands']}")
    if not only and any(not t.free_tests for t in run.tasks):
        results = run.final_probes()
        bad = [r for r in results if r["ok"] is False]
        if any(r["id"].startswith("found-") for r in bad):
            from .challenge import recheck              # found by the hunters, and possibly at odds with each other
            gone = recheck(root, [r for r in bad if r["id"].startswith("found-")], log)
            if gone:
                _git(root, "add", "--", "probes.toml")
                _git(root, "-c", "user.name=localmotive", "-c", "user.email=localmotive@localhost", "commit", "-q",
                     "-m", "probes: dropped " + ", ".join(sorted(gone)), "--", "probes.toml")
                head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
                if head:
                    (run.state / "owner-ref").write_text(head)
                results = [r for r in results if r["id"] not in gone]
                bad = [r for r in bad if r["id"] not in gone]
        for r in results:
            log(f"[probe {r['id']}] " + ("ok" if r["ok"] else "could not be judged: " + r["why"] if r["ok"] is None
                                         else "FAILED: " + r["why"][:600]))
        if bad:
            text = ("The owner's own checks of the finished program fail. Each runs the program on a real "
                    "input and looks at the result:\n\n" + "\n".join(
                        f"- {r['why'].strip()}" for r in bad) + "\n")
            (run.state / "probes-failed.txt").write_text(text)
            log(f"The build is done but {len(bad)} probe(s) fail; see .localmotive/probes-failed.txt "
                "(usable as a change request).")
            return 5
        (run.state / "probes-failed.txt").unlink(missing_ok=True)
    return 0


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
