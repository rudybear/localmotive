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


def _ext_path() -> str:
    env = os.environ.get("LOCALMOTIVE_PI_EXT")
    if env:
        return env
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pi" / "index.ts").exists():
            return str(parent / "pi" / "index.ts")
    raise FileNotFoundError("pi extension not found; set LOCALMOTIVE_PI_EXT to pi/index.ts")


def _env() -> dict:
    """Sessions and checks can call `localmotive` (for example `localmotive verify plan`)."""
    return {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}


def _run_check(cmd: str, cwd: Path, timeout_s: float = 900, mem: str | None = None) -> tuple[bool, str]:
    code, out, err = _run(["bash", "-c", cmd], cwd, timeout_s, mem, env=_env())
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
        tasks.append(Task(str(t["id"]), t["prompt"].strip(), check, int(t.get("attempts", proj.get("attempts", 3))),
                          float(t.get("timeout_s", proj.get("timeout_s", 1800))), t.get("critique"),
                          bool(t.get("free_tests", False)), t.get("context")))
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("task ids must be unique")
    return root, proj, tasks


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
Answer done=false only when a substantial part of the task is absent or faked, and say in under
150 words exactly what is missing."""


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


def _judge_image(image: Path, expect: str) -> tuple[bool | None, str]:
    """A vision model compares the picture with the owner's description. None: nobody could look."""
    import base64
    data = image.read_bytes()
    try:                                              # a smaller picture is read faster and as well
        from PIL import Image
        import io
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((768, 768))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        data = buf.getvalue()
    except Exception:
        pass
    content = [{"type": "text", "text": "The owner's description of what this picture must show:\n" + expect},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}]
    schema = {"type": "object", "required": ["sees", "matches"],
              "properties": {"sees": {"type": "string"}, "matches": {"type": "boolean"}}}
    for role in [r.strip() for r in os.environ.get("LOCALMOTIVE_VISION", "alt1,coder").split(",") if r.strip()]:
        try:
            v = json.loads(ask_model(role, _JUDGE, content, schema, 800, fallback=False))
            return bool(v["matches"]), str(v.get("sees", ""))[:500]
        except (ValueError, KeyError, TypeError):
            continue
    return None, "no vision model answered"


def run_probes(root: Path, only: set[str] | None = None, timeout_s: float = 600) -> list[dict]:
    """Run the owner's probes. Each result: id, ok (None when it could not be judged), why."""
    out_dir = root / ".localmotive" / "out" / "probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for p in load_probes(root):
        if only is not None and p["id"] not in only:
            continue
        for f in out_dir.glob(p["id"] + ".*"):
            f.unlink()
        cmd = p["run"].replace("{out}", str(out_dir)).replace("{id}", p["id"])
        ok, text = _run_check(cmd, root, float(p.get("timeout_s", timeout_s)))
        res: dict = {"id": p["id"], "ok": ok, "why": "" if ok else "the command failed:\n" + text[-800:]}
        if ok and p.get("image"):
            img = Path(p["image"].replace("{out}", str(out_dir)).replace("{id}", p["id"]))
            img = img if img.is_absolute() else root / img
            if not img.exists():
                res.update(ok=False, why=f"the command did not write {p['image']}")
            else:
                good, sees = _judge_image(img, p["expect"])
                res.update(ok=good, why=("" if good else f"the picture must show: {p['expect'].strip()}\n"
                                         f"A reviewer who looked at it sees: {sees}"))
        results.append(res)
    return results


def ask_model(role: str, system: str, text: str | list, schema: dict | None = None, max_tokens: int = 3000,
              fallback: bool = True) -> str:
    """One question to a role through the gateway. Returns the reply text ('' if nobody can answer)."""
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
                with urllib.request.urlopen(req, timeout=1800) as r:
                    choice = json.load(r)["choices"][0]
            except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError):
                break
            text = choice["message"].get("content") or ""
            if text.strip() or choice.get("finish_reason") != "length":
                return text
    return ""


def _read_files(root: Path, patterns: list[str], budget: int = 110_000) -> str:
    parts, left = [], budget
    for pat in patterns:
        for f in sorted(root.glob(pat)):
            if not f.is_file() or left <= 0:
                continue
            text = f.read_text(errors="replace")[:left]
            left -= len(text)
            parts.append(f"===== {f.relative_to(root)} =====\n{text}")
    return "\n\n".join(parts)


def _critique(root: Path, task: Task, log) -> str:
    """Notes from every reviewing role, asked at the same time (they run on different machines)."""
    c = task.critique or {}
    text = _read_files(root, list(c.get("files", [])))
    if not text:
        return ""
    ask = c.get("ask", "Review these files and list concrete problems, most serious first.")
    roles = c.get("roles") or [x.strip() for x in os.environ.get("LOCALMOTIVE_REVIEWERS", "review").split(",")
                               if x.strip()]
    with concurrent.futures.ThreadPoolExecutor(len(roles)) as pool:
        replies = list(pool.map(lambda r: ask_model(r, ask, text, fallback=False).strip(), roles))
    notes = [f"--- reviewer {n} ---\n{r[:int(9000 / len(roles))]}" for n, r in enumerate(replies, 1) if r]
    log(f"[{task.id}] {len(notes)} of {len(roles)} reviewers answered")
    return "\n\n".join(notes)


def _files_in_check(root: Path, check: str) -> list[str]:
    return [w for w in dict.fromkeys(re.findall(r"[\w./-]+\.\w+", check)) if (root / w).is_file()]


_DISPUTE = ("An implementation keeps failing its acceptance check. Decide where the fault "
            "is. Answer 'tests' only if a test contradicts the specification, expects a value "
            "that is miscalculated, or cannot pass for any correct implementation; name the test "
            "and say exactly what is wrong. Otherwise answer 'code'.")

_VERDICT = {"type": "object", "required": ["fault", "reason"],
            "properties": {"fault": {"type": "string", "enum": ["tests", "code"]}, "reason": {"type": "string"}}}


class _Run:
    """One plan run: sessions, checks, journal."""

    def __init__(self, path: Path, pi_bin: str | None, log):
        self.path, self.log = path, log
        self.root, self.proj, self.tasks = load_plan(path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pi = pi_bin or shutil.which("pi") or str(Path.home() / ".npm-global/bin/pi")
        self.state = self.root / ".localmotive"
        self.state.mkdir(exist_ok=True)
        self.base_print = ""
        self.journal = self.state / "work.jsonl"
        self.model = self.proj.get("model", "localmotive/coder")
        self.mem = self.proj.get("memory_max", "8G") or None
        self.check_timeout = float(self.proj.get("check_timeout_s", 300))
        self.last_winner = self.model

    def rows(self) -> list[dict]:
        return [json.loads(x) for x in self.journal.read_text().splitlines()] if self.journal.exists() else []

    def check(self, task: Task, cwd: Path | None = None) -> tuple[bool, str]:
        return _run_check(task.check, cwd or self.root, self.check_timeout, self.mem)

    def session(self, task: Task, prompt: str, cwd: Path | None = None, model: str | None = None,
                cancel: threading.Event | None = None) -> str:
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
        if (cwd / ".localmotive" / "notes.md").exists() and not own:
            attach.append("@.localmotive/notes.md")
        if self.proj.get("map", False):
            (cwd / ".localmotive" / "MAP.md").write_text(build_map(cwd) + "\n")
            attach.append("@.localmotive/MAP.md")
        code, pout, perr = _run([self.pi, "-e", _ext_path(), "--model", model or self.model, "--no-session", "-nc",
                                 "-p", *attach, prompt], cwd, task.timeout_s, self.mem,
                                env={**_env(), "LOCALMOTIVE_CHECK": task.check,
                                     "LOCALMOTIVE_CHECK_TIMEOUT": str(int(self.check_timeout))}, cancel=cancel)
        (cwd / ".localmotive").mkdir(exist_ok=True)
        (cwd / ".localmotive" / f"last-{task.id}.txt").write_text(pout[-8000:] + "\n--- stderr ---\n" + perr[-4000:])
        if code is None and not (cancel and cancel.is_set()):
            self.log(f"[{task.id}] agent stopped after {task.timeout_s:.0f}s ({model or self.model})")
        # The agent printed nothing and left an error: the model never answered (bad request, endpoint
        # down). Retrying the task cannot help, and its check must not be read as the model's result.
        if code not in (0, None) and not pout.strip() and perr.strip():
            return perr.strip().splitlines()[-1][:300]
        return ""

    # --- racing: the same attempt on several models at once, first passing check wins ----
    def racers(self, task: Task) -> list[str]:
        if task.free_tests:
            return []
        names = self.proj.get("racers")
        if names is None:
            names = [x for x in os.environ.get("LOCALMOTIVE_RACERS", "").split(",") if x.strip()]
        return [n.strip() for n in names] if shutil.which("rsync") else []

    def race(self, task: Task, prompt: str, others: list[str]) -> tuple[bool, str]:
        """Main model works in the project; each other model works on a copy. Returns the project's check."""
        skip = [f"--exclude={x}" for x in (".git", ".localmotive/race", *self.proj.get(
            "race_exclude", ["build", ".venv", "target", "__pycache__"]))]
        lanes = [(self.model, self.root)]
        for n, model in enumerate(others, 1):
            lane = self.state / "race" / str(n)
            lane.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", "--no-times", "--checksum", "--delete", *skip, f"{self.root}/", f"{lane}/"], check=False)
            lanes.append((model, lane))
        stop = threading.Event()

        def lap(model: str, cwd: Path) -> tuple[bool, str]:
            self.session(task, prompt, cwd, model, stop)
            return (False, "") if stop.is_set() else self.checked(task, cwd)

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
        return self.check(task)

    def checked(self, task: Task, cwd: Path | None = None) -> tuple[bool, str]:
        """The check, plus: when it already passed before the task began, a tree with no change is not a pass."""
        ok, out = self.check(task, cwd)
        if ok and self.base_print and _fingerprint(cwd or self.root) == self.base_print:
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
        bad = [r for r in run_probes(self.root, only=was) if r["ok"] is False]
        return "\n\n".join(f"Probe `{r['id']}`: {r['why']}" for r in bad)

    def protect(self) -> None:
        """What the owner supplied is put back as committed: sessions must not adjust it to pass."""
        for name in ("probes.toml", "samples", "probes"):
            if (self.root / name).exists():
                subprocess.run(["git", "checkout", "-q", "HEAD", "--", name], cwd=self.root, capture_output=True)

    def final_probes(self) -> list[dict]:
        """All probes, at the end of a build; remembers which pass so that later tasks may not break them."""
        if not load_probes(self.root):
            return []
        self.protect()
        results = run_probes(self.root)
        state = self.probe_state()
        state.update({r["id"]: True for r in results if r["ok"]})
        state.update({r["id"]: False for r in results if r["ok"] is False})
        (self.state / "probes.json").write_text(json.dumps(state))
        return results

    def second_reviewer(self) -> str:
        roles = [r.strip() for r in os.environ.get("LOCALMOTIVE_REVIEWERS", "review").split(",") if r.strip()]
        return next((r for r in roles if r != "review"), "coder")

    def audit(self, task: Task, role: str = "review") -> str:
        """After the check passes: does the change build what the task asks, or only satisfy the tests?
        Returns what is missing, or '' when the work stands (or nobody could judge)."""
        _git(self.root, "add", "-A", "-N", "--", ".", ":!.localmotive")
        diff = subprocess.run(["git", "diff", "HEAD", "--", ".", ":!.localmotive", ":!*.lock", ":!third_party",
                               f":!{os.path.relpath(self.path, self.root)}"],
                              cwd=self.root, capture_output=True, text=True, errors="replace").stdout
        if not diff.strip():
            return ""
        if len(diff) > 60_000:
            diff = diff[:45_000] + "\n... (diff cut) ...\n" + diff[-15_000:]
        reply = ask_model(role, _AUDIT, f"## Task\n{task.prompt}\n\n## Changes\n```diff\n{diff}\n```",
                          schema={"type": "object", "required": ["done", "missing"],
                                  "properties": {"done": {"type": "boolean"}, "missing": {"type": "string"}}},
                          max_tokens=1500, fallback=False)
        try:
            verdict = json.loads(reply)
        except ValueError:
            return ""
        return "" if verdict.get("done", True) else str(verdict.get("missing", "")).strip()[:1500]

    def attempt_task(self, task: Task, extra: str = "") -> tuple[bool, str, int]:
        """Fresh sessions until the check passes or attempts run out. Returns (ok, check output, attempts)."""
        ok, out, attempt = False, "", 0
        # Unfinished work from an interrupted run: tell the first attempt how its check fails.
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!.localmotive"], cwd=self.root,
                               capture_output=True, text=True).stdout.strip()
        leftover = self.check(task)[1] if dirty else ""
        review = _critique(self.root, task, self.log) if task.critique else ""
        rules = _RULES if not task.free_tests else _RULES.replace(
            "- Do not change, delete or skip existing tests to make them pass. Fix the code.\n", "")
        # A check that passes before any work measures nothing about this task (groundwork steps, loose
        # checks): then an unchanged tree is not accepted, except on the last attempt.
        prepass = not task.free_tests and not dirty and self.check(task)[0]
        before_print = ""
        for attempt in range(1, task.attempts + 1):
            self.base_print = _fingerprint(self.root) if prepass and attempt < task.attempts else ""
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
            if attempt > 1 or leftover:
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
                ok, out = self.checked(task)
            if ok and not task.free_tests and self.proj.get("audit", True):
                missing = self.audit(task)
                if missing and attempt >= task.attempts:
                    # Last attempt: a second reviewer decides. If both find the work faked, the task fails
                    # with the finding as its output, so that recovery splits it instead of accepting it.
                    second = self.audit(task, role=self.second_reviewer())
                    if not second:
                        self.log(f"[{task.id}] audit finding not confirmed by a second reviewer; accepted")
                        with (self.state / "notes.md").open("a") as f:
                            f.write(f"- {time.strftime('%Y-%m-%d')}: runner: task `{task.id}` was accepted "
                                    f"although one reviewer found it incomplete: {missing[:400]}\n")
                        missing = ""
                    else:
                        missing += "\nSecond reviewer: " + second
                if missing:
                    self.log(f"[{task.id}] check passes, but the audit finds the work incomplete: {missing[:300]}")
                    ok, out = False, ("The check passes, but a reviewer who compared the task with the changes "
                                      "found that the work is not really done:\n" + missing +
                                      "\nBuild what is missing; do not merely report it.")
                    if attempt >= task.attempts:
                        break
                    continue
            if ok and not task.free_tests:
                broken = self.regressions()
                if broken:
                    self.log(f"[{task.id}] check passes, but it broke what worked before: {broken[:300]}")
                    ok, out = False, ("The check passes, but the program no longer does something it did "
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
                break
            self.log(f"[{task.id}] check failed")
        return ok, out, attempt

    # --- recovery: when a task has used all its attempts ---------------------------------
    def dispute(self, task: Task, out: str) -> bool:
        """Ask the reviewer whether the tests or the code are at fault; repair the tests if it is them."""
        files = _files_in_check(self.root, task.check)
        text = (f"Task:\n{task.prompt}\n\nCheck command: {task.check}\n\nEnd of its output after "
                f"{task.attempts} failed attempts:\n{out[-5000:]}\n\n"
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
            second = json.loads(ask_model(self.second_reviewer(), _DISPUTE, text, _VERDICT, 1500, fallback=False))
        except ValueError:
            second = {}
        if second.get("fault") != "tests":
            self.log(f"[{task.id}] a second reviewer does not find the tests at fault; they stay as they are")
            return False
        fix = Task(task.id, task.prompt, task.check, 2, task.timeout_s, None, True)
        ok, _, _ = self.attempt_task(fix, extra=(
            "This task failed repeatedly and a reviewer believes the acceptance tests are at fault:\n"
            f"{verdict.get('reason')}\n\nCheck that claim against the specification. If a test really "
            "contradicts the specification or expects a miscalculated value, correct that test and say so "
            "in a comment next to it. Change nothing else in the tests and never weaken a test that agrees "
            "with the specification. Then finish the task."))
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
    i = 0
    while i < len(run.tasks):
        task = run.tasks[i]
        i += 1
        if only and task.id != only:
            continue
        rows = run.rows()
        if any(r["task"] == task.id and r.get("ok") for r in rows) and not only:
            log(f"[{task.id}] already done")
            continue
        _, offset = _tokens_since(root, 0)
        t0 = time.monotonic()
        run.last_winner = run.model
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
            if ok or task.free_tests:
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
            if run.dispute(task, out):
                ok, how = True, " after the tests were corrected"
            elif sum(1 for r in rows if r.get("split") and task.id.startswith(r["task"] + "-")) < 3 \
                    and run.split(task, out):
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
               "ts": int(time.time()), "model": run.last_winner, **usage}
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
        for rep in compile_project(root, min_count=int(proj.get("script_min_count", 3))):
            log(f"[scripts] {rep['name']}: {'registered' if rep['registered'] else 'rejected'} "
                f"({rep['note']}; seen {rep['seen']}x) {rep['commands']}")
    if not only and any(not t.free_tests for t in run.tasks):
        results = run.final_probes()
        bad = [r for r in results if r["ok"] is False]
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
