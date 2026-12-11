"""Planner: turn a goal written by a person into a specification, acceptance tests and a task plan.

Everything is written by the fleet's own models. The stages are ordinary runner tasks, each
with a mechanical check, and a second model (the `review` role) reads the result of each
stage before it is revised. The person supplies only the goal file.
"""
from __future__ import annotations

import json
import os
import re
import time
import shutil
import tomllib
import subprocess
from pathlib import Path

from .proc import run
from .work import load_plan, load_probes

_TOOLS = ["gcc", "g++", "clang", "clang++", "cmake", "ninja", "make", "meson", "pkg-config", "python3", "uv",
          "pip", "node", "npm", "cargo", "rustc", "go", "java", "javac", "dotnet", "zig", "git", "curl", "wget",
          "glslc", "glslangValidator", "vulkaninfo", "nvidia-smi", "nvcc", "docker", "sqlite3", "ffmpeg",
          "xvfb-run", "valgrind", "gdb"]


def _out(cmd: list[str], timeout: float = 15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def preflight() -> list[str]:
    """Things wrong with this machine that would send a plan down the wrong road."""
    bad = []
    if Path("/proc/driver/nvidia/version").exists() and shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if r.returncode != 0:
            bad.append("an NVIDIA GPU driver is loaded but `nvidia-smi` fails ("
                       + (r.stdout or r.stderr).strip().splitlines()[0][:160]
                       + "). New programs cannot use the GPU until this is fixed, usually by a reboot after "
                         "a driver update.")
    return bad


def probe_environment() -> str:
    """Facts about this machine, gathered without any model."""
    lines = ["# This machine", "", "Gathered automatically. Check anything you depend on by running it.", ""]
    lines.append(f"- OS: {_out(['uname', '-srm'])}")
    rel = Path("/etc/os-release")
    if rel.exists():
        m = re.search(r'PRETTY_NAME="?([^"\n]+)', rel.read_text())
        if m:
            lines.append(f"- Distribution: {m.group(1)}")
    lines.append(f"- CPU cores: {os.cpu_count()}")
    mem = re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()) if Path("/proc/meminfo").exists() else None
    if mem:
        lines.append(f"- Memory: {int(mem.group(1)) // 1048576} GB")
    root = subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0 if shutil.which("sudo") else False
    lines.append(f"- Root access: {'yes (sudo without password)' if root else 'no: nothing can be installed system-wide'}")
    net = subprocess.run(["curl", "-sI", "-m", "8", "https://github.com"], capture_output=True).returncode == 0 \
        if shutil.which("curl") else False
    lines.append(f"- Internet: {'reachable (source can be fetched into the project)' if net else 'not reachable'}")
    lines.append(f"- Display: {'DISPLAY=' + os.environ['DISPLAY'] if os.environ.get('DISPLAY') else 'none set (headless)'}")
    gpu = _out(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if gpu and not preflight():
        lines.append(f"- GPU: {gpu.splitlines()[0]}")
    vk = _out(["vulkaninfo", "--summary"])
    if vk:
        devs = re.findall(r"deviceName\s+=\s+(.+)", vk)
        api = re.findall(r"apiVersion\s+=\s+(\S+)", vk)
        lines.append(f"- Vulkan devices: {'; '.join(devs)} (API {', '.join(sorted(set(api)))})")
    lines += ["", "## Tools on PATH", ""]
    have, missing = [], []
    for t in _TOOLS:
        path = shutil.which(t)
        if not path:
            missing.append(t)
            continue
        ver = _out([t, "--version"], 8).splitlines()
        have.append(f"- `{t}`: {ver[0][:90] if ver else path}")
    lines += have + ["", "Not found: " + ", ".join(missing)]
    libs = _out(["pkg-config", "--list-all"])
    if libs:
        names = sorted(x.split()[0] for x in libs.splitlines() if x.strip())
        lines += ["", "## Development libraries known to pkg-config", "", ", ".join(names)[:6000]]
    return "\n".join(lines) + "\n"


_EXPECT = """The owner's request is {where}. Before anything is designed, write `{file}`: the list of
what someone who knows this field well expects when they read that request. Include what the words
imply by convention even though the request does not spell it out: for a named file format, the
parts of the format such a program must honour; for a named technique, all of its standard
components and the inputs it needs; what any user of such a program takes for granted.

{scope}
- Do not open SPEC.md, the source or any other file. Do not consider how hard anything is, what
  this machine has, or what an existing program or its specification leaves out; that comes later.
  The list says what is wanted, never what is left out.
- Format: one line each, `- E-1 — text`, between {lo} and 40 lines, most important first, each
  concrete enough that one could check whether a program has it. Nothing else in the file.
- This session only writes that file."""

_EXPECT_ASK = """The owner's request is {where}. The other file lists what an expert expects of a program
that fulfils the request. List what is missing from the list, at most {cap} points, numbered: standard
components of the techniques the request names, parts of the formats it names, inputs real-world
files of that kind carry, things any user would take for granted. Also name entries that are weaker
than what the owner's words mean, and entries that exclude, postpone or make optional something
the words imply. Do not comment on difficulty.{limit}"""

_EXPECT_REVISE = """Revise `{file}`. A reviewer compared it with the owner's request; the notes are below. Add
each point that holds as a new `- E-n — text` line and strengthen entries the reviewer found
weakened. Keep the format; at most 45 lines."""

_EXPECT_SPEC = """
- `{file}` lists what the owner expects. Every entry must be specified and have acceptance
  criteria. When the spec is written, append to each line of that file the criteria that check
  it, as ` => AC-12, AC-13`. Only an entry that cannot work on this machine at all may get
  ` => excluded: reason` instead; difficulty, size, and anything an earlier `## Out of scope`
  list says are not reasons, and at most one entry in five may be excluded."""


def _expect_file(project: Path) -> str:
    ch = _change_state(project)
    return f".localmotive/expectations-c{ch['n']}.md" if ch else ".localmotive/expectations.md"


_SCOPE_NEW = """- Read the request as addressed to a complete program of its kind, not to the present state of
  this one. Whatever the named technique consumes in real-world files is expected: for a material
  model, every map and factor the format defines for it and the vertex data it needs; for a
  lighting method, its inputs and all of its terms."""

_SCOPE_CHANGE = """- This is a change to a program that exists. The list is as long as the request: one line for each
  thing the owner asks, in the owner's sense, and a line for something the words imply only where
  the owner would call the change unfinished without it. Do not add features, safeguards or
  options the request does not ask for: every line becomes specification, tests and build work,
  and a small request must stay a small job."""

_LIMIT_CHANGE = """ This is a change to an existing program: name only what the owner would miss when
trying the finished change, not what would make it more complete. If nothing is missing, say so."""


def _expect_tasks(prefix: str, file: str, where: str) -> list[str]:
    only_goal = '[[task]]\ncontext = ["GOAL.md"]\n'
    change = bool(prefix)
    return [_task(prefix + "expectations", "localmotive verify expectations --dir .",
                  _EXPECT.format(file=file, where=where, lo=3 if change else 12,
                                 scope=_SCOPE_CHANGE if change else _SCOPE_NEW)).replace("[[task]]\n", only_goal, 1),
            _task(prefix + "expectations-review", "localmotive verify expectations --dir .",
                  _EXPECT_REVISE.format(file=file),
                  (["GOAL.md", file], _EXPECT_ASK.format(where=where, cap=5 if change else 15,
                                                         limit=_LIMIT_CHANGE if change else ""))
                  ).replace("[[task]]\n", only_goal, 1)]


_FEASIBILITY = """You are the architect. Read GOAL.md (the owner's request, in their own words) and
.localmotive/environment.md (what this machine has). Before anything is specified, find out what
can actually be built here, and write the findings to `.localmotive/feasibility.md`.

- First create `.localmotive/feasibility.md` with the questions you intend to answer (which
  language and build system, which third-party code and where it comes from, whether the key
  API or device the goal demands works on this machine). Then answer them one at a time and
  update the file after each answer, so nothing is lost if the session ends.
- Answer each question with the smallest experiment that settles it, for example a short program
  compiled and run against the key library or API. Do the experiments in `.localmotive/scratch/`,
  not elsewhere. At most 20 commands in total; stop experimenting when the choices are settled.
- Do not replace a technology the goal requires with an easier one. If the required technology
  works here, say how you proved it; if something is missing, say what and how to get it into
  the project without root (source fetched into `third_party/`).
- The file ends with a section `## Decisions`: language, build system, each dependency with the
  exact place and version to fetch it from, and how the program can be run and checked with no
  person and no window. Under 120 lines. Do not write SPEC.md in this session."""

_SPEC = """You are the architect. Read GOAL.md (the owner's request, in their own words),
.localmotive/environment.md (what this machine has) and .localmotive/feasibility.md (what was
tried here and decided). Write SPEC.md: the specification that later sessions, which will not see
this conversation, implement and test against. This session writes; the experiments are done.

- Start by creating SPEC.md with all the required section headings, then fill the sections one
  edit at a time. Do not run experiments; rely on feasibility.md.
- Be faithful to GOAL.md. Every requirement stated there is a hard requirement in the spec.
  Do not replace a required technology with an easier one.
- Specify the program the owner would recognise as what they asked for: the features someone
  who knows the field expects of such a program by default, working on real-world inputs, with
  no artificial size caps. The mode that scripts can check is an addition to the program the goal
  describes, never a replacement for it (an interactive program stays interactive).
- Third-party source is fetched into `third_party/` by an idempotent `./setup.sh`; nothing is
  installed system-wide. `./build.sh` builds everything, prints little on success and exits
  non-zero on failure. Specify both scripts' behaviour; do not write them now.
- Everything must be checkable by a script with no person present. Define the automatable
  interface exactly: a headless or batch mode, command-line options, exit codes, output files and
  their formats, and a machine-readable report of what the program did.
- Specify behaviour precisely enough that two engineers would produce the same observable
  result: formulas, conventions, coordinate systems, units, defaults and edge cases. Where the
  goal leaves a choice open, make the simplest choice that honours the goal and write it down.
- Required sections, with these exact headings: `## Overview`, `## Build`, `## Interface`,
  `## Behaviour`, `## Acceptance criteria` (statements a test can check, each written as
  `- AC-7 [S3] — text`, where S3 is the number of the build stage it belongs to; at least 20; most of them must test
  the substance of the program's output, not its plumbing: for every core feature at least one
  criterion with a concrete small input and the exact output values it must produce, worked out
  from the formulas in Behaviour), `## Build stages` (6 to 14 stages from an empty
  skeleton to the complete program, each written as `- S3 — title: what it adds`, the hardest
  parts cut finest), `## Out of scope`.
- The stages are built and tested one after another, so each must be verifiable through the
  automatable interface as it exists when only that stage and the earlier ones are built. Say
  for each stage what the program can already do and report at that point (for example which
  parts of the report exist), give every stage at least two acceptance criteria, and make sure
  no criterion of stage k needs anything from a later stage. A criterion that needs the whole
  program belongs to the last stage that it needs.
- At most 600 lines."""

_SPEC_REVIEW_ASK = """You are reviewing a specification before any code is written. GOAL.md is what the
owner asked for. List concrete problems in SPEC.md, most serious first, at most 15, numbered:
requirements of the goal that are missing or weakened; behaviour left so open that a test could not
be written from the text; statements no script could check; choices unlikely to work on the machine
described in environment.md; contradictions; build stages that are too large for one working
session of a few hundred lines. Quote the passage each point is about. Do not rewrite the spec."""

_REVIEW_EXPECT = """ The expectations file lists what the owner expects, each entry followed by the
criteria said to check it: also report entries that the spec weakens, whose named criteria do not
really check them, or that are excluded for a reason other than impossibility on this machine."""

_SPEC_REVISE = """Revise SPEC.md. A reviewer has read it against GOAL.md; the notes are below. Fix every
point that holds, keep the required section headings, keep it under 600 lines, and keep it
faithful to GOAL.md. Edit the file in place; do not start over."""

_TEST_RULES = """- Tests are pytest files under `tests/` that drive the built program from outside (subprocess,
  files it reads and writes), whatever language the program is in.
- Inputs are generated by the tests themselves from code, never downloaded and never binary files
  committed by hand. Choose inputs for which the right answer is obvious and exact, and derive each
  expected value from the spec in a comment next to it. Allow for rounding with a small tolerance
  unless the spec demands exact bytes.
- A test must not be able to pass before its feature exists.
- Assert what the criterion states and nothing incidental. Not: that `git status` is clean, that
  stderr is empty, an exact pointer position, the text of source files or of SPEC.md, the output of
  `localmotive verify`, that no other process exists. Such assertions fail correct programs.
- A test must not depend on another test having run, and writes its files under pytest's
  `tmp_path`, never under fixed names in /tmp.
- A threshold (pictures "equal" or "different", a tolerance) comes from a measurement you made:
  the value for a pair that must match and for the nearest pair that must not, both written in a
  comment, the threshold well between them.
- Wait for conditions (the window exists, the picture stopped changing) with a time limit; do not
  sleep for fixed times.
- Do not implement the program. Keep each write under 250 lines."""

_HELPERS = """Write the shared support code for the acceptance tests of SPEC.md; the test files
themselves are written by later sessions, one build stage each, and all of them will import this.

- `tests/helpers.py`: run the program and capture exit code, stdout and stderr; build every kind
  of input the acceptance criteria mention from code (one function per kind, parameters for what
  varies); read and decode every output format the spec defines. `tests/conftest.py` for fixtures.
- `pyproject.toml` (name, version, requires-python, dependencies with pytest and whatever the
  helpers import) so that `uv run pytest` works; run `uv lock`.
- Prove the helpers work: call each input builder from a scratch script, inspect the result (for
  example parse the file you generated), then delete the scratch script.
""" + _TEST_RULES

_STAGE_TESTS = """Write `tests/test_{num:02d}_<short_name>.py`: the acceptance tests for build stage {num} of
SPEC.md. Cover exactly these criteria: {criteria}. The label of every criterion must be in the
docstring of a test that checks it. One test may check several criteria that the same run of the
program settles: starting the program is the expensive part, so share runs, and do not test the
same thing twice.

- Read those criteria and the Behaviour they refer to in SPEC.md, and read `tests/helpers.py`
  first. Use the helpers; add to them when something is missing (do not break what other test
  files use).
- Leave other stages' criteria to their own sessions.
- These tests will be run when only stages 1 to {num} are built. They must not require anything
  that SPEC.md assigns to a later stage (later options, later report fields, later output files).
- They are run again after every later stage, for as long as the program lives. Test what stage
  {num} adds, never that something a later stage adds is still absent (an empty page body, an
  option that is refused, a field that is missing): such a test fails as soon as the program grows.
- The file must be collected without error: `uv run pytest --collect-only -q`.
""" + _TEST_RULES

_TESTS_REVIEW_ASK = """You are reviewing acceptance tests against a specification before any code is
written. List concrete problems, most serious first, at most 15, numbered. Look for: an expected
value that contradicts the spec or is miscalculated (redo the arithmetic); a test that depends on
behaviour the spec does not define; a test that could pass without the feature being implemented, above all one that
only reads what the program reports about itself (a field in a report, a printed line) where it
could measure the produced output (the file, the pixels, the values);
a test of something the program shows a person (a window, a page) that never looks at what is really
shown (a capture of the screen) and accepts an exit code, a frame count or the program's own buffer;
acceptance criteria with no test; helper code that builds an invalid input; a test in the file
for stage k (`test_0k_...`) that can only pass once a later build stage exists. Name the test function
for each point and say what the correct expectation is."""

_TESTS_REVISE = """Revise the tests under tests/. A reviewer compared them with SPEC.md; the notes are
below. For each point that holds, correct the test (redo the calculation yourself and show it in
the comment). If the spec itself is ambiguous on a point, fix SPEC.md so that it is exact. Tests
must still be collected without error."""

_PLAN = """Write `plan.toml`: the task list that fresh sessions will carry out one at a time. Each
session sees only SPEC.md and its own task text, so the text must stand on its own.

Format:

    [project]
    dir = "."
    model = "localmotive/coder"
    context = ["SPEC.md"]
    attempts = 3
    timeout_s = 1800
    check_timeout_s = 600
    memory_max = "16G"
    regress = "./build.sh && uv run pytest -q -x"
    rules = "The tests under tests/ are the acceptance tests. Never edit, skip or delete them."

    [[task]]
    id = "short-name"
    check = "./build.sh && uv run pytest -q -x tests/test_01_skeleton.py"
    prompt = \"\"\"
    What to build, which SPEC sections define it, which test file to read first, what to leave
    for later tasks, and the pitfalls you can foresee.
    \"\"\"

- One task per build stage of SPEC.md, in order; split a stage that needs more than about 400
  new lines. Between 6 and 20 tasks.
- The first task creates `setup.sh`, `build.sh` and a skeleton that builds and runs.
- Each check builds, then runs only that stage's own test file (two tasks that share a stage's
  file each select their tests with `-k`). A check is run many times, so it must be quick. Every file
  `tests/test_*.py` must appear in some check.
- `regress` in `[project]` is the whole suite. The runner runs it once each time a task's own check
  has passed, leaving out the tests of tasks not built yet; a task that breaks an earlier test is
  not accepted. Do not repeat earlier test files in a task's check.
- Verify with `localmotive verify plan --dir .` before you stop."""


def write_bootstrap(project: Path, goal: Path, model: str = "localmotive/coder") -> Path:
    """Create the project directory and the plan that produces SPEC.md, the tests and plan.toml."""
    project.mkdir(parents=True, exist_ok=True)
    state = project / ".localmotive"
    state.mkdir(exist_ok=True)
    if not (project / "GOAL.md").exists():
        shutil.copyfile(goal, project / "GOAL.md")
    (state / "environment.md").write_text(probe_environment())
    if not (project / ".gitignore").exists():
        (project / ".gitignore").write_text(
            ".localmotive/*\n!.localmotive/scripts/\n!.localmotive/environment.md\n.venv/\n__pycache__/\nbuild/\n")

    def task(tid: str, check: str, prompt: str, critique: tuple[list[str], str] | None = None) -> str:
        t = f"[[task]]\nid = \"{tid}\"\nfree_tests = true\ncheck = \"{check}\"\nprompt = \'\'\'\n{prompt}\n\'\'\'\n"
        if critique:
            files = ", ".join(f'"{f}"' for f in critique[0])
            t += f"[task.critique]\nfiles = [{files}]\nask = \'\'\'\n{critique[1]}\n\'\'\'\n"
        return t

    ex = ".localmotive/expectations.md"
    plan = "\n".join([
        f'[project]\ndir = ".."\nmodel = "{model}"\ncontext = ["GOAL.md", ".localmotive/environment.md", "{ex}", ".localmotive/feasibility.md", "SPEC.md"]\n'
        'attempts = 3\ntimeout_s = 1800\ncheck_timeout_s = 600\nmemory_max = "16G"\nrecover = false\n',
        *_expect_tasks("", ex, "GOAL.md"),
        task("feasibility", "localmotive verify feasibility --dir .",
             _FEASIBILITY + f"\n- `{ex}` lists what the owner expects; settle whatever those entries need."),
        task("spec", "localmotive verify spec --dir .", _SPEC + _EXPECT_SPEC.format(file=ex)),
        task("spec-review", "localmotive verify spec --dir .", _SPEC_REVISE,
             (["GOAL.md", ".localmotive/environment.md", ex, "SPEC.md"], _SPEC_REVIEW_ASK + _REVIEW_EXPECT)),
    ])
    path = state / "bootstrap.toml"
    path.write_text(plan)
    return path


_SCREEN_NOTE = (
    "\n- This program shows its result in a window, and the owner checks the window on the real display. "
    "A test of what the window shows must capture the display, not read the program's own buffer, saved "
    "picture or report. Capture with `localmotive screen --id <X11 window id> --out file.png` (or "
    "`--title <window title>`); it exits 0 and writes a PNG of the window's area. It first brings the "
    "window to the front: other windows are open on this desktop, and a plain `import -window` of a "
    "covered window returns the window that covers it. Tests and sessions run on a display of their "
    "own (a nested X server; `DISPLAY` is already set to it): nothing else is on it, and it has no window "
    "manager, so windows have no frame and no window-manager behaviour exists (no activation, no "
    "`_NET_CLIENT_LIST`, no interactive resize). Find the program's window by the process id you started, "
    "and give it the keyboard focus yourself (`XSetInputFocus`) before sending keys. A test of how the window answers the mouse must "
    "use the real mouse: `localmotive screen --id <id> --drag x1,y1,x2,y2 [--button N] [--out file.png]` "
    "drags the real pointer inside the window (fractions 0..1 of its width and height; it puts the "
    "pointer back, and with --out captures the display after the drag). Run one window of the program at a time, and "
    "close it before the test ends.")


def _samples_note(project: Path) -> str:
    return _files_note(project) + (_SCREEN_NOTE if any(p.get("window") for p in load_probes(project)) else "")


def _files_note(project: Path) -> str:
    """Real input files the owner put in `samples/`: specifications and tests must use them."""
    d = project / "samples"
    names = sorted(f.name for f in d.iterdir() if f.is_file()) if d.is_dir() else []
    if not names:
        return ""
    return ("\n- `samples/` holds real input files supplied by the owner (" + ", ".join(names[:12]) + "). The "
            "program is judged on what it does with files like these, not only with small made-up inputs: "
            "where this stage changes what such a file produces, say what must be observable in the "
            "program's output for it, and test that by running the program on the file and measuring the "
            "output itself (its values, its pixels), never only a field the program reports about itself.")


def _task(tid: str, check: str, prompt: str, critique: tuple[list[str], str] | None = None,
          only: list[str] | None = None, stages: list[int] | None = None, parallel: bool = False) -> str:
    t = f"[[task]]\nid = \"{tid}\"\nfree_tests = true\ncheck = \"{check}\"\n" + ("parallel = true\n" if parallel else "")
    if only:
        t += "only = [" + ", ".join(f'"{o}"' for o in only) + "]\n"
    t += f"prompt = \'\'\'\n{prompt}\n\'\'\'\n"
    if critique:
        files = ", ".join(f'"{f}"' for f in critique[0])
        t += f"[task.critique]\n" + (f"stages = {list(stages)}\n" if stages else "") + f"files = [{files}]\nask = \'\'\'\n{critique[1]}\n\'\'\'\n"
    return t


def criteria_by_stage(spec: str) -> dict[int, list[str]]:
    """{stage number: [AC labels]} from the spec's acceptance criteria; stage 0 holds untagged ones."""
    part = spec.split("## Acceptance criteria", 1)[-1].split("\n## ", 1)[0]
    out: dict[int, list[str]] = {}
    seen = set()
    for m in re.finditer(r"\bAC-(\d+)\b(.{0,40})", part):
        label = f"AC-{m.group(1)}"
        if label in seen:
            continue
        seen.add(label)
        tag = re.search(r"(?:\bstage\s*|\bS)(\d+)\b", m.group(2), re.I)
        out.setdefault(int(tag.group(1)) if tag else 0, []).append(label)
    return dict(sorted(out.items()))


def write_tests_plan(project: Path, model: str = "localmotive/coder") -> Path:
    """Second planning phase, derived from the finished spec: helpers, one test task per stage, review, plan."""
    spec = (project / "SPEC.md").read_text()
    parts = [f'[project]\ndir = ".."\nmodel = "{model}"\ncontext = ["SPEC.md"]\n'
             'attempts = 3\ntimeout_s = 1800\ncheck_timeout_s = 600\nmemory_max = "16G"\nrecover = false\n',
             _task("tests-helpers", "localmotive verify helpers --dir .", _HELPERS)]
    for num, labels in criteria_by_stage(spec).items():
        parts.append(_task(f"tests-s{num}", f"localmotive verify tests --dir . --stage {num}",
                           _STAGE_TESTS.format(num=num, criteria=", ".join(labels)) + _samples_note(project), parallel=True))
    parts += [_task("tests-review", "localmotive verify tests --dir .", _TESTS_REVISE,
                    (["SPEC.md", "tests/*.py"], _TESTS_REVIEW_ASK)),
              _task("plan", "localmotive verify plan --dir .", _PLAN)]
    path = project / ".localmotive" / "bootstrap2.toml"
    path.write_text("\n".join(parts))
    return path


# --- changing a program that this pipeline already built ----------------------------------------

_CH_FEASIBILITY = """You are the architect of an existing, working program: SPEC.md describes it, the
code and its acceptance tests are in this directory, and .localmotive/notes.md holds what earlier
sessions learned. The owner now asks for a change: the section `## Change request {n}` at the end
of GOAL.md. Find out what the change needs on this machine and append a section `## Change {n}`
to `.localmotive/feasibility.md` (keep everything already in that file).

- Read the request, then the parts of SPEC.md and of the source that it touches. First append the
  heading and the questions you intend to answer (which techniques and formulas, which data the
  change needs and where it comes from, which third-party code, whether the key API works here,
  how each new feature can be checked by a script with exact numbers). Answer them one at a time
  and update the file after each answer.
- Answer each question with the smallest experiment that settles it, in `.localmotive/scratch/`.
  At most 20 commands in total.
- Take the request at full strength: what someone who knows the field means by those words.
  Do not replace what is asked with an easier approximation.
- The section ends with `### Decisions for change {n}`: each technique with its exact formula or
  reference, each dependency with the exact place to fetch it from, and how the result is checked
  with no person present. Under 120 lines for the section. Do not edit SPEC.md in this session."""

_CH_STAGES = """You are the architect of an existing, working program. The owner asks for a change: the section
`## Change request {n}` at the end of GOAL.md. `{ex}` lists what the owner expects of it, and
`.localmotive/feasibility.md` (section `## Change {n}`) holds what was tried and decided. In this
session you only cut the work into build stages; later sessions specify each stage in detail.
The experiments are done: do not run any, and look nothing up.

1. In SPEC.md, section `## Build stages`: stages S1 to S{last_stage} are built and stay as they
   are. Add new stages numbered from S{next_stage}, each one line or two written as
   `- S{next_stage} — title: what it adds and what the program can do and report once it is built`.
   As few stages as the change needs, from 1 to 10. Every stage costs a specification, a test file
   and a build session, so a change one programmer would make in one sitting (one feature, up to
   a few hundred new lines) is ONE stage, and its tests belong to that stage, never to a stage of
   their own. Add a stage only for a part that is itself a few hundred lines and can be built and
   tested before the rest exists; order them so each can be tested when only it and the earlier
   ones exist.
2. In SPEC.md, section `## Out of scope`: remove everything the expectations now ask for.
3. In `{ex}`: append to every line the new stage that delivers it, as ` => S{next_stage}`. Every
   entry must be delivered. Only an entry that cannot work on this machine at all may get
   ` => excluded: reason` instead; difficulty, size, and the earlier Out of scope list are not
   reasons, and at most one entry in five may be excluded.
Change nothing else in SPEC.md. Run `localmotive verify change-stages --dir .` before you stop."""

_CH_SPEC_STAGE = """You are the architect of an existing, working program that is being changed (the section
`## Change request {n}` at the end of GOAL.md). SPEC.md already lists the new build stages. In this
session you specify one of them, S{num}, in SPEC.md, so that later sessions, which will not see
this conversation, can write its tests and its code. The experiments are done
(`.localmotive/feasibility.md`, section `## Change {n}`): run none, and look up at most five facts.

The stage: {stage_line}

It must deliver these expectations of the owner, in full:
{expect}

- Add a subsection `### S{num} — title` at the end of `## Behaviour` (and extend `## Interface`
  for any new option, file or report field). Be precise enough that two engineers would produce
  the same numbers: formulas, conventions, units, defaults, edge cases, what the report says.
- Add acceptance criteria at the end of `## Acceptance criteria`, numbered after the highest
  AC number now in SPEC.md and written as `- AC-n [S{num}] — text`: at least one for each
  expectation above and at least three in all. A criterion states one observable result in one
  or two sentences; it is not a test script (no step lists, no file names, no machine details),
  and two criteria that the same observation settles are one criterion. Aim for at most eight
  for this stage. Most must pin the substance with a concrete small
  input and the exact output values worked out from the formulas; all must be checkable by a
  script when only stages up to S{num} are built.
- If this stage alters the expected result of an existing criterion, delete that criterion and
  write the new expectation as one of this stage's criteria. Leave the others word for word.
- Then, in `{ex}`, add the labels of the criteria that check each of the entries above to its
  line, so that it ends ` => S{num}: AC-n, AC-m`.
- Write first. Your first tool calls are the edits to SPEC.md: the subsection, then the
  criteria, then the labels, in several edits rather than one huge one. Sessions that began by
  checking numbers ran out of room before writing anything. If `.localmotive/handoff.md`
  describes text that was planned but not written, write that text now.
- Expected values in criteria must be ones you can derive by hand from the formulas: special
  cases with a closed form (a constant input, a factor of 0 or 1, a single texel, an axis-aligned
  direction), exact structural facts (sizes, counts, fields), and properties (bounds, symmetry,
  monotonic change, equality or a stated difference between two runs). Do not put in a number
  that needs a program to compute, and do not write programs in this session.
- Run `localmotive verify spec-stage --dir . --stage {num}` before you stop."""

_CH_SPEC_REVIEW_ASK = """You are reviewing the revision of a specification of an existing program before any
code is changed. The owner's request is the last `## Change request` section of GOAL.md. List
concrete problems in SPEC.md, most serious first, at most 15, numbered: parts of the request that
are missing, weakened or approximated by something easier; new behaviour left so open that a test
could not be written from the text; wrong formulas; statements no script could check; old
acceptance criteria that the new behaviour contradicts but that are still there; new build stages
that are too large for one session, or that cannot be tested before a later stage exists. Quote
the passage each point is about. Do not rewrite the spec."""

_CH_PLAN = """The program described by SPEC.md exists and passes its tests up to build stage S{last_stage}.
SPEC.md now has new stages from S{next_stage} on, and their acceptance tests are written
(`tests/test_{next_stage:02d}_*.py` and later). Replace the task list in `plan.toml` with the tasks
that build the new stages; keep the `[project]` table as it is. Each session sees only SPEC.md
and its own task text, so the text must stand on its own.

- One task per new build stage, in order; split a stage that needs more than about 400 new
  lines. Task ids start with `c{n}-`, for example `c{n}-s{next_stage}-short-name`.
- Each task: `id`, `check`, `prompt` (what to build, which SPEC sections define it, which source
  files it will have to change, which test file to read first, what to leave for later tasks,
  and the pitfalls you can foresee).
- Each check builds, then runs only that stage's own test file, for example
  `./build.sh && uv run pytest -q -x tests/test_{next_stage:02d}_name.py`. It is run many times, so
  it must be quick.
- In the `[project]` table add (or keep) the line `regress = "./build.sh && uv run pytest -q -x"`:
  the whole suite. The runner runs it once each time a task's own check has passed, and a task
  that breaks an earlier test is not accepted.
- Verify with `localmotive verify plan --dir .` before you stop."""


# --- the short way for a small change ------------------------------------------------------------
# A change went through nine planning sessions (expectations and their review, feasibility, stages,
# specification and its review, tests and their review, the plan) whatever its size: on three real
# repairs that was 33 to 41 minutes of planning for 10 to 19 minutes of coding. A change that is one
# stage with nothing to try out first needs none of the sizing steps: it gets its specification, its
# tests, one review of both, and a build plan of one task that is written here, not by a session.

_SMALL = """A program exists and its owner asks for a change to it. Decide how the change is planned.
Answer small=true when one programmer would make it in one sitting: repairs of named defects, or
one feature of up to a few hundred new lines that builds on what the program already has, with
nothing that must first be tried out on this machine (no new library, file format, protocol or
technique). Answer small=false when it has several parts that are each a few hundred lines, needs
a new dependency, or needs an experiment before it can be specified. In doubt, small=false."""

_Q_SPEC = """You are the architect of an existing, working program that is being changed: the section
`## Change request {n}` at the end of GOAL.md is what the owner asks. The change is small, so it is
one build stage, S{num}, which `## Build stages` of SPEC.md already lists. In this session you
specify it in SPEC.md, so that later sessions, which will not see this conversation, can write its
tests and its code. Run no experiments and write no programs; read the source only where you must
know what the program does now, with grep, not whole files.

- Take the request at full strength: every point the owner names is delivered. Where a point is
  one instance of a wider gap (a form that is refused in one place is usually refused in others),
  specify the gap closed. Add no feature, safeguard or option the request does not ask for.
- Write first. Your first tool calls are the edits to SPEC.md, in several edits rather than one
  huge one. If `.localmotive/handoff.md` describes text that was planned but not written, write
  that text now.
- In `## Build stages`, reword the line of S{num} so that it says what the stage adds (keep the
  form `- S{num} — title: ...`). Leave the other stages as they are.
- Add a subsection `### S{num} — title` at the end of `## Behaviour` (and extend `## Interface`
  for any new option, file or report field). Be precise enough that two engineers would produce
  the same output: formulas, conventions, defaults, edge cases, exact messages and exit codes.
- Add acceptance criteria at the end of `## Acceptance criteria`, numbered after the highest
  AC number now in SPEC.md and written as `- AC-n [S{num}] — text`: at least one for each point
  of the request and at least four in all, at most ten. A criterion states one observable result
  in one or two sentences, with a concrete small input and the exact output; it is not a test
  script, and two criteria that the same observation settles are one criterion.
- If the change alters the expected result of an existing criterion, delete that criterion, write
  the new expectation as one of this stage's criteria, and write `AC-n (replaced by AC-m)` in the
  new subsection. Leave all other criteria word for word.
- Expected values must be ones you can derive by hand from the text.
- In `## Out of scope`, remove whatever the request now asks for.
- Run `localmotive verify spec-stage --dir . --stage {num}` before you stop."""

_Q_REVIEW_ASK = """You are reviewing a small change to an existing program before any code is changed. The
owner's request is the last `## Change request` section of GOAL.md. You are given the specification
of the one new build stage and its acceptance tests. List concrete problems, most serious first, at
most 12, numbered. In the specification: points of the request that are missing, weakened or
replaced by something easier; behaviour left so open that a test could not be written from the
text; earlier acceptance criteria that the new behaviour contradicts but that are still there. In
the tests: an expected value that contradicts the specification or is miscalculated (redo the
arithmetic); a test that could pass without the change being made; a test that depends on something
the specification does not define or that asserts something incidental (the letter case or wording
of output the specification leaves open); a new criterion with no test. Quote the passage or name
the test function for each point and say what is correct. If nothing is seriously wrong, say so in
one line; do not invent points."""

_Q_REVISE = """Revise the specification of build stage S{num} in SPEC.md and its acceptance tests in
`tests/test_{num:02d}_*.py`. Reviewers read both against the owner's request (the last
`## Change request` section of GOAL.md); their notes are below. For each point that holds, correct
the passage or the test (redo the calculation yourself and show it in a comment); leave what the
notes do not touch. Where the notes find nothing serious, change nothing. The tests must still be
collected without error, and each must still fail on the program as it is now because the change
is not made yet."""

_Q_BUILD = """The program described by SPEC.md exists and passes its tests up to build stage S{last}. Build
stage S{num}: the subsection `### S{num}` of `## Behaviour` in SPEC.md and the criteria {labels}.
It delivers this request of the owner:

{request}

- Read {tests} first: these are the stage's acceptance tests, and they fail now. Then find the
  source that has to change with grep and read only those parts.
- Change the program, not the tests. Where a point of the request is one instance of a wider gap,
  close the gap in the code, not only the instance a test shows.
- Everything the earlier stages built must keep working: the whole test suite is run once your
  own check has passed, and a change that breaks an earlier test is not accepted."""


def is_small(project: Path, request: str) -> bool:
    """One question to the coder model: is this change one stage with nothing to try out first?
    No answer, or an unreadable one, means no."""
    from .work import ask_model
    spec = (project / "SPEC.md").read_text(errors="replace")
    stages = spec.split("## Build stages", 1)[-1].split("\n## ", 1)[0].strip()
    text = (f"# The program, as its build stages\n\n{stages[:5000]}\n\n# The change the owner asks for\n\n"
            f"{request[:12000]}")
    schema = {"type": "object", "required": ["why", "small"],
              "properties": {"why": {"type": "string"}, "small": {"type": "boolean"}}}
    for _ in range(2):                  # asked again once: an unanswered question costs half an hour of planning
        reply = ask_model("coder", _SMALL, text, max_tokens=4000, fallback=False, schema=schema)
        try:
            ans = json.loads(reply)
            print(f"[plan] small change: {'yes' if ans['small'] is True else 'no'} - {str(ans.get('why', ''))[:300]}", flush=True)
            return ans["small"] is True
        except (ValueError, KeyError, TypeError):
            print(f"[plan] the question whether the change is small got no usable answer: {reply[:200]!r}", flush=True)
    return False


def change_is_quick(project: Path, goal: Path, force: bool | None = None) -> bool:
    """Whether this change takes the short way. A change that was begun keeps the way it began with."""
    ch, request = _change_state(project), goal.read_text().strip()
    if ch and request in (project / "GOAL.md").read_text():
        return bool(ch.get("quick"))
    return force if force is not None else is_small(project, request)


def _add_stage(spec: str, num: int, n: int) -> str:
    head, sep, rest = spec.partition("## Build stages")
    body, nxt, tail = rest.partition("\n## ")
    return (head + sep + body.rstrip("\n") + f"\n- S{num} — Change request {n}: everything the section "
            f"`## Change request {n}` of GOAL.md asks, as one stage.\n" + nxt + tail)


def write_quick_plan(project: Path) -> Path:
    """The build plan of a small change: one task, written from what the planning sessions left.
    No session is needed to say `build the stage whose tests are in this file`."""
    ch = _change_state(project)
    n, num, path = ch["n"], ch["last_stage"] + 1, project / "plan.toml"
    old = path.read_text()
    if re.search(rf'^id\s*=\s*"c{n}-', old, re.M):          # a resumed run: the plan is there
        return path
    head = old.split("[[task]]", 1)[0].rstrip() + "\n"
    if not re.search(r"^regress\s*=", head, re.M):
        head += 'regress = "./build.sh && uv run pytest -q -x"\n'
    regress = tomllib.loads(head)["project"]["regress"]
    files = [f"tests/{f.name}" for f in sorted((project / "tests").glob(f"test_{num:02d}_*.py"))]
    request = (project / "GOAL.md").read_text().split(f"## Change request {n}", 1)[-1].strip()
    prompt = _Q_BUILD.format(last=ch["last_stage"], num=num, request=request[:6000], tests=", ".join(files),
                             labels=", ".join(criteria_by_stage((project / "SPEC.md").read_text()).get(num, [])))
    path.write_text(f'{head}\n[[task]]\nid = "c{n}-s{num}-change"\ncheck = {json.dumps(regress + " " + " ".join(files))}\n'
                    f"prompt = {json.dumps(prompt, ensure_ascii=False)}\n")
    return path


def _change_state(project: Path) -> dict:
    f = project / ".localmotive" / "change.json"
    return json.loads(f.read_text()) if f.exists() else {}


def write_change(project: Path, goal: Path, model: str = "localmotive/coder", quick: bool = False) -> Path:
    """First planning phase of a change to a program this pipeline built: feasibility, spec revision, review.
    With `quick` the change is one stage, entered in SPEC.md here, and the phase is its specification."""
    state = project / ".localmotive"
    spec, request = (project / "SPEC.md").read_text(), goal.read_text().strip()
    goal_md = (project / "GOAL.md").read_text()
    ch = _change_state(project)
    if request not in goal_md:                      # otherwise this is a resumed run of the same change
        ch = {"n": ch.get("n", 1) + 1, "last_stage": max(stage_numbers(spec)), "acs": _criteria(spec),
              "last_ac": max(int(c[3:]) for c in _criteria(spec)), "spec_lines": spec.count("\n"), "quick": quick}
        (project / "GOAL.md").write_text(goal_md.rstrip() + f"\n\n## Change request {ch['n']}\n\n{request}\n")
        (state / "change.json").write_text(json.dumps(ch))
        shutil.copyfile(project / "plan.toml", state / f"plan-before-c{ch['n']}.toml")
    if ch.get("quick"):
        if ch["last_stage"] + 1 not in stage_numbers(spec):
            (project / "SPEC.md").write_text(_add_stage(spec, ch["last_stage"] + 1, ch["n"]))
        return write_change_spec(project, model)
    (state / "environment.md").write_text(probe_environment())
    n = ch["n"]
    f = dict(n=n, last_stage=ch["last_stage"], next_stage=ch["last_stage"] + 1, next_ac=ch["last_ac"] + 1,
             max_lines=ch["spec_lines"] + 800)
    ex = _expect_file(project)
    where = f"the section `## Change request {n}` at the end of GOAL.md (a change to the existing program)"
    plan = "\n".join([
        _change_head(model, ex),
        *_expect_tasks(f"c{n}-", ex, where),
        _task(f"c{n}-feasibility", "localmotive verify change-feasibility --dir .", _CH_FEASIBILITY.format(**f)
              + f"\n- `{ex}` lists what the owner expects of the change; settle whatever those entries need. "
                "The existing `## Out of scope` list was written for the earlier request and excludes nothing now."),
        _task(f"c{n}-stages", "localmotive verify change-stages --dir .", _CH_STAGES.format(ex=ex, **f)),
    ])
    path = state / f"change{n}.toml"
    path.write_text(plan)
    return path


def _change_head(model: str, ex: str) -> str:
    return (f'[project]\ndir = ".."\nmodel = "{model}"\ncontext = ["GOAL.md", ".localmotive/environment.md", '
            f'"{ex}", ".localmotive/feasibility.md", "SPEC.md"]\n'
            'attempts = 3\ntimeout_s = 1800\ncheck_timeout_s = 600\nmemory_max = "16G"\nrecover = false\n')


def _stage_lines(spec: str) -> dict[int, str]:
    part = spec.split("## Build stages", 1)[-1].split("\n## ", 1)[0]
    out: dict[int, str] = {}
    for m in re.finditer(r"^\s*(?:[-*]\s*)?\**S(\d+)\b.*(?:\n(?!\s*(?:[-*]\s*)?\**S\d+\b)\s+\S.*)*", part, re.M):
        out[int(m.group(1))] = m.group(0).strip()
    return out


def _expect_by_stage(project: Path) -> dict[int, list[str]]:
    f = project / _expect_file(project)
    out: dict[int, list[str]] = {}
    for ln in (f.read_text().splitlines() if f.exists() else []):
        m = re.match(r"- E-\d+ ", ln) and re.search(r"=>\s*S(\d+)", ln)
        if m:
            out.setdefault(int(m.group(1)), []).append(ln)
    return out


def write_change_spec(project: Path, model: str = "localmotive/coder") -> Path:
    """Between the two phases of a change: one specification task per new stage, then the review."""
    ch = _change_state(project)
    n, ex, spec = ch["n"], _expect_file(project), (project / "SPEC.md").read_text()
    by_stage, parts = _expect_by_stage(project), [_change_head(model, ex)]
    if ch.get("quick"):
        num = ch["last_stage"] + 1
        path = project / ".localmotive" / f"change{n}s.toml"
        path.write_text(f'[project]\ndir = ".."\nmodel = "{model}"\ncontext = ["GOAL.md", "SPEC.md"]\nattempts = 3\n'
                        'timeout_s = 1800\ncheck_timeout_s = 600\nmemory_max = "16G"\nrecover = false\n\n'
                        + _task(f"c{n}-spec-s{num}", f"localmotive verify spec-stage --dir . --stage {num}",
                                _Q_SPEC.format(n=n, num=num) + _samples_note(project)))
        return path
    for num, line in _stage_lines(spec).items():
        if num > ch["last_stage"]:
            parts.append(_task(f"c{n}-spec-s{num}", f"localmotive verify spec-stage --dir . --stage {num}",
                               _CH_SPEC_STAGE.format(n=n, num=num, ex=ex, stage_line=line, expect="\n".join(
                                   ln.split("=>")[0].rstrip() for ln in by_stage.get(num, [])) or "(none listed)")
                               + _samples_note(project)))
    parts.append(_task(f"c{n}-spec-review", "localmotive verify spec --dir .", _SPEC_REVISE.replace(
        "under 600 lines", f"under {ch["spec_lines"] + 1500} lines"),
        (["GOAL.md", ".localmotive/environment.md", ex, "SPEC.md"], _CH_SPEC_REVIEW_ASK + _REVIEW_EXPECT),
        stages=[k for k in stage_numbers((project / "SPEC.md").read_text()) if k > ch["last_stage"]]))
    path = project / ".localmotive" / f"change{n}s.toml"
    path.write_text("\n".join(parts))
    return path


def prune_stale_tests(project: Path) -> list[str]:
    """Remove tests of criteria that the revised SPEC.md no longer contains. Mechanical, so no session has
    to spend its budget on it. Returns what was done, for the log."""
    import ast
    known, done = set(_criteria((project / "SPEC.md").read_text())), []
    for f in sorted((project / "tests").glob("test_*.py")):
        text = f.read_text(errors="replace")
        if not known or not set(re.findall(r"\bAC-\d+\b", text)) - known:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        lines, cut = text.split("\n"), []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                labels = set(re.findall(r"\bAC-\d+\b", ast.get_docstring(node) or ""))
                if labels and not labels & known:
                    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                    cut.append((start - 1, node.end_lineno))
                    done.append(f"tests/{f.name}: removed {node.name} ({', '.join(sorted(labels))} left SPEC.md)")
        for a, b in sorted(cut, reverse=True):
            del lines[a:b]
        text = "\n".join(lines)
        for lab in sorted(set(re.findall(r"\bAC-\d+\b", text)) - known):
            text = re.sub(rf"\b{lab}\b", f"former criterion {lab[3:]}", text)
            done.append(f"tests/{f.name}: mention of {lab} reworded (it left SPEC.md)")
        f.write_text(text)
    return done


def write_change_tests(project: Path, model: str = "localmotive/coder") -> Path:
    """Second phase of a change: tests for each new stage, review, and the tasks that build them."""
    ch = _change_state(project)
    n, spec = ch["n"], (project / "SPEC.md").read_text()
    for line in prune_stale_tests(project):
        print(f"[c{n}-tests] {line}", flush=True)
    parts = [f'[project]\ndir = ".."\nmodel = "{model}"\ncontext = ["SPEC.md"]\n'
             'attempts = 3\ntimeout_s = 1800\ncheck_timeout_s = 600\nmemory_max = "16G"\nrecover = false\n']
    extra = ("\n- This is a change to an existing program: tests/helpers.py and the earlier test files exist. "
             "If an earlier test file still has a test for a criterion that SPEC.md no longer contains, "
             "delete that test."
             "\n- The program is built as it was before this change. Before you stop, run your new test file "
             "against it. Every new test must fail, and fail because the feature is missing (the program "
             "rejects the new option, the output does not change). A test that passes, or that stops for "
             "another reason (a helper called wrongly, a window not found, a time limit in the test's own "
             "machinery), is wrong: correct it now, while it is cheap. In your last message list each test "
             "with the reason it failed.") + _samples_note(project)
    for num, labels in criteria_by_stage(spec).items():
        if num > ch["last_stage"]:
            parts.append(_task(f"c{n}-tests-s{num}", f"localmotive verify tests --dir . --stage {num}",
                               _STAGE_TESTS.format(num=num, criteria=", ".join(labels)) + extra, parallel=True))
    new_files = [f"tests/test_{num:02d}_*.py" for num in stage_numbers(spec) if num > ch["last_stage"]]
    if ch.get("quick"):                 # one review of specification and tests together; the plan is not a session
        num = ch["last_stage"] + 1
        parts.append(_task(f"c{n}-review", f"localmotive verify spec --dir . && localmotive verify tests --dir . --stage {num}",
                           _Q_REVISE.format(num=num), (["GOAL.md", "SPEC.md", *new_files, "tests/helpers.py"], _Q_REVIEW_ASK),
                           stages=[num]))
        path = project / ".localmotive" / f"change{n}b.toml"
        path.write_text("\n".join(parts))
        return path
    parts += [_task(f"c{n}-tests-review", "localmotive verify tests --dir .", _TESTS_REVISE,
                    (["SPEC.md", *new_files, "tests/helpers.py"], _TESTS_REVIEW_ASK),
                    stages=[k for k in stage_numbers(spec) if k > ch["last_stage"]]),
              _task(f"c{n}-plan", "localmotive verify plan --dir .",
                    _CH_PLAN.format(n=n, last_stage=ch["last_stage"], next_stage=ch["last_stage"] + 1)
                    + "\n- This session writes plan.toml only. Any other file it changes is put back.",
                    only=["plan.toml"])]
    path = project / ".localmotive" / f"change{n}b.toml"
    path.write_text("\n".join(parts))
    return path


# --- after a build: what was asked for and is still not there ------------------------------------
_GAPS = """The program in this directory was built in stages, each accepted when its tests passed. Tests
can pass while a thing that was asked for is absent. `{ex}` lists what the owner expects (lines
`- E-n — text`; ignore anything after `=>`). Find out, from the source code, which of them the
program really does. Write `{out}` with exactly one line per expectation, in the same order:

- E-n — MET: path/to/file:LINE — what that line does
- E-n — MISSING: what is absent or only pretended

Rules:
- Write the file early with every entry as MISSING, then go through the entries and upgrade each one
  you can prove. Search with grep; read only the lines around a match.
- MET needs the line where the thing is *done*: computed, sampled, drawn, sent. A value that is
  only parsed, stored, uploaded, bound or reported, and never used to produce the program's
  output, is MISSING. So is a shortcut that replaces the real thing (one sample standing for a
  whole image, a constant standing for a computation).
- An expectation with several parts is MET only when all parts are; otherwise MISSING, naming the
  parts that are absent.
- Do not run the tests and do not change any other file. This is an inspection, not a repair.
"""

_GAPS_RECHECK = """`{out}` is an inspection of this program against `{ex}`: each expectation marked MET
with a source line, or MISSING. The inspector may have been generous. For every MET entry, open
the cited line and try to refute it: is the thing really done there, with its result reaching the
program's output, or only parsed, stored, bound, reported, or done for a special case? Follow the
value to where it is used. Change an entry to `- E-n — MISSING: ...` when the citation does not
hold, or when part of the expectation is absent. Correct a MISSING entry to MET only if you find
the line that does it. Keep the format and order, one line per expectation; change no other file.
"""


def gap_files(project: Path) -> list[tuple[str, str]]:
    """(expectations file, gaps file) pairs, relative to the project."""
    state = project / ".localmotive"
    return [(f".localmotive/{f.name}", f".localmotive/{f.name.replace('expectations', 'gaps')}")
            for f in sorted(state.glob("expectations*.md"))]


def write_gaps(project: Path, model: str = "localmotive/coder") -> Path:
    """Plan of the inspection: for each expectations file, one session that marks, one that tries to refute."""
    parts = [f'[project]\ndir = ".."\nmodel = "{model}"\ncontext = []\n'
             'attempts = 3\ntimeout_s = 1800\ncheck_timeout_s = 120\nmemory_max = "16G"\nrecover = false\n']
    run = time.strftime("%m%d%H%M")
    for ex, out in gap_files(project):
        tag = f"{Path(out).stem}-{run}"                 # a new inspection each time, never "already done"
        (project / out).unlink(missing_ok=True)
        check = f"localmotive verify gaps --dir . --file {out}"
        parts += [_task(tag, check, _GAPS.format(ex=ex, out=out)),
                  _task(tag + "-recheck", check, _GAPS_RECHECK.format(ex=ex, out=out))]
    path = project / ".localmotive" / "gaps.toml"
    path.write_text("\n".join(parts))
    return path


def gaps_request(project: Path) -> str:
    """The MISSING entries as the text of a change request ('' when nothing is missing)."""
    lines = []
    for ex, out in gap_files(project):
        want = dict(re.findall(r"^- (E-\d+) — (.*?)(?:\s*=>.*)?$", (project / ex).read_text(), re.M))
        got = project / out
        for eid, why in re.findall(r"^- (E-\d+) — MISSING: (.*)$", got.read_text() if got.exists() else "", re.M):
            if eid in want:
                lines.append(f"- {want[eid]}\n  Not there yet: {why.strip()}")
    if not lines:
        return ""
    return ("An inspection of the finished program found that the following, which were asked for before, are "
            "absent or only pretended although the tests pass. Build each of them for real, and test each on "
            "the program's actual output:\n\n" + "\n".join(lines) + "\n")


# --- mechanical checks of what the planning sessions produced ---------------------------------

_SECTIONS = ["## Overview", "## Build", "## Interface", "## Behaviour", "## Acceptance criteria",
             "## Build stages", "## Out of scope"]


def _criteria(spec: str) -> list[str]:
    part = spec.split("## Acceptance criteria", 1)[-1].split("\n## ", 1)[0]
    return sorted(set(re.findall(r"\bAC-\d+\b", part)), key=lambda c: int(c[3:]))


def stage_numbers(spec: str) -> list[int]:
    part = spec.split("## Build stages", 1)[-1].split("\n## ", 1)[0]
    return sorted({int(n) for n in re.findall(r"^\s*(?:[-*]\s*)?\**S(\d+)\b", part, re.M)})


def verify(kind: str, project: Path, plan: str = "plan.toml", replaced: str | None = None,
           stage: int | None = None, file: str | None = None) -> list[str]:
    """Returns the list of problems; empty means the stage's output is acceptable."""
    bad: list[str] = []
    if kind == "feasibility":
        f = project / ".localmotive" / "feasibility.md"
        if not f.exists():
            return [".localmotive/feasibility.md does not exist"]
        text = f.read_text()
        if "## Decisions" not in text:
            bad.append("feasibility.md has no `## Decisions` section yet")
        if len(text) < 600:
            bad.append("feasibility.md is too short to record what was tried and decided")
    elif kind == "expectations":
        f = project / _expect_file(project)
        if not f.exists():
            return [f"{_expect_file(project)} does not exist"]
        n = len(re.findall(r"^- E-\d+ — ", f.read_text(), re.M))
        lo = 3 if "-c" in f.name else 12
        if not lo <= n <= 45:
            bad.append(f"{n} lines written as `- E-1 — text`; expected {lo} to 45")
        neg = [ln.split(" ")[1] for ln in f.read_text().splitlines() if re.match(r"- E-\d+ ", ln) and re.search(
            r"out of scope|stays? out|remains? out|not (?:required|supported|needed)|per the spec|optional", ln, re.I)]
        if neg:
            bad.append("an expectation says what is wanted, never what is left out, optional or as the existing "
                       "spec has it; rewrite these as plain requirements: " + ", ".join(neg))
    elif kind == "change-stages":
        ch = _change_state(project)
        spec = (project / "SPEC.md").read_text()
        stages = stage_numbers(spec)
        fresh = [k for k in stages if k > ch["last_stage"]]
        gone = [f"S{k}" for k in range(1, ch["last_stage"] + 1) if k not in stages]
        if gone:
            bad.append("build stages that are already built have disappeared from Build stages: " + ", ".join(gone))
        if not 1 <= len(fresh) <= 12:
            bad.append(f"expected 1 to 10 new lines `- S{ch['last_stage'] + 1} — title: ...` in `## Build stages`; "
                       f"found {len(fresh)}")
        ef = project / _expect_file(project)
        lines = [ln for ln in ef.read_text().splitlines() if re.match(r"- E-\d+ ", ln)]
        loose, out = [], []
        for ln in lines:
            tail = ln.rpartition("=>")[2] if "=>" in ln else ""
            m = re.search(r"\bS(\d+)\b", tail)
            if "excluded" in tail:
                out.append(ln.split(" ")[1])
            elif not m or int(m.group(1)) not in fresh:
                loose.append(ln.split(" ")[1])
        if loose:
            bad.append(f"{_expect_file(project)}: these lines do not end with ` => Sk` naming one of the new "
                       "stages: " + ", ".join(loose[:30]))
        if len(out) > max(1, len(lines) // 5):
            bad.append(f"{len(out)} of {len(lines)} expectations are excluded; at most one in five may be, and "
                       "only when impossible on this machine: " + ", ".join(out))
        empty = [f"S{k}" for k in fresh if k not in _expect_by_stage(project)]
        if empty and not loose and len(empty) > len(fresh) // 2:
            bad.append("most new stages deliver no expectation; spread the work: " + ", ".join(empty))
    elif kind == "spec-stage":
        spec = (project / "SPEC.md").read_text()
        have = criteria_by_stage(spec).get(stage, [])
        if len(have) < 3:
            bad.append(f"stage S{stage} has {len(have)} acceptance criteria written as `- AC-n [S{stage}] — text`; "
                       "at least three are needed")
        if not re.search(rf"^###\s+S{stage}\b", spec, re.M):
            bad.append(f"`## Behaviour` has no subsection headed `### S{stage} — title`")
        known = set(_criteria(spec))
        open_ = [ln.split(" ")[1] for ln in _expect_by_stage(project).get(stage, [])
                 if not (set(re.findall(r"AC-\d+", ln.rpartition("=>")[2])) & known)]
        if open_:
            bad.append(f"{_expect_file(project)}: these lines must end ` => S{stage}: AC-n, ...` with criteria that "
                       "exist in SPEC.md: " + ", ".join(open_))
        nums = [int(c[3:]) for c in _criteria(spec)]
        if len(nums) != len(set(nums)) or len(re.findall(r"^- AC-\d+ ", spec, re.M)) != len(set(nums)):
            bad.append("an AC number is used twice; number new criteria after the highest existing one")
    elif kind == "change-feasibility":
        ch = _change_state(project)
        f = project / ".localmotive" / "feasibility.md"
        text = f.read_text() if f.exists() else ""
        part = text.split(f"## Change {ch.get('n')}", 1)
        if len(part) < 2:
            return [f"feasibility.md has no section `## Change {ch.get('n')}` yet"]
        if f"### Decisions for change {ch.get('n')}" not in part[1]:
            bad.append(f"the section has no `### Decisions for change {ch.get('n')}` yet")
        if len(part[1]) < 600:
            bad.append("the section is too short to record what was tried and decided")
    elif kind == "spec":
        f = project / "SPEC.md"
        if not f.exists():
            return ["SPEC.md does not exist"]
        text = f.read_text()
        if len(text) < 3000:
            bad.append(f"SPEC.md is only {len(text)} characters; it cannot be precise enough")
        ch = _change_state(project)
        limit = ch["spec_lines"] + 1500 if ch else 600
        if text.count("\n") > limit + 50:
            bad.append(f"SPEC.md has {text.count(chr(10))} lines; the limit is {limit}")
        bad += [f"SPEC.md lacks the section heading `{h}`" for h in _SECTIONS if h not in text]
        stages, by_stage = stage_numbers(text), criteria_by_stage(text)
        if len(stages) < 6:
            bad.append(f"found {len(stages)} build stages written as `- S3 — title: ...`; expected 6 to 14")
        empty = [f"S{n}" for n in stages if not by_stage.get(n)]
        if empty:
            bad.append("these build stages have no acceptance criterion, so they cannot be checked on "
                       "their own: " + ", ".join(empty))
        unknown = [f"S{n}" for n in by_stage if n and n not in stages]
        if unknown and stages:
            bad.append("acceptance criteria name stages that are not in Build stages: " + ", ".join(unknown))
        loose = criteria_by_stage(text).get(0, [])
        if loose:
            bad.append("these criteria do not name their build stage as `AC-n [Sk]`: " + ", ".join(loose[:12]))
        if ch:
            gone = [f"S{k}" for k in range(1, ch["last_stage"] + 1) if k not in stages]
            if gone:
                bad.append("build stages that are already built have disappeared from Build stages: " + ", ".join(gone))
            lost = [c for c in ch.get("acs", []) if c not in _criteria(text)
                    and not re.search(rf"\b{c} \(replaced by AC-\d+\)", text)]
            if lost:
                bad.append("acceptance criteria of the existing program were deleted: " + ", ".join(lost) + ". "
                           "Restore each one; or, where this change really replaces the behaviour it described, "
                           "write `AC-n (replaced by AC-m)` in the subsection of the stage that replaces it.")
            fresh = [k for k in stages if k > ch["last_stage"]]
            if not 1 <= len(fresh) <= 12:
                bad.append(f"the change needs 1 to 10 new build stages numbered from S{ch['last_stage'] + 1}; "
                           f"found {len(fresh)}")
            thin = [f"S{k}" for k in fresh if len(by_stage.get(k, [])) < 2]
            if thin:
                bad.append("each new stage needs at least two acceptance criteria; too few for: " + ", ".join(thin))
            new_acs = sum(len(by_stage.get(k, [])) for k in fresh)
            if new_acs < min(8, 4 * len(fresh)):
                bad.append(f"only {new_acs} acceptance criteria belong to the new stages; at least {min(8, 4 * len(fresh))} are needed "
                           "to pin the change down")
        ef = project / _expect_file(project)
        if ef.exists():
            lines = [ln for ln in ef.read_text().splitlines() if re.match(r"- E-\d+ ", ln)]
            known, open_, out = set(_criteria(text)), [], []
            for ln in lines:
                label, _, tail = ln[2:].partition(" ")
                tail = ln.rpartition("=>")[2] if "=>" in ln else ""
                if "excluded" in tail:
                    out.append(label)
                elif not (set(re.findall(r"AC-\d+", tail)) & known):
                    open_.append(label)
            if open_:
                bad.append(f"{_expect_file(project)}: these expectations are not followed by ` => AC-n, ...` naming "
                           "criteria that exist in SPEC.md (specify them, then append the labels to their "
                           "lines): " + ", ".join(open_[:20]))
            if len(out) > max(1, len(lines) // 5):
                bad.append(f"{len(out)} of {len(lines)} expectations are excluded; at most one in five may be, "
                           "and only when impossible on this machine: " + ", ".join(out))
        if len(_criteria(text)) < 12:
            bad.append(f"only {len(_criteria(text))} acceptance criteria labelled `AC-n`; the program "
                       "cannot be pinned down by so few")
        for script in ("setup.sh", "build.sh"):
            if script not in text:
                bad.append(f"SPEC.md does not describe `{script}`")
    elif kind == "helpers":
        if not (project / "tests" / "helpers.py").exists():
            bad.append("tests/helpers.py does not exist")
        if not (project / "pyproject.toml").exists():
            bad.append("pyproject.toml is missing, so `uv run pytest` cannot work")
        code, out, err = run(["uv", "run", "python", "-c", "import sys; sys.path.insert(0, 'tests'); import helpers"],
                             project, 300, "8G")
        if code != 0:
            bad.append("tests/helpers.py cannot be imported:\n" + (out + err)[-2000:])
    elif kind == "tests" and stage is not None:
        spec = (project / "SPEC.md").read_text() if (project / "SPEC.md").exists() else ""
        want = criteria_by_stage(spec).get(stage, [])
        files = sorted((project / "tests").glob(f"test_{stage:02d}_*.py"))
        if not files:
            return [f"no file tests/test_{stage:02d}_<name>.py yet"]
        written = " ".join(f.read_text(errors="replace") for f in files)
        missing = [c for c in want if not re.search(rf"\b{c}\b", written)]
        if missing:
            bad.append(f"{files[0].name}: no test names these criteria in its docstring: " + ", ".join(missing))
        code, out, err = run(["uv", "run", "pytest", "--collect-only", "-q", *[str(f) for f in files]],
                             project, 300, "8G")
        if code != 0:
            bad.append("the file is not collected cleanly:\n" + (out + err)[-2500:])
    elif kind == "tests":
        files = sorted((project / "tests").glob("test_*.py"))
        if len(files) < 3:
            bad.append(f"expected one test file per build stage under tests/, found {len(files)}")
        spec = (project / "SPEC.md").read_text() if (project / "SPEC.md").exists() else ""
        written = " ".join(f.read_text(errors="replace") for f in (project / "tests").glob("*.py"))
        missing = [c for c in _criteria(spec) if not re.search(rf"\b{c}\b", written)]
        if missing:
            bad.append("no test names these acceptance criteria in its docstring: " + ", ".join(missing))
        known = set(_criteria(spec))
        for f in sorted((project / "tests").glob("test_*.py")):
            stale = sorted(set(re.findall(r"\bAC-\d+\b", f.read_text(errors="replace"))) - known)
            if stale and known:
                bad.append(f"tests/{f.name} names criteria that SPEC.md does not contain (delete or rewrite "
                           "those tests): " + ", ".join(stale))
        if not (project / "pyproject.toml").exists():
            bad.append("pyproject.toml is missing, so `uv run pytest` cannot work")
        code, out, err = run(["uv", "run", "pytest", "--collect-only", "-q"], project, 300, "8G")
        if code != 0:
            bad.append("`uv run pytest --collect-only -q` failed:\n" + (out + err)[-2500:])
        else:
            m = re.search(r"(\d+) tests? collected", out)
            if not m or int(m.group(1)) < max(15, len(_criteria(spec))):
                bad.append(f"only {m.group(1) if m else 0} tests collected; the acceptance criteria need more")
    elif kind == "challenges":
        from .challenge import verify_hunt
        bad += verify_hunt(project, file or "")
    elif kind == "gaps":
        for ex, out in gap_files(project):
            if file and out != file:
                continue
            ids = re.findall(r"^- (E-\d+) — ", (project / ex).read_text(), re.M)
            f = project / out
            if not f.exists():
                bad.append(f"{out} does not exist yet")
                continue
            text = f.read_text()
            for eid in ids:
                rows = re.findall(rf"^- {eid} — (MET|MISSING): (.*)$", text, re.M)
                if len(rows) != 1:
                    bad.append(f"{out}: {eid} needs exactly one line `- {eid} — MET: file:LINE — note` or "
                               f"`- {eid} — MISSING: what is absent` (found {len(rows)})")
                    continue
                mark, rest = rows[0]
                m = re.match(r"`?([\w./-]+):(\d+)", rest)
                if mark == "MET":
                    src = project / m.group(1) if m else None
                    if not m or not src.is_file() or int(m.group(2)) > src.read_text(errors="replace").count("\n") + 1:
                        bad.append(f"{out}: {eid} is MET but does not start with an existing `file:LINE`")
                elif len(rest.strip()) < 20:
                    bad.append(f"{out}: {eid} is MISSING without saying what is absent")
            if len(bad) > 12:
                bad = bad[:12] + ["(more of the same)"]
    elif kind == "split":
        part = project / ".localmotive" / "split.toml"
        if not part.exists():
            if replaced and re.search(rf'^id\s*=\s*"{re.escape(replaced)}"\s*$', (project / plan).read_text(), re.M):
                return [".localmotive/split.toml does not exist yet"]
            return verify("plan", project, plan, replaced)              # the plan was edited directly
        from .work import splice_plan
        cand = (project / plan).with_name((project / plan).name + ".candidate.toml")
        cand.write_text(splice_plan((project / plan).read_text(), replaced or "", part.read_text()))
        try:
            bad = [b.replace(cand.name, ".localmotive/split.toml") for b in
                   verify("plan", project, os.path.relpath(cand, project), replaced)]
        finally:
            cand.unlink(missing_ok=True)
        if not re.match(r"\s*(#.*\n\s*)*\[\[task\]\]", part.read_text()):
            bad.append(".localmotive/split.toml must contain only `[[task]]` entries")
    elif kind == "plan":
        path = project / plan
        try:
            root, proj, tasks = load_plan(path)
        except (OSError, ValueError, KeyError) as e:
            return [f"{plan} cannot be loaded: {e}"]
        if root != project.resolve():
            bad.append('[project] dir must be "." relative to the plan file' if plan == "plan.toml" else
                       "[project] dir no longer points at the project")
        ch = _change_state(project) if plan == "plan.toml" else {}
        if ch and not replaced:
            wrong = [t.id for t in tasks if not t.id.startswith(f"c{ch['n']}-")]
            if wrong:
                bad.append(f"every task id must start with `c{ch['n']}-` (the earlier tasks are done and must "
                           "not be listed): " + ", ".join(wrong[:8]))
            if not 1 <= len(tasks) <= 30:
                bad.append(f"{len(tasks)} tasks; expected one per new build stage")
        elif not replaced and not 4 <= len(tasks) <= 30:
            bad.append(f"{len(tasks)} tasks; expected between 6 and 20")
        covered = " ".join(t.check for t in tasks)
        if not replaced and tasks and any("pytest" in t.check for t in tasks):
            if not proj.get("regress"):
                bad.append('[project] needs `regress = "./build.sh && uv run pytest -q -x"` (the whole suite; the '
                           "runner runs it once after a task's own check has passed)")
            earlier: set[str] = set()
            for t in tasks:
                refs = re.findall(r"tests/[\w./-]+\.py", t.check)
                again = [r for r in refs if r in earlier]
                if again and len(refs) > 1 and " -k " not in t.check:
                    bad.append(f"task {t.id}: its check repeats {', '.join(again[:3])}, which an earlier task's check "
                               "runs; a check runs only its own stage's test file, `regress` runs the rest")
                earlier.update(refs)
        for t in tasks:
            for ref in re.findall(r"tests/[\w./-]+\.py", t.check):
                if not (project / ref).exists():
                    bad.append(f"task {t.id}: check names {ref}, which does not exist")
            if "pytest" not in t.check and any((project / "tests").glob("test_*.py")) and (
                    not replaced or t.id.startswith(replaced + "-")):
                bad.append(f"task {t.id}: the check runs no tests, so the task can be reported done with nothing "
                           "built; make it run the test file (or `-k` selection) that this task must turn green")
            if len(t.prompt) < 80:
                bad.append(f"task {t.id}: the prompt is too short to stand on its own")
        runs_all = bool(proj.get("regress")) or (
            bool(tasks) and re.search(r"pytest(?!.*tests/test_)", tasks[-1].check) is not None)
        for f in sorted((project / "tests").glob("test_*.py")):
            if f"tests/{f.name}" not in covered and not runs_all:
                bad.append(f"tests/{f.name} is not run by any task's check")
        if replaced:
            ids = [t.id for t in tasks]
            if replaced in ids:
                bad.append(f"task `{replaced}` is still in the plan; replace it with smaller tasks")
            parts = [i for i in ids if i.startswith(replaced + "-")]
            if not 2 <= len(parts) <= 4:
                bad.append(f"expected 2 to 4 tasks named `{replaced}-1`, `{replaced}-2`, ...; found {len(parts)}")
    else:
        bad.append(f"unknown kind {kind!r}")
    return bad
