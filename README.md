# localmotive

Make a handful of personal machines behave like one inference service that is honest about
its own speed.

Local models are benchmarked on short prompts, one request at a time. Coding agents send long
prompts, several at once. The gap is large: a model that measures around 100 tok/s on a short
prompt can drop below 20 tok/s under a real agent on the same machine. localmotive sits
between the agent and your inference hosts and plans around what the hardware actually does.

It has three parts:

- a **gateway** (Python) that routes, queues and fans out requests across your hosts;
- a **pi extension** (`pi/`) that connects the [pi](https://github.com/badlogic/pi-mono) coding
  agent to the gateway, records its tool calls and keeps its context small;
- a **task runner and script compiler** that carry a plan through a local model one small,
  checked task at a time, and turn commands the agent keeps repeating into single tools.

**Status: early.** The gateway has a test suite on simulated hosts and runs daily in front of
four machines (vLLM, two Ollama hosts, LM Studio). SGLang and MLX hosts are untested. The roles
of that fleet each live on one machine, so choosing between machines for one role is tested on
simulated hosts only.

## What it does today

- **OpenAI-compatible gateway** over any number of hosts (llama.cpp, vLLM, SGLang, MLX, or
  anything that speaks `/v1/chat/completions`), streaming included.
- **Routing on measured speed.** Each host has a profile: prompt-reading speed, generation
  speed at different context depths, and how speed degrades with simultaneous requests. A
  request goes where it is predicted to finish soonest, counting the slowdown it would cause
  to requests already running there.
- **Cache affinity.** A conversation goes back to the host that already holds its prefix, so
  tens of thousands of tokens are not re-read.
- **Governor.** Each host has an in-flight limit; extra requests wait at the gateway instead
  of slowing everything on the host.
- **Self-correction.** Every response updates the host's profile, so a wrong number in the
  config converges on reality.
- **Fan-out.** `POST /v1/map` runs many small schema-constrained calls across the fleet, with
  an optional reduce step.
- **Budgets.** `POST /v1/budget` says how many output tokens fit in a time limit on each host.
- **Decision log.** Every routing choice is stored in SQLite with its prediction and outcome.

In the simulated three-host test (workstation, Spark, Mac profiles; three long conversations
plus twelve short requests) measured routing finishes in about 38 simulated seconds against
65 for round-robin. That is a simulation, not a result on real hardware.

## Quick start

```bash
uv sync
cp fleet.example.toml fleet.toml        # then edit hosts and speeds
uv run localmotive serve --fleet fleet.toml --port 8200
```

Point any OpenAI client at `http://127.0.0.1:8200/v1`. The `model` field selects the route:

| `model` value | Meaning |
|---|---|
| `auto` (or any unknown name) | Any host |
| a role, e.g. `coder`, `tools`, `worker` | Any host with that role |
| a real model name | Hosts serving that model |
| `host:<name>` | That host only |

Other endpoints: `GET /fleet` (live state and totals), `GET /fleet/decisions`,
`POST /v1/map`, `POST /v1/budget`.

To try it without real servers:

```bash
uv run localmotive sim --name fast --port 8301 --gen-tps 100 --concurrency-scale 2=0.45
uv run localmotive sim --name wide --port 8302 --gen-tps 25 --concurrency-scale 2=0.9,8=0.6 --slots 8
```

To measure a real host (this sends real load to it):

```bash
uv run localmotive bench workstation --fleet fleet.toml --depths 1000,8000,32000 --concurrency 1,2,4
```

### Fan-out example

```bash
curl -s localhost:8200/v1/map -H 'Content-Type: application/json' -d '{
  "items": ["text of file one", "text of file two"],
  "instruction": "Summarise this file.",
  "schema": {"type": "object", "required": ["summary"], "properties": {"summary": {"type": "string"}}},
  "reduce": {"instruction": "Merge these summaries.", "role": "coder"}
}'
```

## Using it with pi

```bash
npm install -g @mariozechner/pi-coding-agent
pi -e /path/to/localmotive/pi/index.ts --model localmotive/coder
```

The extension:

- registers every gateway role as a model (`localmotive/coder`, `localmotive/worker`, ...) with
  a deliberately small working context, so pi compacts early instead of letting the context grow;
- records every tool call and model call to `.localmotive/trace.jsonl`;
- shortens long tool output and keeps the full text in `.localmotive/out/`;
- adds `run_check` when started by the task runner: one call that runs the task's check;
- adds `lm_map` (apply one instruction to many files in parallel, off the main context) and
  `lm_ask` (a second opinion from another role in a fresh context);
- registers compiled scripts from `.localmotive/scripts/` as tools;
- tells the model when a reply was cut off at the output limit, so it continues in smaller steps.

Settings: `LOCALMOTIVE_URL`, `LOCALMOTIVE_API_KEY`, `LOCALMOTIVE_CONTEXT` (default 64000),
`LOCALMOTIVE_MAX_OUTPUT` (default 16384), `LOCALMOTIVE_DIGEST` (default 6000 characters),
`LOCALMOTIVE_BASH_TIMEOUT` (default 180 s), `LOCALMOTIVE_MAX_TOOL_CALLS` (default 120),
`LOCALMOTIVE_GUARDS=0` to turn the guards off.

## Running a plan

Long unattended sessions are where local models fail. `localmotive work` avoids them: each
task runs in a fresh agent session that sees only the project's context files and its own
instructions, and is done only when its check command passes. A failed check starts another
fresh session that is given the failure output. Passing tasks are committed to git.

```toml
# plan.toml
[project]
model = "localmotive/coder"
context = ["SPEC.md"]
attempts = 3

[[task]]
id = "lexer"
check = "uv run pytest -q tests/test_lexer.py"
prompt = "Create the lexer described in the spec. Read tests/test_lexer.py first."
```

```bash
uv run localmotive work plan.toml            # resumable: finished tasks are skipped
uv run localmotive work plan.toml --report   # time, model calls and tokens per task
```

Write the checks yourself (or with a stronger model). A local model marking its own work is
not a check.

## From a goal to a program

`localmotive work` carries out a plan you wrote. `localmotive plan` has the fleet write the plan
too: you describe the program in a text file and the local models write the specification, the
tests, the plan and the code, each step reviewed by another model.

You need the gateway running (Quick start), `pi` installed (above), `git`, and a fleet with at
least a `coder` role. A `review` role on a second machine, or a second model, is strongly advised:
a model that reviews its own work finds little.

```bash
cat > goal.txt <<'EOF'
wc2: a command-line program in Python 3 (standard library only, one file wc2.py).
- `python3 wc2.py FILE...` prints lines, words and bytes per file, and a total for several files.
- A file that does not exist is an error on stderr and exit code 1; the other files are still counted.
- `samples/poem.txt` is a real file to try it on.
EOF
uv run localmotive plan goal.txt --dir ~/projects/wc2 --build
```

Say in the goal what the program is called, what it is written in, each command with its exact
output, and what counts as an error. If you have real inputs, put them in `samples/` of the
project directory beforehand, and commands that must work on them in `probes.toml` (next section).

A later change goes the same way: `uv run localmotive plan change.txt --dir ~/projects/wc2 --extend --build`.

All the instructions the models are given are in this repository (`src/localmotive/planner.py`,
`work.py`, `challenge.py`); nothing but your `fleet.toml` and your goal lives outside it. A run
takes from half an hour to several hours, so start it where it survives your terminal
(`tmux`, `systemd-run --user`). Useful settings: `LOCALMOTIVE_REVIEWERS` (roles asked to review,
default `review`), `LOCALMOTIVE_CONTEXT` (the coder's context in tokens).

## Checking that the result is real

Tests written by the same models that write the code can pass while the program does not work.
In one project 67 tests passed while the renderer drew an empty picture. Three things stand
outside the tests:

- **Probes** (`probes.toml` in the project, written by you): commands that run the program on real
  inputs from `samples/`. A probe may name a picture and say in words what it must show; a
  vision-capable model in the fleet (`LOCALMOTIVE_VISION`, default `coder,alt1`) looks at it.
  One judge alone is not believed when a second can look: at the end of a build a picture passes
  only if two judges say so, and a probe re-run after a task fails only if two say so; when they
  disagree, the first looks again at the full-size picture. A reviewer or judge that has not
  answered within `LOCALMOTIVE_ASK_TIMEOUT` seconds (default 600) counts as not having answered.
  Probes run at the end of a build, and a probe that has passed once is run again after every
  accepted task: a task that breaks it is not accepted. Sessions cannot edit probes or samples;
  the runner restores them. `localmotive probes --dir D` runs them by hand.
  The picture a probe failed on is kept in `.localmotive/out/probes/failed/` with the judge's words.
- **A display of their own.** Sessions, checks and tests run on a nested X server (Xephyr) that the
  runner starts and minimises: programs under test draw there and get mouse and keyboard there
  (`localmotive screen --drag` moves that display's pointer). Tests neither depend on nor disturb
  the desktop the owner is using; only the final probes look at the real screen. That display
  has no window manager. `display = "real"` in `[project]` turns it off.
- **Acceptance.** A task is accepted when its own check passes (narrow and quick: its stage's
  tests), then the project's `regress` command (the whole suite) passes once, then the audit and
  the owner's probes. The rules, each learned from a failure:
  a failing test gets a second look only if its file has passed before, and then must pass twice
  in a row (recorded in `.localmotive/flaky.txt`); the audit compares everything since the task
  began, a finding goes back to the programmer only when two reviewers share it, the author is
  never a reviewer, and an audit nobody could do is logged; a build task that changes existing
  tests keeps the change only if two reviewers find it justified, otherwise the tests are put
  back; the owner's probes and samples are restored before every check; a probe nobody could
  judge stops the run; a task with `only = [...]` gets every other file put back; the check's
  time limit follows the measured time of passing runs; stopping the runner ends its session,
  and sessions left by a dead runner are ended at the next start; the second opinion comes from
  the first of the other reviewers in `LOCALMOTIVE_REVIEWERS` that answers, so a machine that is
  off does not turn every two-reviewer rule into a refusal; a session that finds a test no
  correct program could pass writes `.localmotive/test-fault.md` and stops, and the reviewers
  decide at once (a model had diagnosed such a test in its first session and was sent back
  twice more, because it may not touch tests); the audit is shown what the task added to the
  notes, since a task that measures or verifies leaves no code; the full check leaves out the
  tests of tasks that are still to be built; and a task the reviewers sent back although its
  check passes is no longer raced, because "first passing check" is then won by the lane that
  does least: the main model works alone on what the reviewers named.
- **Size follows the request.** For a change to an existing program the expectations are as long
  as the request (three lines suffice), a small change is one build stage, criteria are one or
  two sentences, a test may cover several criteria in one run of the program, and new tests are
  run against the existing build before any code is written, so a test that fails for a reason
  of its own is corrected while that is cheap. Reviewers are given the stages under review, not
  the first pages of the specification.
- **A check runs its own stage.** A task's check runs the tests of its own build stage; `regress`
  in `[project]` is the whole suite, which the runner runs once each time a task's own check has
  passed, without the tests of tasks not built yet. The plan check rejects a plan whose checks
  repeat earlier test files.
- **Notes stay short.** When `.localmotive/notes.md` passes 16,000 characters, a model rewrites it
  between tasks to what a later session needs (build and test commands, pitfalls, decisions,
  measured numbers); the full text goes to `notes-archive.md`. A rewrite that is empty, too long
  or not a list is discarded. On a real 75,000-character file this gave 8,400 characters that
  still held the first day's build facts, which the earlier rule (hand over the recent end) lost.
- **Evaluation.** `localmotive replay DIR --tasks a,b --label NAME` builds finished tasks again,
  each in a clone at the commit before it was accepted, and `localmotive replay --out PATH` prints
  attempts, seconds and tokens per task and per solved task for every label: run it once per
  model, fleet or runner version and compare.
  First measurement (one run per configuration, so only large differences mean anything): 14
  finished build tasks of two projects (SQL over CSV in Rust, a Redis-protocol server in C) built
  again by the main model alone and by a race of six lanes on four machines.

  | Configuration | Accepted | Attempts | Seconds per task | Prompt tokens | Output tokens |
  |---|---|---|---|---|---|
  | main model alone | 14 of 14 | 16 | 279 | 21.8 M | 0.45 M |
  | race, six lanes | 14 of 14 | 15 | 289 | 51.5 M | 1.11 M |

  The race was not faster (23% faster on one project, 30% slower on the other) and used 2.4 times
  the tokens. Every race was won by a lane of the main model on the main machine; the other three
  machines never came first. So racing is off unless asked for, and the same slots are used for
  different work instead: tasks marked `parallel = true` (the test files of different stages) are
  each built by a runner of its own in a copy of the project, `lanes` at a time (default 3), and
  their changes are applied to the project one after another; one that does not apply beside the
  others is built again in the project.
- **Where the time went.** `localmotive timing --dir D [--task c6-]` shows, per task, how long the
  model worked, how long tools ran inside sessions and the rest (the runner's checks, probes,
  waiting), with context sizes and output speed, and names the waste it can see.
  A *screen probe* checks what a windowed program really displays: give `start` (the command
  that opens the window), `window` (its title) and `expect`. The runner starts the program,
  brings the window to the front, captures that area of the display (X11: `xwininfo`, `import`)
  and has the vision model judge the capture. With `drag = "x1,y1,x2,y2"` (fractions of the
  window, `button = 3` for the right button) it first drags the real mouse pointer inside the window, to check what the program
  shows after the user acts; `localmotive screen --drag` gives tests the same. A program's own saved picture or report says
  nothing about its window; a passing test suite did not notice a viewer whose window was never
  drawn into.
  A project with a screen probe is built by one lane at a time by default. `screen_lanes = 3` in
  `[project]` lets models race, each lane on a nested display and temporary directory of its own;
  measured on a GPU path tracer, three lanes at once made timing-dependent window tests fail (two of
  three runs of 38 tests, where a single run passes), so use it only for programs that are light to
  render.

  ```toml
  [[probe]]
  id = "helmet-front"
  run = "cmake --build build >/dev/null && ./build/viewer --headless samples/helmet.glb --out {out}/helmet.png"
  image = "{out}/helmet.png"
  expect = "The front of a helmet with a dark visor, filling a good part of the frame. Not an empty picture."
  ```
- **Gap inspection** (`localmotive gaps --dir D`): after a build, one session marks each expectation
  as met, citing the source line, or missing; a second tries to refute it. What is missing is
  written as a change request for `localmotive plan --extend`.
- **Hostile checks** (`localmotive challenge --dir D`, and at the end of `plan --build` unless
  `--no-challenge`): the tests and the code come from one plan, so what the plan did not think of is
  in neither. Two fresh sessions are given only the owner's goal and the built program and are told
  to break it, one on the forms of input it accepts (features combined, negated and alternate
  spellings, boundary values), one on what it keeps and how it fails (restart, kill -9, time,
  bad input). Each hands in commands that fail now, with the expected value computed
  independently of the program. A command counts only when it fails twice and two reviewers,
  reading the goal, both find the program at fault and not the command. What is confirmed is
  added to `probes.toml` as `found-*` and written as a change request, which `plan --build`
  carries out once. On two finished projects whose tests and probes all passed, this confirmed
  9 of 10 and 7 of 8 commands handed in, among them three of the five defects a person had found
  there by hand (it missed table aliases and BETWEEN) and eight more nobody had noticed (an
  aggregate over zero rows printing no row, a file read twice where once was promised, a header
  printed before an error, `SET k v EX 0` accepted). One hand-in rested on a wrong belief about
  the reference behaviour, and a reviewer threw it out. A second model as hunter was worse than
  none: 37 minutes and nothing handed in, where the coder model needed 4 to 17.
- **Small changes take a short way** (`plan --extend`; `--quick` and `--full` force either way).
  A change used to pass nine planning sessions whatever its size: expectations and their review,
  feasibility, stages, specification and its review, tests and their review, the plan. On three
  real repairs that was 33 to 41 minutes of planning for 10 to 19 minutes of coding. Now the
  coder model is first asked one question: is this something one programmer does in one sitting,
  with nothing to try out first? If so the change is one build stage: a session specifies it,
  a session writes its tests (which must fail on the program as it is), two reviewers read both
  at once and a session revises, and the one-task build plan is written by the runner itself.
  A real request (code inside a list item in a Markdown converter) took 11 minutes from the
  request to all probes passing, 8 of them in the review. No answer to the question means the
  full way.
- **Audit**: after a task's check passes, a reviewer compares the diff with the task. On the last
  attempt a second reviewer decides, and tests are changed only when two reviewers find them wrong.

## Script compiler

After each task the runner mines `.localmotive/trace.jsonl` for shell commands, or short
sequences of them, that the agent ran three or more times. Each becomes
`.localmotive/scripts/<name>.sh` with a manifest, and in later sessions the agent sees one
tool (`script_<name>`) that runs it and returns only the exit code and the end of the output.

```bash
uv run localmotive scripts mine      # show candidates
uv run localmotive scripts compile   # write, replay once, keep the ones that run
```

Scripts are built from the recorded commands, not written by a model. Commands that delete,
move, install, push or redirect output are never compiled. A script that stops working is
retired automatically and the agent goes back to plain commands.

## Does it work?

Two projects were specified with acceptance tests written up front, then built entirely by a
mid-size open-weights model on one GPU through `localmotive work`:

| Project | Tasks | Result | Agent time |
|---|---|---|---|
| A statically typed language: lexer, parser, type checker, bytecode compiler, stack VM, CLI (about 2,000 lines) | 9 | 134 of 134 acceptance tests pass | 45 min counted, plus about 110 min lost to the failures below |
| A durable job queue on SQLite: leases, retries, HTTP API, worker, CLI (about 600 lines) | 6 | 39 of 39 pass, every task on the first attempt | 8 min |

The first project is where the guard rails in this repository came from. Each of these
stopped it at some point, and each now has a fix that is on by default:

- unbounded thinking used the whole reply budget and produced nothing (fix: a thinking budget
  set in the fleet file);
- with thinking off, a long session repeated one file read 279 times while its context grew
  past 140k tokens (fix: repeated-call detector, tool and context budgets, handoff note);
- a task that was too large (compiler and VM at once) never converged in three attempts; split
  into three smaller tasks, each passed first time;
- a half-written program looped and took 88 GB of memory (fix: memory-limited scopes and time
  limits on every shell command).

With those fixes in place both projects were rebuilt from spec and tests alone, unattended,
by three different open-weights models (one run each, so read it as a smoke test, not a ranking):

| Model | Job queue | Language | Notes |
|---|---|---|---|
| A | 39 of 39, 20 min | 134 of 134, 43 min | one task needed a second attempt |
| B | 39 of 39, 6 min | 134 of 134, 26 min | same task needed a second attempt |
| C (fastest generator, small context) | 39 of 39, 8 min | stopped at task 3 of 9 | left a syntax error on all three attempts |

Most of the gap between A and B was time spent waiting on hung commands, not model speed;
that is what the time limits are for. Fan-out across two machines was also tried: it works,
and a machine serving a large, wordy model takes a correspondingly small share of the items.

What did not help: the generated project outline (`map = true`) made no measurable difference
in one with/without comparison, so it is off by default. The script compiler saved little
here, because test output was already short; the token cost of these runs was dominated by
re-sending the conversation on every turn (96% of prompt tokens were cache hits), so fewer
turns and shorter sessions matter more than shorter tool output.

## Things local models need that this handles

- **Runaway thinking.** Some models can spend a whole reply budget on reasoning and answer
  nothing. `extra_body` and `role_body` in the fleet file set request fields per host or per
  role, for example `thinking_budget_tokens = 1200` on llama.cpp, or
  `chat_template_kwargs = { enable_thinking = false }`.
- **Values a server does not accept.** A `rewrite` table on a host translates request values
  before forwarding, for example `[hosts.pc.rewrite.reasoning_effort]` with `medium = "high"`
  for a server that has no medium effort. When the agent gets no answer at all, the runner
  stops with the server's error instead of spending the task's attempts.
- **Loops and bloated sessions.** The extension refuses a call repeated a third time with no
  file change in between, and when a session passes its tool or context budget it asks the
  model for a short handoff note and ends; the runner gives the note to the next fresh session.
- **Runaway programs.** Shell commands get a default time limit, and the runner puts each agent
  session and each check in a memory-limited systemd scope where only the offending command is
  killed.
- **Shared servers.** `yield_external = true` on a llama.cpp host makes the gateway wait while
  other clients are using that server, instead of slowing them down.
- **Overlapping requests.** `max_inflight` queues extra requests at the gateway.

## Roadmap

| Step | State |
|---|---|
| Gateway core, profiler, telemetry | done |
| Routing: affinity, cost model, governor, budgets, decision log | done (several real hosts untested) |
| Fan-out endpoint | done |
| Integration against real hosts | llama.cpp, vLLM, Ollama, LM Studio in use; SGLang, MLX untested |
| pi extension: role models, recorder, digests, fan-out, second opinion | done |
| Task runner with checked tasks, guard rails, handoff notes | done |
| Script compiler | done (sequences and one-parameter templates) |
| Classifier decider (small routing model) | not started; no client in use sends `auto` (42,000 logged requests all named their role) |
| Evaluation: tokens and wall-clock per solved task | `localmotive replay`; first numbers above |
| Learned decider trained on the decision log | measured, not built: on 42,000 logged requests a model fitted to what is known when routing cut the latency error by 5% (3.06 s to 2.91 s mean on the main host), while knowing the reply length cuts it to 0.75 s. The unknown is how long the reply will be, and nothing logged predicts it |

## Limits to know about

- Cache affinity is inferred from routing history, and it only credits a cached prefix to the
  same conversation.
- Token counts before a request are estimated from characters and calibrated from responses.
- The pitch is efficiency, not higher benchmark scores.

## Non-goals

Not a model server, not a way to split one model across machines, not a Kubernetes control
plane, not a new coding agent.

## Development

```bash
uv run pytest
```

Licence: Apache-2.0.
