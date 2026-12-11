"""Command line: serve the gateway, run a simulated host, inspect the fleet, profile a host."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _serve(a) -> int:
    import uvicorn
    from .app import create_app
    from .config import load_fleet
    from .gateway import Gateway
    fleet = load_fleet(a.fleet)
    uvicorn.run(create_app(Gateway(fleet)), host=a.host, port=a.port, log_level="info")
    return 0


def _sim(a) -> int:
    import uvicorn
    from .config import Speed
    from .sim import make_sim
    scale = {1: 1.0}
    for part in filter(None, (a.concurrency_scale or "").split(",")):
        k, v = part.split("=")
        scale[int(k)] = float(v)
    speed = Speed(prompt_tps=a.prompt_tps, gen_tps=[(1000, a.gen_tps)], concurrency_scale=scale)
    uvicorn.run(make_sim(speed, slots=a.slots, time_scale=a.time_scale, name=a.name),
                host=a.host, port=a.port, log_level="warning")
    return 0


def _fleet(a) -> int:
    import httpx
    h = {"Authorization": "Bearer " + a.api_key} if a.api_key else {}
    r = httpx.get(a.url.rstrip("/") + "/fleet", headers=h, timeout=10)
    print(json.dumps(r.json(), indent=2))
    return 0 if r.status_code == 200 else 1


def _bench(a) -> int:
    from .bench import run_bench
    from .config import load_fleet
    fleet = load_fleet(a.fleet)
    if a.hostname not in fleet.hosts:
        print(f"unknown host {a.hostname!r}; known: {', '.join(fleet.hosts)}", file=sys.stderr)
        return 2
    depths = [int(x) for x in a.depths.split(",")]
    conc = [int(x) for x in a.concurrency.split(",")]
    print(run_bench(fleet.hosts[a.hostname], depths, conc, a.max_tokens))
    return 0


def _scripts(a) -> int:
    from pathlib import Path
    from .scripts import compile_project, mine
    project = Path(a.dir).resolve()
    if a.action == "mine":
        for c in mine(project, a.min_count):
            print(f"{c.count:>3}x  {' ; '.join(c.commands)}")
        return 0
    for rep in compile_project(project, a.min_count, do_validate=not a.no_validate):
        print(f"{'registered' if rep['registered'] else 'rejected  '}  {rep['name']}  ({rep['note']}, seen {rep['seen']}x)")
    return 0


def _work(a) -> int:
    from pathlib import Path
    from .work import report, run_plan
    if a.report:
        print(report(Path(a.plan)))
        return 0
    return run_plan(Path(a.plan), only=a.only)


def _plan(a) -> int:
    from pathlib import Path
    from .planner import preflight, write_bootstrap, write_tests_plan
    from .work import run_plan
    problems = preflight()
    if problems and not a.ignore_preflight:
        for x in problems:
            print("MACHINE PROBLEM: " + x, file=sys.stderr)
        print("Not planning on a machine in this state: the plan would be built around the fault. "
              "Fix it, or pass --ignore-preflight.", file=sys.stderr)
        return 3
    project = Path(a.dir).resolve()
    if a.extend:
        from .planner import write_change, write_change_spec, write_change_tests
        if not (project / "SPEC.md").exists() or not (project / "plan.toml").exists():
            print("--extend needs a project that `localmotive plan` already built", file=sys.stderr)
            return 2
        from .planner import change_is_quick, write_quick_plan
        quick = change_is_quick(project, Path(a.goal), True if getattr(a, "quick", False)
                                else False if getattr(a, "full", False) else None)
        print("[plan] a small change: specification, tests, one review, then the build" if quick else
              "[plan] a change planned in full: expectations, feasibility, stages, then specification and tests",
              flush=True)
        code = run_plan(write_change(project, Path(a.goal), a.model, quick=quick))
        if code == 0 and not quick:
            code = run_plan(write_change_spec(project, a.model))
        if code == 0:
            code = run_plan(write_change_tests(project, a.model))
        if code == 0 and quick:
            write_quick_plan(project)
    else:
        code = run_plan(write_bootstrap(project, Path(a.goal), a.model))
        if code == 0:
            code = run_plan(write_tests_plan(project, a.model))
    if code == 0 and a.build:
        code = run_plan(project / "plan.toml")
        # The build passed its own tests and the owner's probes. Now it is attacked from the goal alone;
        # what is confirmed goes through the same pipeline once, as a change request.
        if code == 0 and not a.no_challenge and not a.extend:
            from .challenge import challenge
            if challenge(project):
                req = project / ".localmotive" / "challenge-request.txt"
                return _plan(argparse.Namespace(goal=str(req), dir=str(project), model=a.model, build=True,
                                                extend=True, ignore_preflight=True, no_challenge=True))
    return code


def _challenge(a) -> int:
    from pathlib import Path
    from .challenge import challenge
    hunters = [tuple(h.split("=", 1)) for h in a.hunters.split(",")] if a.hunters else None
    found = challenge(Path(a.dir).resolve(), hunters)
    for c in found:
        print(f"- {c['id']}: {' '.join(c['claim'].split())}")
    if found:
        print(f"Pass .localmotive/challenge-request.txt to `localmotive plan ... --dir {a.dir} --extend --build`.")
    return 6 if found else 0


def _gaps(a) -> int:
    from pathlib import Path
    from .planner import gaps_request, write_gaps
    from .work import run_plan
    project = Path(a.dir).resolve()
    if not list((project / ".localmotive").glob("expectations*.md")):
        print("no expectations file in this project: nothing to inspect against", file=sys.stderr)
        return 2
    code = run_plan(write_gaps(project, a.model))
    if code:
        return code
    text = gaps_request(project)
    out = project / ".localmotive" / "gaps-request.txt"
    out.write_text(text)
    print(text or "nothing missing")
    if text:
        print(f"Written to {out}; pass it to `localmotive plan {out} --dir {project} --extend --build`.")
    return 0


def _screen(args) -> int:
    from .screen import capture_shown, drag, find_window
    wid = int(args.id, 0) if args.id else None
    why = ""
    if args.drag:
        if wid is None:
            found = find_window(args.title or "")
            wid = found[0] if found else None
        why = drag(wid, args.drag, args.button) if wid is not None else f"no window titled {args.title!r}"
        if not why and args.out:
            import time
            time.sleep(args.wait)
    if not why and args.out:
        why = capture_shown(Path(args.out), wid, args.title)
    elif not why and not args.drag:
        why = "give --out, --drag or both"
    if why:
        print(why, file=sys.stderr)
    return 1 if why else 0


def _fingerprint_cmd(a) -> int:
    from .work import _fingerprint
    print(_fingerprint(Path(a.dir).resolve()))
    return 0


def _display(a) -> int:
    """Run a command on a display of its own, as the runner does for sessions and checks."""
    import os
    import subprocess
    from .screen import private_display
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        print("give the command to run, after --", file=sys.stderr)
        return 2
    got = private_display(show=a.show)
    if not got:
        print("no private display (needs DISPLAY and Xephyr)", file=sys.stderr)
        return 2
    try:
        return subprocess.run(cmd, env={**os.environ, "DISPLAY": got[1]}).returncode
    finally:
        got[0].terminate()


def _replay(a) -> int:
    from .replay import replay, report
    out = Path(a.out).resolve()
    if a.tasks:
        if not a.dir or not a.label:
            print("give the project directory and --label", file=sys.stderr)
            return 2
        replay(Path(a.dir).resolve(), [t for t in a.tasks.split(",") if t], out, a.label, a.plan)
    print(report(out))
    return 0


def _timing(a) -> int:
    from .timing import report
    print(report(Path(a.dir).resolve(), a.task or ""))
    return 0


def _probes(a) -> int:
    from pathlib import Path
    from .work import run_probes
    results = run_probes(Path(a.dir).resolve(), strict=True)
    for r in results:
        print(f"{r['id']}: " + ("ok" if r["ok"] else "not judged: " + r["why"] if r["ok"] is None else "FAILED\n" + r["why"]))
    if not results:
        print("no probes.toml in this project")
    return 1 if any(r["ok"] is False for r in results) else 0


def _verify(a) -> int:
    from pathlib import Path
    from .planner import verify
    bad = verify(a.kind, Path(a.dir).resolve(), a.plan, a.replaced, a.stage, a.file)
    for b in bad:
        print("PROBLEM: " + b)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="localmotive", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the gateway")
    s.add_argument("--fleet", default="fleet.toml")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8200)
    s.set_defaults(fn=_serve)

    s = sub.add_parser("sim", help="run a simulated inference host")
    s.add_argument("--name", default="sim")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8301)
    s.add_argument("--prompt-tps", type=float, default=1500)
    s.add_argument("--gen-tps", type=float, default=50)
    s.add_argument("--concurrency-scale", help="e.g. 2=0.6,4=0.35")
    s.add_argument("--slots", type=int, default=1)
    s.add_argument("--time-scale", type=float, default=1.0)
    s.set_defaults(fn=_sim)

    s = sub.add_parser("fleet", help="show live fleet state from a running gateway")
    s.add_argument("--url", default="http://127.0.0.1:8200")
    s.add_argument("--api-key")
    s.set_defaults(fn=_fleet)

    s = sub.add_parser("bench", help="measure a host's speed profile (competes with live work on that host)")
    s.add_argument("hostname")
    s.add_argument("--fleet", default="fleet.toml")
    s.add_argument("--depths", default="1000,8000,32000")
    s.add_argument("--concurrency", default="1,2,4")
    s.add_argument("--max-tokens", type=int, default=200)
    s.set_defaults(fn=_bench)

    s = sub.add_parser("scripts", help="turn repeated agent shell commands into single tools")
    s.add_argument("action", choices=["mine", "compile"])
    s.add_argument("--dir", default=".")
    s.add_argument("--min-count", type=int, default=3)
    s.add_argument("--no-validate", action="store_true", help="do not replay each script once")
    s.set_defaults(fn=_scripts)

    s = sub.add_parser("work", help="run a task plan through a local agent, one checked task at a time")
    s.add_argument("plan")
    s.add_argument("--only", help="run just this task id")
    s.add_argument("--report", action="store_true", help="print time and tokens per task and exit")
    s.set_defaults(fn=_work)

    s = sub.add_parser("plan", help="from a goal file to SPEC.md, acceptance tests and plan.toml, written by the fleet")
    s.add_argument("goal", help="a text file with what you want, in your own words")
    s.add_argument("--dir", required=True, help="project directory (created if missing)")
    s.add_argument("--model", default="localmotive/coder")
    s.add_argument("--build", action="store_true", help="carry out the resulting plan straight away")
    s.add_argument("--extend", action="store_true",
                   help="GOAL is a change request for a project this command already built in --dir")
    s.add_argument("--ignore-preflight", action="store_true", help="plan even if the machine check finds a fault")
    s.add_argument("--quick", action="store_true",
                   help="with --extend: plan the change as one stage (specification, tests, one review); "
                        "by default the coder model is asked whether the change is that small")
    s.add_argument("--full", action="store_true", help="with --extend: always plan the change in full")
    s.add_argument("--no-challenge", action="store_true",
                   help="with --build: do not attack the finished program and repair what is confirmed")
    s.set_defaults(fn=_plan)

    s = sub.add_parser("challenge", help="attack a built program from its goal: failing commands, confirmed by two reviewers, become probes")
    s.add_argument("--dir", required=True)
    s.add_argument("--hunters", help="focus=model pairs, e.g. forms=localmotive/alt1,state=localmotive/coder")
    s.set_defaults(fn=_challenge)

    s = sub.add_parser("gaps", help="inspect a built project: which expectations does the code really meet")
    s.add_argument("--dir", required=True)
    s.add_argument("--model", default="localmotive/coder")
    s.set_defaults(fn=_gaps)

    s = sub.add_parser("probes", help="run the owner's probes (probes.toml) on a project and judge the results")
    s.add_argument("--dir", required=True)
    s.set_defaults(fn=_probes)

    s = sub.add_parser("fingerprint", help="hash of a project's own files (used to tell whether a check ran on these files)")
    s.add_argument("--dir", default=".")
    s.set_defaults(fn=_fingerprint_cmd)

    s = sub.add_parser("display", help="run a command on a display of its own (a nested X server), e.g. a project's window tests")
    s.add_argument("--show", action="store_true", help="leave the nested display's window visible instead of minimised")
    s.add_argument("command", nargs=argparse.REMAINDER)
    s.set_defaults(fn=_display)

    s = sub.add_parser("timing", help="where a build's time went: model, tools, runner; context sizes; waste")
    s.add_argument("--dir", required=True)
    s.add_argument("--task", help="only tasks whose id starts with this, e.g. c6-")
    s.set_defaults(fn=_timing)

    s = sub.add_parser("replay", help="evaluation: build finished tasks again from the commit before each, under a label, and compare labels")
    s.add_argument("dir", nargs="?", help="the finished project (a git repository the runner built)")
    s.add_argument("--tasks", help="comma-separated task ids to build again; without it only the report is printed")
    s.add_argument("--label", help="name of this configuration, e.g. the coder model")
    s.add_argument("--out", default="replay", help="where the clones and results go (default ./replay)")
    s.add_argument("--plan", default="plan.toml")
    s.set_defaults(fn=_replay)

    s = sub.add_parser("screen", help="capture what the display really shows in a window (brought to the front first)")
    s.add_argument("--id", help="X11 window id (decimal or 0x...)")
    s.add_argument("--title", help="window title, when no id is given")
    s.add_argument("--out", help="write a PNG of the window's area of the display here")
    s.add_argument("--drag", help="first drag the real mouse inside the window: x1,y1,x2,y2 as fractions "
                   "(0..1) of its width and height, e.g. 0.3,0.5,0.7,0.5")
    s.add_argument("--button", type=int, default=1, help="mouse button for --drag (1 left, 2 middle, 3 right)")
    s.add_argument("--wait", type=float, default=1.0, help="seconds between the drag and the capture")
    s.set_defaults(fn=_screen)

    s = sub.add_parser("verify", help="mechanical check of a planning stage's output (used as a task check)")
    s.add_argument("kind", choices=["expectations", "feasibility", "change-feasibility", "change-stages", "spec-stage", "spec", "helpers", "tests", "plan", "split", "gaps", "challenges"])
    s.add_argument("--file", help="with `gaps`: the gaps file to check")
    s.add_argument("--dir", default=".")
    s.add_argument("--plan", default="plan.toml")
    s.add_argument("--stage", type=int, help="with `tests` or `spec-stage`: the build stage to check")
    s.add_argument("--replaced", help="a task id that must have been replaced by smaller tasks")
    s.set_defaults(fn=_verify)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
