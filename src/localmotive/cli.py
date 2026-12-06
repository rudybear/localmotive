"""Command line: serve the gateway, run a simulated host, inspect the fleet, profile a host."""
from __future__ import annotations

import argparse
import json
import sys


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
        code = run_plan(write_change(project, Path(a.goal), a.model))
        if code == 0:
            code = run_plan(write_change_spec(project, a.model))
        if code == 0:
            code = run_plan(write_change_tests(project, a.model))
    else:
        code = run_plan(write_bootstrap(project, Path(a.goal), a.model))
        if code == 0:
            code = run_plan(write_tests_plan(project, a.model))
    if code == 0 and a.build:
        code = run_plan(project / "plan.toml")
    return code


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


def _probes(a) -> int:
    from pathlib import Path
    from .work import run_probes
    results = run_probes(Path(a.dir).resolve())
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
    s.set_defaults(fn=_plan)

    s = sub.add_parser("gaps", help="inspect a built project: which expectations does the code really meet")
    s.add_argument("--dir", required=True)
    s.add_argument("--model", default="localmotive/coder")
    s.set_defaults(fn=_gaps)

    s = sub.add_parser("probes", help="run the owner's probes (probes.toml) on a project and judge the results")
    s.add_argument("--dir", required=True)
    s.set_defaults(fn=_probes)

    s = sub.add_parser("verify", help="mechanical check of a planning stage's output (used as a task check)")
    s.add_argument("kind", choices=["expectations", "feasibility", "change-feasibility", "change-stages", "spec-stage", "spec", "helpers", "tests", "plan", "split", "gaps"])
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
