"""Planner and runner recovery, with a scripted stand-in for the agent."""
import stat
import textwrap

from localmotive.planner import probe_environment, verify, write_bootstrap
from localmotive.work import load_plan, run_plan


def test_environment_probe_reports_tools():
    text = probe_environment()
    assert "## Tools on PATH" in text and "python3" in text


def test_bootstrap_plans_load_and_tests_are_split_by_stage(tmp_path):
    from localmotive.planner import criteria_by_stage, write_tests_plan
    goal = tmp_path / "goal.txt"
    goal.write_text("a small tool")
    boot = write_bootstrap(tmp_path / "proj", goal)
    root, proj, tasks = load_plan(boot)
    assert root == (tmp_path / "proj").resolve() and (root / "GOAL.md").read_text() == "a small tool"
    assert [t.id for t in tasks] == ["expectations", "expectations-review", "feasibility", "spec", "spec-review"]
    assert tasks[4].critique["files"][-1] == "SPEC.md" and "reviewing a specification" in tasks[4].critique["ask"]
    assert (root / ".localmotive" / "environment.md").exists()

    spec = ("## Acceptance criteria\n- AC-1 [S1] — builds\n- AC-2 [S2] — renders; see AC-1\n"
            "- AC-3 (stage 2): shades\n- AC-4 — loose\n## Build stages\n1. a\n2. b\n")
    assert criteria_by_stage(spec) == {0: ["AC-4"], 1: ["AC-1"], 2: ["AC-2", "AC-3"]}
    (root / "SPEC.md").write_text(spec)
    _, _, tasks = load_plan(write_tests_plan(root))
    assert [t.id for t in tasks] == ["tests-helpers", "tests-s0", "tests-s1", "tests-s2", "tests-review", "plan"]
    assert "test_02_" in tasks[3].prompt and "AC-2, AC-3" in tasks[3].prompt and 'prompt = """' in tasks[5].prompt
    assert all(t.free_tests for t in tasks)
    (root / "tests").mkdir()
    assert verify("tests", root, stage=2) == ["no file tests/test_02_<name>.py yet"]


def test_verify_spec_names_what_is_missing(tmp_path):
    assert verify("spec", tmp_path) == ["SPEC.md does not exist"]
    (tmp_path / "SPEC.md").write_text("## Overview\n" + "x" * 4000)
    bad = verify("spec", tmp_path)
    assert any("## Acceptance criteria" in b for b in bad) and any("build.sh" in b for b in bad)


_PLAN = '''
[project]
dir = "."
attempts = 1
memory_max = ""
[[task]]
id = "a"
check = "test -f one.txt && test -f two.txt"
prompt = """
Create one.txt and two.txt. This prompt is long enough to stand on its own, as the checker demands.
"""
[[task]]
id = "b"
check = "test -f three.txt"
prompt = """
Create three.txt. This prompt is long enough to stand on its own, as the plan checker demands.
"""
'''


def test_verify_plan_checks_test_coverage_and_replacement(tmp_path):
    (tmp_path / "plan.toml").write_text(_PLAN)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_01_x.py").write_text("")
    bad = verify("plan", tmp_path)
    assert any("test_01_x.py is not run" in b for b in bad) and any("2 tasks" in b for b in bad)
    assert any("still in the plan" in b for b in verify("plan", tmp_path, replaced="a"))


_FAKE_AGENT = r'''#!/usr/bin/env python3
"""Stands in for the agent: cannot do task `a` in one go, can split it, can do the parts."""
import pathlib, re, sys
prompt = sys.argv[-1]
tid = re.search(r"Task `([\w-]+)`", prompt).group(1)
if tid == "split-a":
    plan = pathlib.Path("plan.toml").read_text()
    head, rest = plan.split("[[task]]", 1)
    b = "[[task]]" + rest.split("[[task]]", 1)[1]
    part = '[[task]]\nid = "a-{n}"\ncheck = "{c}"\nprompt = """\nPart {n} of the work on a, described at enough length for the plan checker to accept it.\n"""\n'
    pathlib.Path("plan.toml").write_text(head + part.format(n=1, c="test -f one.txt")
                                         + part.format(n=2, c="test -f one.txt && test -f two.txt") + b)
elif tid == "a-1":
    pathlib.Path("one.txt").write_text("1")
elif tid == "a-2":
    pathlib.Path("two.txt").write_text("2")
elif tid == "b":
    pathlib.Path("three.txt").write_text("3")
'''


def test_failed_task_is_split_and_the_plan_continues(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALMOTIVE_URL", "http://127.0.0.1:9")      # no reviewer reachable
    monkeypatch.setenv("LOCALMOTIVE_PI_EXT", "unused")
    agent = tmp_path / "agent"
    agent.write_text(textwrap.dedent(_FAKE_AGENT))
    agent.chmod(agent.stat().st_mode | stat.S_IEXEC)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "plan.toml").write_text(_PLAN.replace('attempts = 1', 'attempts = 1\nscript_min_count = 99'))
    lines = []
    assert run_plan(proj / "plan.toml", pi_bin=str(agent), log=lines.append) == 0, "\n".join(lines)
    assert all((proj / f).exists() for f in ("one.txt", "two.txt", "three.txt"))
    assert any("split into smaller tasks: a-1, a-2" in x for x in lines), lines
    assert [t.id for t in load_plan(proj / "plan.toml")[2]] == ["a-1", "a-2", "b"]


_RACE_AGENT = r'''#!/usr/bin/env python3
"""The main model never finishes; the other one does the task on its copy."""
import pathlib, sys, time
model = sys.argv[sys.argv.index("--model") + 1]
if model == "slow":
    pathlib.Path("junk.txt").write_text("half done")
    time.sleep(60)
else:
    pathlib.Path("one.txt").write_text("1")
    pathlib.Path("two.txt").write_text("2")
'''


def test_race_takes_the_first_passing_copy_and_stops_the_rest(tmp_path, monkeypatch):
    import time
    monkeypatch.setenv("LOCALMOTIVE_PI_EXT", "unused")
    agent = tmp_path / "agent"
    agent.write_text(_RACE_AGENT)
    agent.chmod(agent.stat().st_mode | stat.S_IEXEC)
    proj = tmp_path / "proj"
    proj.mkdir()
    plan = _PLAN.split("[[task]]")
    (proj / "plan.toml").write_text(plan[0].replace("attempts = 1", 'attempts = 1\nmodel = "slow"\n'
                                    'racers = ["fast"]\nscript_min_count = 99\nrecover = false')
                                    + "[[task]]" + plan[1])
    lines = []
    t0 = time.monotonic()
    assert run_plan(proj / "plan.toml", pi_bin=str(agent), log=lines.append) == 0, "\n".join(lines)
    assert time.monotonic() - t0 < 30, "the slow lane was not stopped"
    assert (proj / "one.txt").exists() and not (proj / "junk.txt").exists()     # winner's tree replaced the loser's
    assert any("first to pass: fast" in x for x in lines), lines


def test_race_does_not_wait_forever_for_slow_lanes(tmp_path, monkeypatch):
    import time
    monkeypatch.setenv("LOCALMOTIVE_PI_EXT", "unused")
    agent = tmp_path / "agent"
    agent.write_text(_RACE_AGENT.replace('model == "slow"', 'model == "fast"').replace(
        'pathlib.Path("one.txt").write_text("1")\n    pathlib.Path("two.txt").write_text("2")', 'pass'))
    agent.chmod(agent.stat().st_mode | stat.S_IEXEC)
    proj = tmp_path / "proj"
    proj.mkdir()
    plan = _PLAN.split("[[task]]")
    (proj / "plan.toml").write_text(plan[0].replace("attempts = 1", 'attempts = 1\nmodel = "main"\n'
                                    'racers = ["fast"]\nrace_grace_s = 2\nscript_min_count = 99\nrecover = false')
                                    + "[[task]]" + plan[1])
    lines = []
    t0 = time.monotonic()
    assert run_plan(proj / "plan.toml", pi_bin=str(agent), log=lines.append) == 1     # nobody did the task
    assert time.monotonic() - t0 < 30 and any("not waiting for 1 slower lane" in x for x in lines), lines


def test_change_request_plans_only_new_stages(tmp_path):
    from localmotive.planner import write_change, write_change_tests
    (tmp_path / ".localmotive").mkdir()
    spec = "\n".join(["## Overview", "x" * 3000, "## Build", "setup.sh build.sh", "## Interface", "## Behaviour",
                      "## Acceptance criteria"] + [f"- AC-{i} [S{(i - 1) // 2 + 1}] — old {i}" for i in range(1, 13)]
                     + ["## Build stages"] + [f"- S{k} — t{k}: adds" for k in range(1, 7)] + ["## Out of scope", "- pbr"])
    (tmp_path / "SPEC.md").write_text(spec)
    (tmp_path / "GOAL.md").write_text("A viewer.\n")
    (tmp_path / "plan.toml").write_text('[project]\ndir = "."\n')
    goal = tmp_path / "change.txt"
    goal.write_text("Add PBR.")
    first = write_change(tmp_path, goal)
    assert [t.id for t in load_plan(first)[2]] == ["c2-expectations", "c2-expectations-review", "c2-feasibility", "c2-stages"]
    assert "## Change request 2\n\nAdd PBR." in (tmp_path / "GOAL.md").read_text()
    assert write_change(tmp_path, goal) == first                       # resumed: same change number
    assert any("1 to 10 new build stages" in b for b in verify("spec", tmp_path))
    new = spec.replace("## Build stages", "\n".join(f"- AC-{i} [S{7 + (i - 13) // 6}] — new {i}" for i in range(13, 25))
                       + "\n## Build stages").replace("## Out of scope", "- S7 — a: adds\n- S8 — b: adds\n## Out of scope")
    (tmp_path / "SPEC.md").write_text(new)
    assert verify("spec", tmp_path) == []
    ex = tmp_path / ".localmotive" / "expectations-c2.md"
    ex.write_text("".join(f"- E-{i} — thing {i}\n" for i in range(1, 13)))
    assert verify("expectations", tmp_path) == []
    assert any("E-1, E-2" in b for b in verify("spec", tmp_path))
    ex.write_text("".join(f"- E-{i} — thing {i} => " + ("excluded: hard\n" if i < 5 else "AC-13\n") for i in range(1, 13)))
    assert any("4 of 12" in b for b in verify("spec", tmp_path))
    ex.write_text("".join(f"- E-{i} — thing {i} => S{7 + i % 2}\n" for i in range(1, 13)))
    assert verify("change-stages", tmp_path) == []
    from localmotive.planner import write_change_spec
    tasks = load_plan(write_change_spec(tmp_path))[2]
    assert [t.id for t in tasks] == ["c2-spec-s7", "c2-spec-s8", "c2-spec-review"]
    assert "E-2 — thing 2" in tasks[0].prompt and "E-1 — thing 1" in tasks[1].prompt and "- S8 — b" in tasks[1].prompt
    assert any("### S7" in b for b in verify("spec-stage", tmp_path, stage=7))
    ex.write_text("".join(f"- E-{i} — thing {i} => S{7 + i % 2}: AC-{12 + i}\n" for i in range(1, 13)))
    (tmp_path / "SPEC.md").write_text(new.replace("## Acceptance criteria", "### S7 — a\n## Acceptance criteria"))
    assert verify("spec-stage", tmp_path, stage=7) == []
    assert verify("spec", tmp_path) == []
    ids = [t.id for t in load_plan(write_change_tests(tmp_path))[2]]
    assert ids == ["c2-tests-s7", "c2-tests-s8", "c2-tests-review", "c2-plan"]


def test_a_small_change_is_one_stage_with_three_planning_sessions_and_a_written_plan(tmp_path, monkeypatch):
    import json
    import localmotive.work as work
    from localmotive.planner import (change_is_quick, write_change, write_change_tests, write_quick_plan)
    (tmp_path / ".localmotive").mkdir()
    (tmp_path / "tests").mkdir()
    spec = "\n".join(["## Overview", "x" * 3000, "## Build", "setup.sh build.sh", "## Interface", "## Behaviour",
                      "## Acceptance criteria"] + [f"- AC-{i} [S{(i - 1) // 2 + 1}] — old {i}" for i in range(1, 13)]
                     + ["## Build stages"] + [f"- S{k} — t{k}: adds" for k in range(1, 7)] + ["", "## Out of scope", "- pbr"])
    (tmp_path / "SPEC.md").write_text(spec)
    (tmp_path / "GOAL.md").write_text("A viewer.\n")
    (tmp_path / "plan.toml").write_text('[project]\ndir = "."\ncontext = ["SPEC.md"]\n\n[[task]]\nid = "s6"\ncheck = "true"\nprompt = "old"\n')
    goal = tmp_path / "change.txt"
    goal.write_text("COUNT over no rows must print 0, it's '''empty''' now.")
    asked = []
    monkeypatch.setattr(work, "ask_model", lambda role, system, text, **k: asked.append(text) or json.dumps({"why": "w", "small": True}))
    assert change_is_quick(tmp_path, goal) is True and "- S6 — t6" in asked[0] and "COUNT over no rows" in asked[0]
    monkeypatch.setattr(work, "ask_model", lambda *a, **k: "")
    assert change_is_quick(tmp_path, goal) is False                    # nobody answered: planned in full
    assert change_is_quick(tmp_path, goal, True) is True
    first = write_change(tmp_path, goal, quick=True)
    assert [t.id for t in load_plan(first)[2]] == ["c2-spec-s7"]
    now = (tmp_path / "SPEC.md").read_text()
    assert "- S6 — t6: adds\n- S7 — Change request 2:" in now and now.rstrip().endswith("- pbr")
    assert change_is_quick(tmp_path, goal, False) is True              # begun the short way, resumed the short way
    assert write_change(tmp_path, goal) == first and (tmp_path / "SPEC.md").read_text() == now
    (tmp_path / "SPEC.md").write_text(now.replace("## Acceptance criteria", "### S7 — count\n## Acceptance criteria").replace(
        "## Build stages", "\n".join(f"- AC-{i} [S7] — new {i}" for i in range(13, 17)) + "\n## Build stages"))
    assert verify("spec-stage", tmp_path, stage=7) == [] and verify("spec", tmp_path) == []
    (tmp_path / "tests" / "test_07_count.py").write_text("def test_a():\n    '''AC-13 AC-14 AC-15 AC-16'''\n")
    tasks = load_plan(write_change_tests(tmp_path))[2]
    assert [t.id for t in tasks] == ["c2-tests-s7", "c2-review"]
    assert tasks[1].critique["stages"] == [7] and "tests/test_07_*.py" in tasks[1].critique["files"]
    root, proj, built = load_plan(write_quick_plan(tmp_path))
    assert [t.id for t in built] == ["c2-s7-change"] and proj["context"] == ["SPEC.md"]
    assert built[0].check.endswith("-q -x tests/test_07_count.py") and built[0].check.startswith("./build.sh && ") and proj["regress"]
    assert "'''empty'''" in built[0].prompt and "AC-13, AC-14" in built[0].prompt and not built[0].free_tests
    assert verify("plan", tmp_path) == []
    before = (tmp_path / "plan.toml").read_text()
    assert write_quick_plan(tmp_path).read_text() == before            # resumed: left as it is
