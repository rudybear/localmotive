

def test_probes_run_owner_commands(tmp_path):
    from localmotive.work import run_probes
    (tmp_path / "probes.toml").write_text(
        '[[probe]]\nid = "good"\nrun = "echo hi > {out}/good.txt"\n\n[[probe]]\nid = "bad"\nrun = "exit 3"\n')
    res = {r["id"]: r for r in run_probes(tmp_path)}
    assert res["good"]["ok"] is True and res["bad"]["ok"] is False
    assert (tmp_path / ".localmotive/out/probes/good.txt").exists()
    assert [r["id"] for r in run_probes(tmp_path, only={"good"})] == ["good"]


def _project(tmp_path, check, extra=""):
    import subprocess
    (tmp_path / "plan.toml").write_text(
        f'[project]\ndir = "."\n\n[[task]]\nid = "t1"\ncheck = "{check}"\n{extra}prompt = "do it"\n')
    (tmp_path / "a.txt").write_text("a\n")
    for cmd in (["init", "-q"], ["add", "-A"],
                ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "i"]):
        subprocess.run(["git", *cmd], cwd=tmp_path, check=True)
    from localmotive.work import _Run
    logs = []
    return _Run(tmp_path / "plan.toml", "pi", logs.append), logs


def _agent(tmp_path, body):
    import stat
    a = tmp_path / "agent"
    a.write_text("#!/usr/bin/env python3\nimport pathlib, subprocess, sys, os\n" + body)
    a.chmod(a.stat().st_mode | stat.S_IEXEC)
    return str(a)


def _reviews(monkeypatch, answers):
    """Reviewer roles answer from a table; every call is recorded."""
    import json
    import localmotive.work as work
    calls = []

    def ask(role, system, text, schema=None, max_tokens=0, fallback=True, timeout_s=None):
        calls.append((role, text if isinstance(text, str) else "picture"))
        a = answers.get(role)
        return a if isinstance(a, str) else json.dumps(a) if a is not None else ""
    monkeypatch.setattr(work, "ask_model", ask)
    monkeypatch.setenv("LOCALMOTIVE_REVIEWERS", "review,alt3")
    monkeypatch.setenv("LOCALMOTIVE_PI_EXT", "unused")
    return calls


def test_failing_and_new_tests_run_first():
    from localmotive.work import _fail_fast
    assert _fail_fast("./build.sh && uv run pytest -q -x tests/a.py") == "./build.sh && uv run pytest --ff --nf -q -x tests/a.py"
    assert _fail_fast("uv run pytest -q") == "uv run pytest --ff --nf -x -q"
    assert _fail_fast("uv run pytest -qx tests") == "uv run pytest --ff --nf -qx tests"
    assert _fail_fast("uv run --with pytest-xdist pytest -x") == "uv run --with pytest-xdist pytest --ff --nf -x"
    assert _fail_fast("localmotive verify plan --dir .") == "localmotive verify plan --dir ."


_FLAKY = ("echo pytest >/dev/null; n=$(cat .n 2>/dev/null || echo 0); n=$((n+1)); echo $n > .n; "
          "case \" {fail} \" in *\" $n \"*) echo 'FAILED tests/test_old.py::test_w - x'; exit 1;; esac; true")


def _flaky_project(tmp_path, fail, green=True):
    run, logs = _project(tmp_path, _FLAKY.format(fail=fail).replace('"', '\\"'))
    (tmp_path / ".localmotive").mkdir(exist_ok=True)
    if green:
        (tmp_path / ".localmotive/green.txt").write_text("tests/test_old.py\n")
    return run, logs


def test_old_test_that_fails_once_and_passes_twice_is_unreliable_not_broken(tmp_path):
    run, logs = _flaky_project(tmp_path, "1")
    assert run.check(run.tasks[0])[0]
    assert (tmp_path / ".n").read_text().strip() == "3"
    assert "tests/test_old.py::test_w" in (tmp_path / ".localmotive/flaky.txt").read_text()
    assert any("unreliable" in line for line in logs)


def test_one_pass_out_of_two_is_not_a_pass(tmp_path):
    run, _ = _flaky_project(tmp_path, "1 3")
    assert not run.check(run.tasks[0])[0]


def test_test_the_task_is_building_gets_no_second_look(tmp_path):
    run, _ = _flaky_project(tmp_path, "1", green=False)
    assert not run.check(run.tasks[0])[0]
    assert (tmp_path / ".n").read_text().strip() == "1"


def test_check_time_limit_follows_measured_time(tmp_path):
    import json
    run, _ = _project(tmp_path, "true")
    assert run.limit() == 300
    (tmp_path / ".localmotive/check-times.json").write_text(json.dumps({"a": 400.0}))
    assert run.limit() == 920


def test_task_limited_to_paths_gets_other_changes_put_back(tmp_path):
    import subprocess
    run, logs = _project(tmp_path, "true", 'only = ["plan.toml"]\n')
    task = run.tasks[0]
    run.base(task)
    (tmp_path / "a.txt").write_text("edited by a planning session\n")
    (tmp_path / "new.c").write_text("int x;\n")
    (tmp_path / "staged.c").write_text("int y;\n")
    subprocess.run(["git", "add", "staged.c"], cwd=tmp_path, check=True)
    (tmp_path / "done.c").write_text("int z;\n")
    subprocess.run(["git", "add", "done.c"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "by the session", "--", "done.c"],
                   cwd=tmp_path, check=True)
    (tmp_path / "plan.toml").write_text((tmp_path / "plan.toml").read_text() + "\n# changed\n")
    run.confine(task)
    assert (tmp_path / "a.txt").read_text() == "a\n"
    assert not any((tmp_path / n).exists() for n in ("new.c", "staged.c", "done.c"))
    assert "# changed" in (tmp_path / "plan.toml").read_text()
    assert (tmp_path / ".localmotive/out/stray/new.c").exists() and (tmp_path / ".localmotive/out/stray/done.c").exists()


def test_audit_sees_work_the_session_committed_itself(tmp_path, monkeypatch):
    import subprocess
    run, _ = _project(tmp_path, "true")
    task = run.tasks[0]
    run.base(task)
    (tmp_path / "a.txt").write_text("the real work\n")
    subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qam", "by the session"], cwd=tmp_path, check=True)
    calls = _reviews(monkeypatch, {"review": {"done": True, "missing": ""}})
    assert run.audit(task) == ("done", "") and "the real work" in calls[0][1]
    assert run.audit(task) == ("done", "") and len(calls) == 1          # the same diff is not asked twice


def test_audit_finding_needs_two_reviewers_and_the_author_is_not_one(tmp_path, monkeypatch):
    run, logs = _project(tmp_path, "true")
    task = run.tasks[0]
    run.base(task)
    (tmp_path / "a.txt").write_text("work\n")
    calls = _reviews(monkeypatch, {"review": {"done": False, "missing": "all of it"}, "alt3": {"done": True, "missing": ""}})
    assert run.audited(task) == "" and [c[0] for c in calls] == ["review", "alt3"]
    assert any("one reviewer finds the work incomplete" in x for x in logs)
    run._audits.clear()
    _reviews(monkeypatch, {"review": {"done": False, "missing": "all of it"}, "alt3": {"done": False, "missing": "yes"}})
    assert "all of it" in run.audited(task)
    monkeypatch.setenv("LOCALMOTIVE_REVIEWERS", "review")
    assert run.second_reviewer() == ""


def test_audit_that_nobody_could_do_is_logged_not_silent(tmp_path, monkeypatch):
    run, logs = _project(tmp_path, "true")
    run.base(run.tasks[0])
    (tmp_path / "a.txt").write_text("work\n")
    _reviews(monkeypatch, {})
    assert run.audited(run.tasks[0]) == "" and any("not audited" in x for x in logs)


def test_changed_tests_are_put_back_unless_two_reviewers_agree(tmp_path, monkeypatch):
    import subprocess
    run, logs = _project(tmp_path, "true")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text("def test_a():\n    assert f() == 4\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "tests"], cwd=tmp_path, check=True)
    task = run.tasks[0]
    run.base(task)
    weak = "def test_a():\n    assert True\n"
    (tmp_path / "tests/test_a.py").write_text(weak)
    (tmp_path / "tests/test_new.py").write_text("def test_n():\n    pass\n")
    _reviews(monkeypatch, {"review": {"justified": True, "reason": "ok"}, "alt3": {"justified": False, "reason": "weakened"}})
    assert "put back" in run.guard_tests(task)
    assert "f() == 4" in (tmp_path / "tests/test_a.py").read_text()
    assert (tmp_path / "tests/test_new.py").exists()                     # adding tests is free
    assert (tmp_path / ".localmotive/out/test-edits/tests/test_a.py").read_text() == weak
    (tmp_path / "tests/test_a.py").write_text("def test_a():\n    assert f() == 5\n")
    _reviews(monkeypatch, {"review": {"justified": True, "reason": "4 was miscalculated"}, "alt3": {"justified": True, "reason": "yes"}})
    assert run.guard_tests(task) == "" and "== 5" in (tmp_path / "tests/test_a.py").read_text()


def test_task_is_not_accepted_when_the_full_check_fails(tmp_path, monkeypatch):
    from localmotive.work import run_plan
    _reviews(monkeypatch, {"review": {"done": True, "missing": ""}})
    agent = _agent(tmp_path, "pathlib.Path('one.txt').write_text('1')\npathlib.Path('broken.txt').write_text('x')\n")
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 2\nextra_rounds = 0\nrecover = false\n'
                                    'regress = "test ! -f broken.txt"\n\n[[task]]\nid = "t"\ncheck = "test -f one.txt"\nprompt = "make one"\n')
    lines = []
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=lines.append) == 1
    assert any("its own check passes, but the full check fails" in x for x in lines), lines


def test_owner_files_are_restored_before_the_check_and_unseen_probes_stop_the_run(tmp_path, monkeypatch):
    import json
    import pytest as _pytest
    from localmotive.work import run_plan
    _reviews(monkeypatch, {"review": {"done": True, "missing": ""}})
    agent = _agent(tmp_path, "pathlib.Path('one.txt').write_text('1')\n"
                             "pathlib.Path('probes.toml').write_text('[[probe]]\\nid = \"p\"\\nrun = \"true\"\\n')\n")
    proj = tmp_path / "p"
    proj.mkdir()
    owner = '[[probe]]\nid = "p"\nrun = "test -f one.txt && echo x > {out}/p.png"\nimage = "{out}/p.png"\nexpect = "x"\n'
    (proj / "probes.toml").write_text(owner)
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 1\nextra_rounds = 0\nrecover = false\n\n'
                                    '[[task]]\nid = "t"\ncheck = "test -f one.txt && grep -q image probes.toml"\nprompt = "make one"\n')
    (proj / ".localmotive").mkdir()
    (proj / ".localmotive/probes.json").write_text(json.dumps({"p": True}))
    with _pytest.raises(SystemExit) as stop:                             # no vision model answers: not a pass
        run_plan(proj / "plan.toml", pi_bin=agent, log=lambda _l: None)
    assert "could not be judged" in str(stop.value)
    assert (proj / "probes.toml").read_text() == owner                   # and the check ran on the owner's file


def test_base_moves_past_work_other_tasks_had_accepted(tmp_path):
    import subprocess
    run, _ = _project(tmp_path, "true")
    task = run.tasks[0]
    first = run.base(task)

    def commit(msg):
        (tmp_path / "a.txt").write_text(msg)
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qam", msg], cwd=tmp_path, check=True)
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    commit("S1: by this task's own session")
    other = commit("repair-x: done by localmotive/coder in 1 attempt(s)")
    commit("S1: more by this task's session")
    assert run.base(task) == first                    # within one run the base stays
    run2, _ = _project_again(tmp_path)
    assert run2.base(run2.tasks[0]) == other          # a new run: the other task's work is not this task's


def _project_again(tmp_path):
    from localmotive.work import _Run
    logs = []
    return _Run(tmp_path / "plan.toml", "pi", logs.append), logs


def test_private_display_name_does_not_outlive_the_display(monkeypatch):
    import os
    from localmotive.work import _close_display

    class Gone:
        def terminate(self):
            pass
    monkeypatch.setenv("DISPLAY", ":77")
    monkeypatch.setenv("LOCALMOTIVE_REAL_DISPLAY", ":1")
    _close_display(Gone())
    assert os.environ["DISPLAY"] == ":1" and "LOCALMOTIVE_REAL_DISPLAY" not in os.environ


def _judges(monkeypatch, table):
    """Vision roles answer from a table of role -> list of (matches, sees), one entry per look."""
    import localmotive.work as work
    looks = []

    def look(role, image, expect, side=768):
        looks.append((role, side))
        left = table.get(role) or []
        return left.pop(0) if left else None
    monkeypatch.setattr(work, "_look", look)
    monkeypatch.setenv("LOCALMOTIVE_VISION", "a,b")
    return looks


def test_a_picture_is_not_failed_or_finally_passed_by_one_judge(tmp_path, monkeypatch):
    from localmotive.work import _judge_image
    img = tmp_path / "x.png"
    # A probe re-run after a task: one "matches" is enough, the second judge is not asked.
    looks = _judges(monkeypatch, {"a": [(True, "helmet")], "b": [(False, "blank")]})
    assert _judge_image(img, "e")[0] is True and looks == [("a", 768)]
    # "Does not match" stands only when the second judge agrees.
    _judges(monkeypatch, {"a": [(False, "blank")], "b": [(False, "blank")]})
    assert _judge_image(img, "e")[0] is False
    # They disagree: the first looks again at the full-size picture, and that settles it.
    looks = _judges(monkeypatch, {"a": [(False, "blank"), (True, "helmet, small")], "b": [(True, "helmet")]})
    good, why = _judge_image(img, "e")
    assert good is True and looks[-1] == ("a", 1536)
    # The final probes: a pass needs both.
    _judges(monkeypatch, {"a": [(True, "helmet"), (False, "back of a helmet")], "b": [(False, "back")]})
    good, why = _judge_image(img, "e", strict=True)
    assert good is False and "disagreed" in why
    _judges(monkeypatch, {"a": [(True, "helmet")], "b": [(True, "helmet")]})
    assert _judge_image(img, "e", strict=True)[0] is True
    # Only one model can look: its answer is used and marked; none: unjudged.
    _judges(monkeypatch, {"a": [], "b": [(True, "helmet")]})
    good, why = _judge_image(img, "e", strict=True)
    assert good is True and "one judge" in why
    _judges(monkeypatch, {})
    assert _judge_image(img, "e")[0] is None


def test_a_reviewer_is_not_waited_for_longer_than_the_limit(monkeypatch):
    import socket
    import threading
    import time
    import localmotive.work as work
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    held = []
    threading.Thread(target=lambda: [held.append(srv.accept()) for _ in range(4)], daemon=True).start()
    monkeypatch.setenv("LOCALMOTIVE_URL", f"http://127.0.0.1:{srv.getsockname()[1]}")
    monkeypatch.setenv("LOCALMOTIVE_ASK_TIMEOUT", "1")
    t0 = time.monotonic()
    assert work.ask_model("review", "s", "t", fallback=False) == ""      # a host that accepts and never answers
    assert time.monotonic() - t0 < 5
    srv.close()


def test_screen_project_races_only_with_a_display_per_lane(tmp_path, monkeypatch):
    run, logs = _project(tmp_path, "true")
    monkeypatch.setenv("LOCALMOTIVE_RACERS", "m1,m2,m3,m4")
    task = run.tasks[0]
    assert run.racers(task) == ["m1", "m2", "m3", "m4"]                   # nothing on the screen: all lanes
    (tmp_path / "probes.toml").write_text('[[probe]]\nid = "w"\nstart = "x"\nwindow = "x"\nexpect = "x"\n')
    assert run.racers(task) == [] and "not racing" in logs[-1]           # one screen, no private displays
    run.display = object()                                               # private displays are in use
    assert run.racers(task) == []                                        # still one lane unless asked for
    monkeypatch.setenv("LOCALMOTIVE_SCREEN_LANES", "3")
    assert run.racers(task) == ["m1", "m2"]                              # three lanes in all


def test_racing_lanes_get_their_own_display_and_the_winner_is_checked_in_the_project(tmp_path, monkeypatch):
    import localmotive.screen as screen
    import localmotive.work as work
    _reviews(monkeypatch, {"review": {"done": True, "missing": ""}})
    started, ended = [], []

    class Disp:
        def __init__(self, n):
            self.n = n

        def terminate(self):
            ended.append(self.n)

        def poll(self):
            return None

    def private_display(size="", show=False, host=None):
        started.append(host)
        return Disp(len(started)), f":9{len(started)}"
    monkeypatch.setattr(screen, "private_display", private_display)
    monkeypatch.setenv("LOCALMOTIVE_REAL_DISPLAY", ":1")
    monkeypatch.setenv("DISPLAY", ":20")
    # The agent writes the display it was given; only a lane (not :20) writes the file the check wants.
    agent = _agent(tmp_path, "d = os.environ.get('DISPLAY', '')\npathlib.Path('seen.txt').write_text(d)\n"
                             "import time\n"
                             "if d == ':20':\n    time.sleep(30)\nelse:\n    pathlib.Path('won.txt').write_text(d)\n")
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "probes.toml").write_text('[[probe]]\nid = "w"\nstart = "x"\nwindow = "x"\nexpect = "x"\n')
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 1\nextra_rounds = 0\nrecover = false\n'
                                    'racers = ["m1"]\n\n[[task]]\nid = "t"\n'
                                    'check = "test -f won.txt && test \\"$DISPLAY\\" = \\"$(cat seen.txt)\\""\nprompt = "p"\n')
    run = work._Run(proj / "plan.toml", agent, lambda _l: None)
    work._git(proj, "init", "-q")
    run.display = Disp(0)
    ok, out = run.race(run.tasks[0], "p", ["m1"])
    assert started == [":1"] and ended == [1]                            # the lane's display: on the real screen, closed after
    assert (proj / "won.txt").read_text() == ":91"                       # the lane worked and was checked on its own display


def test_a_second_reviewer_that_is_off_is_replaced_by_the_next(tmp_path, monkeypatch):
    run, logs = _project(tmp_path, "true")
    calls = _reviews(monkeypatch, {"review": {"done": False, "missing": "the parser"},
                                   "alt1": {"done": False, "missing": "no parser"}})       # alt3 is off
    monkeypatch.setenv("LOCALMOTIVE_REVIEWERS", "review,alt3,alt1")
    (tmp_path / "a.txt").write_text("changed\n")
    assert "Second reviewer: no parser" in run.audited(run.tasks[0])
    assert [c[0] for c in calls] == ["review", "alt3", "alt1"]


def test_replay_builds_a_finished_task_again_from_the_commit_before_it(tmp_path, monkeypatch):
    import subprocess
    from localmotive.replay import replay, report
    from localmotive.work import run_plan
    _reviews(monkeypatch, {"review": {"done": True, "missing": ""}})
    agent = _agent(tmp_path, "pathlib.Path('one.txt').write_text('1')\n")
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 1\nextra_rounds = 0\nrecover = false\n\n'
                                    '[[task]]\nid = "t"\ncheck = "test -f one.txt"\nprompt = "make one"\n')
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "plan"]):
        subprocess.run(["git", *cmd], cwd=proj, check=True)
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=lambda _l: None) == 0
    rows = replay(proj, ["t", "nosuch"], tmp_path / "ev", "first", pi_bin=agent, log=lambda _l: None)
    assert [(r["task"], r["ok"], r["attempts"]) for r in rows] == [("t", True, 1)]
    clone = tmp_path / "ev/first/t"
    assert (clone / "one.txt").exists()                                   # built again in the clone
    log = subprocess.run(["git", "log", "--format=%s"], cwd=clone, capture_output=True, text=True).stdout
    assert log.count("t: done by") == 1                                   # from before it, not on top of it
    text = report(tmp_path / "ev")
    assert "first" in text and "1/1" in text and "per solved task" in text


def test_a_reported_test_fault_goes_to_the_reviewers_at_once(tmp_path, monkeypatch):
    from localmotive.work import run_plan, _RULES
    import re
    assert "test-fault.md" in _RULES
    calls = _reviews(monkeypatch, {"review": {"fault": "tests", "reason": "compares two different paths"},
                                   "alt3": {"fault": "tests", "reason": "paths differ by design"}})
    # The session cannot pass the check; it reports the test. The repair session (it may edit tests) fixes it.
    agent = _agent(tmp_path, "p = sys.argv[-1]\n"
                             "if 'reviewer believes the acceptance tests are at fault' in p:\n"
                             "    pathlib.Path('t.sh').write_text('true\\n')\n"
                             "else:\n"
                             "    pathlib.Path('.localmotive/test-fault.md').write_text('t.sh line 1 can never pass')\n"
                             "    pathlib.Path('work.txt').write_text('real work')\n"
                             "pathlib.Path('.localmotive/n').open('a').write('x')\n")
    proj = tmp_path / "p"
    (proj / ".localmotive").mkdir(parents=True)
    (proj / "t.sh").write_text("false\n")
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 3\naudit = false\n\n'
                                    '[[task]]\nid = "t"\ncheck = "sh t.sh"\nprompt = "p"\n')
    logs = []
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=logs.append) == 0
    assert (proj / ".localmotive/n").read_text() == "xx"                  # one session, then the repair: not 3 + extra rounds
    assert any("reports a faulty test" in ln for ln in logs)
    assert "can never pass" in calls[0][1]                               # the reviewers saw the claim


def test_full_check_leaves_out_tests_that_later_tasks_build(tmp_path, monkeypatch):
    from localmotive.work import run_plan
    _reviews(monkeypatch, {"review": {"done": True, "missing": ""}})
    agent = _agent(tmp_path, "n = 'a' if '`a`' in sys.argv[-1] else 'b'\npathlib.Path(n + '.txt').write_text(n)\n")
    proj = tmp_path / "p"
    (proj / "tests").mkdir(parents=True)
    (proj / "tests/test_x.py").write_text(
        "import pathlib\ndef test_a():\n    assert pathlib.Path('a.txt').exists()\n"
        "def test_b():\n    assert pathlib.Path('b.txt').exists()\n")
    (proj / "plan.toml").write_text(
        '[project]\ndir = "."\nattempts = 1\nextra_rounds = 0\nrecover = false\nregress = "python -m pytest -q tests"\n\n'
        '[[task]]\nid = "a"\ncheck = "python -m pytest -q tests/test_x.py -k test_a"\nprompt = "make a"\n\n'
        '[[task]]\nid = "b"\ncheck = "python -m pytest -q tests/test_x.py -k test_b"\nprompt = "make b"\n')
    logs = []
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=logs.append) == 0   # task a is not failed by test_b
    assert any("leaves out 1 test(s)" in ln for ln in logs)
    assert sum("leaves out" in ln for ln in logs) == 1                    # for the last task nothing is left out


def test_audit_sees_what_the_task_recorded_in_the_notes(tmp_path, monkeypatch):
    run, _ = _project(tmp_path, "true")
    calls = _reviews(monkeypatch, {"review": {"done": True, "missing": ""}})
    (tmp_path / ".localmotive").mkdir(exist_ok=True)
    (tmp_path / ".gitignore").write_text(".localmotive/\n")                # a project need not track the notes
    (tmp_path / ".localmotive/notes.md").write_text("- an older note of another task\n")
    run.base(run.tasks[0])                                               # the task begins here
    (tmp_path / "a.txt").write_text("changed\n")
    with (tmp_path / ".localmotive/notes.md").open("a") as f:
        f.write("- measured: 2.1 s wall clock, 240 MB peak\n")
    (tmp_path / ".localmotive/other.txt").write_text("runner state, not for the reviewer\n")
    assert run.audited(run.tasks[0]) == ""
    assert "240 MB peak" in calls[0][1] and "runner state" not in calls[0][1] and "older note" not in calls[0][1]


def test_work_the_reviewers_sent_back_is_not_raced_again(tmp_path, monkeypatch):
    from localmotive.work import run_plan
    monkeypatch.setenv("LOCALMOTIVE_RACERS", "m1,m2")
    calls = _reviews(monkeypatch, {"review": {"done": False, "missing": "only a skeleton"},
                                   "alt3": {"done": False, "missing": "a skeleton"}})
    # Every session appends the model it ran as; the work is "complete" from the third session on.
    agent = _agent(tmp_path, "m = sys.argv[sys.argv.index('--model') + 1]\n"
                             "f = pathlib.Path('who.txt')\nf.write_text((f.read_text() if f.exists() else '') + m + '\\n')\n"
                             "pathlib.Path('.localmotive/seen').open('a').write(('sent back' in sys.argv[-1] and 'S' or '-'))\n")
    proj = tmp_path / "p"
    (proj / ".localmotive").mkdir(parents=True)
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 2\nextra_rounds = 0\nrecover = false\nracers = []\naudit_later = false\n\n'
                                    '[[task]]\nid = "t"\ncheck = "test -f who.txt"\nprompt = "p"\n')
    import subprocess
    for cmd in (["init", "-q"], ["add", "plan.toml"], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "plan"]):
        subprocess.run(["git", *cmd], cwd=proj, check=True)
    logs = []
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=logs.append) == 1
    assert (proj / ".localmotive/rejected-t.txt").exists()
    assert (proj / ".localmotive/seen").read_text() == "-S"               # the second session was told
    run2_logs = []
    from localmotive.work import _Run
    run = _Run(proj / "plan.toml", agent, run2_logs.append)
    run.proj["racers"] = ["m1"]
    assert run.racers(run.tasks[0]) == []                                # a later run: still the main model alone
    (proj / ".localmotive/rejected-t.txt").unlink()
    assert run.racers(run.tasks[0]) == ["m1"]


def _built(tmp_path):
    import subprocess
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "GOAL.md").write_text("A program `say` that prints yes, and with --no prints no.\n")
    (proj / "say").write_text("#!/bin/sh\necho yes\n")
    (proj / "say").chmod(0o755)
    (proj / ".gitignore").write_text(".localmotive/*\n")
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "built"]):
        subprocess.run(["git", *cmd], cwd=proj, check=True)
    return proj


_HUNT_FILE = """[[challenge]]
id = "no-flag"
claim = "The goal says that with --no the program prints no; it prints yes."
run = '''got=$(./say --no); want=no; test "$got" = "$want" || { echo "got: $got"; echo "want: $want"; exit 1; }'''

[[challenge]]
id = "shouts"
claim = "The program should print YES in capitals when asked loudly, which it does not."
run = '''got=$(./say --loud); want=YES; test "$got" = "$want" || { echo "got: $got"; echo "want: $want"; exit 1; }'''
"""


def test_a_hunters_command_must_fail_on_the_program_as_it_is(tmp_path):
    from localmotive.challenge import verify_hunt
    proj = _built(tmp_path)
    (proj / ".localmotive").mkdir()
    f = proj / ".localmotive/hunt-forms.toml"
    f.write_text(_HUNT_FILE)
    assert verify_hunt(proj, ".localmotive/hunt-forms.toml") == []
    f.write_text(_HUNT_FILE.replace("want=no", "want=yes"))                 # passes now: shows no defect
    assert any("passes on the program" in b for b in verify_hunt(proj, ".localmotive/hunt-forms.toml"))
    f.write_text('tried = "little"\n')                                       # nothing found needs an account
    assert verify_hunt(proj, ".localmotive/hunt-forms.toml")
    f.write_text('tried = "%s"\n' % ("x" * 300))
    assert verify_hunt(proj, ".localmotive/hunt-forms.toml") == []


def test_only_what_two_reviewers_confirm_becomes_a_probe_and_a_request(tmp_path, monkeypatch):
    import json
    import localmotive.work as work
    from localmotive.challenge import challenge
    from localmotive.work import load_probes
    proj = _built(tmp_path)
    agent = _agent(tmp_path, "import os\nos.makedirs('.localmotive', exist_ok=True)\n"
                             "pathlib.Path('.localmotive/hunt-forms.toml').write_text(%r)\n"
                             "pathlib.Path('say').write_text('tampered')\n" % _HUNT_FILE)

    def ask(role, system, text, schema=None, max_tokens=0, fallback=True, timeout_s=None):
        if role == "alt3":
            return ""                                                       # a reviewer that is off
        return json.dumps({"why": "w", "verdict": "beyond" if "capitals" in text and role == "alt1" else "program"})
    monkeypatch.setattr(work, "ask_model", ask)
    monkeypatch.setenv("LOCALMOTIVE_REVIEWERS", "review,alt3,alt1")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=":")
    found = challenge(proj, [("forms", "localmotive/alt1")], log=lambda _l: None, pi_bin=agent)
    assert [c["id"] for c in found] == ["forms-no-flag"]                    # the other one: reviewers disagree
    assert [p["id"] for p in load_probes(proj)] == ["found-forms-no-flag"]
    assert "prints no" in (proj / ".localmotive/challenge-request.txt").read_text()
    assert (proj / "say").read_text().startswith("#!/bin/sh")              # a hunter changes no project file
    assert challenge(proj, [("forms", "localmotive/alt1")], log=lambda _l: None, pi_bin=agent) == []   # known already


def test_a_found_probe_that_still_fails_after_the_repair_is_judged_again(tmp_path, monkeypatch):
    from localmotive.challenge import recheck
    import json
    import localmotive.work as work
    from localmotive.work import load_probes
    proj = tmp_path / "p"
    (proj / ".localmotive").mkdir(parents=True)
    (proj / "GOAL.md").write_text("say prints hi; headers are lower case")
    block = '\n# Found by `localmotive challenge` and confirmed by two reviewers: %s\n[[probe]]\nid = "found-%s"\nrun = \'\'\'false\'\'\'\n'
    (proj / "probes.toml").write_text('[[probe]]\nid = "own"\nrun = "true"\n' + block % ("a count over nothing must be 0", "count")
                                      + block % ("headers must be lower case", "case"))
    seen = []

    def ask(role, system, text, schema=None, max_tokens=0, fallback=True, timeout_s=None):
        seen.append(text)
        return json.dumps({"why": "the header case is not its claim", "verdict": "command"})
    monkeypatch.setattr(work, "ask_model", ask)
    monkeypatch.setenv("LOCALMOTIVE_REVIEWERS", "review,alt1")
    gone = recheck(proj, [{"id": "found-count", "ok": False, "why": "got: count\nwant: COUNT"}], log=lambda _l: None)
    assert gone == {"found-count"} and "headers must be lower case" in seen[0] and "Since then" in seen[0]
    assert [p["id"] for p in load_probes(proj)] == ["own", "found-case"]
    assert "found-count" in (proj / ".localmotive/probes-dropped.toml").read_text()
    monkeypatch.setattr(work, "ask_model", lambda *a, **k: json.dumps({"why": "w", "verdict": "program"}))
    assert recheck(proj, [{"id": "found-case", "ok": False, "why": "got: A"}], log=lambda _l: None) == set()


def test_long_notes_are_condensed_between_tasks_and_the_rest_is_kept(tmp_path, monkeypatch):
    import localmotive.work as work
    run, logs = _project(tmp_path, "true")
    notes = run.state / "notes.md"
    notes.write_text("- build with make\n" * 400)
    assert run.prune_notes(limit=100_000) is False                          # short enough: untouched
    monkeypatch.setattr(work, "ask_model", lambda *a, **k: "sorry")
    assert run.prune_notes(limit=5000) is False and notes.read_text().count("make") == 400   # unusable rewrite
    monkeypatch.setattr(work, "ask_model", lambda *a, **k: "## Build\n" + "- build with make; it takes 3 s\n" * 60)
    assert run.prune_notes(limit=5000) is True
    assert len(notes.read_text()) < 3200 and "notes-archive.md" in notes.read_text()
    assert (run.state / "notes-archive.md").read_text().count("build with make") == 400


def test_independent_tasks_are_built_side_by_side_and_a_clash_is_built_in_the_project(tmp_path, monkeypatch):
    import subprocess, time
    from localmotive.work import run_plan
    proj = tmp_path / "p"
    proj.mkdir()
    # Each session writes its own file and appends a line to a shared one; b and c append at the same
    # place, so one of them cannot be applied beside the other and is built again in the project.
    agent = _agent(tmp_path, "import re, time\nn = re.search(r'make (\\w)', sys.argv[-1]).group(1)\n"
                             "time.sleep(1)\npathlib.Path(n + '.txt').write_text(n)\n"
                             "if n in 'bc':\n    f = pathlib.Path('shared.txt'); f.write_text(f.read_text() + n + '\\n')\n")
    task = '[[task]]\nid = "%s"\nfree_tests = true\nparallel = true\ncheck = "test -f %s.txt"\nprompt = "make %s"\n'
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 1\nextra_rounds = 0\nrecover = false\nlanes = 3\n\n'
                                    + "\n".join(task % (x, x, x) for x in "abc")
                                    + '\n[[task]]\nid = "z"\nfree_tests = true\ncheck = "test -f c.txt"\nprompt = "make z"\n')
    (proj / "shared.txt").write_text("top\n")
    (proj / ".gitignore").write_text(".localmotive/*\n")
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "plan"]):
        subprocess.run(["git", *cmd], cwd=proj, check=True)
    monkeypatch.setenv("LOCALMOTIVE_PI", agent)
    logs = []
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=logs.append) == 0
    assert all((proj / f"{x}.txt").exists() for x in "abcz")
    assert sorted((proj / "shared.txt").read_text().split()) == ["b", "c", "top"]
    text = "\n".join(logs)
    assert "building side by side" in text and text.count("beside other tasks") == 2
    assert "does not fit beside" in text
    done = subprocess.run(["git", "log", "--format=%s"], cwd=proj, capture_output=True, text=True).stdout
    assert all(f"{x}: done by" in done for x in "abcz")


def test_an_earlier_test_that_a_later_task_must_break_goes_to_the_reviewers(tmp_path, monkeypatch):
    import subprocess
    from localmotive.work import run_plan
    calls = _reviews(monkeypatch, {"review": {"fault": "tests", "reason": "pins the unfinished state", "done": True, "missing": ""},
                                   "alt3": {"fault": "tests", "reason": "same"}})
    monkeypatch.setenv("LOCALMOTIVE_REVIEWERS", "review,alt3")
    proj = tmp_path / "p"
    (proj / "tests").mkdir(parents=True)
    # The old test demands that the new file is absent. The build session cannot satisfy both; the
    # repair session (it may edit tests) corrects the old test.
    (proj / "tests/test_old.py").write_text("import os\ndef test_old():\n    assert not os.path.exists('new.txt')\n")
    (proj / "tests/test_new.py").write_text("import os\ndef test_new():\n    assert os.path.exists('new.txt')\n")
    agent = _agent(tmp_path, "p = sys.argv[-1]\npathlib.Path('new.txt').write_text('n')\n"
                             "if 'believes the acceptance tests are at fault' in p:\n"
                             "    pathlib.Path('tests/test_old.py').write_text('def test_old():\\n    pass\\n')\n")
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 2\nextra_rounds = 0\n'
                                    'regress = "python -m pytest -q tests"\n\n[[task]]\nid = "t"\n'
                                    'check = "python -m pytest -q tests/test_new.py"\nprompt = "make new"\n')
    (proj / ".gitignore").write_text(".localmotive/*\n__pycache__/\n.pytest_cache/\n")
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "plan"]):
        subprocess.run(["git", *cmd], cwd=proj, check=True)
    logs = []
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=logs.append) == 0
    assert "after the tests were corrected" in "\n".join(logs)
    assert any("tests/test_old.py" in c[1] for c in calls)                 # reviewers were shown the old test


def test_the_audit_runs_beside_the_next_task_and_a_finding_becomes_a_repair_task(tmp_path, monkeypatch):
    import json, subprocess, time
    import localmotive.work as work
    from localmotive.work import run_plan
    order = []

    def ask(role, system, text, schema=None, max_tokens=0, fallback=True, timeout_s=None):
        if "make a" not in text:
            return json.dumps({"done": True, "missing": ""})
        if "accepted when its tests passed" in text:                    # the repair task's own audit
            order.append("audit of the repair")
            return json.dumps({"done": True, "missing": ""})
        time.sleep(1.5)                                                 # a slow reviewer
        order.append(f"audit of a by {role}")
        return json.dumps({"done": False, "missing": "a.txt is empty"})
    monkeypatch.setattr(work, "ask_model", ask)
    monkeypatch.setenv("LOCALMOTIVE_REVIEWERS", "review,alt3")
    monkeypatch.setenv("LOCALMOTIVE_PI_EXT", "unused")
    agent = _agent(tmp_path, "import re\nn = re.search(r'Task `([\\w-]+)`', sys.argv[-1]).group(1)\n"
                             "pathlib.Path(n + '.txt').write_text(n)\n"
                             "pathlib.Path('.localmotive/order').open('a').write(n + ' ')\n")
    proj = tmp_path / "p"
    (proj / ".localmotive").mkdir(parents=True)
    task = '[[task]]\nid = "%s"\ncheck = "test -f %s.txt"\nprompt = "make %s"\n'
    (proj / "plan.toml").write_text('[project]\ndir = "."\nattempts = 1\nextra_rounds = 0\nrecover = false\n\n'
                                    + "\n".join(task % (x, x, x) for x in "abc"))
    (proj / ".gitignore").write_text(".localmotive/*\n")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "plan"]):
        subprocess.run(["git", *cmd], cwd=proj, check=True)
    logs = []
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=logs.append) == 0, logs
    # b was built while a was being audited; the repair came straight after b, before c.
    assert (proj / ".localmotive/order").read_text().split() == ["a", "b", "a-audit", "c"]
    assert any("a repair task follows: a.txt is empty" in x for x in logs)
    done = [json.loads(x)["task"] for x in (proj / ".localmotive/work.jsonl").read_text().splitlines()]
    assert done == ["a", "b", "a-audit", "c"] and "audit of the repair" in order
    assert not (proj / ".localmotive/audit-pending.json").exists()
    assert run_plan(proj / "plan.toml", pi_bin=agent, log=logs.append) == 0       # a second run: nothing left to do
    assert (proj / ".localmotive/order").read_text().split() == ["a", "b", "a-audit", "c"]
