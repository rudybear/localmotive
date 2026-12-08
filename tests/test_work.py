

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

    def ask(role, system, text, schema=None, max_tokens=0, fallback=True):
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
