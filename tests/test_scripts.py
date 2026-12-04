import json

from localmotive.scripts import compile_project, eligible, mine


def _trace(project, sessions):
    d = project / ".localmotive"
    d.mkdir()
    with (d / "trace.jsonl").open("w") as f:
        for sess, cmds in sessions.items():
            for c in cmds:
                f.write(json.dumps({"type": "tool", "tool": "bash", "session": sess, "args": {"command": c}}) + "\n")
            f.write(json.dumps({"type": "llm", "session": sess, "input": 10, "output": 5}) + "\n")


def test_eligibility():
    assert eligible("python3 -m pytest -q")
    assert eligible("uv run pytest -q tests/test_a.py")
    assert eligible("ruff check . && python3 -m pytest -q")
    assert not eligible("ls -la")
    assert not eligible("rm -rf build")
    assert not eligible("python3 gen.py > out.txt")
    assert not eligible("git commit -m x")
    assert not eligible("pytest -q; rm -rf /")
    assert not eligible("cat <<EOF\nx\nEOF")


def test_mines_repeated_sequence_and_compiles_working_script(tmp_path):
    (tmp_path / "check.py").write_text("print('checked')\n")
    (tmp_path / "t.py").write_text("print('3 passed')\n")
    _trace(tmp_path, {"a": ["ls", "python3 check.py", "python3 t.py", "cat x", "python3 check.py", "python3 t.py"],
                      "b": [f"cd {tmp_path} && python3 check.py", "python3 t.py", "rm -rf junk", "ls"]})
    cands = mine(tmp_path, min_count=3)
    assert cands[0].commands == ["python3 check.py", "python3 t.py"] and cands[0].count == 3
    assert len(cands) == 1                         # the single commands only occur inside the pair
    rep = compile_project(tmp_path, min_count=3)
    assert rep[0]["registered"] and rep[0]["note"] == "exit 0"
    m = json.loads((tmp_path / ".localmotive/scripts" / f"{rep[0]['name']}.json").read_text())
    assert m["commands"] == ["python3 check.py", "python3 t.py"] and m["stale"] is False
    assert compile_project(tmp_path, min_count=3) == []          # nothing new the second time


def test_rejects_script_that_cannot_run(tmp_path):
    _trace(tmp_path, {"a": ["no-such-tool-xyz --flag"] * 3})
    rep = compile_project(tmp_path, min_count=3)
    assert rep and rep[0]["registered"] is False
    assert not list((tmp_path / ".localmotive/scripts").glob("*.sh"))


def test_parameter_template(tmp_path):
    _trace(tmp_path, {"a": ["python3 -m pytest tests/test_a.py", "ls", "python3 -m pytest tests/test_b.py",
                            "ls", "python3 -m pytest tests/test_c.py"]})
    cands = mine(tmp_path, min_count=3)
    assert len(cands) == 1 and cands[0].params == ["arg"]
    assert cands[0].commands == ['python3 -m pytest "$1"']


def test_runner_kills_runaway_check_and_its_children(tmp_path):
    import time
    from localmotive.work import _run_check
    (tmp_path / "spin.sh").write_text("sleep 300 &\nsleep 300\n")
    t0 = time.monotonic()
    ok, out = _run_check("bash spin.sh", tmp_path, timeout_s=1.0, mem=None)
    assert ok is False and "check killed" in out and time.monotonic() - t0 < 10
    ok, out = _run_check("echo fine", tmp_path, timeout_s=10, mem="1G")
    assert ok is True and "fine" in out


def test_normalises_wrappers_and_ignores_code_templates(tmp_path):
    from localmotive.scripts import normalise
    root = str(tmp_path)
    assert normalise(f"cd {root} && timeout 60 uv run pytest -q tests/a.py 2>&1 | tail -20", root) == "uv run pytest -q tests/a.py"
    assert normalise("timeout 120 uv run pytest -x -q 2>&1", root) == "uv run pytest -x -q"
    assert normalise("uv run pytest -q | head -n 5", root) == "uv run pytest -q"
    _trace(tmp_path, {"a": [f"cd {root} && timeout 60 uv run pytest -q 2>&1 | tail -5", "uv run pytest -q",
                            "timeout 30 uv run pytest -q | tail -3",
                            'python3 -c "print(1)"', 'python3 -c "print(2)"', 'python3 -c "import os"']})
    cands = mine(tmp_path, min_count=3)
    assert [c.commands for c in cands] == [["uv run pytest -q"]]


def test_code_map_outlines_python_and_skips_test_bodies(tmp_path):
    from localmotive.codemap import build_map
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text(
        "import os\n\nclass Store(Base):\n    def get(self, key: str, default=None):\n        pass\n\n"
        "def helper(a, *, b: int = 2) -> int:\n    return a\n")
    (tmp_path / "pkg" / "broken.py").write_text("def oops(:\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_core.py").write_text("def test_a():\n    pass\n")
    (tmp_path / "README.md").write_text("# hi\n")
    m = build_map(tmp_path)
    assert "pkg/core.py (9 lines)" in m and "3: class Store(Base)" in m
    assert "4: def get(self, key: str, default=None)" in m and "7: def helper(a, *, b: int=2)" in m
    assert "does not parse" in m and "tests/test_core.py (3 lines)" in m and "test_a" not in m
    assert "README.md" in m


def test_scratch_commands_outside_the_project_are_not_mined():
    assert not eligible("uv run python /tmp/stress.py")
    assert not eligible("python3 ~/try.py")
    assert eligible("uv run python tools/stress.py")


def test_run_kills_what_the_command_left_behind(tmp_path):
    import os
    import time
    from localmotive.proc import run
    pidfile = tmp_path / "pid"
    code, out, _ = run(["bash", "-c", f"setsid sleep 300 & echo $! > {pidfile}; echo started"], tmp_path, 20)
    assert code == 0 and "started" in out
    pid = int(pidfile.read_text())
    for _ in range(50):
        if not os.path.exists(f"/proc/{pid}"):
            break
        time.sleep(0.1)
    assert not os.path.exists(f"/proc/{pid}"), "a detached child outlived the command"


def test_run_times_out_a_hanging_command(tmp_path):
    from localmotive.proc import run
    code, _, _ = run(["bash", "-c", "sleep 300"], tmp_path, 1)
    assert code is None
