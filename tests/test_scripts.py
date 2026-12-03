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
