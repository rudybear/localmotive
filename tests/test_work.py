

def test_probes_run_owner_commands(tmp_path):
    from localmotive.work import run_probes
    (tmp_path / "probes.toml").write_text(
        '[[probe]]\nid = "good"\nrun = "echo hi > {out}/good.txt"\n\n[[probe]]\nid = "bad"\nrun = "exit 3"\n')
    res = {r["id"]: r for r in run_probes(tmp_path)}
    assert res["good"]["ok"] is True and res["bad"]["ok"] is False
    assert (tmp_path / ".localmotive/out/probes/good.txt").exists()
    assert [r["id"] for r in run_probes(tmp_path, only={"good"})] == ["good"]
