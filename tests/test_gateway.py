import asyncio
import json
import time

import httpx
import pytest

from localmotive.affinity import PrefixIndex, build_chain
from localmotive.config import Fleet, Host, Speed, fleet_from_dict
from localmotive.profile import concurrency_scale, gen_tps_at
from localmotive.router import Request, RoundRobinDecider, Router

from conftest import TIME_SCALE, msg


# ---------------------------------------------------------------- pure logic

def test_profile_interpolation():
    sp = Speed(gen_tps=[(1000, 100.0), (128000, 60.0)], concurrency_scale={1: 1.0, 4: 0.2})
    assert gen_tps_at(sp, 10) == 100.0
    assert gen_tps_at(sp, 10**6) == 60.0
    assert 60.0 < gen_tps_at(sp, 30000) < 100.0
    assert concurrency_scale(sp, 1) == 1.0
    assert concurrency_scale(sp, 4) == 0.2
    assert 0.2 < concurrency_scale(sp, 2) < 1.0
    assert concurrency_scale(sp, 8) == pytest.approx(0.1)      # total flat past the last measurement


def test_config_parsing_and_validation():
    f = fleet_from_dict({"hosts": {"pc": {"base_url": "http://x:1/", "model": "m", "engine": "llamacpp",
                                          "roles": ["coder"], "slots": 4,
                                          "speed": {"gen_tps": [[1000, 100], [100000, 60]],
                                                    "concurrency_scale": {"2": 0.5}}}}})
    h = f.hosts["pc"]
    assert h.base_url == "http://x:1" and h.max_inflight == 4
    assert h.speed.concurrency_scale == {1: 1.0, 2: 0.5}
    with pytest.raises(ValueError):
        fleet_from_dict({"hosts": {"bad": {"base_url": "http://x", "model": "m", "engine": "nope"}}})
    with pytest.raises(ValueError):
        fleet_from_dict({"hosts": {}})


def _router(**hosts) -> Router:
    return Router(Fleet(hosts={n: Host(name=n, base_url="http://unused", model=n, context=300_000, **kw)
                               for n, kw in hosts.items()}))


def test_cost_model_prefers_fast_host_and_respects_context():
    r = _router(fast={"speed": Speed(prompt_tps=2000, gen_tps=[(1000, 100.0)])},
                slow={"speed": Speed(prompt_tps=1000, gen_tps=[(1000, 20.0)])})
    d = r.choose(Request("auto", 2000, 400, {}))
    assert d.chosen == "fast"
    r.states["fast"].host.context = 1000
    assert r.choose(Request("auto", 2000, 400, {})).chosen == "slow"


def test_cost_model_values_a_warm_cache_over_raw_speed():
    r = _router(fast={"speed": Speed(prompt_tps=2000, gen_tps=[(1000, 60.0)])},
                slow={"speed": Speed(prompt_tps=2000, gen_tps=[(1000, 40.0)])})
    # 100k-token conversation: re-reading costs 50 s, far more than the generation difference.
    assert r.choose(Request("auto", 100_000, 400, {})).chosen == "fast"
    assert r.choose(Request("auto", 100_000, 400, {"slow": 99_000})).chosen == "slow"


def test_cost_model_counts_the_slowdown_it_causes_others():
    sp = Speed(prompt_tps=2000, gen_tps=[(1000, 100.0)], concurrency_scale={1: 1.0, 2: 0.4})
    r = _router(a={"speed": sp, "max_inflight": 2}, b={"speed": Speed(prompt_tps=2000, gen_tps=[(1000, 45.0)])})
    assert r.choose(Request("auto", 1000, 400, {})).chosen == "a"
    r.states["a"].waiting = 0
    # A long request is now running on "a"; joining it would still be fast for the newcomer
    # (40 tok/s vs 45) but would cost the running request far more than is saved.
    from localmotive.router import Flight
    now = time.monotonic()
    r.states["a"].inflight[1] = Flight(1, now, now + 60)
    assert r.choose(Request("auto", 1000, 400, {})).chosen == "b"


def test_affinity_longest_prefix_and_slot_eviction():
    idx = PrefixIndex({"pc": 1, "mac": 2})
    t1 = {"messages": [{"role": "system", "content": "s" * 400}, {"role": "user", "content": "q1" * 200}]}
    c1 = build_chain(t1, 4.0)
    assert idx.cached_tokens(c1) == {}
    idx.record(c1, "pc")
    t2 = {"messages": t1["messages"] + [{"role": "assistant", "content": "a" * 400},
                                         {"role": "user", "content": "q2"}]}
    c2 = build_chain(t2, 4.0)
    got = idx.cached_tokens(c2)
    assert got == {"pc": c1.total_tokens} and 0 < got["pc"] < c2.total_tokens
    # pc keeps one conversation warm: a different one evicts the first.
    other = build_chain({"messages": [{"role": "user", "content": "something else entirely"}]}, 4.0)
    idx.record(other, "pc")
    assert idx.cached_tokens(c2) == {}


# ---------------------------------------------------------------- end to end

async def test_chat_roundtrip_headers_and_models(rig):
    rig.add("only", gen_tps=80.0)
    url, gw = rig.gateway()
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(url + "/v1/chat/completions", json=msg("hello", n=40))
        assert r.status_code == 200
        assert r.headers["x-localmotive-host"] == "only"
        assert r.json()["usage"]["completion_tokens"] == 40
        assert r.json()["model"] == "only-model"          # model name was rewritten for the host
        ids = [m["id"] for m in (await c.get(url + "/v1/models")).json()["data"]]
        assert ids[:2] == ["auto", "worker"] and "only-model" in ids
        fleet = (await c.get(url + "/fleet")).json()
        assert fleet["hosts"]["only"]["served"] == 1 and fleet["totals"]["only"]["requests"] == 1


async def test_streaming_passthrough_hides_injected_usage_chunk(rig):
    rig.add("only", gen_tps=80.0)
    url, gw = rig.gateway()
    events = []
    async with httpx.AsyncClient(timeout=30) as c:
        async with c.stream("POST", url + "/v1/chat/completions", json=msg("hi", n=24, stream=True)) as r:
            assert r.status_code == 200 and r.headers["x-localmotive-host"] == "only"
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    events.append(line[5:].strip())
    assert events[-1] == "[DONE]"
    objs = [json.loads(e) for e in events[:-1]]
    assert all(o["choices"] for o in objs), "usage-only chunk leaked to a client that did not ask for it"
    assert "".join(o["choices"][0]["delta"].get("content", "") for o in objs).count("tok") == 24
    await asyncio.sleep(0.05)
    row = gw.log.recent(1)[0]
    assert row["status"] == "ok" and row["completion_tokens"] == 24 and row["ttft_s"] is not None


async def test_governor_never_exceeds_host_limit(rig):
    rig.add("only", gen_tps=100.0, max_inflight=1)
    url, _ = rig.gateway()
    async with httpx.AsyncClient(timeout=60) as c:
        rs = await asyncio.gather(*(c.post(url + "/v1/chat/completions", json=msg(f"q{i}", n=40))
                                    for i in range(5)))
    assert all(r.status_code == 200 for r in rs)
    assert rig.stats("only")["peak_active"] == 1


async def test_conversation_returns_to_the_host_that_holds_it(rig):
    # Two identical hosts; a long conversation must stay where its prefix is cached.
    rig.add("a", prompt_tps=1000.0, gen_tps=50.0)
    rig.add("b", prompt_tps=1000.0, gen_tps=50.0)
    url, _ = rig.gateway()
    history = [{"role": "user", "content": "long context " * 4000}]       # ~13k tokens
    hosts = []
    async with httpx.AsyncClient(timeout=120) as c:
        for turn in range(4):
            r = await c.post(url + "/v1/chat/completions",
                             json={"model": "worker", "max_tokens": 16, "messages": history})
            hosts.append(r.headers["x-localmotive-host"])
            history = history + [{"role": "assistant", "content": r.json()["choices"][0]["message"]["content"]},
                                 {"role": "user", "content": f"follow-up {turn}"}]
    assert len(set(hosts)) == 1, hosts
    other = "b" if hosts[0] == "a" else "a"
    assert rig.stats(other)["requests"] == 0
    # The prefix was read once, not four times.
    assert rig.stats(hosts[0])["read_tokens"] < 2 * 13_500


async def test_failover_when_a_host_is_down(rig):
    rig.add("up", gen_tps=50.0)
    rig.hosts["down"] = Host(name="down", base_url="http://127.0.0.1:9", model="x", roles=["worker"],
                             context=200_000, speed=Speed(prompt_tps=1e6, gen_tps=[(1000, 1e6)]))
    url, gw = rig.gateway()
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(url + "/v1/chat/completions", json=msg("hi", n=16))
        assert r.status_code == 200 and r.headers["x-localmotive-host"] == "up"
        assert (await c.get(url + "/fleet")).json()["hosts"]["down"]["healthy"] is False
        r = await c.post(url + "/v1/chat/completions", json=msg("x", n=8, model="host:down"))
        assert r.status_code == 503 and r.json()["error"]["type"] == "no_host_available"


async def test_too_large_for_every_context_is_a_clear_error(rig):
    rig.add("small", context=1000)
    url, _ = rig.gateway()
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(url + "/v1/chat/completions", json=msg("word " * 5000))
    assert r.status_code == 503 and "context" in r.json()["error"]["message"]


async def test_telemetry_corrects_a_wrong_profile(rig):
    # The fleet file claims 200 tok/s; the host really does 50.
    rig.add("liar", gen_tps=50.0, declared=Speed(prompt_tps=2000.0, gen_tps=[(1000, 200.0)]))
    url, gw = rig.gateway()
    async with httpx.AsyncClient(timeout=120) as c:
        for i in range(12):
            await c.post(url + "/v1/chat/completions", json=msg(f"q{i}", n=600))
    corr = gw.router.states["liar"].gen_corr
    assert 0.2 < corr < 0.45, corr         # converging on 50/200 = 0.25


async def _workload(url: str) -> float:
    """Mixed load: a few long conversations plus a burst of short independent requests."""
    async def conversation(i: int, c: httpx.AsyncClient):
        history = [{"role": "user", "content": f"conv {i} " + "context " * 6000}]   # ~12k tokens
        for turn in range(3):
            r = await c.post(url + "/v1/chat/completions",
                             json={"model": "worker", "max_tokens": 48, "messages": history})
            assert r.status_code == 200
            history = history + [{"role": "assistant", "content": "ok"},
                                 {"role": "user", "content": f"next {turn}"}]

    async with httpx.AsyncClient(timeout=300) as c:
        t0 = time.monotonic()
        await asyncio.gather(*(conversation(i, c) for i in range(3)),
                             *(c.post(url + "/v1/chat/completions", json=msg(f"short {i}", n=48))
                               for i in range(12)))
        return (time.monotonic() - t0) * TIME_SCALE


async def test_measured_routing_beats_round_robin(rig):
    rig.add("pc", prompt_tps=2000.0, gen_tps=100.0, scale={2: 0.45, 4: 0.2}, slots=4, max_inflight=2)
    rig.add("spark", prompt_tps=1400.0, gen_tps=25.0, scale={2: 0.9, 4: 0.8, 8: 0.6}, slots=8, max_inflight=8)
    rig.add("mac", prompt_tps=500.0, gen_tps=45.0, scale={2: 0.6}, slots=2, max_inflight=2)
    smart_url, _ = rig.gateway(db="smart.sqlite")
    smart = await _workload(smart_url)
    for name in rig.sims:                       # same hosts, cold again
        rig.sims[name].app.state.cache.clear()
    rr_url, _ = rig.gateway(decider=RoundRobinDecider(), db="rr.sqlite")
    rr = await _workload(rr_url)
    print(f"\nsimulated seconds: measured routing {smart:.1f}, round-robin {rr:.1f}")
    assert smart < 0.8 * rr, (smart, rr)


async def test_map_fans_out_with_schema_and_reduce(rig):
    rig.add("pc", gen_tps=100.0, scale={2: 0.45}, max_inflight=1, roles=("coder", "worker"))
    rig.add("spark", gen_tps=25.0, scale={2: 0.9, 4: 0.8, 8: 0.6}, slots=8, max_inflight=8)
    url, _ = rig.gateway()
    schema = {"type": "object", "required": ["title", "points"],
              "properties": {"title": {"type": "string"}, "points": {"type": "array", "items": {"type": "string"}}}}
    spec = {"items": [f"file {i}: " + "text " * 200 for i in range(16)],
            "instruction": "Summarise this file.", "schema": schema, "max_tokens": 60,
            "reduce": {"instruction": "Merge these summaries.", "schema": schema, "role": "coder", "max_tokens": 80}}
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(url + "/v1/map", json=spec)
    out = r.json()
    assert r.status_code == 200 and out["stats"]["failed"] == 0 and len(out["results"]) == 16
    assert all(set(x["output"]) == {"title", "points"} for x in out["results"])
    assert [x["id"] for x in out["results"]] == [str(i) for i in range(16)]
    assert out["reduce"]["host"] == "pc" and set(out["reduce"]["output"]) == {"title", "points"}
    assert len(out["stats"]["by_host"]) == 2, out["stats"]        # both machines did work
    assert rig.stats("spark")["peak_active"] > 1                  # and the parallel one ran in parallel


async def test_budget_arithmetic(rig):
    rig.add("pc", prompt_tps=2000.0, gen_tps=100.0, context=2_000_000)
    url, _ = rig.gateway()
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(url + "/v1/budget", json={"model": "worker", "prompt_tokens": 20_000 * TIME_SCALE,
                                                   "target_seconds": 30})
        tight = await c.post(url + "/v1/budget", json={"model": "worker", "prompt_tokens": 20_000 * TIME_SCALE,
                                                       "target_seconds": 5})
    h = r.json()["hosts"][0]
    # The rig's wall-clock speeds are TIME_SCALE x: reading takes 10 s, leaving 20 s of generation.
    assert h["read_s"] == pytest.approx(10.0, abs=0.01)
    assert h["max_output_tokens"] == pytest.approx(20 * 100 * TIME_SCALE, rel=0.01) and h["fits"]
    t = tight.json()["hosts"][0]
    assert t["max_output_tokens"] == 0 and t["fits"] is False


async def test_gateway_api_key(rig, tmp_path):
    rig.add("only")
    url, gw = rig.gateway()
    gw.fleet.settings.api_key = "secret"
    async with httpx.AsyncClient(timeout=30) as c:
        assert (await c.post(url + "/v1/chat/completions", json=msg("hi", n=8))).status_code == 401
        ok = await c.post(url + "/v1/chat/completions", json=msg("hi", n=8),
                          headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200


async def test_yields_to_other_clients_of_a_llamacpp_host(rig):
    rig.add("pc", gen_tps=100.0, slots=4)
    rig.hosts["pc"].engine, rig.hosts["pc"].yield_external = "llamacpp", True
    url, gw = rig.gateway()
    gw.fleet.settings.yield_poll_s = 0.05
    sim = rig.sims["pc"].app
    sim.state.external = 2                       # someone else is running two requests there

    async def free_later():
        await asyncio.sleep(0.4)
        sim.state.external = 0

    async with httpx.AsyncClient(timeout=30) as c:
        t0 = time.monotonic()
        _, r = await asyncio.gather(free_later(), c.post(url + "/v1/chat/completions", json=msg("hi", n=16)))
        waited = time.monotonic() - t0
        assert r.status_code == 200 and waited >= 0.4
        assert gw.router.states["pc"].yielded_s >= 0.35
        t0 = time.monotonic()                    # host free: no waiting
        await c.post(url + "/v1/chat/completions", json=msg("hi again", n=16))
        assert time.monotonic() - t0 < 0.3


async def test_expected_reply_length_is_learned(rig):
    rig.add("pc", gen_tps=100.0)
    url, gw = rig.gateway()
    body = {"model": "worker", "messages": [{"role": "user", "content": "hi"}]}     # no max_tokens
    assert gw.expected_out(body) == gw.fleet.settings.default_expected_output
    async with httpx.AsyncClient(timeout=60) as c:
        for i in range(6):
            await c.post(url + "/v1/chat/completions", json={**body, "messages": [{"role": "user", "content": f"q{i}"}]})
    assert gw.expected_out(body) == 100                       # the simulator answers with 100 tokens
    assert gw.expected_out({**body, "max_tokens": 40}) == 40


async def test_map_retries_cut_off_replies_and_keeps_worker_settings_when_pinned(rig):
    rig.add("pc", gen_tps=100.0, roles=("coder", "worker"))
    rig.hosts["pc"].role_body = {"worker": {"lean": True}}
    rig.sims["pc"].app.state.needs_tokens = 100      # anything shorter comes back cut off
    url, _ = rig.gateway()
    schema = {"type": "object", "required": ["title"], "properties": {"title": {"type": "string"}}}
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(url + "/v1/map", json={"items": ["a", "b"], "instruction": "Title it.", "schema": schema,
                                                "role": "host:pc", "max_tokens": 60})
        out = r.json()
        assert out["stats"]["failed"] == 0, out
        assert all(x["attempts"] == 2 and x["output"] == {"title": "sim"} for x in out["results"])
        assert all(b.get("lean") is True for b in rig.sims["pc"].app.state.bodies)   # pinned, still a worker call
        r = await c.post(url + "/v1/map", json={"items": ["c"], "instruction": "Title it.", "schema": schema,
                                                "max_tokens": 10})
        bad = r.json()["results"][0]
        assert bad["error"] == "reply cut off at 20 tokens" and bad["attempts"] == 2


def test_inline_picture_is_not_counted_as_text():
    from localmotive.affinity import build_chain
    pic = {"role": "user", "content": [{"type": "text", "text": "look"},
                                       {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 800_000}}]}
    assert build_chain({"messages": [pic]}, 4.0).total_tokens < 2000


async def test_host_rewrites_values_it_does_not_accept(rig):
    rig.add("pc", gen_tps=100.0, roles=("coder",))
    rig.hosts["pc"].rewrite = {"reasoning_effort": {"medium": "high"}}
    url, _ = rig.gateway()
    async with httpx.AsyncClient(timeout=60) as c:
        for effort in ("medium", "low"):
            await c.post(url + "/v1/chat/completions", json={
                "model": "coder", "reasoning_effort": effort, "messages": [{"role": "user", "content": effort}]})
    assert [b["reasoning_effort"] for b in rig.sims["pc"].app.state.bodies] == ["high", "low"]
