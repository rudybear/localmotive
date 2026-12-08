"""Test helpers: real HTTP servers on free ports for simulated hosts and the gateway."""
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from localmotive.app import create_app
from localmotive.config import Fleet, Host, Settings, Speed
from localmotive.gateway import Gateway
from localmotive.sim import make_sim

TIME_SCALE = 40.0      # one simulated second takes 25 ms


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Served:
    def __init__(self, app):
        self.app = app
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        for _ in range(200):
            try:
                httpx.get(self.url + "/health", timeout=0.5)
                return
            except httpx.HTTPError:
                time.sleep(0.02)
        raise RuntimeError("server did not start")

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)


class FleetRig:
    """Simulated hosts plus a gateway in front of them."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.sims: dict[str, Served] = {}
        self.hosts: dict[str, Host] = {}
        self.gateways: list[Served] = []

    def add(self, name, *, prompt_tps=2000.0, gen_tps=50.0, scale=None, slots=1, max_inflight=1,
            roles=("worker",), context=200_000, declared: Speed | None = None):
        true_speed = Speed(prompt_tps=prompt_tps,
                           gen_tps=gen_tps if isinstance(gen_tps, list) else [(1000, gen_tps)],
                           concurrency_scale={1: 1.0, **(scale or {})})
        srv = Served(make_sim(true_speed, slots=slots, time_scale=TIME_SCALE, name=name))
        self.sims[name] = srv
        self.hosts[name] = Host(name=name, base_url=srv.url, model=f"{name}-model", roles=list(roles),
                                context=context, slots=slots, max_inflight=max_inflight,
                                speed=_scaled(declared or true_speed))
        return self

    def gateway(self, decider=None, db="log.sqlite") -> tuple[str, Gateway]:
        fleet = Fleet(hosts=dict(self.hosts), settings=Settings(db_path=str(self.tmp_path / db),
                                                               unhealthy_cooldown_s=5))
        gw = Gateway(fleet, decider=decider)
        srv = Served(create_app(gw))
        self.gateways.append(srv)
        return srv.url, gw

    def stats(self, name) -> dict:
        return httpx.get(self.sims[name].url + "/stats").json()

    def close(self):
        for s in [*self.gateways, *self.sims.values()]:
            s.stop()


def _scaled(sp: Speed) -> Speed:
    """The gateway sees wall-clock speeds, which are TIME_SCALE times the simulated ones."""
    return Speed(prompt_tps=sp.prompt_tps * TIME_SCALE,
                 gen_tps=[(d, t * TIME_SCALE) for d, t in sp.gen_tps],
                 concurrency_scale=dict(sp.concurrency_scale))


@pytest.fixture
def rig(tmp_path):
    r = FleetRig(tmp_path)
    yield r
    r.close()


def msg(text, n=100, model="worker", **kw):
    return {"model": model, "max_tokens": n, "messages": [{"role": "user", "content": text}], **kw}


@pytest.fixture(autouse=True)
def _no_private_display(monkeypatch):
    """Runner tests must not start a nested X server."""
    monkeypatch.setenv("LOCALMOTIVE_DISPLAY", "real")
