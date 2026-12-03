"""Routing: live host state, the cost model, the in-flight governor and the deciders."""
from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field
from typing import Protocol

from .config import Fleet, Host
from .profile import concurrency_scale, gen_tps_at

_ids = itertools.count(1)


@dataclass
class Flight:
    id: int
    started: float
    predicted_end: float


@dataclass
class HostState:
    host: Host
    inflight: dict[int, Flight] = field(default_factory=dict)
    waiting: int = 0
    gen_corr: float = 1.0        # observed / profiled generation speed (EWMA)
    prompt_corr: float = 1.0     # observed / profiled prompt-reading speed (EWMA)
    unhealthy_until: float = 0.0
    served: int = 0
    yielded_s: float = 0.0       # time spent waiting for other clients of the host
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    @property
    def healthy(self) -> bool:
        return time.monotonic() >= self.unhealthy_until

    # --- governor -----------------------------------------------------------
    async def acquire(self, predicted_s: float) -> Flight:
        try:
            async with self.cond:
                while len(self.inflight) >= self.host.max_inflight:
                    await self.cond.wait()
                now = time.monotonic()
                f = Flight(next(_ids), now, now + predicted_s)
                self.inflight[f.id] = f
                return f
        finally:
            self.waiting -= 1    # the place reserved by Router.choose() is used up either way

    async def release(self, flight: Flight) -> None:
        async with self.cond:
            self.inflight.pop(flight.id, None)
            self.served += 1
            self.cond.notify_all()


@dataclass
class Estimate:
    host: str
    queue_s: float
    read_s: float
    gen_s: float
    externality_s: float
    cached_tokens: int
    streams: int

    @property
    def latency_s(self) -> float:
        return self.queue_s + self.read_s + self.gen_s

    def score(self, externality_weight: float) -> float:
        return self.latency_s + externality_weight * self.externality_s

    def as_dict(self) -> dict:
        return {"host": self.host, "queue_s": round(self.queue_s, 3), "read_s": round(self.read_s, 3),
                "gen_s": round(self.gen_s, 3), "externality_s": round(self.externality_s, 3),
                "latency_s": round(self.latency_s, 3), "cached_tokens": self.cached_tokens,
                "streams": self.streams}


def estimate(state: HostState, prompt_tokens: int, cached_tokens: int, expected_out: int,
             now: float | None = None) -> Estimate:
    """Predict how long this request takes on this host, and what it costs the others there."""
    now = time.monotonic() if now is None else now
    h, sp = state.host, state.host.speed
    running = len(state.inflight)
    ahead = running + state.waiting

    queue_s = 0.0
    if ahead >= h.max_inflight:
        ends = sorted(max(0.0, f.predicted_end - now) for f in state.inflight.values())
        idx = ahead - h.max_inflight
        if ends:
            mean = sum(ends) / len(ends)
            queue_s = ends[min(idx, len(ends) - 1)] + max(0, idx - len(ends) + 1) * mean
    streams = min(ahead + 1, h.max_inflight)

    cached = min(cached_tokens, prompt_tokens)
    read_s = (prompt_tokens - cached) / max(1e-6, sp.prompt_tps * state.prompt_corr)
    tps = gen_tps_at(sp, prompt_tokens) * concurrency_scale(sp, streams) * state.gen_corr
    gen_s = expected_out / max(1e-6, tps)

    externality = 0.0
    if ahead < h.max_inflight and running:
        slow = concurrency_scale(sp, running) / concurrency_scale(sp, running + 1) - 1.0
        externality = slow * sum(max(0.0, f.predicted_end - now) for f in state.inflight.values())
    return Estimate(h.name, queue_s, read_s, gen_s, externality, cached, streams)


@dataclass
class Request:
    """What the router needs to know about one request."""
    target: str                  # role name, model name, "host:<name>" or "auto"
    prompt_tokens: int
    expected_out: int
    cached: dict[str, int]       # host -> tokens believed cached


@dataclass
class Decision:
    chosen: str
    estimates: list[Estimate]
    decider: str

    def estimate_for(self, host: str) -> Estimate:
        return next(e for e in self.estimates if e.host == host)


class Decider(Protocol):
    name: str

    def decide(self, req: Request, estimates: list[Estimate], fleet: Fleet) -> str: ...


class RulesDecider:
    """Stage A: lowest predicted latency plus the slowdown it causes to running requests."""
    name = "rules"

    def decide(self, req: Request, estimates: list[Estimate], fleet: Fleet) -> str:
        w = fleet.settings.externality_weight
        return min(estimates, key=lambda e: (e.score(w), e.host)).host


class RoundRobinDecider:
    """Baseline for comparisons: ignore every measurement."""
    name = "round-robin"

    def __init__(self) -> None:
        self._n = 0

    def decide(self, req: Request, estimates: list[Estimate], fleet: Fleet) -> str:
        hosts = sorted(e.host for e in estimates)
        self._n += 1
        return hosts[self._n % len(hosts)]


class NoCandidates(Exception):
    pass


class Router:
    def __init__(self, fleet: Fleet, decider: Decider | None = None):
        self.fleet = fleet
        self.states = {n: HostState(h) for n, h in fleet.hosts.items()}
        self.decider: Decider = decider or RulesDecider()

    def candidates(self, target: str, prompt_tokens: int, expected_out: int,
                   exclude: set[str] = frozenset()) -> list[HostState]:
        out = []
        for st in self.states.values():
            h = st.host
            if h.name in exclude or not st.healthy:
                continue
            if target.startswith("host:"):
                ok = h.name == target[5:]
            elif target == "auto":
                ok = True
            else:
                ok = target in h.roles or target == h.model
            if ok and prompt_tokens + expected_out <= h.context:
                out.append(st)
        return out

    def choose(self, req: Request, exclude: set[str] = frozenset()) -> Decision:
        """Pick a host and reserve a place in its queue (call acquire() on it next)."""
        cands = self.candidates(req.target, req.prompt_tokens, req.expected_out, exclude)
        if not cands:
            raise NoCandidates(req.target)
        now = time.monotonic()
        ests = [estimate(s, req.prompt_tokens, req.cached.get(s.host.name, 0), req.expected_out, now)
                for s in cands]
        chosen = self.decider.decide(req, ests, self.fleet)
        self.states[chosen].waiting += 1
        return Decision(chosen, ests, self.decider.name)

    def mark_unhealthy(self, host: str) -> None:
        self.states[host].unhealthy_until = time.monotonic() + self.fleet.settings.unhealthy_cooldown_s

    def observe(self, host: str, *, depth: int, streams: int, gen_tps: float | None,
                prompt_tps: float | None, alpha: float = 0.2) -> None:
        """Fold a measured speed into the host's correction factors."""
        st = self.states[host]
        sp = st.host.speed
        if gen_tps and gen_tps > 0:
            base = gen_tps_at(sp, depth) * concurrency_scale(sp, streams)
            st.gen_corr = _clamp((1 - alpha) * st.gen_corr + alpha * gen_tps / base)
        if prompt_tps and prompt_tps > 0:
            st.prompt_corr = _clamp((1 - alpha) * st.prompt_corr + alpha * prompt_tps / sp.prompt_tps)

    def snapshot(self) -> dict:
        now = time.monotonic()
        return {n: {"model": s.host.model, "engine": s.host.engine, "roles": s.host.roles,
                    "healthy": s.healthy, "inflight": len(s.inflight), "waiting": s.waiting,
                    "max_inflight": s.host.max_inflight, "served": s.served,
                    "yielded_s": round(s.yielded_s, 1),
                    "gen_correction": round(s.gen_corr, 3), "prompt_correction": round(s.prompt_corr, 3),
                    "busy_for_s": round(max([f.predicted_end - now for f in s.inflight.values()] + [0.0]), 2)}
                for n, s in self.states.items()}


def _clamp(x: float, lo: float = 0.05, hi: float = 20.0) -> float:
    return max(lo, min(hi, x))
