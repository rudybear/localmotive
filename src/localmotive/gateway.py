"""The gateway core: plan a request, send it to the chosen host, learn from the result."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from .affinity import Chain, PrefixIndex, build_chain
from .config import Fleet
from .router import Decider, Decision, Estimate, Flight, HostState, NoCandidates, Request, Router
from .store import DecisionLog

_CONN_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.RemoteProtocolError)


@dataclass
class Ctx:
    state: HostState
    flight: Flight
    decision: Decision
    est: Estimate
    chain: Chain
    row: int
    t0: float
    decision_target: str = "auto"

    @property
    def host(self) -> str:
        return self.state.host.name


class Gateway:
    def __init__(self, fleet: Fleet, decider: Decider | None = None, db_path: str | None = None,
                 client: httpx.AsyncClient | None = None):
        self.fleet = fleet
        self.router = Router(fleet, decider)
        self.index = PrefixIndex({n: h.slots for n, h in fleet.hosts.items()})
        self.log = DecisionLog(db_path or fleet.settings.db_path)
        self.cpt = fleet.settings.chars_per_token
        self._out_seen: dict[str, tuple[int, float]] = {}    # route -> (samples, mean reply tokens)
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(fleet.settings.request_timeout_s, connect=5.0))

    async def aclose(self) -> None:
        await self.client.aclose()

    # --- planning -------------------------------------------------------------
    def resolve_target(self, body: dict) -> str:
        model = str(body.get("model") or "auto")
        if model == "auto" or model.startswith("host:"):
            return model
        if model in self.fleet.roles() or any(h.model == model for h in self.fleet.hosts.values()):
            return model
        if model in self.fleet.hosts:
            return "host:" + model
        return "auto"   # unknown names fall back to automatic routing, as most clients hard-code one

    def expected_out(self, body: dict) -> int:
        """Likely reply length: what this route has actually been producing, capped by the request."""
        cap = body.get("max_tokens") or body.get("max_completion_tokens")
        n, mean = self._out_seen.get(self.resolve_target(body), (0, 0.0))
        d = mean if n >= 5 else self.fleet.settings.default_expected_output
        return max(1, int(min(cap, d)) if cap else int(d))

    def _learn_out(self, target: str, completion: int) -> None:
        n, mean = self._out_seen.get(target, (0, 0.0))
        self._out_seen[target] = (n + 1, completion if n == 0 else 0.8 * mean + 0.2 * completion)

    async def _start(self, body: dict, exclude: set[str]) -> Ctx:
        chain = build_chain(body, self.cpt)
        req = Request(self.resolve_target(body), chain.total_tokens, self.expected_out(body),
                      self.index.cached_tokens(chain))
        decision = self.router.choose(req, exclude)          # reserves a queue place
        st = self.router.states[decision.chosen]
        est = decision.estimate_for(decision.chosen)
        flight = await st.acquire(est.read_s + est.gen_s)    # governor: waits for a free stream
        if st.host.yield_external and st.host.engine == "llamacpp":
            try:
                yielded = await self._yield_external(st)
            except BaseException:
                await asyncio.shield(st.release(flight))
                raise
            now = time.monotonic()
            flight.started, flight.predicted_end = now, now + est.read_s + est.gen_s
            st.yielded_s += yielded
        row = self.log.open(target=req.target, decider=decision.decider, chosen=decision.chosen,
                            prompt_tokens_est=req.prompt_tokens, cached_tokens_est=est.cached_tokens,
                            expected_out=req.expected_out,
                            estimates=[e.as_dict() for e in decision.estimates],
                            predicted_s=est.latency_s, streams=est.streams)
        return Ctx(st, flight, decision, est, chain, row, time.monotonic(), req.target)

    async def external_busy(self, st: HostState) -> int:
        """Slots on a llama.cpp host that are busy with requests which did not come through us."""
        h = st.host
        headers = {"Authorization": "Bearer " + h.api_key} if h.api_key else {}
        try:
            r = await self.client.get(h.base_url + "/slots", headers=headers, timeout=5.0)
            busy = sum(1 for s in r.json() if s.get("is_processing")) if r.status_code == 200 else 0
        except (httpx.HTTPError, ValueError):
            return 0
        # Our own requests already sent count as busy slots; the caller holds one not yet sent.
        return max(0, busy - (len(st.inflight) - 1))

    async def _yield_external(self, st: HostState) -> float:
        """Wait until nobody else is using the host (bounded). Returns seconds waited."""
        t0 = time.monotonic()
        limit = self.fleet.settings.yield_max_wait_s
        while await self.external_busy(st) > 0 and time.monotonic() - t0 < limit:
            await asyncio.sleep(self.fleet.settings.yield_poll_s)
        return time.monotonic() - t0

    def _forward_body(self, body: dict, ctx: Ctx, stream: bool, as_role: str | None = None) -> tuple[dict, bool]:
        host = ctx.state.host
        fwd = {**host.extra_body, **host.role_body.get(as_role or str(body.get("model")), {}), **body}
        fwd["model"] = ctx.state.host.model
        for name, values in host.rewrite.items():       # e.g. a server that has no "medium" reasoning effort
            if isinstance(fwd.get(name), str) and fwd[name] in values:
                fwd[name] = values[fwd[name]]
        injected = False
        if stream:
            fwd["stream"] = True
            if "stream_options" not in body:
                fwd["stream_options"] = {"include_usage": True}
                injected = True
        else:
            fwd.pop("stream", None)
            fwd.pop("stream_options", None)
        return fwd, injected

    def _headers(self, ctx: Ctx) -> dict:
        h = {"Content-Type": "application/json"}
        if ctx.state.host.api_key:
            h["Authorization"] = "Bearer " + ctx.state.host.api_key
        return h

    # --- learning -------------------------------------------------------------
    async def _finish(self, ctx: Ctx, status: str, *, usage: dict | None = None,
                      timings: dict | None = None, t_first: float | None = None,
                      approx_completion: int = 0) -> dict:
        t_end = time.monotonic()
        await ctx.state.release(ctx.flight)
        actual = t_end - ctx.t0
        usage, timings = usage or {}, timings or {}
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens") or approx_completion or None
        cached = timings.get("cache_n")
        if cached is None:
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        ttft = (t_first - ctx.t0) if t_first else None

        gen_tps = prompt_tps = None
        if timings.get("predicted_per_second") and (timings.get("predicted_n") or 0) >= 16:
            gen_tps = float(timings["predicted_per_second"])
        elif completion and completion >= 16:
            span = (t_end - t_first) if t_first else (actual - ctx.est.read_s)
            if span > 0.05:
                gen_tps = completion / span
        if timings.get("prompt_per_second") and (timings.get("prompt_n") or 0) >= 256:
            prompt_tps = float(timings["prompt_per_second"])
        elif ttft and prompt and (prompt - (cached or 0)) >= 256:
            prompt_tps = (prompt - (cached or 0)) / ttft

        if status == "ok" and completion:
            self._learn_out(ctx.decision_target, completion)
        if status == "ok":
            self.router.observe(ctx.host, depth=prompt or ctx.chain.total_tokens, streams=ctx.est.streams,
                                gen_tps=gen_tps, prompt_tps=prompt_tps)
            self.index.record(ctx.chain, ctx.host)
            if prompt and ctx.chain.total_tokens > 64:
                ratio = ctx.chain.total_tokens / prompt      # >1 means we over-estimated tokens
                self.cpt = max(2.0, min(8.0, self.cpt * (1 + 0.1 * (ratio - 1))))
        meta = {"status": status, "actual_s": actual, "ttft_s": ttft, "prompt_tokens": prompt,
                "completion_tokens": completion, "cached_tokens": cached, "gen_tps": gen_tps,
                "prompt_tps": prompt_tps}
        self.log.close(ctx.row, **meta)
        return {"host": ctx.host, "predicted_s": ctx.est.latency_s, **meta}

    async def _fail_over(self, ctx: Ctx, exclude: set[str], reason: str) -> None:
        await self._finish(ctx, reason)
        self.router.mark_unhealthy(ctx.host)
        self.index.forget_host(ctx.host)
        exclude.add(ctx.host)

    # --- non-streaming ----------------------------------------------------------
    async def chat(self, body: dict, as_role: str | None = None) -> tuple[int, dict, dict]:
        """Returns (http status, response json, routing meta). Raises NoCandidates.

        as_role applies that role's request settings even when the target is a pinned host or model.
        """
        exclude: set[str] = set()
        while True:
            ctx = await self._start(body, exclude)
            try:
                fwd, _ = self._forward_body(body, ctx, stream=False, as_role=as_role)
                r = await self.client.post(ctx.state.host.base_url + "/v1/chat/completions",
                                           json=fwd, headers=self._headers(ctx))
            except _CONN_ERRORS:
                await self._fail_over(ctx, exclude, "unreachable")
                continue
            except BaseException:
                await asyncio.shield(self._finish(ctx, "aborted"))
                raise
            if r.status_code >= 500:
                await self._fail_over(ctx, exclude, f"http_{r.status_code}")
                continue
            try:
                data = r.json()
            except ValueError:
                data = {"error": {"message": r.text[:500]}}
            if r.status_code >= 400:
                meta = await self._finish(ctx, f"http_{r.status_code}")
            else:
                meta = await self._finish(ctx, "ok", usage=data.get("usage"), timings=data.get("timings"))
            return r.status_code, data, meta

    # --- streaming --------------------------------------------------------------
    async def chat_stream(self, body: dict) -> tuple[int, bytes | None, AsyncIterator[bytes] | None, str]:
        """Returns (status, error body, event iterator, host). Raises NoCandidates."""
        exclude: set[str] = set()
        while True:
            ctx = await self._start(body, exclude)
            try:
                fwd, injected = self._forward_body(body, ctx, stream=True)
                req = self.client.build_request("POST", ctx.state.host.base_url + "/v1/chat/completions",
                                                json=fwd, headers=self._headers(ctx))
                resp = await self.client.send(req, stream=True)
            except _CONN_ERRORS:
                await self._fail_over(ctx, exclude, "unreachable")
                continue
            except BaseException:
                await asyncio.shield(self._finish(ctx, "aborted"))
                raise
            if resp.status_code >= 500:
                await resp.aclose()
                await self._fail_over(ctx, exclude, f"http_{resp.status_code}")
                continue
            if resp.status_code >= 400:
                err = await resp.aread()
                await resp.aclose()
                await self._finish(ctx, f"http_{resp.status_code}")
                return resp.status_code, err, None, ctx.host
            return 200, None, self._pump(ctx, resp, injected), ctx.host

    async def _pump(self, ctx: Ctx, resp: httpx.Response, injected: bool) -> AsyncIterator[bytes]:
        usage = timings = None
        t_first = None
        pieces = 0
        status = "aborted"
        buf = b""
        try:
            async for chunk in resp.aiter_bytes():
                buf += chunk.replace(b"\r\n", b"\n")
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    drop = False
                    for line in event.split(b"\n"):
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == b"[DONE]":
                            continue
                        try:
                            obj = json.loads(payload)
                        except ValueError:
                            continue
                        usage = obj.get("usage") or usage
                        timings = obj.get("timings") or timings
                        choices = obj.get("choices") or []
                        if injected and not choices and obj.get("usage"):
                            drop = True       # the usage-only chunk we asked for; the client did not
                        for c in choices:
                            d = c.get("delta") or {}
                            if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                                pieces += 1
                                if t_first is None:
                                    t_first = time.monotonic()
                    if not drop:
                        yield event + b"\n\n"
            if buf.strip():
                yield buf
            status = "ok"
        finally:
            await resp.aclose()
            await asyncio.shield(self._finish(ctx, status, usage=usage, timings=timings,
                                              t_first=t_first, approx_completion=pieces))

    # --- budget -----------------------------------------------------------------
    def budget(self, target: str, prompt_tokens: int, target_seconds: float) -> list[dict]:
        """For each eligible host: how many output tokens fit in the time allowed."""
        from .profile import stream_tps
        from .router import estimate
        out = []
        for st in self.router.candidates(target, prompt_tokens, 0):
            e = estimate(st, prompt_tokens, 0, 0)
            left = target_seconds - e.queue_s - e.read_s
            tps = stream_tps(st.host.speed, prompt_tokens, e.streams) * st.gen_corr
            room = st.host.context - prompt_tokens
            out.append({"host": st.host.name, "model": st.host.model, "queue_s": round(e.queue_s, 2),
                        "read_s": round(e.read_s, 2), "gen_tps": round(tps, 1),
                        "max_output_tokens": max(0, min(room, int(left * tps))),
                        "fits": left > 0})
        return sorted(out, key=lambda r: -r["max_output_tokens"])


__all__ = ["Gateway", "NoCandidates"]
