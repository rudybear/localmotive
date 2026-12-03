"""HTTP surface of the gateway (OpenAI-compatible plus /v1/map, /v1/budget, /fleet)."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .fanout import run_map
from .gateway import Gateway, NoCandidates


def create_app(gw: Gateway) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await gw.aclose()

    app = FastAPI(title="localmotive", lifespan=lifespan)
    app.state.gateway = gw

    def check_auth(request: Request) -> None:
        key = gw.fleet.settings.api_key
        if key and request.headers.get("authorization") != "Bearer " + key:
            raise HTTPException(401, "invalid or missing API key")

    def no_host(target: str) -> JSONResponse:
        return JSONResponse(status_code=503, content={"error": {
            "type": "no_host_available",
            "message": f"no healthy host can serve {target!r} with a context large enough for this request"}})

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(request: Request):
        check_auth(request)
        names = ["auto", *gw.fleet.roles(), *sorted({h.model for h in gw.fleet.hosts.values()})]
        seen, data = set(), []
        for n in names:
            if n not in seen:
                seen.add(n)
                hosts = gw.router.candidates(gw.resolve_target({"model": n}), 0, 0)
                data.append({"id": n, "object": "model", "created": int(time.time()), "owned_by": "localmotive",
                             "context_window": max((h.host.context for h in hosts), default=0)})
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        check_auth(request)
        body = await request.json()
        try:
            if body.get("stream"):
                status, err, events, host = await gw.chat_stream(body)
                if events is None:
                    return Response(content=err, status_code=status, media_type="application/json",
                                    headers={"x-localmotive-host": host})
                return StreamingResponse(events, media_type="text/event-stream",
                                         headers={"x-localmotive-host": host, "Cache-Control": "no-cache"})
            status, data, meta = await gw.chat(body)
        except NoCandidates:
            return no_host(gw.resolve_target(body))
        return JSONResponse(status_code=status, content=data, headers={
            "x-localmotive-host": meta["host"],
            "x-localmotive-predicted-s": f"{meta['predicted_s']:.3f}",
            "x-localmotive-actual-s": f"{meta['actual_s']:.3f}"})

    @app.post("/v1/map")
    async def map_(request: Request):
        check_auth(request)
        spec = await request.json()
        for k in ("items", "instruction"):
            if k not in spec:
                raise HTTPException(400, f"missing field: {k}")
        return await run_map(gw, spec)

    @app.post("/v1/budget")
    async def budget(request: Request):
        check_auth(request)
        b = await request.json()
        target = gw.resolve_target({"model": b.get("model", "auto")})
        return {"target": target, "hosts": gw.budget(target, int(b.get("prompt_tokens", 0)),
                                                     float(b.get("target_seconds", 30)))}

    @app.get("/fleet")
    async def fleet(request: Request):
        check_auth(request)
        return {"decider": gw.router.decider.name, "chars_per_token": round(gw.cpt, 3),
                "hosts": gw.router.snapshot(), "totals": gw.log.summary()}

    @app.get("/fleet/decisions")
    async def decisions(request: Request, n: int = 50):
        check_auth(request)
        return gw.log.recent(n)

    return app
