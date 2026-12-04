"""A simulated inference host: OpenAI-compatible, with configurable speeds and a prefix cache.

Used by the tests and for trying the gateway without touching real servers. Time can be
compressed with time_scale (50 means a simulated second takes 20 ms).
"""
from __future__ import annotations

import asyncio
import json
import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import Speed
from .profile import concurrency_scale, gen_tps_at


def _from_schema(schema: dict):
    t = schema.get("type")
    if t == "object":
        props = schema.get("properties", {})
        return {k: _from_schema(props.get(k, {})) for k in schema.get("required", list(props))}
    if t == "array":
        return [_from_schema(schema.get("items", {}))]
    if t in ("number", "integer"):
        return 1
    if t == "boolean":
        return True
    return "sim"


def make_sim(speed: Speed, *, slots: int = 1, time_scale: float = 1.0, chars_per_token: float = 4.0,
             name: str = "sim") -> FastAPI:
    app = FastAPI(title=f"localmotive-sim-{name}")
    app.state.active = 0
    app.state.peak_active = 0
    app.state.requests = 0
    app.state.read_tokens = 0
    app.state.external = 0               # slots pretended busy by some other client
    app.state.cache: list[str] = []      # most recent prompt per slot
    app.state.needs_tokens = 0           # replies with a smaller max_tokens come back cut off
    app.state.bodies: list[dict] = []    # request bodies as received

    async def nap(seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds) / time_scale)

    def take_cache(prompt: str) -> int:
        best_i, best = -1, 0
        for i, old in enumerate(app.state.cache):
            n = len(os.path.commonprefix([old, prompt]))
            if n > best:
                best_i, best = i, n
        if best_i >= 0 and best > 0:
            app.state.cache.pop(best_i)
        app.state.cache.append(prompt)
        del app.state.cache[:-slots]
        return int(best / chars_per_token)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return {"active": app.state.active, "peak_active": app.state.peak_active,
                "requests": app.state.requests, "read_tokens": app.state.read_tokens}

    @app.get("/slots")
    async def slots_():
        busy = app.state.active + app.state.external
        return [{"id": i, "is_processing": i < busy} for i in range(max(slots, busy))]

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        prompt = json.dumps(body.get("tools") or "") + json.dumps(body.get("messages", []), sort_keys=True)
        prompt_tokens = int(len(prompt) / chars_per_token) + 1
        n_out = int(body.get("max_tokens") or 100)
        schema = ((body.get("response_format") or {}).get("json_schema") or {}).get("schema")
        text = json.dumps(_from_schema(schema)) if schema else None
        app.state.bodies.append(body)
        cut = n_out < app.state.needs_tokens
        if cut and text:
            text = text[: len(text) // 2]

        app.state.requests += 1
        app.state.active += 1
        app.state.peak_active = max(app.state.peak_active, app.state.active)
        cached = take_cache(prompt)
        app.state.read_tokens += prompt_tokens - cached
        t0 = time.monotonic()

        async def generate():
            """Yields text pieces; 8 tokens per step, speed re-read each step as load changes."""
            await nap((prompt_tokens - cached) / speed.prompt_tps)
            t_read = time.monotonic()
            done = 0
            while done < n_out:
                step = min(8, n_out - done)
                tps = gen_tps_at(speed, prompt_tokens) * concurrency_scale(speed, app.state.active)
                await nap(step / tps)
                done += step
                yield step, t_read

        def usage():
            return {"prompt_tokens": prompt_tokens, "completion_tokens": n_out,
                    "total_tokens": prompt_tokens + n_out, "prompt_tokens_details": {"cached_tokens": cached}}

        if body.get("stream"):
            async def sse():
                try:
                    first = True
                    async for step, _ in generate():
                        piece = (text if first and text else "") if text else "tok " * step
                        first = False
                        chunk = {"object": "chat.completion.chunk", "model": body.get("model"),
                                 "choices": [{"index": 0, "delta": {"content": piece or " "}}]}
                        yield f"data: {json.dumps(chunk)}\n\n".encode()
                    end = {"object": "chat.completion.chunk", "model": body.get("model"),
                           "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    yield f"data: {json.dumps(end)}\n\n".encode()
                    if (body.get("stream_options") or {}).get("include_usage"):
                        u = {"object": "chat.completion.chunk", "choices": [], "usage": usage()}
                        yield f"data: {json.dumps(u)}\n\n".encode()
                    yield b"data: [DONE]\n\n"
                finally:
                    app.state.active -= 1
            return StreamingResponse(sse(), media_type="text/event-stream")

        try:
            t_read = t0
            async for _, t_read in generate():
                pass
            t_end = time.monotonic()
        finally:
            app.state.active -= 1
        return JSONResponse({
            "object": "chat.completion", "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "length" if cut else "stop",
                         "message": {"role": "assistant", "content": text or "tok " * n_out}}],
            "usage": usage(),
            "x_sim": {"read_s": (t_read - t0) * time_scale, "gen_s": (t_end - t_read) * time_scale}})

    return app
