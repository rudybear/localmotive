"""Profiler: measure a host's prompt-reading and generation speed at depth and under load.

Prints a `[hosts.<name>.speed]` block for fleet.toml. This sends real work to the host, so
run it when the host is otherwise idle.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import time

import httpx

from .config import Host

_FILLER = ("The switch yard routes each wagon to the track where it will wait the least, "
           "and keeps a note of which engine already carries which load. ")


def _prompt(depth_tokens: int) -> str:
    # A random first line defeats any prefix cache, so the whole prompt is really read.
    body = _FILLER * max(1, int(depth_tokens * 4 / len(_FILLER)))
    return f"run {secrets.token_hex(8)}\n{body}\nSummarise the text above in detail."


async def _one(client: httpx.AsyncClient, host: Host, depth: int, max_tokens: int) -> dict:
    body = {**host.extra_body, "model": host.model, "stream": True, "max_tokens": max_tokens,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": _prompt(depth)}]}
    headers = {"Authorization": "Bearer " + host.api_key} if host.api_key else {}
    t0 = time.monotonic()
    t_first = None
    usage: dict = {}
    timings: dict = {}
    pieces = 0
    async with client.stream("POST", host.base_url + "/v1/chat/completions", json=body, headers=headers) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            obj = json.loads(line[5:])
            usage = obj.get("usage") or usage
            timings = obj.get("timings") or timings
            for c in obj.get("choices") or []:
                d = c.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                    pieces += 1
                    t_first = t_first or time.monotonic()
    t_end = time.monotonic()
    prompt = usage.get("prompt_tokens") or depth
    out = usage.get("completion_tokens") or pieces
    ttft = (t_first or t_end) - t0
    gen = timings.get("predicted_per_second") or (out / max(1e-6, t_end - (t_first or t0)))
    read = timings.get("prompt_per_second") or (prompt / max(1e-6, ttft))
    return {"prompt_tokens": prompt, "prompt_tps": read, "gen_tps": gen}


async def _bench(host: Host, depths: list[int], concurrency: list[int], max_tokens: int) -> str:
    async with httpx.AsyncClient(timeout=httpx.Timeout(3600, connect=5)) as client:
        gen_pts, read = [], []
        for d in sorted(depths):
            r = await _one(client, host, d, max_tokens)
            gen_pts.append((int(r["prompt_tokens"]), round(r["gen_tps"], 1)))
            if r["prompt_tokens"] >= 512:
                read.append(r["prompt_tps"])
        base = gen_pts[0][1]
        scale = {1: 1.0}
        for n in sorted(c for c in concurrency if c > 1):
            rs = await asyncio.gather(*(_one(client, host, min(depths), max_tokens) for _ in range(n)))
            scale[n] = round(sum(x["gen_tps"] for x in rs) / n / base, 3)
    prompt_tps = round(max(read), 0) if read else host.speed.prompt_tps
    lines = [f"[hosts.{host.name}.speed]",
             f"prompt_tps = {prompt_tps:.0f}",
             "gen_tps = [" + ", ".join(f"[{d}, {t}]" for d, t in gen_pts) + "]",
             "concurrency_scale = { " + ", ".join(f'"{k}" = {v}' for k, v in scale.items()) + " }"]
    return "\n".join(lines)


def run_bench(host: Host, depths: list[int], concurrency: list[int], max_tokens: int = 200) -> str:
    return asyncio.run(_bench(host, depths, concurrency, max_tokens))
