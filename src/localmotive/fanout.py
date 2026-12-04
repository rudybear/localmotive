"""Fan-out: many small, independent, schema-constrained calls spread over the fleet."""
from __future__ import annotations

import asyncio
import json
import time

from .gateway import Gateway
from .router import NoCandidates


def _normalise(items: list) -> list[dict]:
    out = []
    for i, it in enumerate(items):
        if isinstance(it, str):
            out.append({"id": str(i), "text": it})
        else:
            out.append({"id": str(it.get("id", i)), "text": str(it["text"])})
    return out


def _response_format(schema: dict | None, name: str) -> dict:
    if not schema:
        return {}
    return {"response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}}


async def _one(gw: Gateway, role: str, instruction: str, text: str, schema: dict | None,
               max_tokens: int, name: str) -> dict:
    """One item. A reply cut off at the token limit, or one that is not valid JSON, gets one
    more try (with twice the room if it was cut off) before it counts as failed."""
    as_role = role if role in gw.fleet.roles() else "worker"
    res: dict = {}
    for attempt in (1, 2):
        body = {"model": role, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": text}],
                **_response_format(schema, name)}
        try:
            status, data, meta = await gw.chat(body, as_role=as_role)
        except NoCandidates:
            return {"error": f"no host can serve role {role!r} for this item", "host": None}
        if status != 200:
            return {"error": (data.get("error") or {}).get("message", f"http {status}"), "host": meta["host"]}
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        res = {"host": meta["host"], "seconds": round(meta["actual_s"] + res.get("seconds", 0), 3),
               "prompt_tokens": meta["prompt_tokens"] + res.get("prompt_tokens", 0),
               "completion_tokens": meta["completion_tokens"] + res.get("completion_tokens", 0),
               "attempts": attempt}
        cut = choice.get("finish_reason") == "length"
        if schema:
            try:
                res["output"] = json.loads(content)
                return res
            except ValueError:
                res["error"] = (f"reply cut off at {max_tokens} tokens" if cut else "reply was not valid JSON")
                res["raw"] = content[:2000]
        elif cut:
            res["error"] = f"reply cut off at {max_tokens} tokens"
            res["raw"] = content[:2000]
        else:
            res["output"] = content
            return res
        if cut:
            max_tokens *= 2
    return res


async def run_map(gw: Gateway, spec: dict) -> dict:
    """spec: {items, instruction, schema?, role?, max_tokens?, reduce?: {instruction, schema?, role?, max_tokens?}}"""
    items = _normalise(spec["items"])
    role = spec.get("role", "worker")
    instruction = spec["instruction"]
    schema = spec.get("schema")
    max_tokens = int(spec.get("max_tokens", 512))
    width = 2 * sum(s.host.max_inflight for s in gw.router.candidates(role, 0, 0)) or 1
    gate = asyncio.Semaphore(width)   # keep choices late enough to follow real progress
    t0 = time.monotonic()

    async def guarded(it: dict) -> dict:
        async with gate:
            r = await _one(gw, role, instruction, it["text"], schema, max_tokens, "item")
            return {"id": it["id"], **r}

    results = await asyncio.gather(*(guarded(it) for it in items))
    out: dict = {"results": results}

    red = spec.get("reduce")
    if red:
        good = [{"id": r["id"], "output": r["output"]} for r in results if "output" in r]
        r = await _one(gw, red.get("role", role), red["instruction"], json.dumps(good, ensure_ascii=False),
                       red.get("schema"), int(red.get("max_tokens", 1024)), "reduced")
        out["reduce"] = r
        results = results + [r]

    by_host: dict[str, int] = {}
    for r in results:
        if r.get("host"):
            by_host[r["host"]] = by_host.get(r["host"], 0) + 1
    out["stats"] = {
        "items": len(items),
        "failed": sum(1 for r in out["results"] if "error" in r),
        "wall_s": round(time.monotonic() - t0, 3),
        "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in results),
        "completion_tokens": sum(r.get("completion_tokens") or 0 for r in results),
        "by_host": by_host,
    }
    return out
