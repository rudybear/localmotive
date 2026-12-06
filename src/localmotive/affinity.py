"""Prompt-cache affinity: remember which host already holds a conversation's prefix.

Each request is reduced to a chain of hashes, one per message, where hash k covers the
tools, and messages 0..k. A later turn of the same conversation shares a long prefix of
that chain, so the longest match tells us how many tokens a host can skip re-reading.

This is inferred from routing history, not read from the servers. A host only keeps
`slots` conversations warm, so older ones are forgotten here in the same way.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class Chain:
    hashes: list[str]          # hashes[k] covers tools + messages[0..k]
    tokens: list[int]          # estimated cumulative tokens through message k
    conv_id: str               # identifies the conversation (through first user message)

    @property
    def total_tokens(self) -> int:
        return self.tokens[-1] if self.tokens else 0


_MEDIA_TOKENS = 1500      # what one attached picture costs a model, roughly; its base64 text is not tokens


def _media_excess(message: dict, chars_per_token: float) -> int:
    """Characters by which inline pictures (data: URLs) overstate a message's size."""
    content, excess = message.get("content"), 0
    if isinstance(content, list):
        for part in content:
            url = (part.get("image_url") or {}).get("url", "") if isinstance(part, dict) else ""
            if isinstance(url, str) and url.startswith("data:"):
                excess += max(0, len(url) - int(_MEDIA_TOKENS * chars_per_token))
    return excess


def build_chain(body: dict, chars_per_token: float) -> Chain:
    h = hashlib.blake2b(digest_size=12)
    tools = body.get("tools")
    chars = 0
    if tools:
        t = json.dumps(tools, sort_keys=True)
        h.update(t.encode())
        chars += len(t)
    hashes: list[str] = []
    tokens: list[int] = []
    conv_id = ""
    for m in body.get("messages", []):
        s = json.dumps(m, sort_keys=True, ensure_ascii=False)
        h.update(b"\x00" + s.encode())
        chars += len(s) - _media_excess(m, chars_per_token)
        hashes.append(h.hexdigest())
        tokens.append(int(chars / chars_per_token) + 1)
        if not conv_id and m.get("role") == "user":
            conv_id = hashes[-1]
    if hashes and not conv_id:
        conv_id = hashes[-1]
    return Chain(hashes, tokens, conv_id)


class PrefixIndex:
    def __init__(self, slots: dict[str, int], max_entries: int = 200_000):
        self._slots = slots                                   # host -> warm conversations kept
        self._live: dict[str, OrderedDict[str, float]] = {h: OrderedDict() for h in slots}
        self._entries: OrderedDict[str, dict[str, tuple[int, str]]] = OrderedDict()
        self._max = max_entries

    def cached_tokens(self, chain: Chain) -> dict[str, int]:
        """Per host, how many leading prompt tokens are believed to be cached."""
        out: dict[str, int] = {}
        for k in range(len(chain.hashes) - 1, -1, -1):
            entry = self._entries.get(chain.hashes[k])
            if not entry:
                continue
            for host, (tok, conv) in entry.items():
                if host not in out and conv in self._live.get(host, ()):
                    out[host] = tok
            if len(out) == len(self._slots):
                break
        return out

    def record(self, chain: Chain, host: str) -> None:
        """Note that `host` has now read this whole prompt."""
        live = self._live.setdefault(host, OrderedDict())
        live[chain.conv_id] = time.monotonic()
        live.move_to_end(chain.conv_id)
        while len(live) > max(1, self._slots.get(host, 1)):
            live.popitem(last=False)
        for hsh, tok in zip(chain.hashes, chain.tokens):
            entry = self._entries.setdefault(hsh, {})
            entry[host] = (tok, chain.conv_id)
            self._entries.move_to_end(hsh)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)

    def forget_host(self, host: str) -> None:
        self._live[host] = OrderedDict()
