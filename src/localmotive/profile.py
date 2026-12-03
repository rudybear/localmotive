"""Speed lookups on a host profile: how fast at this depth, with this many streams."""
from __future__ import annotations

import math

from .config import Speed


def gen_tps_at(speed: Speed, depth: int) -> float:
    """Single-stream generation speed at a filled context depth (log-interpolated)."""
    pts = speed.gen_tps
    if depth <= pts[0][0]:
        return pts[0][1]
    if depth >= pts[-1][0]:
        return pts[-1][1]
    for (d0, t0), (d1, t1) in zip(pts, pts[1:]):
        if d0 <= depth <= d1:
            f = (math.log(depth) - math.log(d0)) / (math.log(d1) - math.log(d0))
            return t0 + f * (t1 - t0)
    return pts[-1][1]


def concurrency_scale(speed: Speed, n: int) -> float:
    """Fraction of single-stream speed that each of n simultaneous streams gets."""
    n = max(1, n)
    table = speed.concurrency_scale
    if n in table:
        return table[n]
    keys = sorted(table)
    if n > keys[-1]:
        k = keys[-1]
        return table[k] * k / n  # total throughput flat beyond what was measured
    lo = max(k for k in keys if k < n)
    hi = min(k for k in keys if k > n)
    f = (n - lo) / (hi - lo)
    return table[lo] + f * (table[hi] - table[lo])


def stream_tps(speed: Speed, depth: int, n: int) -> float:
    return gen_tps_at(speed, depth) * concurrency_scale(speed, n)
