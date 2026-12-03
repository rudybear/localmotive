"""Decision log: every routing choice with what was predicted and what happened.

This is the training data for the later classifier and learned-predictor deciders.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  target TEXT, decider TEXT, chosen TEXT,
  prompt_tokens_est INTEGER, cached_tokens_est INTEGER, expected_out INTEGER,
  estimates TEXT,
  predicted_s REAL,
  status TEXT, actual_s REAL, ttft_s REAL,
  prompt_tokens INTEGER, completion_tokens INTEGER, cached_tokens INTEGER,
  gen_tps REAL, prompt_tps REAL, streams INTEGER
);
"""


class DecisionLog:
    def __init__(self, path: str):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def open(self, *, target: str, decider: str, chosen: str, prompt_tokens_est: int,
             cached_tokens_est: int, expected_out: int, estimates: list[dict], predicted_s: float,
             streams: int) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO decisions (ts,target,decider,chosen,prompt_tokens_est,cached_tokens_est,"
                "expected_out,estimates,predicted_s,streams,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), target, decider, chosen, prompt_tokens_est, cached_tokens_est,
                 expected_out, json.dumps(estimates), predicted_s, streams, "open"))
            self._db.commit()
            return int(cur.lastrowid)

    def close(self, row: int, **fields) -> None:
        if not fields:
            return
        cols = ",".join(f"{k}=?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE decisions SET {cols} WHERE id=?", (*fields.values(), row))
            self._db.commit()

    def recent(self, n: int = 50) -> list[dict]:
        with self._lock:
            cur = self._db.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (n,))
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def summary(self) -> dict:
        with self._lock:
            cur = self._db.execute(
                "SELECT chosen, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cached_tokens),"
                " AVG(actual_s), AVG(ABS(actual_s-predicted_s)) FROM decisions WHERE status='ok' GROUP BY chosen")
            return {r[0]: {"requests": r[1], "prompt_tokens": r[2] or 0, "completion_tokens": r[3] or 0,
                           "cached_tokens": r[4] or 0, "mean_s": round(r[5] or 0, 3),
                           "mean_abs_error_s": round(r[6] or 0, 3)} for r in cur.fetchall()}
