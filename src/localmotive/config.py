"""Fleet description: which hosts exist, what they serve and how fast they are."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ENGINES = {"llamacpp", "vllm", "sglang", "mlx", "openai"}


@dataclass
class Speed:
    """Measured speed of one host+model. All values are single-request baselines.

    gen_tps is a list of (filled context depth in tokens, tokens/second) points.
    concurrency_scale maps "n streams at once" to the fraction of single-stream speed
    each stream gets (1 -> 1.0). Missing entries are interpolated; past the largest
    known n the total throughput is assumed flat.
    """

    prompt_tps: float = 1500.0
    gen_tps: list[tuple[int, float]] = field(default_factory=lambda: [(1000, 50.0)])
    concurrency_scale: dict[int, float] = field(default_factory=lambda: {1: 1.0})


@dataclass
class Host:
    name: str
    base_url: str
    model: str
    engine: str = "openai"
    roles: list[str] = field(default_factory=lambda: ["worker"])
    context: int = 32768
    slots: int = 1
    max_inflight: int = 1
    api_key: str | None = None
    speed: Speed = field(default_factory=Speed)
    extra_body: dict = field(default_factory=dict)
    role_body: dict = field(default_factory=dict)   # role -> extra request fields for that role
    rewrite: dict = field(default_factory=dict)     # request field -> {value sent by the client: value this host accepts}
    yield_external: bool = False   # llamacpp only: wait while other clients are using the host


@dataclass
class Settings:
    chars_per_token: float = 4.0
    default_expected_output: int = 400
    externality_weight: float = 1.0
    unhealthy_cooldown_s: float = 30.0
    db_path: str = "localmotive.sqlite"
    api_key: str | None = None
    request_timeout_s: float = 1800.0
    yield_max_wait_s: float = 900.0
    yield_poll_s: float = 1.0


@dataclass
class Fleet:
    hosts: dict[str, Host]
    settings: Settings = field(default_factory=Settings)

    def roles(self) -> list[str]:
        return sorted({r for h in self.hosts.values() for r in h.roles})


def _read_key(table: dict, base: Path) -> str | None:
    if "api_key" in table:
        return str(table["api_key"])
    if "api_key_env" in table:
        return os.environ.get(table["api_key_env"])
    if "api_key_file" in table:
        p = Path(table["api_key_file"]).expanduser()
        if not p.is_absolute():
            p = base / p
        return p.read_text().strip()
    return None


def _speed(table: dict) -> Speed:
    s = Speed()
    if "prompt_tps" in table:
        s.prompt_tps = float(table["prompt_tps"])
    if "gen_tps" in table:
        g = table["gen_tps"]
        if isinstance(g, (int, float)):
            s.gen_tps = [(1000, float(g))]
        else:
            s.gen_tps = sorted((int(d), float(t)) for d, t in g)
    if "concurrency_scale" in table:
        s.concurrency_scale = {int(k): float(v) for k, v in table["concurrency_scale"].items()}
        s.concurrency_scale.setdefault(1, 1.0)
    return s


def fleet_from_dict(data: dict, base: Path | None = None) -> Fleet:
    base = base or Path.cwd()
    st = Settings()
    gw = data.get("gateway", {})
    for k in ("chars_per_token", "default_expected_output", "externality_weight",
              "unhealthy_cooldown_s", "db_path", "request_timeout_s", "yield_max_wait_s", "yield_poll_s"):
        if k in gw:
            setattr(st, k, type(getattr(st, k))(gw[k]))
    st.api_key = _read_key(gw, base)
    st.db_path = str(Path(st.db_path).expanduser())
    hosts: dict[str, Host] = {}
    for name, t in data.get("hosts", {}).items():
        engine = t.get("engine", "openai")
        if engine not in ENGINES:
            raise ValueError(f"host {name}: unknown engine {engine!r}, expected one of {sorted(ENGINES)}")
        for req in ("base_url", "model"):
            if req not in t:
                raise ValueError(f"host {name}: missing {req}")
        hosts[name] = Host(
            name=name,
            base_url=str(t["base_url"]).rstrip("/"),
            model=str(t["model"]),
            engine=engine,
            roles=list(t.get("roles", ["worker"])),
            context=int(t.get("context", 32768)),
            slots=int(t.get("slots", 1)),
            max_inflight=int(t.get("max_inflight", t.get("slots", 1))),
            api_key=_read_key(t, base),
            speed=_speed(t.get("speed", {})),
            extra_body=dict(t.get("extra_body", {})),
            role_body={str(k): dict(v) for k, v in t.get("role_body", {}).items()},
            rewrite={str(k): dict(v) for k, v in t.get("rewrite", {}).items()},
            yield_external=bool(t.get("yield_external", False)),
        )
    if not hosts:
        raise ValueError("fleet has no hosts")
    return Fleet(hosts=hosts, settings=st)


def load_fleet(path: str | Path) -> Fleet:
    p = Path(path).expanduser()
    with p.open("rb") as f:
        return fleet_from_dict(tomllib.load(f), p.parent)
