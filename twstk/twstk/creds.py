"""Read credentials from the env files that already exist on the VPS.

Values are returned to callers but never logged or printed. `describe()` only
reports which key *names* were found, for diagnostics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from . import config


def read_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, val = line.split("=", 1)
        val = val.strip().strip('"').strip("'")
        out[key.strip()] = val
    return out


def _pick(env: Dict[str, str], *must_contain: str, avoid: Tuple[str, ...] = ()) -> Optional[str]:
    for k, v in env.items():
        ku = k.upper()
        if all(m in ku for m in must_contain) and not any(a in ku for a in avoid) and v:
            return v
    return None


def finmind_token() -> Optional[str]:
    env = read_env_file(config.FINMIND_ENV)
    return _pick(env, "TOKEN") or _pick(env, "KEY")


def sinopac_keys() -> Tuple[Optional[str], Optional[str]]:
    env = read_env_file(config.SINOPAC_ENV)
    secret = _pick(env, "SECRET")
    api = _pick(env, "API", "KEY", avoid=("SECRET",)) or _pick(env, "KEY", avoid=("SECRET",))
    return api, secret


def telegram() -> Tuple[Optional[str], Optional[str]]:
    env = read_env_file(config.TELEGRAM_ENV)
    token = _pick(env, "TOKEN")
    chat = _pick(env, "CHAT")
    return token, chat


def describe() -> Dict[str, object]:
    """Key names found in each file (never values)."""
    res = {}
    for label, p in (("finmind", config.FINMIND_ENV), ("sinopac", config.SINOPAC_ENV),
                     ("telegram", config.TELEGRAM_ENV)):
        res[label] = {"path": str(p), "exists": p.exists(), "keys": sorted(read_env_file(p).keys())}
    res["finmind_token_found"] = finmind_token() is not None
    a, s = sinopac_keys()
    res["sinopac_keys_found"] = bool(a and s)
    t, c = telegram()
    res["telegram_found"] = bool(t and c)
    return res
