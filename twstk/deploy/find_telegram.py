#!/usr/bin/env python3
"""Find the existing Telegram bot settings in /opt/quant9 and ~/twf (READ-ONLY)
and copy them into ~/twstk/tg.env (chmod 600).

  python3 deploy/find_telegram.py            # scan, copy if exactly one bot + chat found
  python3 deploy/find_telegram.py --pick 2   # several found: copy candidate 2
  python3 deploy/find_telegram.py --dry-run  # scan only

Rules (from the handoff): the source folders are only ever opened for reading;
nothing is written, moved or chmod-ed there. Values are never printed: each
candidate is shown by file path, key name and a short fingerprint.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

HOME = Path(os.path.expanduser("~"))
SOURCES = [Path("/opt/quant9"), HOME / "twf"]
TARGET = Path(os.environ.get("TWSTK_HOME", HOME / "twstk")) / "tg.env"
SUFFIXES = {".env", ".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".sh", ".txt", ""}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "site-packages", "data", "logs", ".cache"}
MAX_BYTES = 512 * 1024

TOKEN_RE = re.compile(r"(?<![\w])(\d{8,10}:[A-Za-z0-9_-]{30,50})(?![\w-])")
CHAT_RE = re.compile(r"""(?i)\b([A-Z_]*CHAT[_-]?ID[A-Z_]*|chat)\b\s*["']?\s*[:=]\s*["']?(-?\d{5,16})\b""")


def fp(v: str) -> str:
    return hashlib.sha256(v.encode()).hexdigest()[:8]


def files(root: Path):
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if p.is_symlink() or (p.suffix not in SUFFIXES and not name.startswith(".env")):
                continue
            try:
                if p.stat().st_size <= MAX_BYTES:
                    yield p
            except OSError:
                continue


def scan():
    found = []          # (path, kind, key, value)
    for root in SOURCES:
        for p in files(root):
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:     # read-only
                    text = f.read()
            except OSError:
                continue
            for m in TOKEN_RE.finditer(text):
                line = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
                key = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*[\"']?\s*[:=]", line)
                found.append((p, "token", key[-1] if key else "(literal)", m.group(1)))
            for m in CHAT_RE.finditer(text):
                found.append((p, "chat", m.group(1), m.group(2)))
    return found


def candidates(found):
    """Pair a token with a chat id from the same file first, then the same folder."""
    toks = [f for f in found if f[1] == "token"]
    chats = [f for f in found if f[1] == "chat"]
    pairs, seen = [], set()
    for t in toks:
        same = [c for c in chats if c[0] == t[0]] or [c for c in chats if c[0].parent == t[0].parent] \
            or [c for c in chats if any(str(c[0]).startswith(str(r)) and str(t[0]).startswith(str(r)) for r in SOURCES)]
        for c in same:
            k = (t[3], c[3])
            if k not in seen:
                seen.add(k)
                pairs.append((t, c))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if TARGET.exists() and not a.dry_run and a.pick is None:
        print(f"{TARGET} already exists; nothing to do")
        return 0
    found = scan()
    pairs = candidates(found)
    print(f"scanned (read-only): {', '.join(str(s) for s in SOURCES)}")
    print(f"bot tokens seen: {len({f[3] for f in found if f[1] == 'token'})}, "
          f"chat ids seen: {len({f[3] for f in found if f[1] == 'chat'})}")
    for i, (t, c) in enumerate(pairs, 1):
        print(f"  [{i}] token {t[2]} in {t[0]} (fp {fp(t[3])})  +  chat {c[2]} in {c[0]} (fp {fp(c[3])})")
    if not pairs:
        print("no bot token + chat id pair found; put TOKEN=... and CHAT_ID=... in", TARGET, "yourself")
        return 1
    distinct = {(t[3], c[3]) for t, c in pairs}
    if a.pick is None and len(distinct) > 1:
        print("several different bots/chats: rerun with --pick N")
        return 2
    t, c = pairs[(a.pick or 1) - 1]
    if a.dry_run:
        print("dry run: nothing written")
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(TARGET, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"# copied read-only from {t[0]} ({t[2]}) and {c[0]} ({c[2]})\n")
        f.write(f"TOKEN={t[3]}\nCHAT_ID={c[3]}\n")
    os.chmod(TARGET, 0o600)
    print(f"wrote {TARGET} (chmod 600): token fp {fp(t[3])}, chat fp {fp(c[3])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
