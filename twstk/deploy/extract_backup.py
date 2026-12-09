"""Split the 第0輪 program backup (sections headed '##### name.py') into files,
byte-for-byte, into ~/twstk/private/ (or a given folder). Nothing is edited.

usage: python extract_backup.py BACKUP.txt [TARGET_DIR]
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

HEAD = re.compile(r"^##### (\S+\.py)\s*$")


def split(text: str) -> dict:
    files, name, buf = {}, None, []
    for line in text.splitlines(keepends=True):
        m = HEAD.match(line.rstrip("\n"))
        if m:
            if name:
                files[name] = "".join(buf).rstrip("\n") + "\n"
            name, buf = m.group(1), []
        elif name:
            buf.append(line)
    if name:
        files[name] = "".join(buf).rstrip("\n") + "\n"
    return files


def main() -> int:
    src = Path(sys.argv[1])
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("TWSTK_HOME", Path.home() / "twstk")) / "private"
    target.mkdir(parents=True, exist_ok=True)
    os.chmod(target, 0o700)
    files = split(src.read_text(encoding="utf-8"))
    for name in ("core.py", "ml.py"):
        if name not in files:
            print(f"missing section {name}")
            return 1
    for name, body in files.items():
        (target / name).write_text(body, encoding="utf-8")
        print(f"{name:12s} {len(body.splitlines()):4d} lines  sha256 {hashlib.sha256(body.encode()).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
