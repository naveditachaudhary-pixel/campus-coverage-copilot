"""Append-only audit trail with a SHA-256 hash chain.

Each entry stores the hash of the entry before it, so editing or deleting any
past entry breaks every hash after it, and verify() points to where.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def _digest(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        if self.path and self.path.exists():
            self.entries = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def append(self, event: str, actor: str, **data) -> dict:
        entry = {
            "seq": len(self.entries) + 1,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "actor": actor,
            "data": data,
            "prev": self.entries[-1]["hash"] if self.entries else GENESIS,
        }
        entry["hash"] = _digest(entry)
        self.entries.append(entry)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def verify(self) -> tuple[bool, int | None]:
        """(True, None) if intact, else (False, seq of the first bad entry)."""
        prev = GENESIS
        for e in self.entries:
            if e.get("prev") != prev or e.get("hash") != _digest(e):
                return False, e.get("seq")
            prev = e["hash"]
        return True, None

    def to_jsonl(self) -> str:
        return "".join(json.dumps(e, default=str) + "\n" for e in self.entries)
