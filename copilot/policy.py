"""Rules that decide which network changes run on their own and which wait for a person.

Same model as Cosignal: each rule matches action kinds and conditions, and the
strictest matching decision wins: allow < flag < require_approval < block.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ORDER = ["allow", "flag", "require_approval", "block"]

OPS = {
    "gt": lambda a, b: a is not None and a > b,
    "gte": lambda a, b: a is not None and a >= b,
    "lt": lambda a, b: a is not None and a < b,
    "lte": lambda a, b: a is not None and a <= b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "in": lambda a, b: a in b,
    "not_in": lambda a, b: a not in b,
    "abs_gt": lambda a, b: a is not None and abs(a) > b,
    "abs_lte": lambda a, b: a is not None and abs(a) <= b,
}


@dataclass
class Decision:
    decision: str = "allow"
    rules: list[dict] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        return [r.get("description", r["id"]) for r in self.rules]


class Policy:
    def __init__(self, rules: list[dict]):
        for r in rules:
            if r.get("decision") not in ORDER:
                raise ValueError(f"rule {r.get('id')}: decision must be one of {ORDER}")
            for c in r.get("when", []):
                if c["op"] not in OPS:
                    raise ValueError(f"rule {r.get('id')}: unknown op {c['op']}")
        self.rules = rules

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        return cls((yaml.safe_load(Path(path).read_text()) or {}).get("rules", []))

    def evaluate(self, kind: str, facts: dict) -> Decision:
        matched = []
        for r in self.rules:
            kinds = r.get("actions", ["*"])
            if "*" not in kinds and kind not in kinds:
                continue
            if all(OPS[c["op"]](facts.get(c["field"]), c["value"]) for c in r.get("when", [])):
                matched.append(r)
        if not matched:
            return Decision()
        worst = max(matched, key=lambda r: ORDER.index(r["decision"]))["decision"]
        return Decision(worst, matched)
