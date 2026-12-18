"""Named areas, so people can ask about "the north-east" instead of coordinates."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Zone:
    name: str
    x: tuple[float, float]
    y: tuple[float, float]
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def mask(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        gx, gy = np.meshgrid(xs, ys)
        return (gx >= self.x[0]) & (gx < self.x[1]) & (gy >= self.y[0]) & (gy < self.y[1])

    def contains(self, px: float, py: float) -> bool:
        return self.x[0] <= px < self.x[1] and self.y[0] <= py < self.y[1]


def load_zones(path: str | Path) -> list[Zone]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return [Zone(z["name"], tuple(z["x"]), tuple(z["y"]), tuple(a.lower() for a in z.get("aliases", [])))
            for z in data.get("zones", [])]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def find_zone(text: str, zones: list[Zone]) -> Zone | None:
    """Return the zone a question mentions, preferring the longest match ("north-east" over "north")."""
    t = f" {_norm(text)} "
    best, best_len = None, 0
    for z in zones:
        for name in (z.name.lower(), *z.aliases):
            n = _norm(name)
            if n and f" {n} " in t and len(n) > best_len:
                best, best_len = z, len(n)
    return best
