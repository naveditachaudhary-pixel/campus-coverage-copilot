"""Network state and coverage math.

The heavy work (ray tracing) happens once in scripts/precompute_radio_maps.py.
Here we only combine the saved path-gain maps, so any what-if runs in milliseconds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

BANDWIDTH_HZ = 20e6
NOISE_FIGURE_DB = 7.0
NOISE_DBM = -174 + 10 * np.log10(BANDWIDTH_HZ) + NOISE_FIGURE_DB   # about -94 dBm
COVERED_SINR_DB = 0.0      # a cell counts as covered at 0 dB SINR or better
FLOOR_SINR_DB = -30.0      # value used for cells no site reaches


@dataclass(frozen=True)
class RadioMaps:
    path_gain: np.ndarray      # [K, rows(y), cols(x)], linear
    candidates: np.ndarray     # [K, 3] candidate site positions in scene meters
    xs: np.ndarray             # [cols] cell-center x
    ys: np.ndarray             # [rows] cell-center y
    building: np.ndarray       # [rows, cols] True inside a building
    meta: dict

    @classmethod
    def load(cls, path: str | Path) -> "RadioMaps":
        d = np.load(path, allow_pickle=False)
        return cls(path_gain=d["path_gain"].astype(np.float64), candidates=d["candidates"], xs=d["xs"], ys=d["ys"],
                   building=d["building"].astype(bool), meta=json.loads(str(d["meta"])))

    @property
    def outdoor(self) -> np.ndarray:
        return ~self.building


@dataclass(frozen=True)
class Site:
    id: str
    cand: int
    power_dbm: float


@dataclass
class Network:
    maps: RadioMaps
    sites: dict[str, Site] = field(default_factory=dict)

    def copy(self) -> "Network":
        return Network(self.maps, dict(self.sites))

    # ---------- edits (return new networks; the original is never changed) ----------
    def with_site(self, site: Site) -> "Network":
        n = self.copy()
        n.sites[site.id] = site
        return n

    def without_site(self, site_id: str) -> "Network":
        n = self.copy()
        n.sites.pop(site_id)
        return n

    def with_power(self, site_id: str, power_dbm: float) -> "Network":
        return self.with_site(replace(self.sites[site_id], power_dbm=float(power_dbm)))

    def with_cand(self, site_id: str, cand: int) -> "Network":
        return self.with_site(replace(self.sites[site_id], cand=int(cand)))

    def next_site_id(self) -> str:
        used = {int(s[1:]) for s in self.sites if s[1:].isdigit()}
        i = 1
        while i in used:
            i += 1
        return f"S{i}"

    def used_cands(self) -> set[int]:
        return {s.cand for s in self.sites.values()}

    # ---------- coverage ----------
    def rx_mw(self) -> np.ndarray:
        """Received power in mW from each active site, shape [n_sites, rows, cols]."""
        if not self.sites:
            return np.zeros((0,) + self.maps.building.shape)
        return np.stack([10 ** (s.power_dbm / 10) * self.maps.path_gain[s.cand] for s in self.sites.values()])

    def sinr_db(self) -> np.ndarray:
        rx = self.rx_mw()
        if rx.shape[0] == 0:
            return np.full(self.maps.building.shape, FLOOR_SINR_DB)
        serving = rx.max(0)
        interference = rx.sum(0) - serving
        noise = 10 ** (NOISE_DBM / 10)
        with np.errstate(divide="ignore"):
            s = 10 * np.log10(serving / (interference + noise))
        return np.where(serving > 0, np.maximum(s, FLOOR_SINR_DB), FLOOR_SINR_DB)

    def serving_site(self) -> np.ndarray:
        """Index (into list(self.sites)) of the strongest site in each cell, -1 where none reaches."""
        rx = self.rx_mw()
        if rx.shape[0] == 0:
            return np.full(self.maps.building.shape, -1)
        return np.where(rx.max(0) > 0, rx.argmax(0), -1)

    def metrics(self, zones: list | None = None) -> dict:
        s = self.sinr_db()
        out = self.maps.outdoor
        vals = s[out]
        m = {
            "coverage_pct": round(100 * float((vals >= COVERED_SINR_DB).mean()), 2),
            "edge_sinr_db": round(float(np.percentile(vals, 5)), 2),
            "median_sinr_db": round(float(np.median(vals)), 2),
            "sites": len(self.sites),
            "total_power_w": round(sum(10 ** (x.power_dbm / 10) / 1000 for x in self.sites.values()), 1),
            "zones": {},
        }
        for z in zones or []:
            zm = z.mask(self.maps.xs, self.maps.ys) & out
            if zm.any():
                m["zones"][z.name] = round(100 * float((s[zm] >= COVERED_SINR_DB).mean()), 2)
        return m

    def to_dict(self) -> dict:
        return {sid: {"cand": s.cand, "power_dbm": s.power_dbm} for sid, s in sorted(self.sites.items())}
