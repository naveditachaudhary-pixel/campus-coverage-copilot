"""Find the network changes that most improve coverage.

The planner tries every single change it is allowed to make (add a site,
move one, change its power, remove one), predicts the result from the
ray-traced maps, and ranks them. It never applies anything itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .network import Network, Site

POWER_MIN_DBM, POWER_MAX_DBM = 30.0, 46.0
DEFAULT_POWER_DBM = 40.0
POWER_STEPS_DB = (-3.0, 3.0, 6.0)
ADD_SITE_COST_PTS = 1.0   # prefer cheaper changes unless a new site is clearly better
COLLATERAL_WEIGHT = 0.5   # each point lost in any area costs half a point of score


@dataclass(frozen=True)
class Action:
    kind: str                      # add_site | remove_site | move_site | set_power
    site_id: str
    cand: int | None = None        # add_site / move_site: target candidate position
    power_dbm: float | None = None  # add_site / set_power

    def apply(self, net: Network) -> Network:
        if self.kind == "add_site":
            return net.with_site(Site(self.site_id, int(self.cand), float(self.power_dbm)))
        if self.kind == "remove_site":
            return net.without_site(self.site_id)
        if self.kind == "move_site":
            return net.with_cand(self.site_id, int(self.cand))
        if self.kind == "set_power":
            return net.with_power(self.site_id, float(self.power_dbm))
        raise ValueError(f"unknown action {self.kind}")

    def inverse(self, before: Network) -> "Action":
        """The action that undoes this one, given the network before it ran."""
        if self.kind == "add_site":
            return Action("remove_site", self.site_id)
        old = before.sites[self.site_id]
        if self.kind == "remove_site":
            return Action("add_site", self.site_id, cand=old.cand, power_dbm=old.power_dbm)
        if self.kind == "move_site":
            return Action("move_site", self.site_id, cand=old.cand)
        return Action("set_power", self.site_id, power_dbm=old.power_dbm)

    def describe(self, net: Network | None = None) -> str:
        if self.kind == "add_site":
            return f"Add site {self.site_id} at candidate C{self.cand} ({self.power_dbm:g} dBm)"
        if self.kind == "remove_site":
            return f"Remove site {self.site_id}"
        if self.kind == "move_site":
            frm = f" from C{net.sites[self.site_id].cand}" if net and self.site_id in net.sites else ""
            return f"Move site {self.site_id}{frm} to candidate C{self.cand}"
        frm = f" from {net.sites[self.site_id].power_dbm:g}" if net and self.site_id in net.sites else ""
        return f"Set site {self.site_id} power{frm} to {self.power_dbm:g} dBm"

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class Proposal:
    action: Action
    before: dict
    after: dict
    target: str | None = None
    facts: dict = field(default_factory=dict)
    score: float = 0.0

    @property
    def delta_pts(self) -> float:
        key = self.target
        if key and key in self.after["zones"]:
            return round(self.after["zones"][key] - self.before["zones"][key], 2)
        return round(self.after["coverage_pct"] - self.before["coverage_pct"], 2)


def facts_for(action: Action, net: Network, before: dict, after: dict) -> dict:
    """The fields policy rules can test."""
    zone_deltas = {z: round(after["zones"].get(z, 0) - v, 2) for z, v in before["zones"].items()}
    old_power = net.sites[action.site_id].power_dbm if action.site_id in net.sites else None
    new_power = action.power_dbm if action.power_dbm is not None else old_power
    return {
        "kind": action.kind,
        "site_id": action.site_id,
        "power_dbm": new_power,
        "power_change_db": (new_power - old_power) if (old_power is not None and new_power is not None) else None,
        "coverage_delta_pts": round(after["coverage_pct"] - before["coverage_pct"], 2),
        "worst_zone_delta_pts": min(zone_deltas.values()) if zone_deltas else 0.0,
        "zone_deltas": zone_deltas,
        "sites_after": after["sites"],
    }


def evaluate(net: Network, action: Action, zones: list, target: str | None = None) -> Proposal:
    before = net.metrics(zones)
    after = action.apply(net).metrics(zones)
    p = Proposal(action, before, after, target, facts_for(action, net, before, after))
    median_gain = after["median_sinr_db"] - before["median_sinr_db"]
    if target and target in before["zones"]:
        p.score = p.delta_pts + 0.25 * p.facts["coverage_delta_pts"]
    else:
        p.score = p.facts["coverage_delta_pts"] + 0.05 * median_gain
    # Don't fix one area by breaking another.
    p.score -= COLLATERAL_WEIGHT * max(0.0, -p.facts["worst_zone_delta_pts"])
    if action.kind == "add_site":
        p.score -= ADD_SITE_COST_PTS
    return p


def candidate_actions(net: Network, kinds: set[str] | None = None, site_id: str | None = None) -> list[Action]:
    kinds = kinds or {"add_site", "move_site", "set_power", "remove_site"}
    free = [i for i in range(len(net.maps.candidates)) if i not in net.used_cands()]
    acts: list[Action] = []
    sites = [s for s in net.sites.values() if site_id is None or s.id == site_id]
    if "add_site" in kinds and site_id is None:
        nid = net.next_site_id()
        acts += [Action("add_site", nid, cand=c, power_dbm=DEFAULT_POWER_DBM) for c in free]
    for s in sites:
        if "move_site" in kinds:
            acts += [Action("move_site", s.id, cand=c) for c in free]
        if "set_power" in kinds:
            for step in POWER_STEPS_DB:
                p = s.power_dbm + step
                if POWER_MIN_DBM <= p <= POWER_MAX_DBM:
                    acts.append(Action("set_power", s.id, power_dbm=p))
        if "remove_site" in kinds and len(net.sites) > 1:
            acts.append(Action("remove_site", s.id))
    return acts


def propose(net: Network, zones: list, target: str | None = None, kinds: set[str] | None = None,
            site_id: str | None = None, top: int = 3) -> list[Proposal]:
    """Best single changes, highest score first. Only changes that actually help are returned."""
    ranked = sorted((evaluate(net, a, zones, target) for a in candidate_actions(net, kinds, site_id)),
                    key=lambda p: p.score, reverse=True)
    return [p for p in ranked if p.delta_pts > 0][:top]
