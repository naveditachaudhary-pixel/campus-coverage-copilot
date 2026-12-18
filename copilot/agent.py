"""The copilot: turns a question into a proposed change, runs it past policy,
waits for a human where policy says so, and logs every step.

The agent can only *propose*. Changes reach the network through submit() and
approve(), which is where policy and the audit trail live.
"""
from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import planner
from .audit import AuditLog
from .network import Network, RadioMaps, Site
from .planner import Action, Proposal
from .policy import Decision, Policy
from .zones import Zone, find_zone, load_zones

AGENT = "copilot-agent"
ROOT = Path(__file__).resolve().parent.parent

HELP = (
    "I can answer and act on questions like:\n"
    "- **Where is coverage weakest?**\n"
    "- **Improve coverage in the north-east** (or just *improve coverage*)\n"
    "- **Add a site** / **Move S2** / **Remove S3**\n"
    "- **Raise S1 power by 3 dB** / **Set S2 to 43 dBm**\n"
    "- **Option 2** (pick another of my suggestions), **Undo**, **Show the audit log**, **Status**\n\n"
    "I only propose changes. Policy decides what runs on its own and what waits for a reviewer."
)


@dataclass
class Pending:
    id: str
    proposal: Proposal
    decision: Decision
    requested_by: str
    question: str


@dataclass
class Reply:
    text: str
    kind: str = "info"                     # info | proposal | applied | blocked | error
    pending_id: str | None = None
    proposal: Proposal | None = None
    decision: Decision | None = None
    options: list[Proposal] = field(default_factory=list)


class Copilot:
    def __init__(self, maps: RadioMaps, zones: list[Zone], policy: Policy, sites: list[Site],
                 audit: AuditLog | None = None):
        self.zones = zones
        self.policy = policy
        self.network = Network(maps, {s.id: s for s in sites})
        self.audit = audit or AuditLog()
        self.pending: dict[str, Pending] = {}
        self.history: list[tuple[Action, Network]] = []   # applied actions + the network before each
        self.last_options: list[Proposal] = []
        self._ids = itertools.count(1)
        self.audit.append("session_started", "system", network=self.network.to_dict(),
                          metrics=self.network.metrics(zones), scene=maps.meta.get("scene"))

    @classmethod
    def from_files(cls, root: str | Path = ROOT, audit_path: str | Path | None = None,
                   maps_file: str = "data/radio_maps.npz", config_dir: str | Path | None = None) -> "Copilot":
        """Load network.yaml, zones.yaml and policies.yaml.

        Files in config_dir (or the COPILOT_CONFIG_DIR environment variable) override the ones in root,
        so a second scene, such as your own campus, needs no code changes.
        """
        root = Path(root)
        cdir = Path(config_dir or os.environ.get("COPILOT_CONFIG_DIR") or root)
        if not cdir.is_absolute():
            cdir = root / cdir

        def pick(name: str) -> Path:
            return cdir / name if (cdir / name).exists() else root / name

        cfg = yaml.safe_load(pick("network.yaml").read_text())
        sites = [Site(s["id"], int(s["cand"]), float(s["power_dbm"])) for s in cfg["sites"]]
        return cls(RadioMaps.load(root / cfg.get("radio_maps", maps_file)), load_zones(pick("zones.yaml")),
                   Policy.load(pick("policies.yaml")), sites, AuditLog(audit_path))

    # ------------------------------------------------------------------ asking
    def ask(self, text: str, user: str) -> Reply:
        text = (text or "").strip()
        self.audit.append("question", user, text=text)
        try:
            reply = self._route(text, user)
            if reply is None and _llm_available():
                rewritten = _llm_rewrite(text, [z.name for z in self.zones], list(self.network.sites))
                if rewritten and rewritten.lower() != text.lower():
                    self.audit.append("llm_rewrite", AGENT, original=text, rewritten=rewritten)
                    reply = self._route(rewritten, user)
            reply = reply or Reply(HELP)
        except Exception as e:   # never let one bad question take the app down
            reply = Reply(f"Sorry, I couldn't handle that: {e}", kind="error")
            self.audit.append("error", AGENT, text=text, error=str(e))
        self.audit.append("answer", AGENT, kind=reply.kind, text=reply.text[:500], pending_id=reply.pending_id)
        return reply

    def _route(self, text: str, user: str) -> Reply | None:
        t = text.lower()
        zone = find_zone(text, self.zones)
        site = _site_ref(t, self.network)
        if re.search(r"\b(help|what can you do)\b", t):
            return Reply(HELP)
        if re.search(r"\b(audit|log|history|who approved)\b", t):
            return Reply(self._audit_summary())
        if re.search(r"\b(undo|roll ?back|revert)\b", t):
            return self._undo(text, user)
        m = re.search(r"\boption\s*(\d)\b", t)
        if m:
            i = int(m.group(1)) - 1
            if not 0 <= i < len(self.last_options):
                return Reply("I don't have that option. Ask me to improve an area first.")
            return self._submit_reply(self.last_options[i], user, text, others=[])
        if site and re.search(r"\b(power|dbm|db)\b", t):
            return self._explicit_power(t, site, user, text)
        if site and re.search(r"\b(remove|decommission|shut ?down|turn off)\b", t):
            return self._submit_reply(planner.evaluate(self.network, Action("remove_site", site), self.zones,
                                                       zone.name if zone else None), user, text)
        if re.search(r"\b(move|relocate)\b", t):
            if not site:
                return Reply("Which site should I move? Active sites: " + ", ".join(sorted(self.network.sites)) + ".")
            cand = _cand_ref(t)
            if cand is not None:
                return self._explicit_cand("move_site", site, cand, zone, user, text)
            return self._plan(zone, user, text, kinds={"move_site"}, site_id=site)
        if re.search(r"\b(add|new|build|another)\b.*\b(site|tower|cell|antenna|base station)\b", t):
            cand = _cand_ref(t)
            if cand is not None:
                return self._explicit_cand("add_site", self.network.next_site_id(), cand, zone, user, text)
            return self._plan(zone, user, text, kinds={"add_site"})
        if re.search(r"\b(improve|fix|boost|better|optimi[sz]e|increase coverage|help .* coverage)\b", t):
            return self._plan(zone, user, text)
        if re.search(r"\b(weak|worst|dead ?zone|poor|bad|gap|hole|where)\b", t):
            return Reply(self._weakest())
        if re.search(r"\b(status|summary|overview|how is|how's|current)\b", t) or zone:
            return Reply(self._status(zone))
        return None

    # ------------------------------------------------------------------ planning
    def _plan(self, zone: Zone | None, user: str, text: str, kinds: set[str] | None = None,
              site_id: str | None = None) -> Reply:
        target = zone.name if zone else None
        opts = planner.propose(self.network, self.zones, target, kinds, site_id)
        if not opts:
            where = f" in {target}" if target else ""
            return Reply(f"I couldn't find a single change of that kind that improves coverage{where}. "
                         "Try a different kind of change, or ask where coverage is weakest.")
        self.last_options = opts
        self.audit.append("options_ranked", AGENT, target=target, options=[
            {"action": p.action.to_dict(), "delta_pts": p.delta_pts, "score": round(p.score, 2)} for p in opts])
        return self._submit_reply(opts[0], user, text, others=opts[1:])

    def _explicit_power(self, t: str, site: str, user: str, text: str) -> Reply:
        cur = self.network.sites[site].power_dbm
        m_abs = re.search(r"(?:to|at|=)\s*(-?\d+(?:\.\d+)?)\s*dbm", t)
        m_rel = re.search(r"by\s*(\d+(?:\.\d+)?)\s*db\b", t)
        if m_abs:
            new = float(m_abs.group(1))
        elif m_rel:
            step = float(m_rel.group(1))
            new = cur - step if re.search(r"\b(lower|decrease|reduce|cut|drop)\b", t) else cur + step
        else:
            return Reply(f"{site} is at {cur:g} dBm. Tell me a target, like *set {site} to 43 dBm* "
                         f"or *raise {site} power by 3 dB*.")
        zone = find_zone(text, self.zones)
        p = planner.evaluate(self.network, Action("set_power", site, power_dbm=new), self.zones,
                             zone.name if zone else None)
        return self._submit_reply(p, user, text)

    def _explicit_cand(self, kind: str, site: str, cand: int, zone: Zone | None, user: str, text: str) -> Reply:
        if not 0 <= cand < len(self.network.maps.candidates):
            return Reply(f"There's no candidate C{cand}. Candidates run from C0 to C{len(self.network.maps.candidates) - 1}.")
        if cand in self.network.used_cands():
            return Reply(f"C{cand} already has a site on it.")
        power = planner.DEFAULT_POWER_DBM if kind == "add_site" else None
        p = planner.evaluate(self.network, Action(kind, site, cand=cand, power_dbm=power), self.zones,
                             zone.name if zone else None)
        return self._submit_reply(p, user, text)

    def _undo(self, text: str, user: str) -> Reply:
        if not self.history:
            return Reply("Nothing has been applied yet, so there's nothing to undo.")
        action, before = self.history[-1]
        inv = action.inverse(before)
        return self._submit_reply(planner.evaluate(self.network, inv, self.zones), user, text, undo_of=action)

    # ------------------------------------------------------------------ the gate
    def _submit_reply(self, p: Proposal, user: str, text: str, others: list[Proposal] | None = None,
                      undo_of: Action | None = None) -> Reply:
        what = p.action.describe(self.network)
        pid, decision, applied = self.submit(p, user, text, undo_of=undo_of)
        lines = [f"**{('Undo: ' if undo_of else '')}{what}**",
                 _impact_line(p)]
        if decision.decision == "block":
            blockers = [r.get("description", r["id"]) for r in decision.rules if r["decision"] == "block"]
            lines.append("**Blocked by policy:** " + "; ".join(blockers) + ". Nothing was changed.")
            kind = "blocked"
        elif applied:
            tag = "Applied and flagged for review" if decision.decision == "flag" else "Applied automatically"
            why = f" ({'; '.join(decision.reasons)})" if decision.reasons else " (no rule required approval)"
            lines.append(f"**{tag}**{why}.")
            kind = "applied"
        else:
            lines.append(f"**Waiting for approval** as {pid}: " + "; ".join(decision.reasons) + ".")
            kind = "proposal"
        if others:
            where = f" in {p.target}" if p.target else " overall"
            alt = "; ".join(f"option {i + 2}: {o.action.describe(self.network)} ({o.delta_pts:+.1f} pts{where})"
                            for i, o in enumerate(others))
            lines.append(f"Other options: {alt}.")
        return Reply("\n\n".join(lines), kind=kind, pending_id=pid, proposal=p, decision=decision,
                     options=others or [])

    def submit(self, p: Proposal, requested_by: str, question: str = "", undo_of: Action | None = None
               ) -> tuple[str | None, Decision, bool]:
        """Run a proposal past policy. Returns (pending id or None, decision, applied?)."""
        decision = self.policy.evaluate(p.action.kind, p.facts)
        pid = f"CHG-{next(self._ids):04d}"
        self.audit.append("proposed", AGENT, id=pid, action=p.action.to_dict(), description=p.action.describe(self.network),
                          requested_by=requested_by, predicted=_pred(p), undo_of=undo_of.to_dict() if undo_of else None)
        self.audit.append("policy_decision", "policy", id=pid, decision=decision.decision,
                          rules=[r["id"] for r in decision.rules])
        if decision.decision == "block":
            return None, decision, False
        if decision.decision in ("allow", "flag"):
            self._apply(pid, p, actor="policy:auto")
            return pid, decision, True
        self.pending[pid] = Pending(pid, p, decision, requested_by, question)
        return pid, decision, False

    def approve(self, pid: str, reviewer: str, note: str = "") -> str:
        reviewer = (reviewer or "").strip()
        item = self.pending.get(pid)
        if not item:
            return f"{pid} isn't waiting for approval."
        if not reviewer or reviewer == AGENT:
            return "A named human reviewer has to approve this."
        # Re-check against the network as it is now: it may have changed since this was proposed.
        try:
            fresh = planner.evaluate(self.network, item.proposal.action, self.zones, item.proposal.target)
        except (KeyError, ValueError) as e:
            self.pending.pop(pid)
            self.audit.append("expired", "system", id=pid, reason=f"no longer valid: {e}")
            return f"{pid} no longer applies to the current network, so it was withdrawn."
        act = item.proposal.action
        if act.kind == "add_site" and act.site_id in self.network.sites:
            self.pending.pop(pid)
            self.audit.append("expired", "system", id=pid, reason=f"{act.site_id} already exists")
            return f"{pid} no longer applies: {act.site_id} already exists. Withdrawn."
        if act.cand is not None and act.cand in self.network.used_cands():
            self.pending.pop(pid)
            self.audit.append("expired", "system", id=pid, reason="candidate position is now in use")
            return f"{pid} no longer applies: C{item.proposal.action.cand} is now in use. Withdrawn."
        recheck = self.policy.evaluate(fresh.action.kind, fresh.facts)
        if recheck.decision == "block":
            self.pending.pop(pid)
            self.audit.append("expired", "policy", id=pid, reason="blocked on re-check",
                              rules=[r["id"] for r in recheck.rules])
            return f"{pid} is now blocked by policy, so it was withdrawn."
        self.pending.pop(pid)
        self.audit.append("approved", reviewer, id=pid, note=note, predicted=_pred(fresh))
        self._apply(pid, fresh, actor=reviewer)
        return f"Approved and applied {pid}: {fresh.action.describe()}."

    def reject(self, pid: str, reviewer: str, note: str = "") -> str:
        reviewer = (reviewer or "").strip()
        if pid not in self.pending:
            return f"{pid} isn't waiting for approval."
        if not reviewer or reviewer == AGENT:
            return "A named human reviewer has to reject this."
        self.pending.pop(pid)
        self.audit.append("rejected", reviewer, id=pid, note=note)
        return f"Rejected {pid}. Nothing was changed."

    def _apply(self, pid: str, p: Proposal, actor: str) -> None:
        before = self.network
        self.network = p.action.apply(before)
        self.history.append((p.action, before))
        self.audit.append("applied", actor, id=pid, action=p.action.to_dict(),
                          network=self.network.to_dict(), metrics=self.network.metrics(self.zones))

    # ------------------------------------------------------------------ reports
    def _weakest(self) -> str:
        m = self.network.metrics(self.zones)
        ranked = sorted(m["zones"].items(), key=lambda kv: kv[1])
        rows = "\n".join(f"- **{z}**: {v:.0f}% of outdoor area covered" for z, v in ranked[:3])
        return (f"Overall, {m['coverage_pct']:.0f}% of the outdoor area has usable signal "
                f"(SINR at or above 0 dB). Weakest areas:\n{rows}\n\n"
                f"Ask me to *improve coverage in {ranked[0][0].lower()}* and I'll propose a change.")

    def _status(self, zone: Zone | None) -> str:
        m = self.network.metrics(self.zones)
        sites = ", ".join(f"{s.id} at C{s.cand} ({s.power_dbm:g} dBm)" for s in sorted(self.network.sites.values(), key=lambda s: s.id))
        head = f"**{zone.name}**: {m['zones'].get(zone.name, 0):.0f}% covered. " if zone else ""
        return (f"{head}Network-wide: {m['coverage_pct']:.1f}% of outdoor area covered, median SINR "
                f"{m['median_sinr_db']:.1f} dB, {m['sites']} sites ({sites}). "
                f"{len(self.pending)} change(s) waiting for approval.")

    def _audit_summary(self) -> str:
        ok, bad = self.audit.verify()
        acts = [e for e in self.audit.entries if e["event"] in ("applied", "approved", "rejected", "expired")]
        rows = "\n".join(f"- #{e['seq']} {e['event']} {e['data'].get('id', '')} by {e['actor']}" for e in acts[-8:])
        chain = "intact" if ok else f"BROKEN at entry {bad}"
        return (f"{len(self.audit.entries)} audit entries; hash chain {chain}.\n\n"
                + (rows or "No changes yet.") + "\n\nThe full log is on the Audit trail tab.")


# ---------------------------------------------------------------------- helpers
def _pred(p: Proposal) -> dict:
    return {"coverage_before": p.before["coverage_pct"], "coverage_after": p.after["coverage_pct"],
            "target": p.target, "target_delta_pts": p.delta_pts,
            "worst_zone_delta_pts": p.facts.get("worst_zone_delta_pts")}


def _impact_line(p: Proposal) -> str:
    s = (f"Predicted network coverage: {p.before['coverage_pct']:.1f}% → {p.after['coverage_pct']:.1f}%")
    if p.target:
        s += f"; {p.target}: {p.before['zones'][p.target]:.0f}% → {p.after['zones'][p.target]:.0f}%"
    worst = p.facts.get("worst_zone_delta_pts", 0)
    if worst <= -1:
        z = min(p.facts["zone_deltas"], key=p.facts["zone_deltas"].get)
        s += f". Biggest loss: {z} {worst:+.1f} pts"
    return s + "."


def _site_ref(t: str, net: Network) -> str | None:
    for m in re.finditer(r"\b(?:site\s*)?s\s?(\d+)\b", t):
        sid = f"S{int(m.group(1))}"
        if sid in net.sites:
            return sid
    m = re.search(r"\bsite\s*(\d+)\b", t)
    if m and f"S{int(m.group(1))}" in net.sites:
        return f"S{int(m.group(1))}"
    return None


def _cand_ref(t: str) -> int | None:
    m = re.search(r"\b(?:c|candidate\s*)(\d+)\b", t)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------- optional LLM
def _llm_available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def _llm_rewrite(text: str, zone_names: list[str], site_ids: list[str]) -> str | None:
    """Ask Gemini to restate a free-form question as one of the commands the router understands.

    The model never chooses or applies a change; it only rephrases. Any failure returns None.
    """
    try:
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        prompt = (
            "Rewrite the user's request as exactly one of these commands, filling in names, and output only the command:\n"
            "where is coverage weakest | status | improve coverage | improve coverage in <zone> | add a site in <zone> | "
            "move <site> | remove <site> | set <site> to <n> dBm | raise <site> power by <n> dB | "
            "lower <site> power by <n> dB | undo | show the audit log | help\n"
            f"Zones: {', '.join(zone_names)}. Sites: {', '.join(site_ids)}.\nUser: {text}")
        resp = client.models.generate_content(model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"), contents=prompt)
        out = (resp.text or "").strip().splitlines()[0][:120]
        return out or None
    except Exception:
        return None
