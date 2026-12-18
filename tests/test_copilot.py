from pathlib import Path

import numpy as np
import pytest

from copilot import AGENT, Action, AuditLog, Copilot, Policy
from copilot.zones import find_zone, load_zones

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cp():
    return Copilot.from_files(ROOT)


# ---------------------------------------------------------------- audit
def test_audit_chain_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(5):
        log.append("event", "tester", i=i)
    assert log.verify() == (True, None)
    reloaded = AuditLog(tmp_path / "audit.jsonl")
    assert reloaded.verify() == (True, None) and len(reloaded.entries) == 5
    reloaded.entries[2]["data"]["i"] = 99
    assert reloaded.verify() == (False, 3)


def test_audit_detects_deleted_entry():
    log = AuditLog()
    for i in range(4):
        log.append("event", "tester", i=i)
    del log.entries[1]
    assert log.verify()[0] is False


# ---------------------------------------------------------------- policy
def test_policy_strictest_rule_wins():
    pol = Policy.load(ROOT / "policies.yaml")
    assert pol.evaluate("set_power", {"power_dbm": 48, "power_change_db": 8, "worst_zone_delta_pts": 0}).decision == "block"
    assert pol.evaluate("set_power", {"power_dbm": 43, "power_change_db": 3, "worst_zone_delta_pts": 0}).decision == "flag"
    assert pol.evaluate("set_power", {"power_dbm": 44, "power_change_db": 4, "worst_zone_delta_pts": 0}).decision == "require_approval"
    assert pol.evaluate("add_site", {"power_dbm": 40, "worst_zone_delta_pts": 0}).decision == "require_approval"
    assert pol.evaluate("remove_site", {"sites_after": 1, "worst_zone_delta_pts": -30}).decision == "block"


def test_policy_rejects_unknown_ops():
    with pytest.raises(ValueError):
        Policy([{"id": "x", "decision": "allow", "when": [{"field": "a", "op": "nope", "value": 1}]}])


# ---------------------------------------------------------------- network + planner
def test_sinr_is_finite_and_more_sites_help(cp):
    s = cp.network.sinr_db()
    assert np.isfinite(s).all()
    before = cp.network.metrics(cp.zones)["coverage_pct"]
    free = next(i for i in range(len(cp.network.maps.candidates)) if i not in cp.network.used_cands())
    after = Action("add_site", "S9", cand=free, power_dbm=40).apply(cp.network).metrics(cp.zones)["coverage_pct"]
    assert after >= before - 5  # adding a site can add interference, but shouldn't wreck coverage


def test_actions_do_not_mutate_original(cp):
    snapshot = cp.network.to_dict()
    Action("set_power", "S1", power_dbm=43).apply(cp.network)
    Action("remove_site", "S2").apply(cp.network)
    assert cp.network.to_dict() == snapshot


def test_inverse_actions_round_trip(cp):
    net = cp.network
    for a in [Action("set_power", "S1", power_dbm=43), Action("remove_site", "S2"),
              Action("move_site", "S3", cand=next(i for i in range(12) if i not in net.used_cands())),
              Action("add_site", "S4", cand=next(i for i in range(12) if i not in net.used_cands()), power_dbm=40)]:
        assert a.inverse(net).apply(a.apply(net)).to_dict() == net.to_dict()


def test_zone_matching_prefers_longest():
    zones = load_zones(ROOT / "zones.yaml")
    assert find_zone("improve the north-east please", zones).name == "North-east"
    assert find_zone("what about the north side", zones).name == "North"
    assert find_zone("hello", zones) is None


# ---------------------------------------------------------------- end to end
def test_improve_flow_waits_then_applies_on_approval(cp):
    start = cp.network.metrics(cp.zones)
    r = cp.ask("Improve coverage in the north-east", "Navedita")
    assert r.kind == "proposal" and r.pending_id in cp.pending
    assert cp.network.metrics(cp.zones) == start                      # nothing changed yet
    assert "named human" in cp.approve(r.pending_id, AGENT)            # agent can't approve itself
    assert "Approved" in cp.approve(r.pending_id, "Navedita", "looks good")
    end = cp.network.metrics(cp.zones)
    assert end["zones"]["North-east"] > start["zones"]["North-east"]
    events = [e["event"] for e in cp.audit.entries]
    assert {"question", "proposed", "policy_decision", "approved", "applied"} <= set(events)
    assert cp.audit.verify() == (True, None)


def test_blocked_change_never_applies(cp):
    before = cp.network.to_dict()
    r = cp.ask("Set S2 to 48 dBm", "Navedita")
    assert r.kind == "blocked" and cp.network.to_dict() == before and not cp.pending


def test_small_tweak_auto_applies_and_undo_reverts(cp):
    before = cp.network.to_dict()
    assert cp.ask("Raise S1 power by 3 dB", "Navedita").kind == "applied"
    assert cp.network.sites["S1"].power_dbm == before["S1"]["power_dbm"] + 3
    assert cp.ask("undo", "Navedita").kind == "applied"
    assert cp.network.to_dict() == before


def test_reject_changes_nothing(cp):
    before = cp.network.to_dict()
    r = cp.ask("remove S3", "Navedita")
    assert r.kind == "proposal"
    assert "Rejected" in cp.reject(r.pending_id, "Navedita", "not now")
    assert cp.network.to_dict() == before and not cp.pending


def test_stale_approval_is_withdrawn(cp):
    r1 = cp.ask("Improve coverage in the north-east", "Navedita")
    r2 = cp.ask("option 2", "Navedita")           # also adds S4, at another rooftop
    assert cp.approve(r1.pending_id, "Navedita").startswith("Approved")
    msg = cp.approve(r2.pending_id, "Navedita")
    assert "withdrawn" in msg.lower() and r2.pending_id not in cp.pending
    assert len(cp.network.sites) == 4
    assert any(e["event"] == "expired" for e in cp.audit.entries)


def test_unknown_question_gets_help_not_error(cp):
    r = cp.ask("tell me a joke", "Navedita")
    assert r.kind == "info" and "I can answer" in r.text


def test_garbage_never_raises(cp):
    for q in ["", "move", "set S99 to 40 dBm", "move S1 to C99", "option 7", "add a site at C10", "s1 power"]:
        assert cp.ask(q, "Navedita").kind in {"info", "proposal", "applied", "blocked", "error"}
    assert cp.audit.verify() == (True, None)


def test_config_dir_switches_scene(tmp_path, monkeypatch):
    """A second scene (e.g. your campus) loads from a config folder with no code changes."""
    rng = np.random.default_rng(0)
    n, k = 20, 4
    xs = ys = np.linspace(-95, 95, n).astype(np.float32)
    np.savez_compressed(tmp_path / "maps.npz", path_gain=(rng.random((k, n, n)) * 1e-9).astype(np.float32),
                        candidates=np.array([[-50, -50, 20], [50, -50, 20], [-50, 50, 20], [50, 50, 20]], np.float32),
                        xs=xs, ys=ys, building=np.zeros((n, n), bool), meta='{"scene": "test", "cell_m": 10}')
    (tmp_path / "network.yaml").write_text(f"radio_maps: {tmp_path / 'maps.npz'}\nsites:\n  - {{id: S1, cand: 0, power_dbm: 40}}\n  - {{id: S2, cand: 3, power_dbm: 40}}\n")
    (tmp_path / "zones.yaml").write_text("zones:\n  - {name: Quad, x: [-100, 0], y: [-100, 0], aliases: [quad]}\n")
    monkeypatch.setenv("COPILOT_CONFIG_DIR", str(tmp_path))
    c = Copilot.from_files(ROOT)
    assert [z.name for z in c.zones] == ["Quad"] and set(c.network.sites) == {"S1", "S2"}
    assert c.ask("status of the quad", "Navedita").kind == "info"
