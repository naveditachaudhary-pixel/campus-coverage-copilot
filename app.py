"""Campus Coverage Copilot: Streamlit app.

    pip install -r requirements.txt
    streamlit run app.py
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from copilot import AGENT, Copilot  # noqa: E402
from copilot.audit import AuditLog  # noqa: E402
from copilot.network import COVERED_SINR_DB, Network  # noqa: E402

ROOT = Path(__file__).resolve().parent
QUICK = ["Where is coverage weakest?", "Improve coverage in the north-east", "Raise S1 power by 3 dB",
         "Set S2 to 48 dBm", "Undo", "Status"]

st.set_page_config(page_title="Campus Coverage Copilot", page_icon="📡", layout="wide")


def new_session():
    st.session_state.cp = Copilot.from_files(ROOT)
    st.session_state.chat = [("assistant", "Hi. I plan changes to this radio network from ray-traced coverage maps. "
                                           "Ask where coverage is weak, or ask me to improve an area. "
                                           "I propose; policy and a human reviewer decide.")]
    st.session_state.start = st.session_state.cp.network.metrics(st.session_state.cp.zones)


if "cp" not in st.session_state:
    new_session()
cp: Copilot = st.session_state.cp


# ---------------------------------------------------------------- drawing
def draw(net: Network, title: str, highlight: int | None = None, moved_from: int | None = None):
    m = net.maps
    s = net.sinr_db()
    c = m.meta.get("cell_m", 5.0)
    ext = [m.xs[0] - c / 2, m.xs[-1] + c / 2, m.ys[0] - c / 2, m.ys[-1] + c / 2]
    fig, ax = plt.subplots(figsize=(6.2, 6.0), dpi=110)
    shown = np.ma.masked_where(m.building, s)
    im = ax.imshow(shown, origin="lower", extent=ext, cmap="viridis", vmin=-10, vmax=30)
    ax.imshow(np.ma.masked_where(~m.building, np.ones_like(s)), origin="lower", extent=ext, cmap="Greys",
              vmin=0, vmax=1.6, alpha=0.9)
    ax.contour(m.xs, m.ys, np.where(m.building, 99, s), levels=[COVERED_SINR_DB], colors="white", linewidths=0.6)
    for z in cp.zones:
        ax.add_patch(plt.Rectangle((z.x[0], z.y[0]), z.x[1] - z.x[0], z.y[1] - z.y[0], fill=False,
                                   ls="--", lw=0.8, ec="#ffffffaa"))
        ax.text(z.x[0] + 6, z.y[1] - 8, z.name, color="white", fontsize=7, va="top")
    used = {st_.cand: st_.id for st_ in net.sites.values()}
    for i, (x, y, _) in enumerate(m.candidates):
        if i in used:
            ax.plot(x, y, marker="^", ms=11, mfc="#ff5a36", mec="white", mew=1.2)
            ax.annotate(used[i], (x, y), xytext=(6, 6), textcoords="offset points", color="white",
                        fontsize=9, weight="bold")
        else:
            ax.plot(x, y, marker="o", ms=7, mfc="none", mec="#dddddd", mew=1)
            ax.annotate(f"C{i}", (x, y), xytext=(5, -10), textcoords="offset points", color="#dddddd", fontsize=7)
    if highlight is not None:
        hx, hy, _ = m.candidates[highlight]
        ax.plot(hx, hy, marker="*", ms=20, mfc="none", mec="#ffd400", mew=1.8)
        if moved_from is not None:
            fx, fy, _ = m.candidates[moved_from]
            ax.annotate("", (hx, hy), (fx, fy), arrowprops=dict(arrowstyle="->", color="#ffd400", lw=1.5))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("meters east")
    ax.set_ylabel("meters north")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("SINR (dB) · white line = 0 dB coverage edge", fontsize=8)
    fig.tight_layout()
    return fig


def handle(prompt: str):
    reply = cp.ask(prompt, st.session_state.get("reviewer", "Navedita") or "Navedita")
    st.session_state.chat += [("user", prompt), ("assistant", reply.text)]


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📡 Coverage Copilot")
    st.text_input("Your name (reviewer)", value="Navedita", key="reviewer",
                  help="Approvals are recorded under this name. The agent can't approve its own changes.")
    meta = cp.network.maps.meta
    st.caption(f"Scene: **{meta.get('scene')}** · {meta.get('frequency_hz', 0) / 1e9:.1f} GHz · "
               f"{meta.get('size_m', 0):.0f} m square · {meta.get('cell_m', 0):g} m cells · "
               f"ray-traced with NVIDIA Sionna RT {meta.get('sionna_rt', '')}")
    ok, bad = cp.audit.verify()
    st.markdown(f"Audit chain: {'✅ intact' if ok else f'❌ broken at entry {bad}'} · {len(cp.audit.entries)} entries")
    if st.button("Reset demo", width="stretch"):
        new_session()
        st.rerun()
    st.divider()
    st.caption("Triangles are live sites, circles are candidate rooftops. Gray is buildings. "
               "Coverage counts outdoor cells at 0 dB SINR or better.")

# ---------------------------------------------------------------- header
start = st.session_state.start
now = cp.network.metrics(cp.zones)
st.title("Campus Coverage Copilot")
st.caption("An AI copilot that plans radio network changes from ray-traced coverage maps. "
           "Every change passes a policy gate, risky ones wait for a human, and every step is hash-chained into an audit trail.")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Outdoor coverage", f"{now['coverage_pct']:.1f}%", f"{now['coverage_pct'] - start['coverage_pct']:+.1f} pts vs start")
k2.metric("Median SINR", f"{now['median_sinr_db']:.1f} dB", f"{now['median_sinr_db'] - start['median_sinr_db']:+.1f} dB")
k3.metric("Sites on air", now["sites"], f"{now['total_power_w']:g} W total", delta_color="off")
k4.metric("Waiting for approval", len(cp.pending))

tab_chat, tab_appr, tab_audit, tab_how = st.tabs(
    ["Copilot", f"Approvals ({len(cp.pending)})", "Audit trail", "How it works"])

# ---------------------------------------------------------------- copilot tab
with tab_chat:
    left, right = st.columns([1.05, 1])
    with left:
        st.pyplot(draw(cp.network, "Current network"), clear_figure=True)
        zdf = pd.DataFrame({"Area": list(now["zones"]), "Covered now (%)": list(now["zones"].values()),
                            "At start (%)": [start["zones"][z] for z in now["zones"]]})
        st.dataframe(zdf, hide_index=True, width="stretch")
    with right:
        box = st.container(height=520)
        for role, text in st.session_state.chat:
            box.chat_message(role).markdown(text)
        cols = st.columns(3)
        for i, q in enumerate(QUICK):
            if cols[i % 3].button(q, key=f"quick{i}", width="stretch"):
                handle(q)
                st.rerun()
        prompt = st.chat_input("Ask the copilot, e.g. 'add a site in the south-east'")
        if prompt:
            handle(prompt)
            st.rerun()

# ---------------------------------------------------------------- approvals tab
with tab_appr:
    if not cp.pending:
        st.info("Nothing is waiting. Ask the copilot to improve an area, add a site, or make a big power change.")
    for pid, item in list(cp.pending.items()):
        p = item.proposal
        with st.container(border=True):
            st.subheader(f"{pid} · {p.action.describe(cp.network)}")
            st.markdown("**Why it's waiting:** " + "; ".join(item.decision.reasons))
            st.caption(f"Requested by {item.requested_by} via the copilot: \u201c{item.question}\u201d")
            a, b = st.columns(2)
            with a:
                st.pyplot(draw(cp.network, "Now"), clear_figure=True)
            with b:
                try:
                    after = p.action.apply(cp.network)
                    st.pyplot(draw(after, "Predicted after approval", highlight=p.action.cand,
                                   moved_from=cp.network.sites[p.action.site_id].cand
                                   if p.action.kind == "move_site" and p.action.site_id in cp.network.sites else None),
                              clear_figure=True)
                except (KeyError, ValueError):
                    st.warning("This change no longer applies to the current network. Approving will withdraw it.")
            deltas = p.facts.get("zone_deltas", {})
            st.dataframe(pd.DataFrame({"Area": list(deltas), "Change (pts)": list(deltas.values())}),
                         hide_index=True, width="stretch")
            note = st.text_input("Note for the audit trail (optional)", key=f"note_{pid}")
            c1, c2, _ = st.columns([1, 1, 3])
            if c1.button("Approve", key=f"ok_{pid}", type="primary", width="stretch"):
                msg = cp.approve(pid, st.session_state.reviewer, note)
                st.session_state.chat.append(("assistant", msg))
                st.rerun()
            if c2.button("Reject", key=f"no_{pid}", width="stretch"):
                msg = cp.reject(pid, st.session_state.reviewer, note)
                st.session_state.chat.append(("assistant", msg))
                st.rerun()

# ---------------------------------------------------------------- audit tab
with tab_audit:
    ok, bad = cp.audit.verify()
    (st.success if ok else st.error)(
        "Hash chain intact: no entry has been changed or removed." if ok else f"Hash chain broken at entry {bad}.")
    rows = [{"#": e["seq"], "time (UTC)": e["ts"], "event": e["event"], "actor": e["actor"],
             "details": json.dumps(e["data"], default=str)[:160], "hash": e["hash"][:12]} for e in cp.audit.entries]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420)
    d1, d2 = st.columns(2)
    d1.download_button("Download audit log (JSONL)", cp.audit.to_jsonl(), "coverage_copilot_audit.jsonl",
                       "application/json", width="stretch")
    if d2.button("Tamper test: edit one past entry in a copy", width="stretch"):
        copy_log = AuditLog()
        copy_log.entries = copy.deepcopy(cp.audit.entries)
        target = copy_log.entries[len(copy_log.entries) // 2]
        target["actor"] = "someone-else"
        ok2, bad2 = copy_log.verify()
        st.warning(f"Changed the actor on entry {target['seq']} in a copy. Verification now fails at entry {bad2}. "
                   "The real log above is untouched.")

# ---------------------------------------------------------------- how it works
with tab_how:
    st.markdown(f"""
**1. Simulate once.** `scripts/precompute_radio_maps.py` loads a 3D city scene into NVIDIA Sionna RT, picks
{len(cp.network.maps.candidates)} rooftop candidate sites, and ray-traces a path-gain map from each one
(line of sight, reflections and transmission through walls). That file is all the app needs.

**2. Predict instantly.** For any set of sites and powers, the app combines those maps into SINR
(strongest site as signal, the rest as interference, plus thermal noise) in milliseconds.

**3. Plan.** The planner tries every single change it may make: add a site, move one, change power,
remove one. It scores each by coverage gained in the area you asked about, and penalizes changes that
hurt any other area.

**4. Gate.** `policies.yaml` decides what happens next: small power tweaks run on their own but are
flagged, new sites, moves, removals and big power changes wait for a human, and anything over the
licensed power is blocked. Approvals are re-checked against the network as it is at approval time.

**5. Record.** Every question, proposal, policy decision, approval and change is appended to a
SHA-256 hash-chained audit trail. Edit any past entry and verification fails from that point on.

The same pattern as [Cosignal](https://github.com/naveditachaudhary-pixel/cosignal), which puts human approval in
front of AI agents that move money, applied to an AI agent that changes a radio network.
""")
