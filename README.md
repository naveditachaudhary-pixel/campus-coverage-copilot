# Campus Coverage Copilot

**An AI copilot for radio network planning. It finds coverage gaps in a ray-traced 3D city, proposes fixes, and won't change the network until policy, and where needed a human, signs off. Every step is recorded in a tamper-evident audit trail.**

[![tests](https://github.com/naveditachaudhary-pixel/campus-coverage-copilot/actions/workflows/tests.yml/badge.svg)](https://github.com/naveditachaudhary-pixel/campus-coverage-copilot/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)

**[▶ Try the live demo](https://campus-coverage-copilot.streamlit.app)** · no sign-up

![Copilot proposing a new site for the north-east](docs/copilot.png)

## What it does

Ask it in plain language:

| You ask | It does |
|---|---|
| *Where is coverage weakest?* | Ranks areas by the share of outdoor ground with usable signal |
| *Improve coverage in the north-east* | Tries every single change it may make, predicts each from the ray-traced maps, and proposes the best one with the alternatives |
| *Raise S1 power by 3 dB* | A small tweak: policy lets it run on its own, flagged for the RF team |
| *Set S2 to 48 dBm* | Over the licensed power: blocked, nothing changes |
| *Add a site* / *Move S2* / *Remove S3* | Waits in the Approvals tab with a before/after map until a named person approves or rejects it |
| *Undo* | Proposes the exact inverse of the last change, through the same gate |

![Approval with predicted before/after coverage](docs/approval.png)

## Why it's built this way

Operators want AI in network operations, but a change to a live radio network affects thousands of users. So the agent here can only *propose*:

1. **Simulate once, predict instantly.** `scripts/precompute_radio_maps.py` uses [NVIDIA Sionna RT](https://github.com/NVlabs/sionna-rt) to ray-trace a path-gain map from every candidate rooftop (line of sight, reflections and transmission through walls). The app combines those maps into SINR for any set of sites and powers in milliseconds, so it runs on a laptop or Streamlit Community Cloud with no GPU.
2. **Plan.** The planner scores every add, move, power change and removal by coverage gained where you asked, and penalizes changes that hurt any other area.
3. **Gate.** [`policies.yaml`](policies.yaml) decides what happens: `allow`, `flag` (run and log), `require_approval`, or `block`. The strictest matching rule wins. Approvals are re-checked against the network as it is when someone clicks Approve, so a stale proposal can't slip through.
4. **Record.** Every question, proposal, policy decision, approval and change goes into a SHA-256 hash-chained log. Edit or delete any past entry and verification fails from that point. The Audit trail tab has a tamper test you can try.

This is the same approval pattern as [Cosignal](https://github.com/naveditachaudhary-pixel/cosignal), which puts human approval in front of AI agents that move money, here applied to an agent that changes a radio network.

## Run it

```bash
git clone https://github.com/naveditachaudhary-pixel/campus-coverage-copilot.git
cd campus-coverage-copilot
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt && pytest -q` (17 tests, including a full approve cycle driven through the Streamlit UI).

**Optional: plain-language questions with Gemini.** Set `GEMINI_API_KEY` and `pip install google-genai`. When a question doesn't match a known command, Gemini rephrases it into one. The model never picks or applies a change, and if the call fails the copilot falls back to its built-in commands.

## Use your own campus

The demo uses Sionna's built-in Munich scene. To run it on a real place, for example the University of Cincinnati campus:

```bash
pip install -r requirements-sim.txt

# 1. Buildings from OpenStreetMap -> a Sionna scene (needs internet)
python scripts/osm_to_scene.py --center 39.1329 -84.5150 --size 700 --out scenes/uc \
    --zones-latlon my_zones.yaml        # optional: named lat/lon boxes, see the script's docstring

# 2. Ray-trace candidate rooftops (CPU works; about a minute)
python scripts/precompute_radio_maps.py --scene scenes/uc/scene.xml --size 600 \
    --out data/uc_radio_maps.npz --network-out scenes/uc/network.yaml

# 3. Point the app at it
COPILOT_CONFIG_DIR=scenes/uc streamlit run app.py
```

Files in `COPILOT_CONFIG_DIR` (`network.yaml`, `zones.yaml`, `policies.yaml`) override the defaults. Building heights come from OpenStreetMap tags, or a default where they're missing, so treat the result as a planning sketch, not a survey.

## Model and limits

- 3.5 GHz, 20 MHz bandwidth, 7 dB noise figure, isotropic antennas, 5 m grid over a 600 m square, receivers at 1.5 m.
- "Covered" means outdoor SINR at or above 0 dB. Cells inside buildings are excluded from the coverage figures.
- One change at a time; the planner doesn't search multi-step plans.
- Next step: run the same loop on NVIDIA Aerial Omniverse Digital Twin for system-level simulation with real traffic.

## Layout

```
app.py                      Streamlit UI
copilot/network.py          SINR and coverage from precomputed maps
copilot/planner.py          candidate changes, prediction, ranking, undo
copilot/policy.py           YAML policy engine (allow / flag / require_approval / block)
copilot/audit.py            hash-chained audit log
copilot/agent.py            question routing, approval gate, optional Gemini rephrasing
scripts/precompute_radio_maps.py   Sionna RT ray tracing
scripts/osm_to_scene.py     OpenStreetMap buildings -> Sionna scene
CASE_STUDY.md               what I built, the decisions, and what broke
```

Built by [Navedita Chaudhary](https://naveditachaudhary-pixel.github.io/) as a member of the NVIDIA 6G Developer Program.
