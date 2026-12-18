# Case study: an AI copilot that's allowed to touch the network

## The problem

Telecom operators want AI agents to help run their networks, but radio changes are high-stakes. A new site costs a lease and a budget; a power change can fix one street and hurt the next; a bad change affects every phone in range. The question isn't "can an AI suggest a change?" It's "how does an operator let it act without losing control?"

I set out to build the smallest thing that answers that end to end: a real physics simulation, an agent that proposes changes, a policy gate, a human approval step and an audit trail an auditor would accept.

## What I built

- **Simulation.** NVIDIA Sionna RT ray-traces a path-gain map from 12 candidate rooftops in a 600 m square of a 3D city: 20 million rays per site, up to 5 bounces (reflections and transmission through walls), about 50 seconds on a 2-core CPU. Path gain doesn't depend on transmit power, so one map per rooftop covers every power setting.
- **Prediction.** Combining saved maps into SINR takes milliseconds, so the planner scores all 40-plus single changes in about 0.05 seconds and the app runs with no GPU.
- **Agent.** Routes plain-language questions to a report or a ranked set of proposals. An optional Gemini layer rephrases unclear questions into known commands; it never chooses a change.
- **Gate and record.** YAML policy rules (the same model as my Cosignal project), approval by a named human, and a SHA-256 hash-chained audit log.
- **Portability.** A script turns OpenStreetMap buildings into a Sionna scene, and the app switches scenes through a config folder with no code changes.

## Results on the demo scene

Starting network: 3 sites, 58.4% of outdoor area covered, the north-east at 21%.

Asked to *improve coverage in the north-east*, the copilot proposed one new rooftop site, predicted the north-east to go from 21% to 89% and the whole network from 58.4% to 74.2%, and held it for approval because new sites need budget sign-off. After approval the measured result matched the prediction exactly, because both come from the same maps.

## Decisions and trade-offs

- **Precompute, don't simulate live.** Live ray tracing would be more flexible (antenna tilt, new candidate positions) but needs a GPU in production and makes every question slow. Precomputing kept the app instant and free to host. The cost is that the agent can only choose among surveyed rooftops, which is also how real site acquisition works.
- **The LLM rephrases; it doesn't decide.** Network changes come from a deterministic planner that can be tested. The model only helps with language, and if it fails the copilot still works.
- **Four outcomes, not two.** `flag` lets low-risk tweaks run without making a human click through every one, while still leaving a trail. Without that middle option, reviewers start rubber-stamping.
- **Re-check at approval time.** A proposal can go stale while it waits. Approving re-runs the prediction and the policy against the current network, and withdraws anything that no longer applies (for example, two pending proposals that both add site S4).

## What broke, and the fixes

- **The planner's first choice was a bad trade.** For the north-east it proposed moving an existing site, which helped the target but cut another area by 17 points. I added a collateral-damage penalty so the score accounts for every area, and a policy rule so any change that costs an area more than 2 points needs approval regardless.
- **"Cell-edge SINR" was meaningless.** With large uncovered areas, the 5th-percentile SINR sat at the floor value for every option, so it couldn't rank anything. I switched the tiebreaker to median SINR.
- **Scene loading failed on generated campuses.** Sionna rejected the scene because a material and a shape had the same name. I renamed the materials and added a test that builds a scene from sample footprints and ray-traces it.
- **Building mask alignment.** Before trusting the coverage numbers, I checked the ray-traced grid's cell centers against my building mask in every orientation and confirmed the axes matched.

## What I'd do next with an operator

1. Replace the OpenStreetMap heights with the operator's surveyed 3D model, and calibrate against drive-test measurements.
2. Add sector antennas and tilt as actions.
3. Run the same approve-and-record loop on NVIDIA Aerial Omniverse Digital Twin for system-level results with real traffic.
4. Send approvals to the operator's change-management tool instead of the app's own tab.
