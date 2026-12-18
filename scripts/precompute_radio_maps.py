"""Ray-trace one coverage map per candidate cell site with NVIDIA Sionna RT.

Run this once (CPU is fine, a GPU is faster). The Streamlit app only reads the
output file, so it never needs Sionna installed.

    pip install -r requirements-sim.txt
    python scripts/precompute_radio_maps.py                         # built-in Munich scene
    python scripts/precompute_radio_maps.py --scene scenes/uc/uc.xml --out data/uc_radio_maps.npz

Path gain does not depend on transmit power, so one map per candidate is
enough: the app scales each map by the site's power and combines them.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="munich",
                   help="a Sionna built-in scene name (munich, etoile, florence) or a path to a Mitsuba XML file")
    p.add_argument("--out", default="data/radio_maps.npz")
    p.add_argument("--center", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"),
                   help="center of the study area, in scene meters")
    p.add_argument("--size", type=float, default=600.0, help="side of the square study area, in meters")
    p.add_argument("--cell", type=float, default=5.0, help="grid cell size, in meters")
    p.add_argument("--candidates", type=int, default=12, help="number of candidate rooftop sites")
    p.add_argument("--min-roof", type=float, default=12.0, help="lowest roof (m) that counts as a candidate site")
    p.add_argument("--mast", type=float, default=4.0, help="antenna height above the roof, in meters")
    p.add_argument("--freq", type=float, default=3.5e9, help="carrier frequency in Hz (3.5 GHz is a common 5G band)")
    p.add_argument("--samples", type=int, default=4_000_000, help="rays per transmitter")
    p.add_argument("--depth", type=int, default=5, help="maximum number of bounces per ray")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--network-out", help="also write a starting network.yaml (3 sites nearest the center) here")
    return p.parse_args()


def main():
    a = parse_args()
    import mitsuba as mi
    try:
        mi.set_variant("cuda_ad_mono_polarized")
    except Exception:
        mi.set_variant("llvm_ad_mono_polarized")
    import drjit as dr
    import sionna.rt as rt
    from sionna.rt import PlanarArray, RadioMapSolver, Transmitter, load_scene

    src = getattr(rt.scene, a.scene) if hasattr(rt.scene, a.scene) else a.scene
    scene = load_scene(src, merge_shapes=True)
    scene.frequency = a.freq
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = scene.tx_array

    n = int(round(a.size / a.cell))
    half = a.size / 2
    xs = a.center[0] - half + a.cell * (np.arange(n) + 0.5)
    ys = a.center[1] - half + a.cell * (np.arange(n) + 0.5)
    gx, gy = np.meshgrid(xs, ys)  # row = y, col = x

    # Height of whatever is under each cell: cast a ray straight down.
    top = float(scene.mi_scene.bbox().max.z) + 50
    o = mi.Point3f(gx.ravel().astype(np.float32), gy.ravel().astype(np.float32), np.full(gx.size, top, np.float32))
    si = scene.mi_scene.ray_intersect(mi.Ray3f(o, mi.Vector3f(0, 0, -1)))
    t = np.array(si.t)
    hit_z = np.where(np.isfinite(t), top - t, 0.0).reshape(n, n)
    building = hit_z > 2.0  # roof above 2 m means the cell is inside a building

    # Candidate sites: rooftops, spread out with farthest-point sampling.
    rng = np.random.default_rng(a.seed)
    margin = int(round(40 / a.cell))
    roof = (hit_z >= a.min_roof)
    roof[:margin, :] = roof[-margin:, :] = roof[:, :margin] = roof[:, -margin:] = False
    idx = np.argwhere(roof)
    if len(idx) < a.candidates:
        raise SystemExit(f"Only {len(idx)} rooftop cells above {a.min_roof} m; lower --min-roof.")
    chosen = [idx[rng.integers(len(idx))]]
    dist = np.full(len(idx), np.inf)
    for _ in range(a.candidates - 1):
        dist = np.minimum(dist, np.hypot(*(idx - chosen[-1]).T))
        chosen.append(idx[int(np.argmax(dist))])
    cands = np.array([[gx[r, c], gy[r, c], hit_z[r, c] + a.mast] for r, c in chosen], dtype=np.float32)

    for i, p in enumerate(cands):
        scene.add(Transmitter(f"cand{i}", position=[float(v) for v in p], power_dbm=0.0))

    t0 = time.time()
    rm = RadioMapSolver()(scene, cell_size=(a.cell, a.cell), samples_per_tx=a.samples, max_depth=a.depth,
                          center=[a.center[0], a.center[1], 1.5], orientation=[0, 0, 0], size=[a.size, a.size])
    pg = np.array(rm.path_gain.numpy(), dtype=np.float32)  # [K, rows(y), cols(x)]
    print(f"ray-traced {len(cands)} sites on a {n}x{n} grid in {time.time() - t0:.1f}s")

    meta = dict(scene=str(a.scene), frequency_hz=a.freq, cell_m=a.cell, size_m=a.size, center=a.center,
                samples_per_tx=a.samples, max_depth=a.depth, sionna_rt=getattr(rt, "__version__", "unknown"))
    np.savez_compressed(a.out, path_gain=pg, candidates=cands, xs=xs.astype(np.float32), ys=ys.astype(np.float32),
                        building=building, meta=json.dumps(meta))
    print(f"saved {a.out}  ({(pg > 0).mean():.0%} of cells reached by at least one site)")
    for i, p in enumerate(cands):
        print(f"  C{i}: x={p[0]:7.1f}  y={p[1]:7.1f}  antenna height={p[2]:5.1f} m")
    if a.network_out:
        from pathlib import Path
        start = [int(i) for i in np.argsort(np.hypot(cands[:, 0] - a.center[0], cands[:, 1] - a.center[1]))[:3]]
        lines = [f"radio_maps: {a.out}", "sites:"] + [
            f"  - {{id: S{k + 1}, cand: {c}, power_dbm: 40}}" for k, c in enumerate(start)]
        Path(a.network_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.network_out).write_text("\n".join(lines) + "\n")
        print(f"wrote a starting network ({', '.join(f'C{c}' for c in start)}) to {a.network_out}")


if __name__ == "__main__":
    main()
