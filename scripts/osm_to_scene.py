"""Build a Sionna RT scene for a real place (e.g. the UC campus) from OpenStreetMap buildings.

    pip install -r requirements-sim.txt
    python scripts/osm_to_scene.py --center 39.1329 -84.5150 --size 700 --out scenes/uc
    python scripts/precompute_radio_maps.py --scene scenes/uc/scene.xml --out data/uc_radio_maps.npz

Then point the app at it (see README, "Use your own campus").

Buildings are extruded from their OpenStreetMap footprints. Heights come from the
`height` tag, else `building:levels` x 3.2 m, else --default-height. Walls are
concrete, the ground is medium-dry ground. Good enough for planning a demo; a real
deployment would use surveyed 3D models.

Optionally pass --zones-latlon with named lat/lon boxes and the script writes a
matching zones.yaml in scene meters.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

OVERPASS = "https://overpass-api.de/api/interpreter"
M_PER_DEG_LAT = 110_540.0
M_PER_DEG_LON_EQ = 111_320.0

XML = """<scene version="2.1.0">
    <bsdf type="itu-radio-material" id="itu-concrete">
        <string name="type" value="concrete"/>
        <float name="thickness" value="0.2"/>
    </bsdf>
    <bsdf type="itu-radio-material" id="itu-ground">
        <string name="type" value="medium_dry_ground"/>
        <float name="thickness" value="1.0"/>
    </bsdf>
    <shape type="ply" id="mesh-buildings">
        <string name="filename" value="meshes/buildings.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="itu-concrete" name="bsdf"/>
    </shape>
    <shape type="ply" id="mesh-ground">
        <string name="filename" value="meshes/ground.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="itu-ground" name="bsdf"/>
    </shape>
</scene>
"""


class Projector:
    """Local flat projection around a center point: x = meters east, y = meters north."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self.kx = M_PER_DEG_LON_EQ * math.cos(math.radians(lat0))

    def __call__(self, lat: float, lon: float) -> tuple[float, float]:
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * M_PER_DEG_LAT

    def bbox(self, half_m: float) -> tuple[float, float, float, float]:
        dlat, dlon = half_m / M_PER_DEG_LAT, half_m / self.kx
        return self.lat0 - dlat, self.lon0 - dlon, self.lat0 + dlat, self.lon0 + dlon


def fetch_buildings(south: float, west: float, north: float, east: float) -> list[dict]:
    q = f"[out:json][timeout:120];way['building']({south},{west},{north},{east});out tags geom;"
    req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "campus-coverage-copilot"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["elements"]


def height_of(tags: dict, default: float) -> float:
    for key in ("height", "building:height"):
        try:
            return max(3.0, float(str(tags[key]).split()[0].replace("m", "")))
        except (KeyError, ValueError):
            pass
    try:
        return max(3.0, float(tags["building:levels"]) * 3.2)
    except (KeyError, ValueError):
        return default


def footprints(elements: list[dict], proj: Projector, default_h: float) -> list[tuple[list[tuple[float, float]], float]]:
    out = []
    for el in elements:
        geom = el.get("geometry")
        if not geom or len(geom) < 4:
            continue
        pts = [proj(g["lat"], g["lon"]) for g in geom]
        out.append((pts, height_of(el.get("tags", {}), default_h)))
    return out


def build_meshes(fps: list[tuple[list[tuple[float, float]], float]], half: float, out: Path) -> int:
    import trimesh
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    meshes = []
    for pts, h in fps:
        poly = make_valid(Polygon(pts))
        polys = [poly] if poly.geom_type == "Polygon" else [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"]
        for p in polys:
            if p.area < 4:
                continue
            try:
                meshes.append(trimesh.creation.extrude_polygon(p.simplify(0.2), h))
            except Exception:
                continue
    if not meshes:
        raise SystemExit("No buildings found in that area.")
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    trimesh.util.concatenate(meshes).export(out / "meshes" / "buildings.ply")
    g = half + 100
    ground = trimesh.Trimesh(vertices=[[-g, -g, 0], [g, -g, 0], [g, g, 0], [-g, g, 0]], faces=[[0, 1, 2], [0, 2, 3]])
    ground.export(out / "meshes" / "ground.ply")
    (out / "scene.xml").write_text(XML)
    return len(meshes)


def zones_from_latlon(path: Path, proj: Projector, out: Path) -> None:
    import yaml
    data = yaml.safe_load(path.read_text())
    zones = []
    for z in data["zones"]:
        x0, y0 = proj(z["south"], z["west"])
        x1, y1 = proj(z["north"], z["east"])
        zones.append({"name": z["name"], "x": [round(min(x0, x1), 1), round(max(x0, x1), 1)],
                      "y": [round(min(y0, y1), 1), round(max(y0, y1), 1)], "aliases": z.get("aliases", [])})
    (out / "zones.yaml").write_text(yaml.safe_dump({"zones": zones}, sort_keys=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--center", type=float, nargs=2, required=True, metavar=("LAT", "LON"))
    ap.add_argument("--size", type=float, default=700, help="side of the square area to fetch, in meters")
    ap.add_argument("--out", default="scenes/uc")
    ap.add_argument("--default-height", type=float, default=12.0)
    ap.add_argument("--zones-latlon", help="YAML of named boxes: name, south, west, north, east")
    ap.add_argument("--from-json", help="use a saved Overpass response instead of downloading")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proj = Projector(*a.center)
    if a.from_json:
        elements = json.loads(Path(a.from_json).read_text())["elements"]
    else:
        elements = fetch_buildings(*proj.bbox(a.size / 2))
        (out / "osm_buildings.json").write_text(json.dumps({"elements": elements}))
    n = build_meshes(footprints(elements, proj, a.default_height), a.size / 2, out)
    (out / "origin.json").write_text(json.dumps({"lat": a.center[0], "lon": a.center[1], "size_m": a.size}))
    if a.zones_latlon:
        zones_from_latlon(Path(a.zones_latlon), proj, out)
    print(f"wrote {out / 'scene.xml'} with {n} buildings")
    print(f"next: python scripts/precompute_radio_maps.py --scene {out / 'scene.xml'} --size {int(a.size - 100)} "
          f"--out data/{out.name}_radio_maps.npz")


if __name__ == "__main__":
    main()
