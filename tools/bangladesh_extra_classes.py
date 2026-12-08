"""Add EuroSAT classes that ESA WorldCover cannot produce automatically, from well-known Bangladesh locations.

Each class has a few boxes around known places. Candidate 640 m cells (= one 64x64 tile) are drawn at random
inside the boxes and kept only if their WorldCover shares pass a class-specific rule (e.g. a lake tile must be
>= 95 % water). Tiles are then exported exactly like bangladesh_gee_export.py does.

These labels are CURATED (location + automatic rule), not manually verified: report them as such in the paper.

Run:  python bangladesh_extra_classes.py --project YOUR_GEE_PROJECT --out bangladesh_s2
"""
import argparse
import sys
from pathlib import Path

import ee
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bangladesh_gee_export import CRS, GSD, TILE_PX, fetch_all, s2_composite  # noqa: E402

# lon_min, lat_min, lon_max, lat_max (approximate; the WorldCover rule removes cells that do not fit)
BOXES = {
    "SeaLake": [
        (92.15, 22.50, 92.30, 22.70),   # Kaptai Lake, Rangamati
        (91.70, 21.15, 91.86, 21.40),   # Bay of Bengal, off Cox's Bazar
        (89.30, 21.70, 89.60, 21.80),   # Bay of Bengal, south of the Sundarbans
    ],
    "PermanentCrop": [
        (91.68, 24.25, 91.80, 24.36),   # Srimangal tea estates, Moulvibazar
        (91.84, 24.90, 91.92, 24.97),   # Malnicherra / Lakkatura tea estates, Sylhet
        (91.95, 24.55, 92.05, 24.65),   # Kulaura tea estates
    ],
    "Industrial": [
        (90.255, 23.930, 90.290, 23.960),  # Dhaka EPZ, Savar
        (90.510, 23.690, 90.545, 23.715),  # Adamjee EPZ, Narayanganj
        (91.775, 22.265, 91.825, 22.295),  # Chittagong EPZ and Karnaphuli EPZ
        (90.385, 23.880, 90.415, 23.905),  # Tongi industrial area
    ],
}
SHARES = {"tree": 10, "grass": 30, "crop": 40, "built": 50, "water": 80}
RULES = {
    "SeaLake": lambda s: s["water"] >= 0.95,
    "PermanentCrop": lambda s: s["tree"] + s["crop"] + s["grass"] >= 0.9 and s["built"] <= 0.03 and s["water"] <= 0.05,
    "Industrial": lambda s: s["built"] >= 0.6,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", default="bangladesh_s2")
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--start", default="2023-11-01")
    ap.add_argument("--end", default="2024-02-29")
    ap.add_argument("--max-cloud", type=float, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ee.Initialize(project=args.project)
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    wc = wc.where(wc.eq(95), 10)
    shares = ee.Image.cat([wc.eq(c).rename(k) for k, c in SHARES.items()])
    cell = TILE_PX * GSD

    def to_cell(f):
        c = f.geometry().transform(CRS, 1).coordinates()
        x0 = ee.Number(c.get(0)).divide(cell).floor().multiply(cell)
        y0 = ee.Number(c.get(1)).divide(cell).floor().multiply(cell)
        box = ee.Geometry.Rectangle([x0, y0, x0.add(cell), y0.add(cell)], CRS, False)
        ll = f.geometry().coordinates()
        return ee.Feature(box, {"x0": x0, "y0": y0, "lon": ll.get(0), "lat": ll.get(1)})

    cands = []
    for cls, boxes in BOXES.items():
        kept, seen = [], set()
        for b in boxes:
            area = ee.Geometry.Rectangle(list(b))
            pts = ee.FeatureCollection.randomPoints(area, args.per_class * 2, args.seed)
            fc = shares.reduceRegions(collection=pts.map(to_cell), reducer=ee.Reducer.mean(), scale=GSD,
                                      crs=CRS, tileScale=4)
            for f in fc.getInfo()["features"]:
                p = f["properties"]
                if (p["x0"], p["y0"]) in seen:
                    continue
                seen.add((p["x0"], p["y0"]))
                s = {k: p.get(k) or 0.0 for k in SHARES}
                if RULES[cls](s):
                    kept.append({"class": cls, "lon": p["lon"], "lat": p["lat"], "box": b, **s})
        kept = pd.DataFrame(kept).sample(frac=1, random_state=args.seed)
        # spread the tiles over the boxes instead of filling the quota from the first box
        kept = kept.groupby(kept["box"].astype(str), sort=False, group_keys=False).head(
            int(np.ceil(args.per_class / len(boxes)))).head(args.per_class)
        print(f"{cls}: {len(kept)} cells pass the rule", flush=True)
        cands.append(kept)
    cands = pd.concat(cands, ignore_index=True)

    region = ee.Geometry.MultiPolygon([ee.Geometry.Rectangle(list(b)).coordinates() for bs in BOXES.values() for b in bs])
    img = s2_composite(region, args.start, args.end, args.max_cloud)
    out = Path(args.out)
    jobs = [(out / c["class"] / f"BDX_{i:05d}.tif", c["lon"], c["lat"]) for i, c in cands.iterrows()]
    ok = fetch_all(jobs, img)
    rows = [{"id": p.stem, "class": c["class"], "lat": c["lat"], "lon": c["lon"],
             "source": "curated location + WorldCover rule",
             "worldcover_shares": {k: round(c[k], 3) for k in SHARES}, "verified": ""}
            for (p, _, _), good, (_, c) in zip(jobs, ok, cands.iterrows()) if good]
    pd.DataFrame(rows).to_csv(out / "metadata_extra.csv", index=False)
    print("done:", pd.DataFrame(rows)["class"].value_counts().to_dict())


if __name__ == "__main__":
    main()
