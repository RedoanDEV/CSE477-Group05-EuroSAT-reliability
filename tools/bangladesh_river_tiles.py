"""Replace WorldCover 'River' tiles with tiles that look like EuroSAT's River class.

EuroSAT River tiles show a channel running through land (water is usually well under half the tile). The
majority-class rule of bangladesh_gee_export.py instead picks cells that are ~98 % water on the km-wide
Padma / Jamuna / Meghna, which look like EuroSAT SeaLake. This script samples water points across Bangladesh
and keeps cells whose water share is 15-60 %, with the rest mostly land and little built-up area.

Run:  python bangladesh_river_tiles.py --project YOUR_GEE_PROJECT --out bangladesh_s2 --n 150
"""
import argparse
import shutil
import sys
from pathlib import Path

import ee
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bangladesh_gee_export import CRS, GSD, TILE_PX, fetch_all, s2_composite  # noqa: E402

SHARES = {"tree": 10, "grass": 30, "crop": 40, "built": 50, "water": 80}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", default="bangladesh_s2")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--min-water", type=float, default=0.15)
    ap.add_argument("--max-water", type=float, default=0.60)
    ap.add_argument("--start", default="2023-11-01")
    ap.add_argument("--end", default="2024-02-29")
    ap.add_argument("--max-cloud", type=float, default=20)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    ee.Initialize(project=args.project)
    bd = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", "Bangladesh")).geometry()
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

    out = Path(args.out)
    cand_file = out / f"river_candidates_seed{args.seed}_n{args.n}.csv"
    if cand_file.exists():
        cells = pd.read_csv(cand_file)
    else:
        pts = wc.stratifiedSample(numPoints=0, classBand="Map", region=bd, scale=200, seed=args.seed,
                                  classValues=[80], classPoints=[args.n * 6], geometries=True, tileScale=16)
        pts = [f["geometry"]["coordinates"] for f in pts.getInfo()["features"]]
        print(f"{len(pts)} water sample points", flush=True)
        rows, seen = [], set()
        for i in range(0, len(pts), 100):
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(ll)) for ll in pts[i:i + 100]])
            fc = shares.reduceRegions(collection=fc.map(to_cell), reducer=ee.Reducer.mean(), scale=GSD,
                                      crs=CRS, tileScale=4)
            for f in fc.getInfo()["features"]:
                p = f["properties"]
                if (p["x0"], p["y0"]) in seen:
                    continue
                seen.add((p["x0"], p["y0"]))
                s = {k: p.get(k) or 0.0 for k in SHARES}
                if args.min_water <= s["water"] <= args.max_water and s["built"] <= 0.15 \
                        and s["water"] + s["crop"] + s["tree"] + s["grass"] >= 0.9:
                    rows.append({"lon": p["lon"], "lat": p["lat"], **s})
        cells = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).head(args.n).reset_index(drop=True)
        cells.to_csv(cand_file, index=False)
    print(f"{len(cells)} river-channel cells", flush=True)

    # move the old majority-water River tiles aside (kept, not deleted, in case they are wanted later)
    old = out / "River"
    if old.exists() and any(old.glob("BD_*.tif")):
        aside = out.parent / (out.name + "_excluded") / "River_mostly_water"
        aside.mkdir(parents=True, exist_ok=True)
        for f in old.glob("BD_*.tif"):
            shutil.move(str(f), aside / f.name)
        print(f"moved old River tiles to {aside}", flush=True)

    img = s2_composite(bd, args.start, args.end, args.max_cloud)
    jobs = [(old / f"BDR_{i:05d}.tif", c["lon"], c["lat"]) for i, c in cells.iterrows()]
    ok = fetch_all(jobs, img)
    meta = [{"id": p.stem, "class": "River", "lat": c["lat"], "lon": c["lon"],
             "source": "WorldCover water share 15-60 % (river channel through land)",
             "worldcover_shares": {k: round(c[k], 3) for k in SHARES}, "verified": ""}
            for (p, _, _), good, (_, c) in zip(jobs, ok, cells.iterrows()) if good]
    pd.DataFrame(meta).to_csv(out / "metadata_river.csv", index=False)
    print("done:", len(meta), "River tiles")


if __name__ == "__main__":
    main()
