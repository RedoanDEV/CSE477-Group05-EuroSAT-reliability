"""Export a EuroSAT-compatible Sentinel-2 test set for Bangladesh from Google Earth Engine.

UNTESTED HELPER: it needs your own Earth Engine account; check the first few tiles by eye.

Output (what the pipeline's section 21 expects):
    OUT_DIR/<EuroSATClass>/BD_<id>.tif   64 x 64 x 13 uint16, bands in the EuroSAT file order
                                         B01..B12 then B8A, Sentinel-2 L1C TOA DN (reflectance x 10000)
    OUT_DIR/metadata.csv                 id, class, lat, lon, worldcover purity, verified (empty)

Labels are WEAK (ESA WorldCover majority class in the 640 m tile). They must be checked by hand:
delete wrong tiles, or move them to the right folder, and fill the `verified` column. Report the
number of tiles per class and the agreement between two annotators (Cohen's kappa) in the paper.

Setup:  pip install earthengine-api requests tifffile numpy pandas
        earthengine authenticate
Run:    python bangladesh_gee_export.py --project YOUR_GEE_PROJECT --out bangladesh_s2 --per-class 150
"""
import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import requests
import tifffile

EUROSAT_BAND_ORDER = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "B11", "B12", "B8A"]

# ESA WorldCover v200 class -> EuroSAT class. Classes that WorldCover cannot separate
# (Highway, Industrial, Pasture, PermanentCrop, SeaLake) are NOT produced automatically: add them by
# hand (e.g. tea estates in Sylhet -> PermanentCrop, the Bay of Bengal / Kaptai Lake -> SeaLake).
WORLDCOVER_TO_EUROSAT = {
    10: "Forest",                # tree cover (includes Sundarbans mangrove forest if 95 is mapped here)
    30: "HerbaceousVegetation",  # grassland
    40: "AnnualCrop",            # cropland (mostly paddy)
    50: "Residential",           # built-up (review: some is industrial)
    80: "River",                 # permanent water (review: lakes/sea -> SeaLake)
}
TILE_PX, GSD = 64, 10
CRS = "EPSG:32646"               # UTM 46N covers almost all of Bangladesh


def s2_composite(region, start, end, max_cloud):
    """Dry-season, cloud-masked median of Sentinel-2 L1C (harmonised = same DN scale as 2017 EuroSAT)."""
    s2 = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(region).filterDate(start, end)
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud)))
    prob = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY").filterBounds(region).filterDate(start, end)
    joined = ee.Join.saveFirst("cloud").apply(s2, prob, ee.Filter.equals(leftField="system:index",
                                                                         rightField="system:index"))

    def mask(img):
        img = ee.Image(img)
        clear = ee.Image(img.get("cloud")).select("probability").lt(40)
        return img.updateMask(clear)

    return ee.ImageCollection(joined).map(mask).median().select(EUROSAT_BAND_ORDER)


def candidate_cells(region, per_class, min_purity, seed):
    """Candidate 640 m cells (one cell = one 64x64 tile) with their majority WorldCover class and its share.

    Points are drawn per class from WorldCover at 10 m, snapped to the 640 m UTM grid, and each cell's class
    shares are measured over its 64x64 pixels. Only cells whose majority class reaches `min_purity` are kept.
    (Computing purity for the whole country at once exceeds Earth Engine's reprojection limit.)"""
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    wc = wc.where(wc.eq(95), 10)    # mangroves -> tree cover (Forest); remove this line to drop them
    codes = list(WORLDCOVER_TO_EUROSAT)
    cell = TILE_PX * GSD
    def to_cell(f):
        c = f.geometry().transform(CRS, 1).coordinates()
        x0 = ee.Number(c.get(0)).divide(cell).floor().multiply(cell)
        y0 = ee.Number(c.get(1)).divide(cell).floor().multiply(cell)
        box = ee.Geometry.Rectangle([x0, y0, x0.add(cell), y0.add(cell)], CRS, False)
        ll = f.geometry().coordinates()
        return ee.Feature(box, {"x0": x0, "y0": y0, "lon": ll.get(0), "lat": ll.get(1)})

    shares = ee.Image.cat([wc.eq(c).rename(f"c{c}") for c in codes])
    rows = []
    # One request per class and per batch of 100 cells: a single big request exceeds the 5-min interactive limit.
    for code in codes:
        pts = wc.stratifiedSample(numPoints=0, classBand="Map", region=region, scale=200, seed=seed,
                                  classValues=[code], classPoints=[per_class * 3],
                                  geometries=True, tileScale=16)
        pts = [f["geometry"]["coordinates"] for f in pts.getInfo()["features"]]
        print(f"  {WORLDCOVER_TO_EUROSAT[code]}: {len(pts)} sample points", flush=True)
        for i in range(0, len(pts), 100):
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(ll)) for ll in pts[i:i + 100]])
            fc = shares.reduceRegions(collection=fc.map(to_cell), reducer=ee.Reducer.mean(), scale=GSD,
                                      crs=CRS, tileScale=4)
            rows += [f["properties"] for f in fc.getInfo()["features"]]
    out, seen = [], set()
    for r in rows:
        key = (r["x0"], r["y0"])
        if key in seen:
            continue
        seen.add(key)
        fr = [r.get(f"c{c}") or 0.0 for c in codes]
        k = int(np.argmax(fr))
        if fr[k] >= min_purity:
            out.append({"lon": r["lon"], "lat": r["lat"], "code": codes[k], "purity": fr[k]})
    df = pd.DataFrame(out).sample(frac=1, random_state=seed)
    return df.groupby("code", sort=False).head(per_class).reset_index(drop=True)


def download_tile(image, lon, lat):
    """64x64 tile centred on the cell containing (lon, lat), snapped to the 640 m grid."""
    pt = ee.Geometry.Point([lon, lat]).transform(CRS, 1)
    x, y = pt.coordinates().getInfo()
    x0 = np.floor(x / (TILE_PX * GSD)) * TILE_PX * GSD
    y0 = np.floor(y / (TILE_PX * GSD)) * TILE_PX * GSD
    box = ee.Geometry.Rectangle([x0, y0, x0 + TILE_PX * GSD, y0 + TILE_PX * GSD], CRS, False)
    url = image.toUint16().getDownloadURL({"region": box, "crs": CRS, "scale": GSD,
                                            "format": "GEO_TIFF", "bands": EUROSAT_BAND_ORDER})
    a = tifffile.imread(io.BytesIO(requests.get(url, timeout=120).content))
    if a.ndim == 3 and a.shape[0] == 13:
        a = np.moveaxis(a, 0, -1)
    return a[:TILE_PX, :TILE_PX, :]           # (64, 64, 13), same layout as the EuroSAT files


def fetch_tile(path, image, lon, lat):
    """Download one tile to `path` (skipped if it exists). Returns True if the file is there afterwards."""
    if path.exists():
        return True
    for attempt in range(3):
        try:
            a = download_tile(image, lon, lat)
            break
        except Exception as e:  # noqa: BLE001 - network / quota errors: retry
            print(f"  retry {path.stem}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        return False
    if a.shape != (TILE_PX, TILE_PX, 13) or (a == 0).mean() > 0.01:
        print(f"  skip {path.stem}: shape {a.shape} or masked pixels (clouds / edge)", flush=True)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, a.astype(np.uint16))
    return True


def fetch_all(jobs, image, workers=8):
    """jobs: list of (path, lon, lat). Downloads in parallel; returns the list of booleans in job order."""
    done = [False] * len(jobs)
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_tile, p, image, lon, lat): k for k, (p, lon, lat) in enumerate(jobs)}
        for n, f in enumerate(as_completed(futs), 1):
            done[futs[f]] = f.result()
            if n % 50 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} tiles", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", default="bangladesh_s2")
    ap.add_argument("--per-class", type=int, default=150, help="tiles per class BEFORE manual checking")
    ap.add_argument("--min-purity", type=float, default=0.7)
    ap.add_argument("--start", default="2023-11-01")
    ap.add_argument("--end", default="2024-02-29")
    ap.add_argument("--max-cloud", type=float, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ee.Initialize(project=args.project)
    bd = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", "Bangladesh")).geometry()
    img = s2_composite(bd, args.start, args.end, args.max_cloud)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cand_file = out / f"candidates_seed{args.seed}_n{args.per_class}.csv"   # sampling takes ~15 min: cache it
    if cand_file.exists():
        cells = pd.read_csv(cand_file)
    else:
        cells = candidate_cells(bd, args.per_class, args.min_purity, args.seed)
        cells.to_csv(cand_file, index=False)
    print(f"{len(cells)} candidate cells:",
          {WORLDCOVER_TO_EUROSAT[k]: v for k, v in cells["code"].value_counts().items()})

    jobs = [(out / WORLDCOVER_TO_EUROSAT[c["code"]] / f"BD_{i:05d}.tif", c["lon"], c["lat"])
            for i, c in cells.iterrows()]
    ok = fetch_all(jobs, img)
    rows = [{"id": p.stem, "class": p.parent.name, "lat": lat, "lon": lon,
             "worldcover_purity": round(c["purity"], 3), "verified": ""}
            for (p, lon, lat), good, (_, c) in zip(jobs, ok, cells.iterrows()) if good]
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print("done:", pd.DataFrame(rows)["class"].value_counts().to_dict())
    print("NEXT: check every tile by eye; fix or delete wrong ones; add PermanentCrop/SeaLake/Highway/"
          "Industrial tiles by hand if you want those classes.")


if __name__ == "__main__":
    main()
