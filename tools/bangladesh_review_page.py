"""Build a one-file HTML page for checking a random sample of the Bangladesh tiles by eye.

Each tile is shown as a true-colour image (B04, B03, B02) with its label. The reviewer marks it
correct / wrong / unsure and clicks "Download results", which saves review_results.csv.

Run:  python bangladesh_review_page.py --data bangladesh_s2 --frac 0.10 --out bangladesh_review.html
"""
import argparse
import base64
import io
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

logging.disable(logging.CRITICAL)   # tifffile warns about the GDAL_NODATA tag of every GEE tile

BAND_IDX = {"B04": 3, "B03": 2, "B02": 1}   # EuroSAT file order B01..B12, B8A


def rgb(path):
    return tifffile.imread(path).astype(np.float32)[..., [BAND_IDX["B04"], BAND_IDX["B03"], BAND_IDX["B02"]]]


def rgb_png(path, lo, hi, size=192):
    """True colour with ONE stretch for all tiles (per colour, from the whole set), so tiles look comparable
    and dark water is not blown up into noise."""
    a = np.clip((rgb(path) - lo) / np.maximum(hi - lo, 1), 0, 1) ** 0.8
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bangladesh_s2")
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--min-per-class", type=int, default=8)
    ap.add_argument("--out", default="bangladesh_review.html")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", nargs="*", help="only sample these classes (stretch still uses all tiles)")
    ap.add_argument("--exclude", nargs="*", default=[], help="review_results CSVs whose tiles are skipped")
    args = ap.parse_args()

    root = Path(args.data)
    tiles = pd.DataFrame([{"id": p.stem, "class": p.parent.name, "path": p} for p in sorted(root.glob("*/*.tif"))])
    done = set()
    for f in args.exclude:
        done |= set(pd.read_csv(f)["id"])
    tiles_all = tiles
    tiles = tiles[~tiles["id"].isin(done)]
    rng = np.random.default_rng(args.seed)
    pick = []
    for cls, g in tiles.groupby("class"):
        if args.classes and cls not in args.classes:
            continue
        n = min(len(g), max(args.min_per_class, int(round(args.frac * len(g)))))
        pick.append(g.iloc[rng.permutation(len(g))[:n]])
    sample = pd.concat(pick).sample(frac=1, random_state=args.seed)   # shuffle so classes are mixed

    meta = {}
    for f in ("metadata.csv", "metadata_extra.csv", "metadata_river.csv"):
        if (root / f).exists():
            m = pd.read_csv(root / f)
            meta.update({r["id"]: (r["lat"], r["lon"]) for _, r in m.iterrows()})

    px = np.concatenate([rgb(p).reshape(-1, 3)[::7] for p in tiles_all["path"]])
    px = px[px.min(1) > 0]
    lo, hi = np.percentile(px, 1, axis=0), np.percentile(px, 99, axis=0)

    items = []
    for _, r in sample.iterrows():
        lat, lon = meta.get(r["id"], (None, None))
        items.append({"id": r["id"], "label": r["class"], "img": rgb_png(r["path"], lo, hi),
                      "map": f"https://www.google.com/maps/@{lat},{lon},16z/data=!3m1!1e3" if lat else ""})

    html = TEMPLATE.replace("__ITEMS__", json.dumps(items)).replace("__N__", str(len(items))) \
                   .replace("__TOTAL__", str(len(tiles_all)))
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"{len(items)} of {len(tiles)} tiles in {args.out}:", sample["class"].value_counts().to_dict())


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Bangladesh tile check</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#f5f5f4;color:#1c1917}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d6d3d1;padding:12px 20px;display:flex;gap:16px;align-items:center;z-index:2}
 header h1{font-size:17px;margin:0}
 #prog{font-variant-numeric:tabular-nums;color:#57534e}
 button{font:inherit;cursor:pointer;border:1px solid #a8a29e;background:#fff;border-radius:6px;padding:6px 12px}
 #dl{margin-left:auto;background:#1c1917;color:#fff;border-color:#1c1917}
 .help{padding:12px 20px;max-width:900px;line-height:1.5;color:#44403c}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px;padding:0 20px 40px}
 .card{background:#fff;border:2px solid #e7e5e4;border-radius:8px;padding:10px}
 .card.ok{border-color:#16a34a}.card.bad{border-color:#dc2626}.card.unsure{border-color:#ca8a04}
 .card img{width:100%;image-rendering:pixelated;border-radius:4px;display:block}
 .lab{font-weight:600;margin:8px 0 6px}
 .row{display:flex;gap:6px}.row button{flex:1;padding:5px 0}
 .card.ok .b-ok{background:#16a34a;color:#fff}.card.bad .b-bad{background:#dc2626;color:#fff}
 .card.unsure .b-unsure{background:#ca8a04;color:#fff}
 select{width:100%;margin-top:6px;font:inherit;display:none}.card.bad select{display:block}
 .meta{font-size:12px;color:#78716c;margin-top:6px;display:flex;justify-content:space-between}
</style></head><body>
<header><h1>Bangladesh tile check</h1><span id="prog"></span><button id="dl">Download results</button></header>
<div class="help">__N__ randomly chosen tiles out of __TOTAL__. For each tile, is the label right?
Each tile is 640 m &times; 640 m, true colour. <b>Correct</b> if the label describes most of the tile,
<b>Wrong</b> if not (then pick the right class if you can), <b>Unsure</b> if you cannot tell. "map" opens the place in
Google Maps satellite view. When done, click <b>Download results</b> and send me the file.</div>
<div class="grid" id="g"></div>
<script>
const ITEMS=__ITEMS__;
const CLASSES=["AnnualCrop","Forest","HerbaceousVegetation","Highway","Industrial","Pasture","PermanentCrop","Residential","River","SeaLake","Other / mixed"];
const res={};
const g=document.getElementById('g'),prog=document.getElementById('prog');
function upd(){prog.textContent=Object.keys(res).length+' / '+ITEMS.length+' checked';}
ITEMS.forEach(it=>{
  const c=document.createElement('div');c.className='card';
  c.innerHTML=`<img src="data:image/png;base64,${it.img}" alt="tile ${it.id}"><div class="lab">${it.label}</div>
  <div class="row"><button class="b-ok">Correct</button><button class="b-bad">Wrong</button><button class="b-unsure">Unsure</button></div>
  <select><option value="">correct class?</option>${CLASSES.filter(x=>x!==it.label).map(x=>`<option>${x}</option>`).join('')}</select>
  <div class="meta"><span>${it.id}</span>${it.map?`<a href="${it.map}" target="_blank" rel="noopener">map</a>`:''}</div>`;
  const set=v=>{c.className='card '+v;res[it.id]={verdict:v,correct_class:c.querySelector('select').value};upd();};
  c.querySelector('.b-ok').onclick=()=>set('ok');c.querySelector('.b-bad').onclick=()=>set('bad');
  c.querySelector('.b-unsure').onclick=()=>set('unsure');
  c.querySelector('select').onchange=()=>{if(res[it.id])res[it.id].correct_class=c.querySelector('select').value;};
  g.appendChild(c);
});
upd();
document.getElementById('dl').onclick=()=>{
  const rows=[['id','label','verdict','correct_class']].concat(ITEMS.map(it=>[it.id,it.label,(res[it.id]||{}).verdict||'',(res[it.id]||{}).correct_class||'']));
  const blob=new Blob([rows.map(r=>r.join(',')).join('\n')],{type:'text/csv'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='review_results.csv';a.click();
};
</script></body></html>"""

if __name__ == "__main__":
    main()
