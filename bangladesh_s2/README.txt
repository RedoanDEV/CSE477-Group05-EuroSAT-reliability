Bangladesh Sentinel-2 test set (EuroSAT-compatible), 695 tiles, 7 classes.
Each tile: 64x64 px, 13 bands, uint16, Sentinel-2 L1C TOA (COPERNICUS/S2_HARMONIZED), EuroSAT file band order
B01..B12 then B8A, 10 m pixels, UTM 46N. Cloud-masked median, dry season 2023-11-01 to 2024-02-29.
Labels: AnnualCrop, Forest, Residential from ESA WorldCover v200 majority class (>=70% of tile; mangrove counted
as Forest). PermanentCrop (tea estates), SeaLake, Industrial (EPZs) from curated locations plus a WorldCover rule.
River: tiles 15-60% water with land around it; every River tile was checked by eye and only 'correct' ones kept.
Other classes: a random ~10% sample (62 tiles) was checked by eye: 53 correct, 1 wrong (removed), 7 unsure,
1 skipped, i.e. 1 of 54 judged tiles wrong.
Masked pixels (<=1% of a tile) were filled with the median of valid neighbours (column pixels_filled).
metadata_all.csv: id, class, file, lat, lon, source, WorldCover purity/shares, human_check, pixels_filled.
