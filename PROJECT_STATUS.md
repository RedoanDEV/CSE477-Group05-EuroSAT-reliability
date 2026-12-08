# Group 05: EuroSAT paper project status
*Last updated: 2026-12-03*

## 1. What existed before (Task 1–3 work)
- **EDA notebook.** It inspected the 27,000 EuroSAT-MS tiles (64×64, 13 bands, 10 classes).
- **Task 2 and Task 3 notebooks.** They train a CNN + GCN + multi-head self-attention model:
  - v1 has 326k parameters;
  - v2 has 898k parameters and uses a ResNet18 stem;
  - baselines are SimpleCNN, ResNet18, MobileNetV2 and EfficientNet-B0;
  - extras are an ablation, Grad-CAM and LIME.
- Four PDF reports.
- **Problems found in that work:**
  - The test set was used to guide the V2 design and the ablation conclusions.
  - Early-stopping "validation" images overlapped with training images.
  - Each result came from a single seed.
  - Baselines were trained with different recipes.
  - Bands B09–B12 were probably mislabelled.
  - There was no cost evidence (FLOPs or latency).

## 2. What we decided to do
- Earlier fixes:
  - change the input size from 64×64 to 224×224, as the professor asked;
  - fix the EDA issues;
  - rebuild the training protocol so it holds up to review.
- **New research direction.** Accuracy on EuroSAT is saturated at about 99%, so the paper studies **reliability of lightweight models**:
  - **RQ0:** accuracy versus cost under a leakage-free, multi-seed protocol.
  - **RQ1:** unseen locations, using spatial splits and So2Sat's unseen test cities.
  - **RQ2:** missing bands and other sensors (Landsat-8-like, RGB+NIR, RGB, random band loss).
  - **RQ3:** calibration and selective prediction.
  - **RQ4:** zero-shot transfer to Bangladesh, and int8 deployment.
- **Method: v2-SA.** This is v2 plus three additions:
  - sensor-mixture band dropout during training;
  - inverse-dropout rescaling of the input;
  - FiLM conditioning on the band-availability mask.
- **Second dataset:** So2Sat LCZ42.
- **New dataset:** a Bangladesh test set. The group is building it.

## 3. What has been done
| Item | Where | Status |
|---|---|---|
| 224×224 resize in EDA / Task 2 / Task 3 notebooks | the three original notebooks | done, smoke-tested |
| PyTorch installed locally (CPU) | — | done |
| Literature review: graph models, EuroSAT results, foundation models, spatial splits, missing bands, calibration | this conversation; summarised in `paper/main.tex` Related Work | done (some references need author lists, marked `TODO verify`) |
| **Paper pipeline notebook** (28 cells): leakage-free 70/10/20 split, 3 seeds, one training recipe, learning-rate search on validation, McNemar + bootstrap, FLOPs and latency | `Group05_EuroSAT_paper_pipeline.ipynb` | done |
| Band order checked from the data (B10 cirrus position) | notebook §5 | done |
| RQ1: GeoTIFF coordinates → 50 km spatial-block split and east-Europe hold-out (5 km buffer), split maps | notebook §4, §18 | done |
| RQ2: missing-band and cross-sensor scenarios for every run, "+ band dropout" baselines, significance per scenario | notebook §6, §17 | done |
| RQ3: ECE, NLL, Brier, AURC, temperature scaling, reliability diagrams, risk–coverage curves | notebook §8, §19 | done |
| RQ4: int8 static quantisation on CPU (size, accuracy, speed) | notebook §20 | done |
| RQ4: Bangladesh evaluation (format checks, results without retraining, confusion matrix) | notebook §21 | done (waiting for data) |
| v2-SA model + ablation (14 variants, including no FiLM, no rescaling, no band dropout) | notebook §7, §16 | done |
| **So2Sat LCZ42 as a second dataset** (`PIPELINE_DATASET=so2sat`), with official test-city hold-out | notebook §1–§6 | done, smoke-tested |
| Explainability: band and band-group importance, Grad-CAM, LIME | notebook §22 | done |
| Paper tables and number macros written by the notebook, so no number is copied by hand | notebook §23 → `paper/` | done |
| IEEE paper draft with results, related-work table and references | `paper/main.tex`, `paper/refs.bib` | draft done |
| Earth Engine helper to export Bangladesh tiles | `tools/bangladesh_gee_export.py` | written, **untested** (needs a GEE account) |
| Smoke tests on fake data | — | both modes passed every section (EuroSAT: 43/43 numbers, 8 tables; So2Sat: 37/37 numbers, 7 tables) |

| **EuroSAT pipeline run on Kaggle: all 48 main runs + ablation + spatial + band-dropout + int8** | output in `kaggle_output/` (tables, figures, CSVs; model weights only on Kaggle in `eurosat-runs2`) | done 2026-12-07, 40/43 numbers |
| Bangladesh test set: 695 tiles, 7 classes; River fully checked by eye (94 of 149 kept), other classes on a 62-tile sample (1 of 54 judged wrong); masked pixels filled | `bangladesh_s2/`, `bangladesh-s2-test.zip`, `tools/bangladesh_*.py` | done; upload to Kaggle as `bangladesh-s2-test` |
| Paper filled with the real results and reframed (reliability study; v2-SA is not the most accurate, robustness comes from band dropout) | `paper/main.tex` (old version: `paper/main_before_results.tex`), extra macros from `tools/paper_extra_numbers.py` | done, not yet compiled |
| EDA cell 12c: 64 px vs 224 px, shows that resizing adds no detail | `Group05_EuroSAT_task_EDA.ipynb` | done, tested on Sentinel-2 tiles |

## 3b. Main findings (EuroSAT, 3 seeds)
- Random split: all models within ~1 point; v2-SA (98.20% at 64 px) is significantly below ResNet-18, MobileNetV2 and EfficientNet-B0.
- Unseen locations: −3.0 to −5.3 points (blocks), −2.0 to −5.6 (east); ECE rises from <0.9% to 1.4–4.9%.
- Missing bands: models without band dropout keep 56–88%; with band dropout 97–98% for every architecture. EfficientNet-B0 + band dropout (98.05%) beats v2-SA (97.35%).
- Ablation: GCN and self-attention add nothing; band dropout and the pretrained stem matter.
- 224 px: −0.3 to +0.5 points for ~11× the compute; not worth it.
- int8: v2-SA 1.2 MB, −0.19 points; EfficientNet-B0 and MobileNetV2 fail with static post-training quantisation.


## 4. Work left
### Must do
1. **Upload `bangladesh-s2-test.zip`** as the private Kaggle dataset `bangladesh-s2-test`.
2. **Recipe run (one Kaggle run, ~1.5 h):** add the "+SA" wrapper (rescaling + FiLM) to EfficientNet-B0, ResNet-18 and
   MobileNetV2; attach this run's output as a dataset (`eurosat-runs3`) and `bangladesh-s2-test`. This trains only the 9
   new models, evaluates every model on Bangladesh and fills the 3 missing numbers. Success rule fixed in advance:
   "+SA" must beat "+SD" significantly in all seeds on the held-out scenarios (no red edge, no SWIR) for at least 2 of 3 networks.
3. **So2Sat run** after the GPU quota resets (`DATASET = "so2sat"`); then remove the `TODO(so2sat)` comments in the paper.
4. **Paper:** after each run, copy `paper/*` from the output into `paper/generated/` and run
   `python tools/paper_extra_numbers.py --results <output folder>`; fill the remaining `	odo{}`
   (authors, emails, 3 citation gaps, Bangladesh interpretation, links); verify Table I; compile on Overleaf.

### Optional extras
- Run the 224 px input on So2Sat if GPU time allows.
- Test on real Landsat-8 imagery, not just simulated missing bands.
- Release the code, the split files and the Bangladesh test set publicly (GitHub/Kaggle), and add the links to the paper.

### Risks to watch
- v2-SA may not beat "v2 + band dropout". If so, report it honestly; the reliability study is still the main contribution.
- GPU time: the 224 px runs (especially ConvNeXt-Tiny) are the slowest part. Drop them before dropping seeds.
