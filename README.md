# Group05 — Reliability of lightweight land-cover classifiers on Sentinel-2 (EuroSAT, So2Sat LCZ42, Bangladesh)

CSE477 project, East West University.

| Path | What it is |
|---|---|
| `Group05_EuroSAT_paper_pipeline.ipynb` | Full EuroSAT pipeline: splits, training, evaluation, every table, figure and number in the paper |
| `Group05_So2Sat_paper_pipeline.ipynb` | Same pipeline in So2Sat LCZ42 mode (42 training cities, 10 unseen test cities) |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`); `paper/generated/` holds the tables and number macros written by the pipeline |
| `kaggle_output2/` | Results of the final EuroSAT run (CSV files, figures, `split.json`) |
| `kaggle_output/` | Results of the earlier 64 px run |
| `bangladesh_s2/` | Bangladesh Sentinel-2 zero-shot test set (also on Kaggle: `redoanmozumder/bangladesh-s2-test`) |
| `tools/` | Bangladesh export from Google Earth Engine, tile review, and extra paper numbers |
| `EuroSAT*_task*.ipynb`, `Task*_Report*.pdf` | Earlier course tasks |

Kaggle notebooks:
- EuroSAT: https://www.kaggle.com/code/redoanmozumder/land-cover-eurosat-finale
- So2Sat LCZ42: https://www.kaggle.com/code/nadimsrabon6/so2sat-finale

To retrain from scratch, set `ALLOW_FRESH_START = True` in the first code cell of the notebook.
