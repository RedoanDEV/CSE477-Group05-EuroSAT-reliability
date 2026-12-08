# Paper draft — how it fits together

- `main.tex` — IEEE conference draft. **Every result is a macro** (for example `\PropAccRandom`), so no number is typed by hand.
- `generated/` — placeholder now. After the Kaggle runs, replace it with the notebook's `WORK_DIR/paper/` folder. That folder holds `numbers.tex`, `tab_*.tex` and all figures.
- `refs.bib` — the classic references are complete. Entries marked `TODO verify` were found in the literature search, but their author lists still need checking.

## Before submission
1. Run the pipeline stages, then copy `paper/` into `generated/`.
2. Compile with `pdflatex main && bibtex main && pdflatex main && pdflatex main`, or upload to Overleaf. Any `??` in the PDF means that result has not been produced yet.
3. Search `main.tex` for `TODO(results)`. Those sentences state an *expected* direction (for example "v2-SA keeps more accuracy when bands are missing"). Rewrite each one to match the measured numbers. If v2-SA does not beat "v2 + band dropout", say so: the reliability study is still the main contribution.
4. Search for `\todo{`. These are the Bangladesh dataset description, the interpretation paragraphs, the author names and the links.
5. Verify every tick in Table I against the cited papers.
