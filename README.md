# LVR_Workshop

Code, results and paper for **"Causal Use Is Not Utility: A Controlled Study of Iterative Latent Slot
Reasoning in Medical and Fine-Grained Image Classification"** (WACV 2027 workshop submission).
SlotDx, an iterative concept-slot classifier on frozen DINOv2-S tokens, is compared with ten controls on
HAM10000, APTOS-2019 (+ external Messidor-2 and IDRiD) and CUB-200, under a Use–Utility framework
(causal state swaps, slot ablations, probes, matched single-step utility).

## Layout

| Path | Contents |
|---|---|
| `slotdx/` | All code (see below) |
| `configs/` | `matched.json` (sizes of matched baselines), `efficiency.json` (params / FLOPs / latency) |
| `scripts/` | Batch scripts for the extra experiments (run from anywhere; they `cd` to the repo root) |
| `notebooks/` | Colab notebooks (full pipeline; offloading of single experiments) |
| `paper_tex/` | Submitted LaTeX source (`main.tex`, `main.bib`, generated `tables/`, `figs/`); `rebuttal.tex` template |
| `paper/` | `numbers.json`, `framework.json` (all paper numbers), source figures, generators of the review PDFs |
| `docs/` | Submitted PDF, Overleaf zip, pre-submission and results-check documents |
| `reference/` | Original teammate notebooks and original Overleaf project (git-ignored) |
| `features/` | Cached DINOv2-S tokens for all datasets, 23 GB (git-ignored; regenerate with `slotdx.extract`) |
| `runs/`, `runs_cv/` | Checkpoints, test predictions, metrics, analyses for every run (git-ignored, ~5 GB) |
| `logs/` | Logs of the batch runs (git-ignored) |

Deleted after submission because they are regenerable: `features_zoom/` (`scripts/extract_zoom.sh`, ~1 h) and
`features_mid/` (`scripts/extract_extra.sh`). Re-extract them only to re-analyse the zoom or unfrozen runs.

## Data (outside the repo, `~/Datasets/lvr/`)

- HAM10000: Kaggle `kmader/skin-cancer-mnist-ham10000` (lesion-grouped 70/10/20 split, 6,958/1,029/2,028); masks `tschandl/ham10000-lesion-segmentations`
- APTOS-2019: Kaggle mirror `mariaherrerot/aptos2019` (2,930/366/366)
- Messidor-2: `mariaherrerot/messidor2preprocess` + grades `google-brain/messidor2-dr-grades`; IDRiD: `mariaherrerot/idrid-dataset`
- CUB-200-2011: `veeralakrishna/200-bird-species-with-11788-images` (official split, 10% of train for validation)

## Reproduce

```bash
pip install -r requirements.txt
python -m slotdx.extract --dataset ham --root ~/Datasets/lvr/ham --out features --eval_views 4   # likewise aptos, cub; messidor/idrid with --splits test
python -m slotdx.match                                    # size matched baselines
python -m slotdx.run_all --dataset ham --stage select     # LR (+ diversity weight) on validation
python -m slotdx.run_all --dataset ham --stage seeds --seeds 0 1 2 3 4
python -m slotdx.run_all --dataset ham --stage ablations --seeds 0 1 2
python -m slotdx.run_all --dataset ham --stage analysis   # probes, state/image swap, slot ablation
# extra experiments: scripts/*.sh, python -m slotdx.{cv_h4,ext_eval,extras,mechanism,probe_heads}
# paper: numbers -> tables -> figures -> PDF
python -m slotdx.efficiency && python -m slotdx.paper && python -m slotdx.framework
python -m slotdx.latex && python -m slotdx.figures_paper
cd paper_tex && tectonic -X compile main.tex
```

Every stage skips runs that already exist. Keep at most ~4 light GPU jobs (or one unfrozen-backbone job) at a time on a 16 GB card.

## Code (`slotdx/`)

| File | Contents |
|---|---|
| `data.py`, `extract.py` | Dataset indexing/splits; token caching (also zoomed quadrants and mid-block tokens) |
| `models.py` | SlotDx, Slot Attention, recurrent glimpse, B0–B4, attentive probe, unfrozen backbone tail |
| `train.py` | Training on cached tokens (weighted CE / balanced softmax, EMA, TTA, deep supervision, dropout fixes, zoom schedules) |
| `analysis.py` | Probes (+ untrained control), state swap, image swap, slot ablation with BH-FDR |
| `mechanism.py`, `framework.py` | First-read dominance, shortcut check; Causal Use / Utility Gain, adaptive exit |
| `cv_h4.py`, `ext_eval.py`, `extras.py`, `probe_heads.py` | Cross-validated H4, external test sets, lesion masks / slot health / clinical, baseline probes |
| `report.py`, `paper.py`, `latex.py`, `figures_paper.py`, `qualitative.py` | Reports, paper numbers, LaTeX tables, figures |
