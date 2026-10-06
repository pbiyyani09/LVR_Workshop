# LVR_Workshop

Reimplementation of the iterative concept-slot classifier (SlotDx, formerly "LatentDx") and its
latent-state utility battery, on frozen DINOv2-S tokens for HAM10000 and APTOS-2019.

## Pipeline

```bash
pip install -r requirements.txt
python -m slotdx.extract --dataset ham   --root ~/Datasets/lvr/ham   --out features   # cache tokens
python -m slotdx.extract --dataset aptos --root ~/Datasets/lvr/aptos --out features
python -m slotdx.match                                   # size B2 / B2F / B2D / RG against SlotDx
python -m slotdx.run_all --dataset ham --stage select    # LR (+ diversity weight) on val, seed 0
python -m slotdx.run_all --dataset ham --stage seeds --seeds 0 1 2 3 4
python -m slotdx.run_all --dataset ham --stage ablations --seeds 0 1 2
python -m slotdx.run_all --dataset ham --stage analysis  # probes, state/image swap, slot ablation
python -m slotdx.report  --dataset ham                   # tables -> runs/ham/REPORT.md
```

Every stage skips runs that already exist, so work can be split between machines sharing `runs/`
(see `colab.ipynb`, which keeps `features/` and `runs/` on Google Drive).

## Data

- HAM10000: Kaggle `kmader/skin-cancer-mnist-ham10000`; lesion-grouped stratified 70/10/20 split (6,958 / 1,029 / 2,028).
- APTOS-2019: Kaggle mirror `mariaherrerot/aptos2019` (2,930 / 366 / 366 split of the labelled training set).

## Layout

| File | Contents |
|---|---|
| `slotdx/models.py` | SlotDx, Slot Attention, recurrent glimpse, B0–B4, attentive probe |
| `slotdx/analysis.py` | per-step probes (+ untrained control), state swap, image swap, slot ablation with BH-FDR |
| `slotdx/train.py` | training on cached tokens (class-weighted CE, flipped feature views) |
| `slotdx/report.py` | paper tables with seed-pooled paired bootstrap |
