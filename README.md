# Causal Use Is Not Utility

Code, results and paper source for **"Causal Use Is Not Utility: A Controlled Study of Iterative Latent Slot
Reasoning in Medical and Fine-Grained Image Classification"**, accepted as a poster at the LVR workshop, WACV 2027.

[Paper (PDF)](docs/paper.pdf) · [LaTeX source](paper_tex/) · [All paper numbers](paper/numbers.json)

Saptarshi Pani, Rajdeep Pal, Jotiraditya Banerjee, Prashanth Reddy Biyyani, Venkat Sumanth Reddy Bommireddy,
Amith Gorthi Srinivasa Prabhakara Narasimha

## Overview

When a model refines a latent state over several steps, does iterating actually help? We separate two questions:

- **Causal Use**: do later steps read the state? Measured by swapping states between images.
- **Utility Gain**: does iterating beat a matched single-step model?

We test SlotDx, an iterative concept-slot classifier on frozen DINOv2-S tokens, against ten control heads.

## Main results

Mean ± std over five seeds:

| Test set | Metric | SlotDx, 3 steps | SlotDx, 1 step |
|---|---|---|---|
| HAM10000 | macro-AUC | 0.953 ± 0.002 | 0.953 ± 0.003 |
| APTOS-2019 | QWK | 0.900 ± 0.012 | 0.912 ± 0.007 |
| Messidor-2 (external) | QWK | 0.611 ± 0.012 | 0.628 ± 0.012 |
| IDRiD (external) | QWK | 0.792 ± 0.012 | 0.772 ± 0.009 |
| CUB-200-2011 | top-1 (%) | 85.9 ± 0.4 | 85.2 ± 0.2 |

- The state is causally used on all five test sets, although the effect on Messidor-2 is weak.
- Iterating meets the pre-declared utility rule only on CUB-200, with a gain of under one point.
- The first read accounts for 76–94% of single-step prediction flips; later reads nearly repeat it.

## Setup

```bash
git clone https://github.com/pbiyyani09/LVR_Workshop.git && cd LVR_Workshop
pip install -r requirements.txt
mkdir -p logs
```

### Data

Datasets are not included. Download them to `~/Datasets/lvr/` (`ham/`, `ham_masks/`, `aptos/`, `cub/`, and `ext/` for the external sets):

| Dataset | Kaggle source | Split (train/val/test) |
|---|---|---|
| HAM10000 | `kmader/skin-cancer-mnist-ham10000`; masks `tschandl/ham10000-lesion-segmentations` | lesion-grouped, 6,958/1,029/2,028 |
| APTOS-2019 | `mariaherrerot/aptos2019` | 2,930/366/366 |
| Messidor-2 | `mariaherrerot/messidor2preprocess`; grades `google-brain/messidor2-dr-grades` | test only |
| IDRiD | `mariaherrerot/idrid-dataset` | test only |
| CUB-200-2011 | `veeralakrishna/200-bird-species-with-11788-images` | official, 10% of train for validation |

## Reproduce

```bash
# 1. cache DINOv2-S tokens (~23 GB for all datasets); likewise aptos and cub; scripts/external.sh for messidor and idrid
python -m slotdx.extract --dataset ham --root ~/Datasets/lvr/ham --out features --eval_views 4

# 2. train and analyse
python -m slotdx.match                                    # size matched baselines
python -m slotdx.run_all --dataset ham --stage select     # hyperparameters on validation
python -m slotdx.run_all --dataset ham --stage seeds --seeds 0 1 2 3 4
python -m slotdx.run_all --dataset ham --stage ablations --seeds 0 1 2
python -m slotdx.run_all --dataset ham --stage analysis   # probes, state/image swap, slot ablation

# 3. extra experiments: scripts/*.sh and
#    python -m slotdx.{cv_h4,ext_eval,extras,mechanism,probe_heads,camera_ready}

# 4. paper: numbers -> tables -> figures -> PDF (needs the outputs of all runs above)
python -m slotdx.efficiency && python -m slotdx.paper && python -m slotdx.framework
python -m slotdx.latex && python -m slotdx.figures_paper
cd paper_tex && tectonic -X compile main.tex
```

Stages skip runs that already exist. On a 16 GB GPU, run at most about four light jobs, or one unfrozen-backbone job,
at a time. [notebooks/colab.ipynb](notebooks/colab.ipynb) runs the main pipeline on Colab.

Checkpoints, per-run outputs (`runs/`, `runs_cv/`) and token caches (`features*/`) are too large for git and are not
included; the aggregated numbers are in `paper/numbers.json` and `paper/framework.json`.

## Repository layout

| Path | Contents |
|---|---|
| `slotdx/` | All code (see below) |
| `scripts/` | Batch scripts for the extra experiments; `cr_*.sh` are the camera-ready additions |
| `configs/` | Sizes of matched baselines; parameters, FLOPs and latency |
| `notebooks/` | Colab notebook |
| `paper/` | Aggregated paper numbers and source figures |
| `paper_tex/` | LaTeX source with generated tables and figures |
| `docs/` | Paper PDF |

| Module in `slotdx/` | Contents |
|---|---|
| `data.py`, `extract.py` | Dataset indexing and splits; token caching (also zoomed quadrants and mid-block tokens) |
| `models.py` | SlotDx, Slot Attention, recurrent glimpse, B0–B4, attentive probe, unfrozen backbone tail |
| `match.py`, `efficiency.py` | Sizing of matched baselines; parameters, FLOPs, latency |
| `train.py`, `run_all.py`, `metrics.py` | Training on cached tokens; staged experiment runner; metrics |
| `analysis.py` | Probes, state swap, image swap, slot ablation with BH-FDR |
| `mechanism.py`, `framework.py` | First-read dominance, shortcut check; Causal Use, Utility Gain, adaptive exit |
| `camera_ready.py` | Imbalance-aware donor-adoption chance, slot-mosaic null, readout after step 1 |
| `cv_h4.py`, `ext_eval.py`, `extras.py`, `probe_heads.py` | Cross-validated slot necessity, external test sets, lesion masks and slot health, baseline probes |
| `report.py`, `paper.py`, `latex.py`, `figures_paper.py`, `qualitative.py` | Reports, paper numbers, LaTeX tables, figures |

## Citation

```bibtex
@inproceedings{pani2027causal,
  title     = {Causal Use Is Not Utility: A Controlled Study of Iterative Latent Slot Reasoning in Medical and Fine-Grained Image Classification},
  author    = {Pani, Saptarshi and Pal, Rajdeep and Banerjee, Jotiraditya and Biyyani, Prashanth Reddy and Bommireddy, Venkat Sumanth Reddy and Gorthi Srinivasa Prabhakara Narasimha, Amith},
  booktitle = {LVR Workshop at the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets, the dataset images shown in figures, and the WACV
LaTeX template files keep their own terms.
