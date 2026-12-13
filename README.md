# PlatosContext: transferring in-context learning between language models with an orthogonal map

A single rotation between two language models' hidden states can carry what one model has learned **in
context** to another model. Model A (the donor) sees four demonstrations of a task and forms a task vector.
We map that vector into model B (the recipient) with one PCA + orthogonal Procrustes map. Given only the
bare query, B then performs the task, even though B never saw the demonstrations.

![Main result](figures/fig1_result.png)

## Key results

Setup: 20 directed pairs of five open models (Qwen2.5-0.5B/1.5B, Qwen3-0.6B/1.7B, LFM2-1.2B), nine tasks,
5-fold cross-validation over items.

- **Transfer works.** With the mapped donor task vector, the recipient reaches **82%** of the accuracy of its
  own task vector. Without the transfer it reaches 1–4%. An affine map trained through the frozen recipient
  reaches 95%.
- **What the map is fit on matters.** The map works when it is fit on states where both models are about to
  produce the task's answers. Task-free copy prompts over the answer words recover 65–81% of the transfer.
  Zero-shot prompts recover none of it, and generic text recovers little.
- **The pattern holds at 7B.** For a cross-family pair (Qwen2.5-7B ↔ OLMo-2-7B) the ordering is the same.
  Transfer is asymmetric: 74% in one direction and 36% in the other.
- **Demonstrations increase alignment.** Mutual-kNN alignment between models rises with the number of
  demonstrations, most strongly in the layers where transfer works.

| | |
|---|---|
| ![Fitting data](figures/fig2_fitdata.png) | ![Alignment](figures/fig3_alignment.png) |
| ![Learned maps](figures/fig4_learned.png) | ![End-to-end training curve](figures/fig5_e2e_curve.png) |

Tables with every number and paired test (Wilcoxon over pairs, McNemar over items) are in
[`results/summary_tables.md`](results/summary_tables.md),
[`results/summary_tables_ext.md`](results/summary_tables_ext.md) and
[`results/summary_tables_learned.md`](results/summary_tables_learned.md).

## 1. Setup

```bash
# Python 3.11 + CUDA 12.x
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# models (~45 GB, all public and ungated) into ./hf_cache, WikiText-103 validation into ./data
.venv/bin/python download_assets.py                 # add --skip-7b to save ~30 GB
.venv/bin/python download_assets.py --checkpoints-only   # only the fitted maps (239 MB, see below)
```

All scripts read models from `./hf_cache` (they set `HF_HUB_CACHE` themselves).

## 2. Pretrained map checkpoints

The fitted donor→recipient maps for all 20 pairs (depth 0.8, fold 0) are attached to the
[v1.0 release](https://github.com/ejisoop/PlatosContext/releases/tag/v1.0).
`download_assets.py --checkpoints` downloads them, verifies the SHA-256 and unpacks them to
`checkpoints/maps_d0.8_fold0/<donor>__<recipient>.pt`. Each file holds:

| key | map |
|---|---|
| `procrustes/{zs,icl,shuf,copy_out,copy_in}` | PCA-128 + orthogonal Procrustes + scale, fit on each fitting set (stored factored) |
| `ridge/icl` | full-dimensional affine ridge map |
| `e2e/icl` | affine map trained through the frozen recipient |

```python
from save_maps import load_map
f = load_map("checkpoints/maps_d0.8_fold0/qwen3_1p7b__qwen25_0p5b.pt", "procrustes/icl")
XB = f(XA)   # (n, d_donor) float32 -> (n, d_recipient) float32, hidden states at relative depth 0.8
```

`save_maps.py` refits these maps, reloads each one from disk and scores it on the held-out fold
(`results/checkpoint_check.csv`).

## 3. Reproduce everything

```bash
./reproduce.sh                  # all stages, on GPU 0 (set CUDA_VISIBLE_DEVICES to choose)
./reproduce.sh transfer         # one stage: align | transfer | followups | learned | maps | figures
```

Each step is skipped if its output file already exists; delete an output to rerun its step. Logs go to
`logs/`. `results/` contains every output, so `./reproduce.sh figures` rebuilds all figures and tables on
CPU in about 2 minutes.

| stage | what it runs | output | time (1× L40S) |
|---|---|---|---|
| `align` | `extract.py` for 5 models → `analyze.py` → `alignment_controls.py` | `reps/*.npy` (4.5 GB, not shipped), `results/alignment*.csv`, `results/accuracy.csv` | ~1.5 h |
| `transfer` | `exp_transfer.py` | `results/exp_transfer.parquet` (one row per item × pair × depth × map × arm) | ~25 min |
| `followups` | `exp_transfer.py --tag vocab / genscale / 7b` | `results/exp_transfer_{vocab,genscale,7b}.parquet` | ~1 h |
| `learned` | `exp_learned.py` (3 jobs: `--tag a`, `b`, `7b`) | `results/exp_learned_{a,b,7b}.parquet` | ~1.1 h |
| `maps` | `e2e_curves.py`, `save_maps.py` | `results/e2e_curves.parquet`, `checkpoints/`, `results/checkpoint_check.csv` | ~10 min |
| `figures` | `make_tables.py`, `make_figures.py` | `results/summary_tables*.md`, `figures/fig1–11.{pdf,png}` | ~2 min, CPU |

One 40 GB GPU runs everything; without the 7B steps a 16 GB GPU is enough. Everything is deterministic given
the seeds in the code (prompt and demo sampling, folds, random rotations). Greedy bfloat16 decoding can still
flip a few items between GPU types.

Running a single experiment by hand:

```bash
.venv/bin/python exp_transfer.py --smoke                    # quick check: 2 models, 1 depth
.venv/bin/python exp_transfer.py                            # main run
.venv/bin/python exp_transfer.py --tag vocab --methods zs,icl,shuf,rand,icl_loto,copy_out,copy_in,copy_out_loto,copy_in_loto
.venv/bin/python exp_transfer.py --tag genscale --depths 0.8 --methods icl,generic --gen_sizes 800,2400,8000
.venv/bin/python exp_transfer.py --tag 7b --models qwen25_7b,olmo2_7b --methods ALL_EXT
.venv/bin/python exp_learned.py --tag all                   # learned maps, all 5 small models
```

## 4. Code map

| file | role |
|---|---|
| `tasks9.py` | the 9 transfer tasks × 60 items |
| `exp_transfer.py` | transfer experiment: map fitting (PCA + orthogonal Procrustes + scale), patching, 5-fold CV |
| `exp_learned.py` | learned maps (PCA-affine, ridge, MLP, end-to-end through the recipient) vs PCA + Procrustes |
| `e2e_curves.py` | training and held-out curves of the end-to-end map |
| `save_maps.py` | fits, saves and re-scores the released map checkpoints; `load_map()` |
| `data.py` | alignment prompts: 173 nouns × 5 tasks × k ∈ {0,1,2,4,8,16}, true and shuffled demos |
| `extract.py` | last-token hidden states at every layer + first-token accuracy |
| `analyze.py` | mutual-kNN / CKA / Procrustes-retrieval alignment with a permutation null |
| `alignment_controls.py` | depth profile of the alignment gain; answer-residualised alignment |
| `make_tables.py`, `make_figures.py` | summary tables with paired tests; all figures |
| `download_assets.py`, `reproduce.sh`, `requirements.txt` | setup and end-to-end reproduction |

### Fitting sets (`--methods`)

| name | the map is fit on |
|---|---|
| `zs` | zero-shot `x ->` states |
| `icl` | 4-shot states with correct demos (train-fold items, all tasks) |
| `shuf` | 4-shot states with answers cyclically shifted (wrong mapping, same format and vocabulary) |
| `icl_loto`, `shuf_loto` | as above, using only the other 8 tasks (one map per held-out task) |
| `copy_out` | 4-shot *copy* prompts (`w -> w`) over the tasks' **answer** words |
| `copy_in` | 4-shot copy prompts over the tasks' **input** words |
| `copy_out_loto`, `copy_in_loto` | copy prompts without the held-out task's words |
| `generic` | word-final token states on WikiText (`generic128`, `generic512` = PCA dim; `_nN` = first N snippets) |
| `rand` | a random orthogonal map in the `icl` PCA spaces |

`exp_learned.py` fits each learner on the `zs`, `generic`, `copy_out`, `shuf` and `icl` data:
`procrustes` (the baseline above), `pca_affine` (unconstrained affine map in the same PCA-128 spaces),
`ridge` (full-dimensional affine ridge, alpha by inner CV), `mlp` (PCA-256 → 1024 → d_B with a linear skip),
and `e2e` (affine map trained through the recipient with cross-entropy on the answer; the only learner
that sees labels).

Every map is evaluated two ways at each relative depth: `repl` replaces the recipient's last-token state with
the mapped donor 4-shot state, and `tv` adds the mapped donor task vector (one vector per task).

## Authors

Eric J. Park, Max Dunmire, David Veksler, Matthew Okner (University of California, Berkeley)
