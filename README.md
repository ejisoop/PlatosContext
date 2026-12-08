# iclp: in-context learning and cross-model representational alignment

Does a single rotation between two LLMs' hidden states (as in "Plato's Key") carry **in-context task
information** from one model to another, and what does the rotation have to be fit on?

- **Write-up:** [REPORT.md](REPORT.md) (figures in `figures/`, tables in `results/summary_tables*.md`)
- **Lab notebook:** [NOTEBOOK.md](NOTEBOOK.md) (chronological, includes superseded pilots)

Everything is inference only (no training). One GPU with 40 GB or more reproduces the whole project in about
3 hours. Without the 7B follow-up, a 16 GB GPU is enough.

## 1. Setup

```bash
# Python 3.11 + CUDA 12.x
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# models (~45 GB, all public/ungated) into ./hf_cache, and WikiText-103 validation into ./data
.venv/bin/python download_assets.py            # add --skip-7b to save ~30 GB
```

All scripts read models from `./hf_cache` (they set `HF_HUB_CACHE` themselves), so nothing touches
`~/.cache/huggingface`.

## 2. Reproduce everything

```bash
./reproduce.sh                  # all stages, on GPU 0 (set CUDA_VISIBLE_DEVICES to choose)
./reproduce.sh align            # or one stage: align | transfer | followups | figures
```

Each step is skipped if its output file already exists. Delete an output to re-run its step. Logs go to `logs/`.
`results/` already contains every output file, so `./reproduce.sh figures` rebuilds all figures and tables
from the shipped results on CPU in about 2 minutes.

| stage | what it runs | output | time (1× L40S) |
|---|---|---|---|
| `align` (RQ1, RQ2) | `extract.py` for 5 models → `analyze.py` → `q2_controls.py` | `reps/*.npy` (4.5 GB, not shipped), `results/alignment.csv`, `results/accuracy.csv`, `results/q2_*.csv` | ~1.5 h (the two Mamba hybrids run at batch size 2) |
| `transfer` (RQ3) | `exp_transfer.py` | `results/exp_transfer.parquet` (one row per item × pair × depth × map × arm) | ~25 min |
| `followups` | `exp_transfer.py --tag vocab / genscale / 7b` | `results/exp_transfer_{vocab,genscale,7b}.parquet` | ~1 h |
| `figures` | `make_figures.py`, `make_figures_ext.py` | `figures/fig1–8*.png`, `results/summary_tables.md`, `results/summary_tables_ext.md` | ~2 min, CPU |

Running a single experiment by hand:

```bash
.venv/bin/python exp_transfer.py --smoke                    # 1-minute check: 2 models, 1 depth
.venv/bin/python exp_transfer.py                            # main run
.venv/bin/python exp_transfer.py --tag vocab --methods zs,icl,shuf,rand,icl_loto,copy_out,copy_in,copy_out_loto,copy_in_loto
.venv/bin/python exp_transfer.py --tag genscale --depths 0.8 --methods icl,generic --gen_sizes 800,2400,8000
.venv/bin/python exp_transfer.py --tag 7b --models qwen25_7b,olmo2_7b --methods ALL_EXT
```

Everything is deterministic given the seeds in the code (prompt and demo sampling, folds, random rotations).
Greedy decoding in bf16 can still flip a few items between GPU types.

## 3. Code map

| file | role |
|---|---|
| `data.py` | alignment-study prompts: 173 nouns × 5 tasks × k ∈ {0,1,2,4,8,16}, true and shuffled demos |
| `extract.py` | last-token hidden states at every layer + first-token accuracy (prompts bucketed by length, no padding) |
| `analyze.py` | mutual-kNN / CKA / Procrustes-retrieval alignment, with a permutation null maxed over the layer grid |
| `q2_controls.py` | depth profile of the alignment gain; answer-residualised alignment |
| `tasks9.py` | 9 transfer tasks × 60 items |
| `exp_transfer.py` | transfer experiment: map fitting (PCA + orthogonal Procrustes + scale), patching, 5-fold CV |
| `make_figures.py`, `make_figures_ext.py` | figures, tables, Wilcoxon / McNemar tests |
| `download_assets.py`, `reproduce.sh`, `requirements.txt` | setup and end-to-end reproduction |
| `q4_transfer.py`, `q4b_controls.py` | pilot versions of the transfer experiment, kept for the record (superseded) |
| `run_queue.sh`, `gpu_run.sh`, `gpu_lib.sh` | optional launch wrappers for a shared GPU server (`LAB=1 ./reproduce.sh`) |

### Map types (`--methods`)

| name | the rotation is fit on |
|---|---|
| `zs` | zero-shot `x ->` states |
| `icl` | 4-shot states with correct demos (train-fold items, all tasks) |
| `shuf` | 4-shot states with answers cyclically shifted (wrong mapping, same format and vocabulary) |
| `icl_loto`, `shuf_loto` | as above, but only the other 8 tasks (one map per held-out task) |
| `copy_out` | 4-shot *copy* prompts (`w -> w`) over the tasks' **answer** words |
| `copy_in` | 4-shot copy prompts over the tasks' **input** words |
| `copy_out_loto`, `copy_in_loto` | copy prompts without the held-out task's words |
| `generic` | word-final token states on WikiText (`generic128`, `generic512` = PCA dim; `_nN` = first N snippets) |
| `rand` | a random orthogonal map in the `icl` PCA spaces |

Every map is evaluated in two ways at each relative depth: `repl` replaces the recipient's last-token state
with the mapped donor 4-shot state, and `tv` adds the mapped donor task vector (one vector per task).
