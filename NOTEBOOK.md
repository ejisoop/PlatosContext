# Lab notebook (chronological)

> Final write-up: [REPORT.md](REPORT.md). How to reproduce: [README.md](README.md). This file is the running notebook; early sections describe pilot versions that were later superseded.

Direction D1 from `../reports/ICL and Platonic representations.md`.

**Question.** For a fixed set of queries, does cross-model representational
alignment (Platonic-hypothesis style) rise as in-context demonstrations are added,
and is that driven by the input→output mapping rather than by prompt length or format?

**Design.**
- 173 nouns × 5 functions (first_letter, last_letter, uppercase, plural, spanish).
  At k=0 every task sees the identical prompt `dog ->`, so only the demos define the task.
- k ∈ {0,1,2,4,8,16}. Demos are nested across k and identical for every model.
- Control `shuf`: same demo inputs, answers cyclically shifted (same length and format, wrong mapping).
- Models (all cached locally, mixed architectures): Qwen2.5-1.5B, Qwen3-1.7B-Base (transformers),
  Granite-4.0-H-1B, Falcon-H1-1.5B (Mamba hybrids), LFM2-1.2B (conv hybrid).
- Metrics are computed within a task, on the last-token state:
  - mutual kNN (k=10), maximised over the layer-pair grid, with a permutation null maximised over the same grid
  - debiased CKA
  - held-out Procrustes top-1 retrieval

**Files.**
- `data.py`: prompt construction.
- `extract.py`: hidden states and accuracy. Prompts are bucketed by length, so there is no padding.
- `run_queue.sh`: waits for a GPU no other user is on, and enforces eric's 2-GPU cap and headroom.
- `analyze.py`: alignment metrics. CPU only. Writes `results/*.csv`.

**Sizing.** Qwen2.5-1.5B on 300 prompts: 4.0 GB GPU, 3.8 GB RSS, about 1 s of compute.
A full model run is 9,515 prompts and under a minute of GPU time.

## Results (2026-12-05)

**Alignment vs k** (`analyze.py`, 5 models, 10 pairs). Mutual-kNN excess rises with correct
demos more than with shuffled ones in all 10 pairs (gain at k=4: +0.14 to +0.25). The gain
tracks ICL success (r=0.69). Last letter, which all models fail, shows no gain.

**Q2: answer controls** (`q2_controls.py`). The gain sits almost entirely in the last third of
each network. Up to about 0.7 relative depth, demos *lower* cross-model alignment compared with
zero-shot. For first letter, removing the answer-class means wipes out about 75% of the gain;
a small residual (+0.06) is positive in all 10 pairs. Conclusion: the effect is mostly output agreement.

**Q4: functional transfer** (`q4_transfer.py`; Qwen2.5-1.5B, Qwen3-1.7B, LFM2-1.2B; 6 directed pairs;
held-out queries; each map is PCA-128 Procrustes plus a scale). The recipient sees only "q ->".

| depth | own state (bound) | map fit zero-shot | map fit 4-shot | random map | own task vector | task vector, 4-shot map | task vector, zero-shot map |
|---|---|---|---|---|---|---|---|
| ≤0.5 | ≈0 | 0 | ≈0.01 | ≈0 | ≈0 | ≈0.01 | 0 |
| 0.6 | 0.08 | 0 | 0.09 | 0.01 | 0.13 | 0.04 | 0 |
| 0.75 | 0.63 | **0.00** | **0.46** | 0.03 | 0.59 | **0.36** | **0.00** |
| 0.9 | 0.75 | **0.00** | **0.50** | 0.02 | 0.44 | 0.20 | 0.00 |

- A rotation fit on zero-shot states transfers nothing: 0% in every pair and at every depth.
- A rotation fit on in-context states transfers about 65–75% of the recipient's own upper bound.
- The per-task map (138 points, the same count as the zero-shot fit) ≈ the pooled map, so this is not a data-quantity effect.
- The task-vector arm adds ONE constant vector per task, shared by every query, so its
  success (36% at depth 0.75, against 59% for the recipient's own vector) is transfer of the function, not copying of the answer.

**Open controls:**
- Fit the map on shuffled-demo states, to separate "long-context state distribution" from "task computation".
- Raise the PCA dim of the zero-shot fit.
- Add the hybrid models with a batch-size-limited patch run.

## Q4b controls (2026-12-06, `q4b_controls.py`)

Mean over 6 directed pairs. Each cell has 175 held-out patches (SE ≈ 3–4 pp).

| depth 0.75 | zero-shot | generic-128 (WikiText) | generic-512 | shuffled-demo map | true-demo map | random | recipient's own |
|---|---|---|---|---|---|---|---|
| state replacement | 0.00 | 0.05 | 0.12 | 0.26 | **0.46** | 0.05 | 0.63 |
| additive task vector | 0.00 | 0.01 | 0.07 | 0.28 | **0.36** | 0.00 | 0.59 |

- Generic maps (the steering-vector-transfer recipe) mostly fail on ICL states and vectors.
- A shuffled-demo map, fit on the same format with wrong labels, recovers most of the task-vector transfer
  (about 78% of the true-demo map) and about half of the state-replacement transfer.
- Correct demos add more on top: true > shuffled in 6/6 pairs for replacement, and in 5/6 for task vectors (one tie).
- Interpretation: the zero-shot failure is mostly "the map was fit on the wrong state distribution"
  (prompt format and context), not task-specific convergence. The task computation adds a smaller,
  consistent share. Caveat: models still partly do the task under shuffled demos, so the shuffled-demo map is not a task-free control.
