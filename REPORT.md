# Where does cross-model alignment live? Transferring in-context task information between LLMs with a single rotation

*Class research project. Every experiment runs inference only, on 1–2 L40S GPUs. Code, data and raw results are in this directory (see Reproducibility).*

## Abstract

The Platonic Representation Hypothesis (PRH) says that different neural networks converge toward a shared representation. Recent work ("Plato's Key") shows that a single rotation plus a scale can map one LLM's hidden states onto another's well enough to swap factual "keys".

We ask whether this shared geometry also covers **in-context learning (ICL)**. Two questions:
1. Do few-shot demonstrations make two models' representations more alike?
2. Can a rotation carry in-context task information from one model to another?

Setup: 5 open models from 1 transformer family and 1 hybrid conv-attention family (0.5B–1.7B), 9 tasks, 20 directed model pairs, and 5-fold cross-validation.

Results:
- **(1) Alignment rises with demonstrations, but this is mostly shared output.** The rise is confined to the last third of the network, and about 75% of it disappears once the answer identity is regressed out.
- **(2) Transfer works, but only if the map is fit on the right data.** A task vector (one vector per task) taken from the donor's 4-shot run is mapped into a recipient that sees only `x ->`. It reaches **82% of the recipient's own task vector**, including across model families.
  - The same kind of rotation fit on **zero-shot states transfers nothing** (1.8%, the same as a random rotation).
  - A rotation fit on **generic text** recovers 23%.
  - A rotation fit on **other tasks' in-context prompts** recovers only 10%.
  - A rotation fit on the same task with **shuffled (wrong) answers** recovers 34%.
  - Every ordering holds in **20/20 model pairs** (Wilcoxon p < 1e-4).
- **(3) Follow-ups test why.**
  - A map fit on *task-free copy prompts* (`w -> w`) over the task's **answer words** recovers 65% of the in-context map's task-vector transfer (81% for state replacement).
  - The same copy map over the **input words** recovers nothing (0.04, about the same as a zero-shot map). The gap is positive in 20/20 pairs.
  - Ten times more generic text (216k words) adds only 1–2 points.
  - The ordering repeats on a 7B cross-family pair (Qwen2.5-7B ↔ OLMo-2-7B). There, transfer is strongly asymmetric, and correct demonstrations matter more than at 1B.
  - Replacing the rotation with a **learned map** (ridge, MLP, or a map trained through the recipient with answer labels) helps only modestly: +0.03 at 1B and +0.09 at 7B without labels, up to +0.14 with labels. No learner rescues the wrong fitting data (zero-shot stays at about 0.02).
- We read this as evidence that **cross-model alignment is local, not global.** A linear map carries a task only if it was fit on states that cover that task's *output* distribution. Correct input→output pairings add a further, consistent share.

## 1. Motivation and research question

The PRH ([Huh et al., ICML 2024](https://arxiv.org/abs/2405.07987)) argues that models converge as they become more capable. Its evidence is correlational *across* models, where scale, data and architecture all vary at once. ICL gives a causal handle *within* a model: with frozen weights, adding four demonstrations takes task accuracy from about 2% to 80–85% (Table A). Plato's Key ([Hazy Research, 2026](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)) fits one global rotation under a single zero-shot prompt style and uses it to transfer factual keys.

**Research question:** *Is cross-model representational alignment a fixed, global property of two models, or does it depend on the context (and computation) under which the states are produced? Specifically:*
- **RQ1:** Does cross-model alignment increase with the number of in-context demonstrations, beyond what prompt length and format explain?
- **RQ2:** Is any such increase more than "both models encode the same answer"?
- **RQ3:** Is the alignment *functional*? Can a rotation move in-context task information between models, and which fitting data does the rotation need?

## 2. Related work (brief)

- **Alignment can depend on context.**
  - [Wang, Isola & Cheung (2025)](https://arxiv.org/abs/2510.02425) show that prompt cues raise LLM↔vision-encoder alignment at inference time.
  - [Hu, Niu & Varma (2026)](https://arxiv.org/abs/2607.04525) show that context moves concept representations in a way shared across model families.
  - [Balcells et al. (2026)](https://arxiv.org/abs/2609.17376) show that several LLMs build the same belief-state geometry in context.
  - None of these compares LLM-to-LLM alignment against the number of demonstrations, or tests functional transfer.
- **Moving vectors between models.**
  - Steering vectors and SAEs have been transferred across LLMs with affine maps fit on generic text ([Oozeer et al., ICML 2025](https://arxiv.org/abs/2503.04429); [Chen et al., 2025](https://arxiv.org/abs/2506.06609)).
  - ICL task vectors and function vectors ([Hendel et al., 2023](https://arxiv.org/abs/2310.15916); [Todd et al., ICLR 2024](https://arxiv.org/abs/2310.15213)) are usually studied within a single model.
  - The closest work is [Kwon et al. (NeurIPS 2026)](https://arxiv.org/abs/2605.20730), which transfers ICL task vectors across scales within one model family.
- **Caveat on alignment metrics.** Uncalibrated similarity metrics overstate convergence ([Gröger et al., ICML 2026](https://arxiv.org/abs/2602.14486)). That is why every alignment number here is reported above a permutation null.

A literature review (`../reports/ICL and Platonic representations.md`) found no prior paper measuring LLM-to-LLM alignment against the number of demonstrations, or comparing which fitting data lets a rotation carry ICL task vectors. Two searches remain to be done: OpenReview ICLR 2027 submissions and the cited-by lists of the papers above.

## 3. Setup

**Models:**
- Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen3-0.6B-Base and Qwen3-1.7B-Base (transformers).
- LFM2-1.2B (a hybrid of gated convolutions and attention, from a different lab, with a different tokenizer).
- For the RQ1/RQ2 alignment study we also added two Mamba-hybrid models (Granite-4.0-H-1B and Falcon-H1-1.5B) and dropped the two smallest Qwen models.

**Tasks.** Prompts have the form `x1 -> y1 \n ... \n x ->`, with k=4 demonstrations unless stated otherwise.
- *Alignment study:* 173 nouns, each sent through 5 functions: first letter, last letter, uppercase, plural and Spanish. At k=0 the prompt is identical for all five tasks, so only the demonstrations define the task.
- *Transfer study:* 9 tasks × 60 items. These are the 5 noun tasks plus country→capital, antonym, past tense and English→French.
- *Control:* **shuffled demos**. These keep the same demo inputs and answers, but the answers are cyclically shifted, so length, format and vocabulary match while the mapping is wrong.

**Alignment metric (RQ1/2).**
- Mutual kNN (k=10) of Huh et al., computed on last-token states within a task, so the 173 query nouns are the points being compared.
- Reported as excess over a permutation null. Both the alignment and the null are maximized over the same layer-pair grid, so layer selection doesn't inflate the result.

**Transfer (RQ3).**
- The recipient B sees only the zero-shot prompt `x ->` and scores ~2% on it.
- At B's layer at relative depth *d*, we modify the last-token residual state in one of two ways:
  - *State replacement (repl):* overwrite it with a map of donor A's 4-shot state for the same query.
  - *Task vector (tv):* add a map of A's **task vector**, mean(4-shot state − zero-shot state) over training items. This is one constant vector per task, so success means B computes the function for its own query rather than copying an answer.
- Every map is an orthogonal Procrustes rotation between 128-dimensional PCA spaces plus a global scale, as in Plato's Key. Maps differ only in their fitting data:
  - **zs:** zero-shot states
  - **icl:** 4-shot states, same tasks
  - **shuf:** 4-shot states with shuffled answers
  - **icl-LOTO:** 4-shot states of the *other 8 tasks only*
  - **generic-128 / generic-512:** about 21.7k word-aligned token states from the same WikiText passages, the steering-vector-transfer recipe
  - **random:** a random orthogonal map
- Reference: **own**, meaning B's own 4-shot state or task vector.
- 5-fold cross-validation over items within each task: maps and task vectors are fit on training folds only, and each of the 540 items is tested once per (pair, depth, map).

## 4. Results

### RQ1: alignment rises with correct demonstrations

![fig1](figures/fig1_alignment_vs_k.png)

- Correct demonstrations raise cross-model alignment well above both the zero-shot level and the shuffled-demo control. Example: Spanish, 0.33 at k=0 → 0.61 at k=4, against 0.24 shuffled.
- This holds in **all 10 model pairs**, including transformer↔Mamba-hybrid and conv-hybrid pairs. The gain over shuffled at k=4 is +0.14 to +0.25.
- The gain tracks whether the models can do the task: r = 0.69 between the alignment gain and the accuracy gap.
- On *last letter*, which all models fail (under 20% accuracy), there is no gain.

### RQ2: …but the rise is mostly output agreement

![fig2](figures/fig2_gain_by_depth.png)

- The gain is essentially zero until about 50% depth and is concentrated in the last third of the network, where the answer is being read out.
- At early and middle depths, demonstrations actually make the models *less* aligned than at zero-shot.
- For first letter, the answer class can be regressed out by subtracting the mean state of each answer letter. This removes **about 75% of the gain**: from +0.21 to +0.06 over shuffled. A small residual remains, positive in 10/10 pairs.
- **So RQ1's effect is mostly "two models that compute the same answer have similar pre-answer states".** It is not strong evidence of context-induced Platonic convergence.

### RQ3: in-context task information transfers, but only with a map fit on the right data

![fig3](figures/fig3_transfer_vs_depth.png)

Transfer accuracy at the best depth (0.8). Mean over 20 directed pairs; "own" is the recipient's own state or vector:

| map fit on | task vector | state replacement |
|---|---|---|
| zero-shot states | 0.018 | 0.005 |
| random rotation | 0.017 | 0.012 |
| 4-shot, other tasks only (LOTO) | 0.098 | 0.095 |
| generic text, 128-d | 0.116 | 0.076 |
| generic text, 512-d | 0.232 | 0.266 |
| 4-shot, shuffled answers, same task | 0.339 | 0.304 |
| **4-shot, correct answers, same task** | **0.452** | **0.567** |
| *own (upper bound)* | *0.554* | *0.798* |

**Paired tests over the 20 directed pairs (task vector, depth 0.8):**

| comparison | mean difference | pairs where the first is higher | Wilcoxon p |
|---|---|---|---|
| icl > shuf | +0.11 | 20/20 | 8.8e-5 |
| shuf > generic-512 | +0.11 | 18/20 | 1.4e-4 |
| generic-512 > icl-LOTO | +0.14 | 20/20 | 8.8e-5 |
| icl-LOTO > zs | +0.08 | 20/20 | 8.8e-5 |

State replacement gives the same orderings; all tests are in `results/summary_tables.md`.

**Findings:**
1. **Transfer is real and crosses model families.** The in-context map transfers a single task vector at 82% of the recipient's own (0.452 / 0.554).
   - Within Qwen pairs it reaches 78–109% of the recipient's own.
   - Pairs involving LFM2 reach 61–82% (Fig. 5).
2. **A rotation fit the "standard" zero-shot way transfers nothing:** 1.8%, the same as a random map.
   - This is a direct limit on the single-global-rotation picture that Plato's Key relies on.
3. **Maps fit on generic text are much weaker,** at 23% (512-d) and 12% (128-d). Generic-512 actually beats the in-context map on capitals (0.69 vs 0.63) but transfers almost nothing for:
   - uppercase: 0.03
   - Spanish and French: ≈0
   - first letter: 0.11

   See Fig. 4.
4. **A map fit on other tasks' in-context prompts barely generalizes (10%).** The exceptions are tasks with a *sibling* among the training tasks: first letter reaches 0.41 when last letter (also a single-letter output) is in the fit, and antonym reaches 0.20. So prompt format alone is not enough.
5. **Correct answers aren't necessary, but they help.** A map fit on shuffled-answer prompts of the same task recovers about 75% of the in-context map's transfer. Correct pairings add +0.11 (task vector) and +0.26 (state replacement), positive in 20/20 pairs.
6. **Transfer only works from about 60% depth onward, even within a single model.** This matches RQ2: the task becomes linearly carried at the last token only in the late layers.

![fig4](figures/fig4_transfer_by_task.png)

![fig5](figures/fig5_pair_matrix.png)

### Follow-up 1: answer vocabulary, not input vocabulary, is what the map needs

This test checks the "output coverage" account directly. Each map is fit on **4-shot copy prompts** (`w1 -> w1 \n ... \n w ->`), which never perform the task, built from one of two vocabularies:
- **copy_out:** the task's **answer** words (e.g. `Paris -> Paris`, `went -> went`). The models are about to emit a task answer without computing the task.
- **copy_in:** the task's **input** words (e.g. `France -> France`, `go -> go`). Same format, same task-free computation, different region of vocabulary.
- **\_loto variants:** the same, but without the held-out task's words.

The prompt count, format and folds are the same as for the other maps.

![fig6](figures/fig6_vocab_maps.png)

| depth 0.8, 20 directed pairs | task vector | state replacement |
|---|---|---|
| zero-shot states | 0.018 | 0.005 |
| copy prompts over **input** words | 0.037 | 0.023 |
| copy over input words, other tasks | 0.040 | 0.020 |
| copy over answer words, other tasks | 0.070 | 0.091 |
| **copy prompts over answer words** | **0.294** | **0.458** |
| 4-shot, shuffled answers (same task) | 0.339 | 0.304 |
| 4-shot, correct answers (same task) | 0.452 | 0.567 |
| *own (upper bound)* | *0.554* | *0.798* |

- **The answer-word copy map beats the input-word copy map in 20/20 pairs,** by +0.26 for task vectors and +0.44 for state replacement (Wilcoxon p = 8.8e-5).
  - The input-word copy map is barely above a zero-shot map (+0.02).
  - So the map needs to have seen the *output* region of state space. The input region, or the copy computation itself, is not enough.
- **A task-free map recovers most of the transfer.** The answer-word copy map reaches 65% of the in-context map for task vectors and 81% for state replacement.
  - For state replacement it even beats the shuffled-demo map (+0.15, 20/20 pairs).
  - The correct task still adds a consistent share on top (icl − copy_out = +0.16 for task vectors, 20/20 pairs).
- **Removing the held-out task's answer words removes the effect** (copy_out − copy_out_loto = +0.22, 20/20 pairs).
  - Per task, the exception is the pair that shares an answer vocabulary. For first letter, the other-tasks copy map still works (0.54 for state replacement) because last letter's answers are also single letters.
- Every per-task result is in `results/summary_tables_ext.md`.

### Follow-up 2: more generic text barely helps

The generic WikiText maps were refit on nested subsets of 800, 2,400 and 8,000 snippets (22k, 65k and 216k words) at depth 0.8.

![fig7](figures/fig7_generic_scaling.png)

- **Ten times more text adds only 1–2 points:**
  - generic-512 task vectors: 0.232 → 0.245
  - state replacement: 0.266 → 0.286
- The 512-d map still trails the in-context map by 0.21 (task vector) and 0.28 (state replacement) in 20/20 pairs.
- **Map dimension matters far more than data:** 128-d vs 512-d at 216k words is 0.12 vs 0.25.
- So the generic map's weakness is not a sample-size artefact. It sees the wrong part of state space, which matches Follow-up 1.

### Follow-up 3: a 7B cross-family pair

The experiment was repeated with **Qwen2.5-7B** and **OLMo-2-7B** (different labs, data and tokenizers). Their 4-shot accuracy is 0.91 and 0.88; zero-shot is 0.07 and 0.01.

![fig8](figures/fig8_7b_depth.png)

| depth 0.8, mean of both directions | task vector | state replacement |
|---|---|---|
| random rotation | 0.031 | 0.003 |
| zero-shot states | 0.046 | 0.015 |
| copy over input words | 0.054 | 0.013 |
| 4-shot, other tasks only | 0.081 | 0.041 |
| generic text, 512-d | 0.138 | 0.149 |
| copy over answer words | 0.221 | 0.261 |
| 4-shot, shuffled answers | 0.220 | 0.161 |
| **4-shot, correct answers** | **0.408** | **0.369** |
| *own (upper bound)* | *0.671* | *0.842* |

- **The same ordering holds.** Only same-task in-context maps and answer-vocabulary maps carry the task, and the zero-shot map stays at the random level.
- Item-level exact McNemar tests (both directions pooled, 540 items each):
  - icl > shuf: 227 vs 24 discordant items, p = 1e-42
  - copy_out > copy_in: 187 vs 6, p = 1e-47
- **Transfer is strongly asymmetric:**
  - OLMo → Qwen reaches 0.64 with task vectors, 74% of Qwen's own.
  - Qwen → OLMo reaches only 0.17, 36% of OLMo's own.
  - At 1B, the two directions of a pair differed by 0.09 on average (at most 0.21) in units of the recipient's own; here they differ by 0.38. With one pair we can't tell whether this comes from scale or from this particular pair.
- **Correct demonstrations matter more at 7B.** The shuffled and answer-word maps recover about 54% of the in-context map here, against 65–75% at 1B.
  - The larger models' in-context states seem to carry more task-specific structure than output coverage alone.
  - This is a single pair, so treat it as a direction for follow-up rather than a result.

### Follow-up 4: learned maps vs PCA + Procrustes

Is the Plato's-Key-style map (PCA-128 + orthogonal rotation + scale) the bottleneck? We kept the data, folds, depths (0.7, 0.8, 0.9) and evaluation fixed, and replaced only the learner (`exp_learned.py`):

| learner | what it is | answer labels? |
|---|---|---|
| procrustes | baseline: PCA-128 (512 for generic) + orthogonal rotation + global scale | no |
| pca_affine | unconstrained affine map between the same PCA-128 spaces (ridge) | no |
| ridge | full-dimensional affine ridge regression A→B, alpha by inner 5-fold CV on held-out MSE | no |
| mlp | PCA-256 → 1024 GELU → d_B with a linear skip, AdamW, early stopping | no |
| e2e | affine map trained *through the recipient* with cross-entropy on the answer token (init = ridge, depth 0.8 only) | yes (train folds) |

- For a non-linear map f, the task vector is mapped as mean f(4-shot A) − mean f(zero-shot A).
- **Control for e2e:** feed the trained map the donor's *zero-shot* state, which carries no task information. Success there would mean the map learned the task itself.

![fig9](figures/fig9_learned_maps.png)

| depth 0.8, 20 pairs (tv / repl) | procrustes | pca_affine | ridge | mlp | e2e |
|---|---|---|---|---|---|
| zero-shot | 0.018 / 0.005 | 0.017 / 0.004 | 0.018 / 0.006 | 0.020 / 0.007 | – |
| generic text | 0.232 / 0.266 | 0.098 / 0.060 | **0.285 / 0.363** | 0.188 / 0.164 | – |
| copy, answer words | 0.294 / 0.458 | 0.330 / 0.464 | **0.336 / 0.512** | – | – |
| 4-shot, shuffled | 0.339 / 0.304 | 0.357 / 0.292 | 0.358 / 0.330 | – | – |
| 4-shot, correct | 0.452 / 0.567 | 0.484 / 0.527 | 0.478 / 0.596 | 0.453 / 0.576 | **0.528 / 0.606** |
| *own* | *0.554 / 0.798* | | | | |

**7B pair at depth 0.8** (mean of both directions):

| | procrustes | ridge | e2e | own |
|---|---|---|---|---|
| 4-shot, correct (tv / repl) | 0.408 / 0.369 | 0.496 / 0.449 | 0.550 / 0.489 | 0.671 / 0.842 |
| generic text | 0.138 / 0.149 | 0.226 / 0.282 | – | |
| zero-shot | 0.046 / 0.015 | 0.036 / 0.011 | – | |

![fig10](figures/fig10_learned_vs_depth.png)

1. **The fitting data matters far more than the learner.**
   - Across fitting data, transfer ranges from 0.02 to 0.48. Across label-free learners on the same data, it moves by about ±0.05 at 1B.
   - Every learner stays at the random level on zero-shot data. Ridge vs Procrustes there: +0.000, 9/20 pairs, p = 0.96.
   - The ordering correct > shuffled ≈ answer-copy > generic ≫ zero-shot holds under every learner.
2. **Full-dimensional ridge is the best label-free learner, by a small margin.**
   - On in-distribution data it beats Procrustes by +0.025 tv (12/20 pairs, p = 0.03) at 1B and by +0.088 tv at 7B (123 vs 28 discordant items, p = 2e-15).
   - On generic text it gains +0.05 / +0.10 (18/20 pairs).
   - Its gain is also larger at depth 0.9: 0.314 vs 0.254 tv on icl data.
3. **The PCA bottleneck, not the rotation, is what hurts on generic text.** pca_affine (−0.13 / −0.21) and the MLP (−0.04 / −0.10) both go through a PCA projection and lose, in 0–1/20 pairs, while full-dimensional ridge gains. The task-relevant directions are low-variance in generic text, consistent with the output-coverage account.
4. **An MLP adds nothing over a linear map** (+0.000 tv, +0.009 repl on icl data, n.s.). The cross-model relation is essentially linear at this data scale.
5. **A map trained through the recipient is best.**
   - It reaches 0.528 tv at 1B (95% of the recipient's own task vector; +0.075 over Procrustes, 17/20 pairs, p = 0.008) and 0.550 at 7B (82%; +0.142, p = 1e-27).
   - Its zero-shot-input control is 0.053 at 1B and 0.05–0.08 at 7B, so it is a better *translation* of the donor's in-context state, not a task-solving map.
   - It does not remove the 7B asymmetry: OLMo → Qwen reaches 89% of the recipient's own, Qwen → OLMo 68%.

So the Plato's-Key-style rotation is a reasonable but slightly lossy map, and its loss grows with model size. The main result does not depend on it: whether a map transfers in-context task information is set by what its fitting data covers, under every learner tried.

## 5. Discussion

**Interpretation: alignment is local in output space.** A linear map between two models carries a task only if its fitting data covered the region of state space that the task's outputs occupy:
- **Zero-shot prompts** contain no task, so they cover nothing.
- **Generic English text** covers tasks whose answers are ordinary English words (capitals, plurals, past tense). It doesn't cover uppercase strings, single letters, or Spanish and French words.
- **Other tasks' prompts** cover a task only when a sibling task shares its output type (first and last letter).
- **Shuffled-answer prompts of the same task** contain exactly the right answer vocabulary, and recover most of the transfer.
- **A more flexible learner doesn't change this** (Follow-up 4). Ridge, MLP and end-to-end maps all fail on zero-shot data and keep the same ordering of fitting data.

- **Task-free copy prompts over the answer words** cover it too, and recover 65–81% of the transfer. The same prompts over the input words recover nothing (Follow-up 1).

This account was formed after the main experiment. Follow-up 1 then tested it with a prediction that could have failed: input-vocabulary and answer-vocabulary copy maps should differ sharply. They did, in 20/20 pairs. The account is incomplete in one respect: correct demonstrations add a further share (+0.11 to +0.16 at 1B, more at 7B) that output coverage alone does not explain.

**What it means for the PRH.** Two models' representations can be *linked* by a rotation even across families, but that rotation isn't a single global object. Here the "Platonic" alignment is a patchwork of locally aligned regions. Calibrated studies point the same way: after null calibration, mostly local neighbourhood structure survives ([Gröger et al.](https://arxiv.org/abs/2602.14486)). In practice, anyone transferring ICL task vectors, function vectors or keys between models should fit the map on in-distribution prompts. Correct labels are not needed.

**Limitations:**
- **Mostly small models:** the main study uses 0.5–1.7B models with two architecture families. The 7B check is a single cross-family pair, which was strongly asymmetric.
- **Toy tasks:** short, single-token-answer tasks with first-token accuracy as the metric.
- **Map families:** the main results use Procrustes in PCA-128 space with k=4. Follow-up 4 adds ridge, MLP and end-to-end maps with untuned hyperparameters: the inner CV picked ridge alpha = 1, the second-largest value in a 5-point grid, in every icl fit.
- **Pseudoreplication:** the 20 pairs share models, so the pair-level tests are not fully independent. The effects are large, but the p-values should be read as descriptive.
- **Generic baseline:** we scaled it to 216k words. Larger PCA dimensions (above 512) were not tried, and dimension mattered more than data.
- **Imperfect shuffled control:** models still partly perform the task under shuffled demos, so it is not entirely task-free.
- **Novelty is provisional:** the OpenReview and cited-by checks are still to do, and Kwon et al. should be read in full.

**Next steps:**
1. Add more 7B+ pairs, using the standard function-vector task suite, to test whether the asymmetry and the larger "correct-demo" share are general.
2. Find what the remaining correct-demo share is. Fit maps on answer-word copy prompts *plus* other tasks' in-context prompts, and test whether that closes the gap to the in-context map.
3. Run a Plato's Key replication with few-shot versus zero-shot fitting (direction D3 in the literature review).
4. For robotics: test whether in-context adaptation latents of separately trained humanoid controllers can be linked the same way (direction D4).

## Reproducibility

Setup and the full pipeline are in [README.md](README.md). `./reproduce.sh` reruns every experiment, and `./reproduce.sh figures` rebuilds every figure and table from the shipped `results/` on CPU.

| step | script | compute (1× L40S) |
|---|---|---|
| hidden states for the alignment study | `extract.py` | ~1.5 h in total (the Mamba hybrids dominate) |
| alignment vs k, answer controls (RQ1, RQ2) | `analyze.py`, `q2_controls.py` | CPU, minutes |
| transfer experiment (RQ3) | `exp_transfer.py` (tasks: `tasks9.py`) | ~25 min |
| follow-ups 1–3 | `exp_transfer.py --tag vocab / genscale / 7b` | ~1 h |
| follow-up 4 (learned maps) | `exp_learned.py --tag a / b / 7b`, then `make_figures_learned.py` | ~1.1 h |
| figures and statistics | `make_figures.py`, `make_figures_ext.py` | CPU, ~2 min |

Pilot versions of the transfer experiment (`q4_transfer.py`, `q4b_controls.py`) are kept for the record; their conclusions are superseded by `exp_transfer.py`.

**Table A. Per-model accuracy on the 9-task set:**

| model | zero-shot | 4-shot |
|---|---|---|
| Qwen2.5-0.5B | 0.007 | 0.802 |
| Qwen2.5-1.5B | 0.035 | 0.850 |
| Qwen3-0.6B-Base | 0.017 | 0.817 |
| Qwen3-1.7B-Base | 0.011 | 0.854 |
| LFM2-1.2B | 0.026 | 0.819 |
| Qwen2.5-7B | 0.074 | 0.907 |
| OLMo-2-1124-7B | 0.006 | 0.880 |
