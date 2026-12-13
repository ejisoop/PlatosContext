"""Alignment controls: is the in-context alignment gain more than 'both models encode the same answer'?

(a) Depth profile: mutual-kNN excess (over the analytic chance k/(N-1)) at matched
    relative depth, true vs shuffled demos. If the gain only appears where the
    answer is read out (last layers), it is likely output agreement.
(b) first_letter, answer-residualised: subtract each answer class's mean (26 letters)
    from both models' states before measuring alignment. Any remaining gain over the
    shuffled demos cannot be explained by encoding the answer.
    The same labels (true first letters) are used for every condition, including k=0.

usage: python alignment_controls.py   (CPU; reads reps/*.npy)
"""
import glob, itertools, json, os

import numpy as np
import pandas as pd

from analyze import KNN, knn_idx, load, mknn, norm, permuted_knn
from data import NOUNS

DEPTHS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
rng = np.random.default_rng(1)
words = sorted(NOUNS)
first = np.array([w[0] for w in words])


def states(H, df, task, cond, k, layer):
    g = df[(df.task == task) & (df.cond == cond) & (df.k == k)].sort_values("qi")
    return np.asarray(H[g.index.values, layer], dtype=np.float32)


def resid(X, labels):
    X = X.copy()
    for c in np.unique(labels):
        m = labels == c
        X[m] -= X[m].mean(0)
    return X


def main():
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob("reps/*.npy"))
    data = {n: load(n) for n in names}
    chance = KNN / (len(words) - 1)
    prof, res = [], []
    for na, nb in itertools.combinations(names, 2):
        (HA, dA), (HB, dB) = data[na], data[nb]
        nLA, nLB = HA.shape[1] - 1, HB.shape[1] - 1  # index 0 = embeddings
        for task in ["first_letter", "last_letter", "plural", "spanish", "uppercase"]:
            for cond, k in [("true", 0), ("true", 4), ("shuf", 4), ("true", 16), ("shuf", 16)]:
                for d in DEPTHS:
                    la, lb = max(1, round(d * nLA)), max(1, round(d * nLB))
                    s = mknn(knn_idx(norm(states(HA, dA, task, cond, k, la))),
                             knn_idx(norm(states(HB, dB, task, cond, k, lb))))
                    prof.append(dict(A=na, B=nb, task=task, cond=cond, k=k, depth=d, ex=s - chance))
        # (b) residualised first_letter, max over a layer grid, permutation null over same grid
        LA = list(range(1, nLA + 1, 2)); LB = list(range(1, nLB + 1, 2))
        perms = [rng.permutation(len(words)) for _ in range(10)]
        for cond, k in [("true", 0), ("true", 4), ("shuf", 4), ("true", 16), ("shuf", 16)]:
            for mode in ["raw", "resid"]:
                f = (lambda X: X) if mode == "raw" else (lambda X: resid(X, first))
                kA = {l: knn_idx(norm(f(states(HA, dA, "first_letter", cond, k, l)))) for l in LA}
                kB = {l: knn_idx(norm(f(states(HB, dB, "first_letter", cond, k, l)))) for l in LB}
                best = max(mknn(kA[a], kB[b]) for a in LA for b in LB)
                null = np.mean([max(mknn(kA[a], permuted_knn(kB[b], p)) for a in LA for b in LB) for p in perms])
                res.append(dict(A=na, B=nb, cond=cond, k=k, mode=mode, mknn=best, null=null, ex=best - null))
        print("done", na, nb, flush=True)
    pd.DataFrame(prof).to_csv("results/alignment_depth_profile.csv", index=False)
    pd.DataFrame(res).to_csv("results/alignment_first_letter_resid.csv", index=False)


if __name__ == "__main__":
    main()
