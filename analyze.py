"""Cross-model alignment vs number of in-context examples.

For every model pair, task, k and condition (true / shuffled demos), compare the
two models' last-token representations of the SAME 173 queries:
  * mutual kNN (Huh et al. 2024), k=10, cosine on L2-normalised features,
    maximised over a layer-pair grid, with a permutation null maximised over
    the same grid (so selection bias is in the null too)
  * debiased linear CKA at matched relative depth (best depth reported)
  * held-out orthogonal-Procrustes retrieval (5-fold, PCA-64) at the best
    mutual-kNN layer pair; chance = 1/test-fold size
Also reports each model's ICL accuracy (first answer token).

usage: python analyze.py   (CPU only; reads reps/*.npy)
"""
import glob, itertools, json, os

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "2")
rng = np.random.default_rng(0)
KNN = 10
NPERM = 10
LAYER_STRIDE = 2


def load(name):
    meta = json.load(open(f"reps/{name}.json"))
    H = np.load(f"reps/{name}.npy", mmap_mode="r")
    df = pd.DataFrame(meta["meta"])
    df["correct"] = meta["correct"]
    return H, df


def norm(X):
    X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def knn_idx(X):
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :KNN]


def mknn(a, b):
    """a, b: (N, k) neighbour index arrays."""
    return (a[:, :, None] == b[:, None, :]).sum((1, 2)).mean() / KNN


def permuted_knn(b, perm):
    """Neighbours of B[perm] expressed in the permuted index space."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    return inv[b[perm]]


def cka_debiased(X, Y):
    def hsic(K, L):
        n = K.shape[0]
        K = K.copy(); L = L.copy()
        np.fill_diagonal(K, 0); np.fill_diagonal(L, 0)
        t = (K * L).sum() + K.sum() * L.sum() / ((n - 1) * (n - 2)) - 2 * (K.sum(0) @ L.sum(0)) / (n - 2)
        return t / (n * (n - 3))
    K, L = X @ X.T, Y @ Y.T
    return hsic(K, L) / np.sqrt(hsic(K, K) * hsic(L, L) + 1e-12)


def procrustes_retrieval(X, Y, folds=5, dim=64):
    n = len(X)
    idx = rng.permutation(n)
    accs = []
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        def pca(Z):
            mu = Z[tr].mean(0)
            _, _, Vt = np.linalg.svd(Z[tr] - mu, full_matrices=False)
            P = (Z - mu) @ Vt[:dim].T
            return P / np.linalg.norm(P[tr], axis=1).mean()
        A, B = pca(X), pca(Y)
        U, _, Vt = np.linalg.svd(A[tr].T @ B[tr])
        R = U @ Vt
        At = A[te] @ R; Bt = B[te]
        At /= np.linalg.norm(At, axis=1, keepdims=True); Bt /= np.linalg.norm(Bt, axis=1, keepdims=True)
        accs.append(((At @ Bt.T).argmax(1) == np.arange(len(te))).mean())
    return float(np.mean(accs)), 1.0 / (n // folds)


def main():
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob("reps/*.npy"))
    data = {n: load(n) for n in names}
    acc_rows, rows = [], []
    for n, (H, df) in data.items():
        for (t, c, k), g in df.groupby(["task", "cond", "k"]):
            acc_rows.append(dict(model=n, task=t, cond=c, k=k, acc=g.correct.mean()))
    pd.DataFrame(acc_rows).to_csv("results/accuracy.csv", index=False)

    for na, nb in itertools.combinations(names, 2):
        (HA, dfA), (HB, dfB) = data[na], data[nb]
        LA = list(range(1, HA.shape[1], LAYER_STRIDE)); LB = list(range(1, HB.shape[1], LAYER_STRIDE))
        perms = [rng.permutation(dfA.qi.nunique()) for _ in range(NPERM)]
        for (t, c, k), gA in dfA.groupby(["task", "cond", "k"]):
            gA = gA.sort_values("qi")
            gB = dfB[(dfB.task == t) & (dfB.cond == c) & (dfB.k == k)].sort_values("qi")
            assert (gA.qi.values == gB.qi.values).all()
            XA = {l: norm(np.asarray(HA[gA.index.values, l], dtype=np.float32)) for l in LA}
            XB = {l: norm(np.asarray(HB[gB.index.values, l], dtype=np.float32)) for l in LB}
            kA = {l: knn_idx(XA[l]) for l in LA}; kB = {l: knn_idx(XB[l]) for l in LB}
            grid = np.array([[mknn(kA[a], kB[b]) for b in LB] for a in LA])
            ia, ib = np.unravel_index(grid.argmax(), grid.shape)
            null = [max(mknn(kA[a], permuted_knn(kB[b], p)) for a in LA for b in LB) for p in perms]
            # matched relative depth CKA
            cka = []
            for a in LA:
                b = LB[int(round((a / HA.shape[1]) * (len(LB) - 1)))]
                cka.append(cka_debiased(XA[a], XB[b]))
            ret, chance = procrustes_retrieval(XA[LA[ia]], XB[LB[ib]])
            rows.append(dict(A=na, B=nb, task=t, cond=c, k=k, mknn=grid.max(), mknn_null=float(np.mean(null)),
                             mknn_null95=float(np.quantile(null, 0.95)), layerA=LA[ia], layerB=LB[ib],
                             cka_best=float(np.max(cka)), procrustes_top1=ret, procrustes_chance=chance))
            print(na, nb, t, c, k, f"mknn={grid.max():.3f} null={np.mean(null):.3f} "
                  f"cka={np.max(cka):.3f} ret={ret:.2f}", flush=True)
    pd.DataFrame(rows).to_csv("results/alignment.csv", index=False)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
