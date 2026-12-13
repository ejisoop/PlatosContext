"""Fit and save donor->recipient map checkpoints (depth 0.8, fold 0) for all 20 directed pairs.

For each pair this saves, in checkpoints/maps_d0.8_fold0/<donor>__<recipient>.pt:
  procrustes/<src>  PCA-128 + orthogonal Procrustes + scale, in factored form
                    (muA, VA, muB, VB, R, s), for src in zs, icl, shuf, copy_out, copy_in
  ridge/icl         full affine map (W, b), alpha chosen by inner CV
  e2e/icl           affine map trained through the frozen recipient (same procedure as exp_learned.py)
Large matrices are stored in float16. Each saved map is then RELOADED from disk and evaluated on the
held-out fold-0 items (task-vector and state-replacement arms), so results/checkpoint_check.csv reports
the accuracy that the checkpoints themselves give.

usage: python save_maps.py            (about 5-10 min on one L40S)
load:  from save_maps import load_map; f = load_map(path, "procrustes/icl"); XB = f(XA)
"""
import os, sys, time

import numpy as np
import torch

DEPTH, FOLD_ID = 0.8, 0
OUT = f"checkpoints/maps_d{DEPTH}_fold{FOLD_ID}"


def load_map(path, key):
    """returns f: (n, d_A) float32 numpy -> (n, d_B) float32 numpy"""
    c = torch.load(path, map_location="cpu")[key]
    g = {k: (v.float().numpy() if torch.is_tensor(v) else v) for k, v in c.items()}
    if key.startswith("procrustes/"):
        W = g["s"] * g["VA"].T @ g["R"] @ g["VB"]
        return lambda X: g["muB"] + (X - g["muA"]) @ W
    return lambda X: X @ g["W"] + g["b"]


def main():
    sys.argv = [sys.argv[0]]  # exp_learned parses its own (default) arguments at import
    import pandas as pd
    import exp_transfer as E
    import exp_learned as L

    E.MODELS = {k: E.ALL[k] for k in ["qwen25_0p5b", "qwen25_1p5b", "qwen3_0p6b", "qwen3_1p7b", "lfm2_1p2b"]}
    E.DEPTHS = [DEPTH]
    TASK_OF, FOLD, TASKS = E.TASK_OF, E.FOLD, E.TASKS
    tr = np.where(FOLD != FOLD_ID)[0]; te = np.where(FOLD == FOLD_ID)[0]
    h16 = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32)).half()
    os.makedirs(OUT, exist_ok=True); os.makedirs("results", exist_ok=True)
    t0 = time.time()

    S = {}
    for n in E.MODELS:
        tok, m = E.load(n)
        lids = E.layer_ids(m)
        st = {}
        for src, P in [("zs", E.ZS), ("icl", E.TRUE), ("shuf", E.SHUF), ("copy_out", E.COPY_OUT), ("copy_in", E.COPY_IN)]:
            st[src] = E.forward(tok, m, P, grab=lids)[1][:, 0]
        S[n] = dict(st=st, lid=lids[0], tg=E.targets(tok))
        print(f"{n}: states [{time.time()-t0:.0f}s]", flush=True)
        del m; torch.cuda.empty_cache()

    rows = []
    for nb in E.MODELS:
        tok, m = E.load(nb)
        m.requires_grad_(False)
        B = S[nb]; lb, tg = B["lid"], B["tg"]

        def evaluate(patch, add):
            pred, _ = E.forward(tok, m, [E.ZS[i] for i in te], patch_layer=lb, patch=patch, add=add, bs=256)
            return float(np.mean(pred == tg[te]))

        def tv_patch(fn, A):
            P = np.zeros((len(te), B["st"]["zs"].shape[1]), dtype=np.float32)
            for ti in range(len(TASKS)):
                trt = tr[TASK_OF[tr] == ti]
                P[TASK_OF[te] == ti] = fn(A["st"]["icl"][trt]).mean(0) - fn(A["st"]["zs"][trt]).mean(0)
            return P

        own = lambda X: X
        rows.append((nb, nb, "own", "repl", evaluate(B["st"]["icl"][te], False)))
        rows.append((nb, nb, "own", "tv", evaluate(tv_patch(own, B), True)))
        for na in E.MODELS:
            if na == nb:
                continue
            A = S[na]; ck = {}
            for src in ["zs", "icl", "shuf", "copy_out", "copy_in"]:
                XA, XB = A["st"][src][tr], B["st"][src][tr]
                muA, VA = E.pca(XA, E.DIM); muB, VB = E.pca(XB, E.DIM)
                a, b = (XA - muA) @ VA.T, (XB - muB) @ VB.T
                U, _, Vt = np.linalg.svd(a.T @ b)
                s = np.linalg.norm(b, axis=1).mean() / np.linalg.norm(a, axis=1).mean()
                ck[f"procrustes/{src}"] = dict(muA=h16(muA), VA=h16(VA), muB=h16(muB), VB=h16(VB),
                                               R=h16(U @ Vt), s=float(s))
            XA, XB = A["st"]["icl"][tr], B["st"]["icl"][tr]
            W, b, alpha = L.ridge(XA, XB)
            ck["ridge/icl"] = dict(W=W.half().cpu(), b=b.half().cpu(), alpha=float(alpha))
            We, be, hist = L.e2e(tok, m, lb, XA, tr, tg[tr], W, b)
            ck["e2e/icl"] = dict(W=We.half().cpu(), b=be.half().cpu(), epochs=len(hist))
            path = f"{OUT}/{na}__{nb}.pt"
            torch.save(ck, path)
            for key in ck:  # evaluate the map as reloaded from disk
                fn = load_map(path, key)
                rows.append((na, nb, key, "repl", evaluate(fn(A["st"]["icl"][te]).astype(np.float32), False)))
                rows.append((na, nb, key, "tv", evaluate(tv_patch(fn, A).astype(np.float32), True)))
            print(f"  {na}->{nb}: saved {os.path.getsize(path)/1e6:.0f} MB [{time.time()-t0:.0f}s]", flush=True)
        del m; torch.cuda.empty_cache()

    df = pd.DataFrame(rows, columns=["A", "B", "map", "arm", "acc"])
    df.to_csv("results/checkpoint_check.csv", index=False)
    print(df[df.A != df.B].groupby(["map", "arm"]).acc.mean().unstack().round(3))
    print("done", f"[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
