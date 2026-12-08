"""Learned cross-model maps vs the PCA + orthogonal Procrustes (Plato's-Key-style) map.

Same data, folds, depths, patching and arms as exp_transfer.py; only the map learner changes.
Learners (all fit on donor/recipient state pairs from a SOURCE, train folds only):
  procrustes  PCA-128 (512 for generic) + orthogonal rotation + global scale   (baseline, = exp_transfer)
  pca_affine  unconstrained affine map between the same PCA-128 spaces, ridge   (drops orthogonality only)
  ridge       full-dimensional affine ridge regression A -> B, alpha by inner 5-fold CV on held-out MSE
  mlp         PCA-256 -> 1024 GELU -> d_B with a linear skip, AdamW, early stopping on a 10% split
  e2e         affine map trained THROUGH the recipient with cross-entropy on the answer token
              (uses train-fold answer labels; init = ridge). Only for source icl, at --e2e_depth.
Sources: zs, icl, shuf, copy_out (4-shot copy prompts over answer words), generic (WikiText word states).
None of the learners except e2e sees answer labels.
tv arm for any map f: mean_train f(4-shot A) - mean_train f(zero-shot A), per task (= v W for affine maps).
Control for e2e: "repl_zsin" feeds the map the donor's ZERO-SHOT state (no task information); success there
means the map learned the task itself rather than translating the donor's in-context state.

usage: python exp_learned.py [--smoke] [--models ...] [--recipients ...] [--tag NAME]
"""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--models", default="qwen25_0p5b,qwen25_1p5b,qwen3_0p6b,qwen3_1p7b,lfm2_1p2b")
ap.add_argument("--recipients", default="", help="subset of --models used as recipients (to split across GPUs)")
ap.add_argument("--depths", default="0.7,0.8,0.9")
ap.add_argument("--e2e_depth", type=float, default=0.8)
ap.add_argument("--mlp_sources", default="zs,icl,generic")
ap.add_argument("--tag", default="")
args = ap.parse_args()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import exp_transfer as E

E.MODELS = {k: E.ALL[k] for k in args.models.split(",")}
E.DEPTHS = [float(x) for x in args.depths.split(",")]
RECIP = args.recipients.split(",") if args.recipients else list(E.MODELS)
SOURCES = ["zs", "icl", "shuf", "copy_out", "generic"]
MLP_SRC = set(args.mlp_sources.split(","))
DEV = E.DEV
TASK_OF, FOLD, TASKS = E.TASK_OF, E.FOLD, E.TASKS
FOLDS = E.FOLDS
if args.smoke:
    E.DEPTHS, FOLDS_RUN = [0.8], [0]
    E.SNIPS = E.SNIPS[:100]
else:
    FOLDS_RUN = list(range(FOLDS))
T = lambda x: torch.as_tensor(x, device=DEV, dtype=torch.float32)

# ---------------- learners ----------------


def _ridge_solve(X, Y, lam):
    """X (n,p), Y (n,q) centred torch float32 -> W (p,q); dual form when n < p"""
    n, p = X.shape
    Xd, Yd = X.double(), Y.double()
    if n < p:
        K = Xd @ Xd.T
        return (Xd.T @ torch.linalg.solve(K + lam * torch.eye(n, device=DEV, dtype=torch.float64), Yd)).float()
    G = Xd.T @ Xd
    return torch.linalg.solve(G + lam * torch.eye(p, device=DEV, dtype=torch.float64), Xd.T @ Yd).float()


def ridge(XA, XB, alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0), k=5, seed=0):
    """affine ridge A->B, alpha chosen by k-fold held-out MSE. lam = alpha * mean eigenvalue of X^T X."""
    XA, XB = T(XA), T(XB)
    n = len(XA)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(DEV)
    folds = perm.chunk(k)
    err = np.zeros(len(alphas))
    for vi in range(k):
        va = folds[vi]; tr = torch.cat([folds[j] for j in range(k) if j != vi])
        mA, mB = XA[tr].mean(0), XB[tr].mean(0)
        Xc, Yc = XA[tr] - mA, XB[tr] - mB
        scale = (Xc ** 2).sum() / XA.shape[1]
        for ai, a in enumerate(alphas):
            W = _ridge_solve(Xc, Yc, a * scale)
            err[ai] += ((XA[va] - mA) @ W + mB - XB[va]).pow(2).mean().item()
    a = alphas[int(err.argmin())]
    mA, mB = XA.mean(0), XB.mean(0)
    Xc, Yc = XA - mA, XB - mB
    W = _ridge_solve(Xc, Yc, a * (Xc ** 2).sum() / XA.shape[1])
    b = mB - mA @ W
    return W, b, a


def affine_fn(W, b):
    def f(X):
        return (T(X) @ W + b).cpu().numpy()
    return f


def pca_affine(XA, XB, dim=128):
    muA, VA = E.pca(XA, dim); muB, VB = E.pca(XB, dim)
    VA, VB, muA, muB = T(VA), T(VB), T(muA), T(muB)
    M, c, a = ridge(((T(XA) - muA) @ VA.T).cpu().numpy(), ((T(XB) - muB) @ VB.T).cpu().numpy())
    W = VA.T @ M @ VB
    b = muB + c @ VB - muA @ W
    return W, b


class MLP(nn.Module):
    def __init__(self, din, dout, h=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, h), nn.GELU(), nn.Linear(h, dout))
        self.skip = nn.Linear(din, dout)

    def forward(self, x):
        return self.net(x) + self.skip(x)


def mlp(XA, XB, seed=0, steps=3000, bs=1024):
    torch.manual_seed(seed)
    muA, VA = E.pca(XA, 256)
    VA, muA = T(VA), T(muA)
    ZA = (T(XA) - muA) @ VA.T
    sA = ZA.std()
    ZA = ZA / sA
    muB = T(XB).mean(0); YB = T(XB) - muB
    sB = YB.std(); YB = YB / sB
    n = len(ZA)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(DEV)
    nv = max(8, n // 10)
    va, tr = perm[:nv], perm[nv:]
    net = MLP(ZA.shape[1], YB.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, bad = 1e9, None, 0
    g = torch.Generator(device=DEV).manual_seed(seed)
    for s in range(steps):
        b = tr[torch.randint(len(tr), (min(bs, len(tr)),), device=DEV, generator=g)]
        loss = F.mse_loss(net(ZA[b]), YB[b])
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 50 == 49:
            with torch.no_grad():
                v = F.mse_loss(net(ZA[va]), YB[va]).item()
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 8:
                    break
    net.load_state_dict(best_state)
    net.eval()

    def f(X):
        with torch.no_grad():
            Z = ((T(X) - muA) @ VA.T) / sA
            return (net(Z) * sB + muB).cpu().numpy()
    return f


def e2e(tok, m, lb, XA_tr, idx_tr, tg_tr, W0, b0, seed=0, epochs=150, lr=1e-4):
    """train affine map through the recipient: CE of the answer token with the last-token state at layer lb
    replaced by XA W + b. 10% of the train items are held out for early stopping."""
    rng = np.random.default_rng(seed)
    n = len(idx_tr)
    perm = rng.permutation(n); nv = max(8, n // 10)
    va, tr = perm[:nv], perm[nv:]
    enc = [tok(E.ZS[i])["input_ids"] for i in idx_tr]
    W = W0.clone().requires_grad_(True); b = b0.clone().requires_grad_(True)
    opt = torch.optim.Adam([W, b], lr=lr)
    X = T(XA_tr); y = torch.as_tensor(tg_tr, device=DEV)
    cur = {}

    def hook(mod, inp, out):
        o = (out[0] if isinstance(out, tuple) else out).clone()
        o[:, -1, :] = cur["v"].to(o.dtype)
        return (o,) + tuple(out[1:]) if isinstance(out, tuple) else o

    def buckets(sub):
        bk = {}
        for j in sub:
            bk.setdefault(len(enc[j]), []).append(j)
        return list(bk.values())

    def run(sub, train):
        tot, cnt = 0.0, 0
        for grp in buckets(sub):
            g = torch.as_tensor(grp, device=DEV)
            cur["v"] = X[g] @ W + b
            with torch.set_grad_enabled(train):
                logits = m(input_ids=torch.tensor([enc[j] for j in grp], device=DEV)).logits[:, -1].float()
                loss = F.cross_entropy(logits, y[g], reduction="sum")
            if train:
                (loss / len(sub)).backward()
            tot += loss.item(); cnt += len(grp)
        return tot / cnt

    h = m.model.layers[lb].register_forward_hook(hook)
    best, bestWb, bad, hist = 1e9, (W0.clone(), b0.clone()), 0, []
    try:
        for ep in range(epochs):
            opt.zero_grad()
            trl = run(tr, True)
            opt.step()
            v = run(va, False)
            hist.append((trl, v))
            if v < best - 1e-4:
                best, bestWb, bad = v, (W.detach().clone(), b.detach().clone()), 0
            else:
                bad += 1
                if bad >= 8:
                    break
    finally:
        h.remove()
    return bestWb[0], bestWb[1], hist

# ---------------- main ----------------


def main():
    t0 = time.time()
    S = {}
    for name in E.MODELS:
        tok, m = E.load(name)
        lids = E.layer_ids(m)
        pz, sz = E.forward(tok, m, E.ZS, grab=lids)
        pt, st = E.forward(tok, m, E.TRUE, grab=lids)
        _, ss = E.forward(tok, m, E.SHUF, grab=lids)
        _, sc = E.forward(tok, m, E.COPY_OUT, grab=lids)
        keys, sg = E.word_states(tok, m, lids)
        tg = E.targets(tok)
        S[name] = dict(zs=sz, icl=st, shuf=ss, copy_out=sc, gkeys=keys, gen=sg, lids=lids, tg=tg,
                       acc_zs=pz == tg, acc_icl=pt == tg)
        print(f"{name}: collected, 4-shot acc {np.mean(pt == tg):.3f} [{time.time()-t0:.0f}s]", flush=True)
        del m; torch.cuda.empty_cache()

    rows, log = [], []
    GEN = {}

    def rec(A, B, d, f, src, lrn, arm, idx, correct):
        for i, c in zip(idx, correct):
            rows.append((A, B, d, f, src, lrn, arm, TASKS[TASK_OF[i]], int(i), bool(c)))

    for nb in RECIP:
        tok, m = E.load(nb)
        m.requires_grad_(False)
        B = S[nb]; tg = B["tg"]
        for i_d, d in enumerate(E.DEPTHS):
            lb = B["lids"][i_d]
            for f in FOLDS_RUN:
                tr = np.where(FOLD != f)[0]; te = np.where(FOLD == f)[0]

                def evaluate(patch, add, prompts_idx=te):
                    pred, _ = E.forward(tok, m, [E.ZS[i] for i in prompts_idx], patch_layer=lb, patch=patch, add=add, bs=256)
                    return pred == tg[prompts_idx]

                def tv_patch(fn, A, i_d):
                    P = np.zeros((len(te), B["zs"].shape[2]), dtype=np.float32)
                    for ti in range(len(TASKS)):
                        trt = tr[TASK_OF[tr] == ti]
                        P[TASK_OF[te] == ti] = fn(A["icl"][trt, i_d]).mean(0) - fn(A["zs"][trt, i_d]).mean(0)
                    return P

                rec(nb, nb, d, f, "-", "none", "-", te, B["acc_zs"][te])
                rec(nb, nb, d, f, "-", "self", "repl", te, evaluate(B["icl"][te, i_d], False))
                rec(nb, nb, d, f, "-", "self", "tv", te, evaluate(tv_patch(lambda X: X, B, i_d), True))
                for na in E.MODELS:
                    if na == nb:
                        continue
                    A = S[na]
                    tf = time.time()
                    maps = {}
                    for src in SOURCES:
                        if src == "generic":
                            key = (na, nb, d)
                            if key not in GEN:
                                common = sorted(set(A["gkeys"]) & set(B["gkeys"]))
                                ia = {k: j for j, k in enumerate(A["gkeys"])}; ib = {k: j for j, k in enumerate(B["gkeys"])}
                                XA = A["gen"][[ia[k] for k in common], i_d].astype(np.float32)
                                XB = B["gen"][[ib[k] for k in common], i_d].astype(np.float32)
                                g = {"procrustes": E.make_map(XA, XB, 512)[0]}
                                W, b, _ = ridge(XA, XB); g["ridge"] = affine_fn(W, b)
                                g["pca_affine"] = affine_fn(*pca_affine(XA, XB))
                                if "generic" in MLP_SRC:
                                    g["mlp"] = mlp(XA, XB)
                                GEN[key] = g
                            for lrn, fn in GEN[key].items():
                                maps[(src, lrn)] = fn
                            continue
                        XA, XB = A[src][tr, i_d], B[src][tr, i_d]
                        maps[(src, "procrustes")] = E.make_map(XA, XB)[0]
                        W, b, alpha = ridge(XA, XB)
                        maps[(src, "ridge")] = affine_fn(W, b)
                        maps[(src, "pca_affine")] = affine_fn(*pca_affine(XA, XB))
                        if src in MLP_SRC:
                            maps[(src, "mlp")] = mlp(XA, XB)
                        if src == "icl" and abs(d - args.e2e_depth) < 1e-9:
                            We, be, hist = e2e(tok, m, lb, XA, tr, tg[tr], W, b)
                            maps[("icl", "e2e")] = affine_fn(We, be)
                            log.append(dict(A=na, B=nb, depth=d, fold=f, ridge_alpha=alpha, e2e_epochs=len(hist),
                                            e2e_first=hist[0], e2e_best_val=min(h[1] for h in hist)))
                    tfit = time.time() - tf
                    for (src, lrn), fn in maps.items():
                        rec(na, nb, d, f, src, lrn, "repl", te, evaluate(fn(A["icl"][te, i_d]), False))
                        rec(na, nb, d, f, src, lrn, "tv", te, evaluate(tv_patch(fn, A, i_d), True))
                        if lrn == "e2e":  # control: donor ZERO-SHOT state through the trained map
                            rec(na, nb, d, f, src, lrn, "repl_zsin", te, evaluate(fn(A["zs"][te, i_d]), False))
                    print(f"  {na}->{nb} d={d} fold={f}: fit {tfit:.0f}s, total {time.time()-tf:.0f}s [{time.time()-t0:.0f}s]", flush=True)
            print(f"recipient {nb} depth {d} done [{time.time()-t0:.0f}s]", flush=True)
        del m; torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    suffix = "_smoke" if args.smoke else (f"_{args.tag}" if args.tag else "")
    df = pd.DataFrame(rows, columns=["A", "B", "depth", "fold", "source", "learner", "arm", "task", "item", "correct"])
    df.to_parquet(f"results/exp_learned{suffix}.parquet")
    json.dump(dict(models=E.MODELS, recipients=RECIP, depths=E.DEPTHS, e2e_depth=args.e2e_depth, sources=SOURCES,
                   mlp_sources=sorted(MLP_SRC), log=log,
                   acc={n: dict(zs=float(S[n]["acc_zs"].mean()), icl=float(S[n]["acc_icl"].mean())) for n in S}),
              open(f"results/exp_learned{suffix}_meta.json", "w"), indent=1, default=float)
    print("done", len(df), "rows", f"[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
