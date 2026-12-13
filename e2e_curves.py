"""Training / validation curves for the end-to-end (e2e) map of exp_learned.py.

exp_learned.py trains an affine donor->recipient map through the frozen recipient (cross-entropy on the
answer token) with early stopping, but logs only the stopping epoch. This script re-runs that training for
all 20 directed pairs (source = 4-shot states, depth 0.8, fold 0) for a FIXED number of epochs and records,
after every full-batch Adam step:
  train CE (90% of the training items), validation CE (the 10% early-stopping split),
  test accuracy (state replacement on the held-out fold-0 items), and the early-stopping epoch
  exp_learned.py would have chosen (patience 8 on validation CE).
Epoch 0 is the ridge initialisation (no gradient step yet).

usage: python e2e_curves.py [--epochs 40]   -> results/e2e_curves.parquet
"""
import argparse, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--depth", type=float, default=0.8)
ap.add_argument("--fold", type=int, default=0)
args = ap.parse_args()

sys.argv = [sys.argv[0]]  # exp_learned parses its own (default) arguments at import
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import exp_transfer as E
import exp_learned as L

E.MODELS = {k: E.ALL[k] for k in ["qwen25_0p5b", "qwen25_1p5b", "qwen3_0p6b", "qwen3_1p7b", "lfm2_1p2b"]}
E.DEPTHS = [args.depth]
DEV, T = E.DEV, L.T
TASK_OF, FOLD = E.TASK_OF, E.FOLD
tr_all = np.where(FOLD != args.fold)[0]
te = np.where(FOLD == args.fold)[0]


def main():
    t0 = time.time()
    S = {}
    for n in E.MODELS:
        tok, m = E.load(n)
        lids = E.layer_ids(m)
        _, sz = E.forward(tok, m, E.ZS, grab=lids)
        _, st = E.forward(tok, m, E.TRUE, grab=lids)
        S[n] = dict(zs=sz[:, 0], icl=st[:, 0], lid=lids[0], tg=E.targets(tok))
        print(f"{n}: states [{time.time()-t0:.0f}s]", flush=True)
        del m; torch.cuda.empty_cache()

    rows = []
    for nb in E.MODELS:
        tok, m = E.load(nb)
        m.requires_grad_(False)
        B = S[nb]; lb = B["lid"]
        enc = {i: tok(E.ZS[i])["input_ids"] for i in range(len(E.ZS))}
        cur = {}

        def hook(mod, inp, out):
            o = (out[0] if isinstance(out, tuple) else out).clone()
            o[:, -1, :] = cur["v"].to(o.dtype)
            return (o,) + tuple(out[1:]) if isinstance(out, tuple) else o

        h = m.model.layers[lb].register_forward_hook(hook)
        try:
            for na in E.MODELS:
                if na == nb:
                    continue
                A = S[na]
                # identical split to exp_learned.e2e (seed 0): 10% of the training items for early stopping
                rng = np.random.default_rng(0)
                perm = rng.permutation(len(tr_all)); nv = max(8, len(tr_all) // 10)
                va, trn = tr_all[perm[:nv]], tr_all[perm[nv:]]
                W0, b0, _ = L.ridge(A["icl"][tr_all], B["icl"][tr_all])
                W = W0.clone().requires_grad_(True); b = b0.clone().requires_grad_(True)
                opt = torch.optim.Adam([W, b], lr=1e-4)
                y = torch.as_tensor(B["tg"], device=DEV)

                def run(idx, train=False):
                    """mean CE and accuracy over items idx (prompts bucketed by length, no padding)"""
                    bk = {}
                    for i in idx:
                        bk.setdefault(len(enc[i]), []).append(i)
                    tot, corr = 0.0, 0
                    for grp in bk.values():
                        g = torch.as_tensor(grp, device=DEV)
                        cur["v"] = T(A["icl"][grp]) @ W + b
                        with torch.set_grad_enabled(train):
                            lg = m(input_ids=torch.tensor([enc[i] for i in grp], device=DEV)).logits[:, -1].float()
                            loss = F.cross_entropy(lg, y[g], reduction="sum")
                        if train:
                            (loss / len(idx)).backward()
                        tot += loss.item(); corr += (lg.argmax(-1) == y[g]).sum().item()
                    return tot / len(idx), corr / len(idx)

                best, bad, stop = 1e9, 0, None
                for ep in range(args.epochs + 1):
                    if ep > 0:
                        opt.zero_grad(); trl, tra = run(trn, True); opt.step()
                    else:
                        trl, tra = run(trn)
                    vl, vacc = run(va)
                    tel, tea = run(te)
                    if stop is None and ep > 0:  # exp_learned's rule: patience 8 on validation CE
                        if vl < best - 1e-4:
                            best, bad = vl, 0
                        else:
                            bad += 1
                            if bad >= 8:
                                stop = ep
                    rows.append(dict(A=na, B=nb, epoch=ep, train_ce=trl, train_acc=tra, val_ce=vl, val_acc=vacc,
                                     test_ce=tel, test_acc=tea))
                rows_pair = [r for r in rows if r["A"] == na and r["B"] == nb]
                bestep = int(np.argmin([r["val_ce"] for r in rows_pair[1:]])) + 1
                for r in rows_pair:
                    r["stop_epoch"] = stop if stop is not None else args.epochs
                    r["best_val_epoch"] = bestep
                print(f"  {na}->{nb}: test acc ep0 {rows_pair[0]['test_acc']:.3f} -> best-val ep{bestep} "
                      f"{rows_pair[bestep]['test_acc']:.3f}; stop {stop} [{time.time()-t0:.0f}s]", flush=True)
        finally:
            h.remove()
        del m; torch.cuda.empty_cache()

    pd.DataFrame(rows).to_parquet("results/e2e_curves.parquet")
    print("done", len(rows), "rows", f"[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
