"""Q4: is the ICL-induced convergence functional? (Plato's-Key-style patching)

Donor A sees a 4-shot prompt for task t and query q. Recipient B sees only the
zero-shot prompt "q ->", which carries no task information. At B's layer lB we
overwrite the last token's residual state with a map of A's 4-shot state, and check
whether B now outputs the task answer (first answer token, argmax).

Maps (orthogonal Procrustes in PCA-DIM spaces plus a global scale, fit on TRAIN queries only):
  zs         fit on zero-shot states (k=0)                 <- standard PRH-style alignment
  icl_task   fit on 4-shot states of the same task (same number of points as zs)
  icl_pool   fit on 4-shot states of all 5 tasks pooled
  rand       random orthogonal map in icl_pool's PCA spaces (control)
Recipient-only references (not cross-model):
  self_pca   B's own 4-shot state, passed through B's PCA-DIM reconstruction
  self_full  B's own 4-shot state, uncompressed (upper bound)
  none       no patch (zero-shot accuracy, which should be ~0)
Test queries (20%) are never used in any fit.

usage: python q4_transfer.py
"""
import itertools, json, os, random
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import NOUNS, TASKS

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
DEV = os.environ.get("DEV", "cuda")
SMOKE = os.environ.get("SMOKE") == "1"
MODELS = {"qwen25_1p5b": "Qwen/Qwen2.5-1.5B", "qwen3_1p7b": "Qwen/Qwen3-1.7B-Base", "lfm2_1p2b": "LiquidAI/LFM2-1.2B"}
DEPTHS = [0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
if SMOKE:
    MODELS = {k: MODELS[k] for k in ("qwen25_1p5b", "lfm2_1p2b")}; DEPTHS = [0.25, 0.9]
K = 4
DIM = 128
words = sorted(NOUNS)
rs = np.random.default_rng(0)
test_q = set(rs.choice(len(words), size=len(words) // 5, replace=False).tolist())
train_q = [i for i in range(len(words)) if i not in test_q]
test_q = sorted(test_q)


def prompt(task, qi, k):
    q = words[qi]
    if k == 0:
        return f"{q} ->"
    rng = random.Random(f"0-{task}-{qi}")  # same demos as data.build_prompts (nested; first k)
    demos = rng.sample([w for w in words if w != q], 16)[:k]
    f = TASKS[task]
    return "\n".join([f"{a} -> {f(a)}" for a in demos] + [f"{q} ->"])


def load(name):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    m = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.bfloat16).to(DEV).eval()
    return tok, m


def target(tok, p, ans):
    full = tok(p + " " + ans)["input_ids"]; base = len(tok(p)["input_ids"])
    return full[base]


def run(tok, m, prompts, patch_layer=None, patch=None, collect=False, add=False):
    """Forward each prompt (bucketed by length, no padding). Returns argmax ids and,
    if collect, last-token outputs of every decoder layer -> (N, L, d) float32."""
    layers = m.model.layers
    enc = [tok(p)["input_ids"] for p in prompts]
    by_len = defaultdict(list)
    for i, e in enumerate(enc):
        by_len[len(e)].append(i)
    preds = np.zeros(len(prompts), dtype=np.int64)
    st = np.zeros((len(prompts), len(layers), m.config.hidden_size), dtype=np.float32) if collect else None
    cur = {}

    def grab(li):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            cur[li] = o[:, -1, :].float().cpu().numpy()
        return h

    def put(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        o = o.clone()
        if add:
            o[:, -1, :] = o[:, -1, :] + cur["patch"].to(o.dtype)
        else:
            o[:, -1, :] = cur["patch"].to(o.dtype)
        return (o,) + tuple(out[1:]) if isinstance(out, tuple) else o

    hooks = []
    if collect:
        hooks += [layers[i].register_forward_hook(grab(i)) for i in range(len(layers))]
    if patch_layer is not None:
        hooks.append(layers[patch_layer].register_forward_hook(put))
    try:
        with torch.no_grad():
            for L, idx in by_len.items():
                for s in range(0, len(idx), 64):
                    b = idx[s:s + 64]
                    if patch_layer is not None:
                        cur["patch"] = torch.tensor(patch[b], device=DEV)
                    out = m(input_ids=torch.tensor([enc[i] for i in b], device=DEV))
                    preds[b] = out.logits[:, -1].argmax(-1).cpu().numpy()
                    if collect:
                        for li in range(len(layers)):
                            st[b, li] = cur[li]
    finally:
        for h in hooks:
            h.remove()
    return preds, st


def fit_map(XA, XB, dim, random_rot=False):
    muA, muB = XA.mean(0), XB.mean(0)
    _, _, VA = np.linalg.svd(XA - muA, full_matrices=False); VA = VA[:dim]
    _, _, VB = np.linalg.svd(XB - muB, full_matrices=False); VB = VB[:dim]
    A, B = (XA - muA) @ VA.T, (XB - muB) @ VB.T
    if random_rot:
        R, _ = np.linalg.qr(rs.normal(size=(dim, dim)))
    else:
        U, _, Vt = np.linalg.svd(A.T @ B); R = U @ Vt
    s = np.linalg.norm(B, axis=1).mean() / np.linalg.norm(A, axis=1).mean()
    return lambda X: muB + s * ((X - muA) @ VA.T @ R) @ VB


def main():
    os.makedirs("results", exist_ok=True)
    tasks = list(TASKS)[:2] if SMOKE else list(TASKS)
    # 1) collect states: k=0 (all queries) and k=4 (all tasks x queries) for every model
    S = {}
    for name in MODELS:
        tok, m = load(name)
        p0 = [prompt("first_letter", qi, 0) for qi in range(len(words))]
        pk = [prompt(t, qi, K) for t in tasks for qi in range(len(words))]
        _, s0 = run(tok, m, p0, collect=True)
        predk, sk = run(tok, m, pk, collect=True)
        tg = np.array([target(tok, prompt(t, qi, K), TASKS[t](words[qi])) for t in tasks for qi in range(len(words))])
        S[name] = dict(s0=s0, sk=sk.reshape(len(tasks), len(words), *sk.shape[1:]), nL=sk.shape[1],
                       icl_acc=float((predk == tg).mean()))
        print(name, "4-shot acc", round(S[name]["icl_acc"], 3), flush=True)
        del m; torch.cuda.empty_cache()

    rows = []
    for nb in MODELS:  # recipient
        tok, m = load(nb)
        zs_prompts = [prompt(t, qi, 0) for t in tasks for qi in test_q]
        tg = np.array([target(tok, prompt(t, qi, 0), TASKS[t](words[qi])) for t in tasks for qi in test_q])
        pred, _ = run(tok, m, zs_prompts)
        rows.append(dict(A="-", B=nb, depth=None, method="none", acc=float((pred == tg).mean())))
        for d in DEPTHS:
            lb = round(d * S[nb]["nL"]) - 1
            skB = S[nb]["sk"][:, :, lb]
            own = np.concatenate([skB[ti, test_q] for ti in range(len(tasks))])
            pool_B = np.concatenate([skB[ti, train_q] for ti in range(len(tasks))])
            pca_self = fit_map(pool_B, pool_B, DIM)  # identity map through B's PCA-DIM subspace
            for meth, patch in [("self_full", own), ("self_pca", pca_self(own))]:
                pred, _ = run(tok, m, zs_prompts, lb, patch.astype(np.float32))
                rows.append(dict(A=nb, B=nb, depth=d, method=meth, acc=float((pred == tg).mean())))
            tvB = [(skB[ti, train_q] - S[nb]["s0"][train_q, lb]).mean(0) for ti in range(len(tasks))]
            patch = np.concatenate([np.repeat(tvB[ti][None], len(test_q), 0) for ti in range(len(tasks))])
            pred, _ = run(tok, m, zs_prompts, lb, patch.astype(np.float32), add=True)
            rows.append(dict(A=nb, B=nb, depth=d, method="tv_self", acc=float((pred == tg).mean())))
            for na in MODELS:
                if na == nb:
                    continue
                la = round(d * S[na]["nL"]) - 1
                skA = S[na]["sk"][:, :, la]
                donor = np.concatenate([skA[ti, test_q] for ti in range(len(tasks))])
                maps = {
                    "zs": fit_map(S[na]["s0"][train_q, la], S[nb]["s0"][train_q, lb], DIM),
                    "icl_pool": fit_map(np.concatenate([skA[ti, train_q] for ti in range(len(tasks))]), pool_B, DIM),
                    "rand": fit_map(np.concatenate([skA[ti, train_q] for ti in range(len(tasks))]), pool_B, DIM, True),
                }
                for meth, f in maps.items():
                    pred, _ = run(tok, m, zs_prompts, lb, f(donor).astype(np.float32))
                    rows.append(dict(A=na, B=nb, depth=d, method=meth, acc=float((pred == tg).mean())))
                # icl_task: one map per task, same #points as zs
                patch = np.concatenate([fit_map(skA[ti, train_q], skB[ti, train_q], DIM)(skA[ti, test_q])
                                        for ti in range(len(tasks))])
                pred, _ = run(tok, m, zs_prompts, lb, patch.astype(np.float32))
                rows.append(dict(A=na, B=nb, depth=d, method="icl_task", acc=float((pred == tg).mean())))
                # additive task vectors: mean(4-shot - zero-shot) over TRAIN queries, mapped by each map's linear part
                tvA = [ (skA[ti, train_q] - S[na]["s0"][train_q, la]).mean(0) for ti in range(len(tasks)) ]
                for meth, f in [("tv_zs", maps["zs"]), ("tv_icl_pool", maps["icl_pool"]), ("tv_rand", maps["rand"])]:
                    mu = S[na]["s0"][train_q, la].mean(0) if meth == "tv_zs" else np.concatenate([skA[ti, train_q] for ti in range(len(tasks))]).mean(0)
                    lin = lambda v: f(mu[None] + v[None])[0] - f(mu[None])[0]
                    patch = np.concatenate([np.repeat(lin(tvA[ti])[None], len(test_q), 0) for ti in range(len(tasks))])
                    pred, _ = run(tok, m, zs_prompts, lb, patch.astype(np.float32), add=True)
                    rows.append(dict(A=na, B=nb, depth=d, method=meth, acc=float((pred == tg).mean())))
                print(na, "->", nb, d, {r["method"]: round(r["acc"], 3) for r in rows[-7:]}, flush=True)
        del m; torch.cuda.empty_cache()
    json.dump(dict(rows=rows, icl_acc={n: S[n]["icl_acc"] for n in S}, test_q=test_q, dim=DIM, k=K),
              open("results/q4_transfer%s.json" % ("_smoke" if SMOKE else ""), "w"), indent=1)


if __name__ == "__main__":
    main()
