"""Main experiment: cross-model transfer of in-context task information.

Recipient model B sees only the zero-shot prompt "x ->". At B's layer (relative depth d) we either
  * repl: overwrite the last-token state with a map of donor A's 4-shot state for the same x, or
  * tv:   add a map of A's task vector (mean over TRAIN items of [4-shot state - zero-shot state])
          to B's own zero-shot state. One constant vector per task, so success = B computing the
          function for its own query.
Maps are orthogonal Procrustes in PCA-128 spaces plus a global scale (Plato's-Key style), fit on:
  zs          zero-shot states                     (train-fold items, all tasks)
  icl         4-shot states, true demos            (train-fold items, all tasks)
  icl_loto    4-shot true, OTHER tasks only        (one map per held-out task)
  shuf        4-shot states, shuffled demo answers (train-fold items, all tasks)
  shuf_loto   shuffled, OTHER tasks only
  generic128 / generic512   word-final token states on ~20k WikiText words (same text in both models)
  rand        random orthogonal map in icl's PCA spaces
Optional (--methods), the vocabulary test of the "output coverage" account:
  copy_out    4-shot COPY prompts ("y' -> y'") over the tasks' ANSWER words (train-fold items, all tasks):
              the models are about to emit a task answer, but are not doing the task
  copy_in     the same copy prompts over the tasks' INPUT words
  copy_out_loto / copy_in_loto   the same, without the held-out task's words
Generic maps can be fit on nested subsets of the WikiText snippets (--gen_sizes) to test data scaling.
5-fold CV over items within each task: every item is a test item exactly once.
Item-level correctness is saved to results/exp_transfer.parquet.

usage: python exp_transfer.py [--smoke]                      # main run (results/exp_transfer.parquet)
       python exp_transfer.py --tag vocab --methods zs,icl,shuf,rand,copy_out,copy_in,copy_out_loto,copy_in_loto
       python exp_transfer.py --tag genscale --depths 0.8 --methods icl,generic --gen_sizes 800,2400,8000
       python exp_transfer.py --tag 7b --models qwen25_7b,olmo2_7b --methods ALL_EXT
"""
import argparse, json, os, random, re, time

# project-local model cache (the shared ~/.cache/huggingface was pruned mid-run on 2026-12-06)
os.environ.setdefault("HF_HUB_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tasks9 import build_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--dev", default="cuda")
ap.add_argument("--models", default="", help="comma list of MODELS keys (default: the 5 small models)")
ap.add_argument("--depths", default="", help="comma list of relative depths (default 0.5..0.9)")
ap.add_argument("--methods", default="", help="comma list of map methods; 'generic' = all generic maps; "
                "default = the main run's set; ALL_EXT = main set + copy maps")
ap.add_argument("--gen_sizes", default="", help="comma list of nested snippet counts for generic maps (default 800)")
ap.add_argument("--tag", default="", help="output suffix: results/exp_transfer_{tag}.parquet")
args = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])  # importable with defaults
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
DEV = args.dev

MODELS = {
    "qwen25_0p5b": "Qwen/Qwen2.5-0.5B", "qwen25_1p5b": "Qwen/Qwen2.5-1.5B",
    "qwen3_0p6b": "Qwen/Qwen3-0.6B-Base", "qwen3_1p7b": "Qwen/Qwen3-1.7B-Base",
    "lfm2_1p2b": "LiquidAI/LFM2-1.2B",
}
EXTRA_MODELS = {"qwen25_7b": "Qwen/Qwen2.5-7B", "olmo2_7b": "allenai/OLMo-2-1124-7B"}
BASE_METHODS = ["zs", "icl", "shuf", "rand", "generic", "icl_loto", "shuf_loto"]
COPY_METHODS = ["copy_out", "copy_in", "copy_out_loto", "copy_in_loto"]
DEPTHS = [0.5, 0.6, 0.7, 0.8, 0.9]
K, DIM, FOLDS, N_SNIP = 4, 128, 5, 800
WIKI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "wikitext103_validation.parquet")
GEN_SIZES = [N_SNIP]
ALL = {**MODELS, **EXTRA_MODELS}
if args.smoke:
    MODELS = {k: MODELS[k] for k in ("qwen25_0p5b", "qwen3_0p6b")}
    DEPTHS, N_SNIP, GEN_SIZES = [0.8], 60, [60]
if args.models:
    MODELS = {k: ALL[k] for k in args.models.split(",")}
if args.depths:
    DEPTHS = [float(x) for x in args.depths.split(",")]
if args.gen_sizes:
    GEN_SIZES = [int(x) for x in args.gen_sizes.split(",")]
    N_SNIP = max(GEN_SIZES)
METHODS = (BASE_METHODS if not args.methods else BASE_METHODS + COPY_METHODS if args.methods == "ALL_EXT"
           else args.methods.split(","))
USE_GEN = "generic" in METHODS

# ---------------- data ----------------
T = build_tasks()
TASKS = list(T)
ITEMS = [(t, x, y) for t in TASKS for (x, y) in T[t]]
TASK_OF = np.array([TASKS.index(t) for t, _, _ in ITEMS])
FOLD = np.zeros(len(ITEMS), dtype=int)
for ti, t in enumerate(TASKS):
    idx = np.where(TASK_OF == ti)[0]
    perm = np.random.default_rng(ti).permutation(len(idx))
    FOLD[idx[perm]] = np.arange(len(idx)) % FOLDS


def demo_prompt(i, shuf=False):
    t, x, y = ITEMS[i]
    pool = [p for p in T[t] if p[0] != x]
    demos = random.Random(f"{t}-{x}").sample(pool, K)
    ins = [a for a, _ in demos]
    outs = [b for _, b in demos]
    if shuf:
        outs = outs[1:] + outs[:1]
    return "\n".join([f"{a} -> {b}" for a, b in zip(ins, outs)] + [f"{x} ->"])


ZS = [f"{x} ->" for _, x, _ in ITEMS]
TRUE = [demo_prompt(i) for i in range(len(ITEMS))]
SHUF = [demo_prompt(i, True) for i in range(len(ITEMS))]


def copy_prompt(i, side):
    """4-shot copy prompt over one side (0 = inputs, 1 = answers) of item i's task vocabulary"""
    t, x, y = ITEMS[i]
    q = (x, y)[side]
    pool = sorted({p[side] for p in T[t]} - {q})
    demos = random.Random(f"copy-{side}-{t}-{x}").sample(pool, K)
    return "\n".join([f"{w} -> {w}" for w in demos] + [f"{q} ->"])


COPY_IN = [copy_prompt(i, 0) for i in range(len(ITEMS))]
COPY_OUT = [copy_prompt(i, 1) for i in range(len(ITEMS))]


def snippets():
    paras = [x.strip() for x in pq.read_table(WIKI).column("text").to_pylist()
             if len(x.split()) >= 40 and not x.strip().startswith("=")]
    r = random.Random(0)
    out = []
    for _ in range(N_SNIP):
        w = r.choice(paras).split()
        n = r.randint(20, 40); s = r.randint(0, len(w) - n)
        out.append(" ".join(w[s:s + n]))
    return out


SNIPS = snippets()

# ---------------- model utils ----------------


def load(name):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    m = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.bfloat16).to(DEV).eval()
    return tok, m


def layer_ids(m):
    n = len(m.model.layers)
    return [round(d * n) - 1 for d in DEPTHS]


def forward(tok, m, prompts, grab=(), patch_layer=None, patch=None, add=False, bs=128):
    """Last-token argmax per prompt; optionally collect last-token outputs of layers in `grab`
    (-> (N, len(grab), d) float32) and patch the last token at `patch_layer`."""
    layers = m.model.layers
    enc = [tok(p)["input_ids"] for p in prompts]
    buckets = defaultdict(list)
    for i, e in enumerate(enc):
        buckets[len(e)].append(i)
    preds = np.zeros(len(prompts), dtype=np.int64)
    st = np.zeros((len(prompts), len(grab), m.config.hidden_size), dtype=np.float32) if grab else None
    cur = {}
    hooks = []
    for gi, li in enumerate(grab):
        def h(mod, inp, out, gi=gi):
            o = out[0] if isinstance(out, tuple) else out
            cur[gi] = o[:, -1, :].float().cpu().numpy()
        hooks.append(layers[li].register_forward_hook(h))
    if patch_layer is not None:
        def p(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o = o.clone()
            v = cur["patch"].to(o.dtype)
            o[:, -1, :] = o[:, -1, :] + v if add else v
            return (o,) + tuple(out[1:]) if isinstance(out, tuple) else o
        hooks.append(layers[patch_layer].register_forward_hook(p))
    try:
        with torch.no_grad():
            for L, idx in buckets.items():
                for s in range(0, len(idx), bs):
                    b = idx[s:s + bs]
                    if patch_layer is not None:
                        cur["patch"] = torch.tensor(patch[b], device=DEV)
                    out = m(input_ids=torch.tensor([enc[i] for i in b], device=DEV))
                    preds[b] = out.logits[:, -1].argmax(-1).cpu().numpy()
                    for gi in range(len(grab)):
                        st[b, gi] = cur[gi]
    finally:
        for h in hooks:
            h.remove()
    return preds, st


def word_states(tok, m, lids):
    """States at the last token of each word (words 4..end of each snippet).
    -> keys [(snip, word)], array (N, len(lids), d) float16"""
    layers = m.model.layers
    cur = {}
    hooks = []
    for gi, li in enumerate(lids):
        def h(mod, inp, out, gi=gi):
            cur[gi] = (out[0] if isinstance(out, tuple) else out)[0].float().cpu().numpy()
        hooks.append(layers[li].register_forward_hook(h))
    keys, rows = [], []
    try:
        with torch.no_grad():
            for si, s in enumerate(SNIPS):
                e = tok(s, return_offsets_mapping=True)
                ends = {}
                for ti, (a, b) in enumerate(e["offset_mapping"]):
                    if b > a:
                        ends[b] = ti  # last token ending at char b
                m(input_ids=torch.tensor([e["input_ids"]], device=DEV))
                for wi, mt in enumerate(re.finditer(r"\S+", s)):
                    if wi < 3 or mt.end() not in ends:
                        continue
                    keys.append((si, wi))
                    rows.append(np.stack([cur[g][ends[mt.end()]] for g in range(len(lids))]))
    finally:
        for h in hooks:
            h.remove()
    return keys, np.stack(rows).astype(np.float16)


def targets(tok):
    out = []
    for (t, x, y), p in zip(ITEMS, ZS):
        base = tok(p)["input_ids"]; full = tok(p + " " + y)["input_ids"]
        assert full[:len(base)] == base, (p, y)
        out.append(full[len(base)])
    return np.array(out)

# ---------------- maps ----------------


def pca(X, dim):
    """top-`dim` principal axes, computed on DEV (torch) to keep CPU/GPU-idle time low"""
    mu = X.mean(0)
    Xt = torch.tensor(X - mu, device=DEV, dtype=torch.float32)
    if len(X) <= 30000:
        _, _, Vt = torch.linalg.svd(Xt, full_matrices=False)
        return mu, Vt[:dim].cpu().numpy()
    # many rows (large generic sets): eigendecomposition of the covariance, same axes
    ev, V = torch.linalg.eigh((Xt.T @ Xt).double())
    return mu, V[:, ev.argsort(descending=True)[:dim]].T.float().cpu().numpy()


def make_map(XA, XB, dim=DIM, basesA=None, basesB=None, random_rot=False, rng=None):
    muA, VA = basesA if basesA is not None else pca(XA, dim)
    muB, VB = basesB if basesB is not None else pca(XB, dim)
    A, B = (XA - muA) @ VA.T, (XB - muB) @ VB.T
    if random_rot:
        R, _ = np.linalg.qr(rng.normal(size=(VA.shape[0], VB.shape[0])))
    else:
        U, _, Vt = np.linalg.svd(A.T @ B); R = U @ Vt
    s = np.linalg.norm(B, axis=1).mean() / np.linalg.norm(A, axis=1).mean()
    W = s * VA.T @ R @ VB  # (dA, dB) linear part
    return lambda X: muB + (X - muA) @ W, W

# ---------------- main ----------------


def main():
    t0 = time.time()
    S = {}
    for name in MODELS:
        tok, m = load(name)
        lids = layer_ids(m)
        pz, sz = forward(tok, m, ZS, grab=lids)
        pt, stt = forward(tok, m, TRUE, grab=lids)
        _, ss = forward(tok, m, SHUF, grab=lids)
        tg = targets(tok)
        keys, sg = word_states(tok, m, lids) if USE_GEN else ([], None)
        S[name] = dict(zs=sz, true=stt, shuf=ss, gkeys=keys, gen=sg, lids=lids,
                       acc_zs=(pz == tg), acc_icl=(pt == tg))
        if any(mm.startswith("copy") for mm in METHODS):
            S[name]["cin"] = forward(tok, m, COPY_IN, grab=lids)[1]
            S[name]["cout"] = forward(tok, m, COPY_OUT, grab=lids)[1]
        print(f"{name}: zs acc {np.mean(pz == tg):.3f}  4-shot acc {np.mean(pt == tg):.3f}  "
              f"generic words {len(keys)}  [{time.time()-t0:.0f}s]", flush=True)
        del m; torch.cuda.empty_cache()

    rows = []
    rng = np.random.default_rng(0)
    GMAPS, GB = {}, {}

    def gsel(n, ns):
        """rows of model n's generic set that come from the first ns snippets"""
        return np.array([k[0] < ns for k in S[n]["gkeys"]])

    def gbase(n, i_d, dd, ns):
        if (n, i_d, ns) not in GB:
            GB[(n, i_d, ns)] = pca(S[n]["gen"][gsel(n, ns), i_d].astype(np.float32), 512)
        mu, V = GB[(n, i_d, ns)]
        return mu, V[:dd]

    def record(A, B, d, f, meth, arm, test_idx, correct):
        for i, c in zip(test_idx, correct):
            rows.append((A, B, d, f, meth, arm, TASKS[TASK_OF[i]], int(i), bool(c)))

    for nb in MODELS:
        tok, m = load(nb)
        tg = targets(tok)
        B = S[nb]
        for i_d, d in enumerate(DEPTHS):
            lb = B["lids"][i_d]
            # generic PCA bases for B at this depth (fold-independent)
            gB_all = B["gen"][:, i_d].astype(np.float32) if USE_GEN else None
            for f in range(FOLDS):
                tr = np.where(FOLD != f)[0]; te = np.where(FOLD == f)[0]
                zsB, trueB = B["zs"][:, i_d], B["true"][:, i_d]

                def tv_patch(src_zs, src_true, W=None):
                    """constant per-task vector from TRAIN items, optionally mapped by linear W"""
                    P = np.zeros((len(te), zsB.shape[1]), dtype=np.float32)
                    for ti in range(len(TASKS)):
                        trt = tr[TASK_OF[tr] == ti]
                        v = (src_true[trt] - src_zs[trt]).mean(0)
                        if W is not None:
                            v = v @ W
                        P[TASK_OF[te] == ti] = v
                    return P

                def evaluate(patch, add):
                    pred, _ = forward(tok, m, [ZS[i] for i in te], patch_layer=lb, patch=patch, add=add, bs=256)
                    return pred == tg[te]

                record(nb, nb, d, f, "none", "-", te, B["acc_zs"][te])
                record(nb, nb, d, f, "self", "repl", te, evaluate(trueB[te], False))
                record(nb, nb, d, f, "self", "tv", te, evaluate(tv_patch(zsB, trueB), True))
                for na in MODELS:
                    if na == nb:
                        continue
                    A = S[na]
                    zsA, trueA, shufA = A["zs"][:, i_d], A["true"][:, i_d], A["shuf"][:, i_d]
                    shufB = B["shuf"][:, i_d]
                    maps = {}
                    if "zs" in METHODS:
                        maps["zs"] = make_map(zsA[tr], zsB[tr])
                    if "icl" in METHODS:
                        maps["icl"] = make_map(trueA[tr], trueB[tr])
                    if "shuf" in METHODS:
                        maps["shuf"] = make_map(shufA[tr], shufB[tr])
                    if "rand" in METHODS:
                        maps["rand"] = make_map(trueA[tr], trueB[tr], random_rot=True, rng=rng)
                    for c, key_ in (("copy_out", "cout"), ("copy_in", "cin")):
                        if c in METHODS:
                            maps[c] = make_map(A[key_][tr, i_d], B[key_][tr, i_d])
                    key = (na, nb, d)
                    if USE_GEN and key not in GMAPS:  # fold-independent; PCA bases = each model's generic set
                        common = sorted(set(A["gkeys"]) & set(B["gkeys"]))
                        ia = {k: j for j, k in enumerate(A["gkeys"])}; ib = {k: j for j, k in enumerate(B["gkeys"])}
                        gA_all = A["gen"][[ia[k] for k in common], i_d].astype(np.float32)
                        gB_c = gB_all[[ib[k] for k in common]]
                        snip = np.array([k[0] for k in common])
                        GMAPS[key] = {}
                        for ns in GEN_SIZES:
                            sel = snip < ns
                            sfx = "" if len(GEN_SIZES) == 1 else f"_n{ns}"
                            for dd in (128, 512):
                                GMAPS[key][f"generic{dd}{sfx}"] = make_map(
                                    gA_all[sel], gB_c[sel], dd, basesA=gbase(na, i_d, dd, ns), basesB=gbase(nb, i_d, dd, ns))
                    if USE_GEN:
                        maps.update(GMAPS[key])
                    for meth, (fn, W) in maps.items():
                        record(na, nb, d, f, meth, "repl", te, evaluate(fn(trueA[te]), False))
                        record(na, nb, d, f, meth, "tv", te, evaluate(tv_patch(zsA, trueA, W), True))
                    # leave-one-task-out maps: for each held-out task, fit on other tasks' train items
                    loto = [("icl_loto", trueA, trueB), ("shuf_loto", shufA, shufB)]
                    if "copy_out_loto" in METHODS:
                        loto.append(("copy_out_loto", A["cout"][:, i_d], B["cout"][:, i_d]))
                    if "copy_in_loto" in METHODS:
                        loto.append(("copy_in_loto", A["cin"][:, i_d], B["cin"][:, i_d]))
                    for meth, XA, XB in [l for l in loto if l[0] in METHODS]:
                        rp = np.zeros((len(te), zsB.shape[1]), dtype=np.float32)
                        tp = np.zeros_like(rp)
                        for ti in range(len(TASKS)):
                            trn = tr[TASK_OF[tr] != ti]
                            fn, W = make_map(XA[trn], XB[trn])
                            sel = TASK_OF[te] == ti
                            rp[sel] = fn(trueA[te[sel]])
                            trt = tr[TASK_OF[tr] == ti]
                            tp[sel] = (trueA[trt] - zsA[trt]).mean(0) @ W
                        record(na, nb, d, f, meth, "repl", te, evaluate(rp, False))
                        record(na, nb, d, f, meth, "tv", te, evaluate(tp, True))
            print(f"recipient {nb} depth {d} done [{time.time()-t0:.0f}s]", flush=True)
        del m; torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows, columns=["A", "B", "depth", "fold", "method", "arm", "task", "item", "correct"])
    suffix = "_smoke" if args.smoke else (f"_{args.tag}" if args.tag else "")
    df.to_parquet(f"results/exp_transfer{suffix}.parquet")
    acc = {n: dict(zs=float(S[n]["acc_zs"].mean()), icl=float(S[n]["acc_icl"].mean()),
                   icl_by_task={t: float(S[n]["acc_icl"][TASK_OF == ti].mean()) for ti, t in enumerate(TASKS)},
                   generic_words=len(S[n]["gkeys"])) for n in S}
    json.dump(dict(acc=acc, depths=DEPTHS, k=K, dim=DIM, folds=FOLDS, tasks=TASKS, n_items=len(ITEMS),
                   models=MODELS, methods=METHODS, gen_sizes=GEN_SIZES if USE_GEN else None),
              open(f"results/exp_transfer{suffix}_meta.json", "w"), indent=1)
    print("done", len(df), "rows", f"[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
