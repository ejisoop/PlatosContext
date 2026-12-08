"""Q4b: is the zero-shot map's failure trivial? Two controls for q4_transfer.py.

(1) shuf:   map fit on 4-shot states whose demos have SHUFFLED answers (same format,
            same length, same demo inputs, wrong mapping). If it transfers as well as the
            true-demo map, the effect is about long-context state distribution, not the task.
(2) generic: map fit on last-token states of 3000 WikiText snippets (identical text in both
            models), the way steering-vector transfer papers fit maps. PCA-128 and PCA-512.
            If generic maps also fail on ICL states/vectors, ICL computation lives in a
            subspace general alignment misses. If they work, the zs failure was just
            'fit on the wrong data'.
Reference arms are re-run for comparability: zs, icl_pool, rand, self_full, tv_self.
Each map is evaluated with full-state replacement (repl) and an additive task vector (tv).

usage: python q4b_controls.py
"""
import json, os, random

import numpy as np
import pyarrow.parquet as pq
import torch

from q4_transfer import (MODELS, K, DIM, TASKS, words, test_q, train_q, prompt, load, run, fit_map, target)

DEPTHS = [0.5, 0.6, 0.75, 0.9]
N_GEN = 3000
WIKI = ("/home/eric/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
        "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/validation-00000-of-00001.parquet")


def shuf_prompt(task, qi, k):
    q = words[qi]
    rng = random.Random(f"0-{task}-{qi}")  # same demo inputs as data.build_prompts
    d_in = rng.sample([w for w in words if w != q], 16)[:k]
    f = TASKS[task]
    d_out = [f(w) for w in d_in[1:] + d_in[:1]]  # cyclic shift, as in data.py
    return "\n".join([f"{a} -> {b}" for a, b in zip(d_in, d_out)] + [f"{q} ->"])


def generic_snippets():
    paras = [x.strip() for x in pq.read_table(WIKI).column("text").to_pylist()
             if len(x.split()) >= 40 and not x.strip().startswith("=")]
    r = random.Random(0)
    out = []
    while len(out) < N_GEN:
        w = r.choice(paras).split()
        n = r.randint(8, 40)
        s = r.randint(0, len(w) - n)
        out.append(" ".join(w[s:s + n]))
    return out


def main():
    tasks = list(TASKS)
    gen = generic_snippets()
    S = {}
    for name in MODELS:
        tok, m = load(name)
        _, s0 = run(tok, m, [prompt("first_letter", qi, 0) for qi in range(len(words))], collect=True)
        _, sk = run(tok, m, [prompt(t, qi, K) for t in tasks for qi in range(len(words))], collect=True)
        _, ss = run(tok, m, [shuf_prompt(t, qi, K) for t in tasks for qi in range(len(words))], collect=True)
        _, sg = run(tok, m, gen, collect=True)
        nL = sk.shape[1]
        S[name] = dict(s0=s0, sk=sk.reshape(len(tasks), len(words), *sk.shape[1:]),
                       ss=ss.reshape(len(tasks), len(words), *ss.shape[1:]), sg=sg.astype(np.float16), nL=nL)
        print(name, "collected", flush=True)
        del m; torch.cuda.empty_cache()

    rows = []
    for nb in MODELS:
        tok, m = load(nb)
        zs_prompts = [prompt(t, qi, 0) for t in tasks for qi in test_q]
        tg = np.array([target(tok, prompt(t, qi, 0), TASKS[t](words[qi])) for t in tasks for qi in test_q])

        def acc(patch, lb, add):
            pred, _ = run(tok, m, zs_prompts, lb, patch.astype(np.float32), add=add)
            return float((pred == tg).mean())

        for d in DEPTHS:
            lb = round(d * S[nb]["nL"]) - 1
            skB = S[nb]["sk"][:, :, lb]
            own = np.concatenate([skB[ti, test_q] for ti in range(len(tasks))])
            tvB = [(skB[ti, train_q] - S[nb]["s0"][train_q, lb]).mean(0) for ti in range(len(tasks))]
            rows.append(dict(A=nb, B=nb, depth=d, method="self_full", arm="repl", acc=acc(own, lb, False)))
            rows.append(dict(A=nb, B=nb, depth=d, method="self", arm="tv",
                             acc=acc(np.concatenate([np.repeat(v[None], len(test_q), 0) for v in tvB]), lb, True)))
            for na in MODELS:
                if na == nb:
                    continue
                la = round(d * S[na]["nL"]) - 1
                A, B = S[na], S[nb]
                skA = A["sk"][:, :, la]
                pool = lambda X, l: np.concatenate([X[ti, train_q, l] for ti in range(len(tasks))])
                gA, gB = A["sg"][:, la].astype(np.float32), B["sg"][:, lb].astype(np.float32)
                maps = {
                    "zs": fit_map(A["s0"][train_q, la], B["s0"][train_q, lb], DIM),
                    "icl_pool": fit_map(pool(A["sk"], la), pool(B["sk"], lb), DIM),
                    "shuf_pool": fit_map(pool(A["ss"], la), pool(B["ss"], lb), DIM),
                    "generic128": fit_map(gA, gB, 128),
                    "generic512": fit_map(gA, gB, 512),
                    "rand": fit_map(pool(A["sk"], la), pool(B["sk"], lb), DIM, random_rot=True),
                }
                donor = np.concatenate([skA[ti, test_q] for ti in range(len(tasks))])
                tvA = [(skA[ti, train_q] - A["s0"][train_q, la]).mean(0) for ti in range(len(tasks))]
                for meth, f in maps.items():
                    rows.append(dict(A=na, B=nb, depth=d, method=meth, arm="repl", acc=acc(f(donor), lb, False)))
                    # linear part of the map (translation cancels for a difference vector)
                    lin = [f(v[None])[0] - f(np.zeros_like(v)[None])[0] for v in tvA]
                    patch = np.concatenate([np.repeat(v[None], len(test_q), 0) for v in lin])
                    rows.append(dict(A=na, B=nb, depth=d, method=meth, arm="tv", acc=acc(patch, lb, True)))
                print(na, "->", nb, d, {f'{r["method"]}/{r["arm"]}': round(r["acc"], 2) for r in rows[-12:]}, flush=True)
        del m; torch.cuda.empty_cache()
    os.makedirs("results", exist_ok=True)
    json.dump(dict(rows=rows, test_q=test_q, dim=DIM, k=K, n_gen=N_GEN), open("results/q4b_controls.json", "w"), indent=1)


if __name__ == "__main__":
    main()
