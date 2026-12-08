"""Extract last-token hidden states (all layers) + first-token ICL accuracy.

Prompts are bucketed by exact token length so no padding is ever used
(hybrid/SSM models do not handle left padding cleanly).

usage: python extract.py MODEL_ID OUT_NAME [--limit N] [--bs 32]
"""
import argparse, json, os, time
os.environ.setdefault("HF_HUB_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import build_prompts

torch.set_num_threads(2)

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("name")
ap.add_argument("--limit", type=int, default=0, help="only first N prompts (sizing run)")
ap.add_argument("--bs", type=int, default=32)
args = ap.parse_args()

os.makedirs("reps", exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()

P = build_prompts()
if args.limit:
    P = P[: args.limit]

enc = [tok(p["prompt"])["input_ids"] for p in P]
# target = first token of " answer" (answer follows "->" with a space)
tgt = []
for p in P:
    full = tok(p["prompt"] + " " + p["answer"])["input_ids"]
    base = len(tok(p["prompt"])["input_ids"])
    tgt.append(full[base] if len(full) > base else -1)

buckets = defaultdict(list)
for i, ids in enumerate(enc):
    buckets[len(ids)].append(i)

H = None
correct = np.zeros(len(P), dtype=bool)
t0 = time.time()
with torch.no_grad():
    for L, idxs in sorted(buckets.items()):
        for s in range(0, len(idxs), args.bs):
            b = idxs[s : s + args.bs]
            x = torch.tensor([enc[i] for i in b], device="cuda")
            o = model(input_ids=x, output_hidden_states=True)
            hs = torch.stack([h[:, -1, :] for h in o.hidden_states], 1)  # (B, L+1, d)
            if H is None:
                H = np.zeros((len(P), hs.shape[1], hs.shape[2]), dtype=np.float16)
            H[b] = hs.float().cpu().numpy().astype(np.float16)
            pred = o.logits[:, -1, :].argmax(-1).cpu().numpy()
            correct[b] = pred == np.array([tgt[i] for i in b])

dt = time.time() - t0
np.save(f"reps/{args.name}.npy", H)
meta = [{k: p[k] for k in ("task", "cond", "k", "qi")} for p in P]
json.dump(dict(model=args.model, meta=meta, correct=correct.tolist(), seconds=dt,
               n_layers=H.shape[1], dim=H.shape[2]), open(f"reps/{args.name}.json", "w"))
print(f"{args.name}: {len(P)} prompts, H={H.shape}, {dt:.1f}s, "
      f"peak GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
# quick accuracy table
acc = defaultdict(list)
for m, c in zip(meta, correct):
    acc[(m["task"], m["cond"], m["k"])].append(c)
for key in sorted(acc):
    print(key, f"{np.mean(acc[key]):.2f}")
