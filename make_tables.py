"""All result tables and statistical tests, from the files in results/. CPU only, about 1 minute.

results/summary_tables.md          alignment study (mutual-kNN vs k, gain by depth, answer residualisation) and
                                   the main transfer experiment (accuracy by depth, paired Wilcoxon tests,
                                   per-task transfer, donor x recipient matrix, per-model accuracy)
results/summary_tables_ext.md      vocabulary (copy-prompt) maps, generic-text scaling, 7B pair (McNemar tests)
results/summary_tables_learned.md  learned maps vs PCA + Procrustes (1B and 7B)

usage: python make_tables.py
"""
import glob, json, os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


def table(md, df, title):
    md.append(f"\n### {title}\n\n" + df.to_markdown() + "\n")


def load_transfer(tag):
    d = pd.read_parquet(f"results/exp_transfer_{tag}.parquet")
    pair = d[d.A != d.B].groupby(["A", "B", "depth", "method", "arm"]).correct.mean().rename("acc").reset_index()
    own = d[(d.A == d.B) & (d.method == "self")].groupby(["B", "depth", "arm"]).correct.mean().rename("own").reset_index()
    return d, pair, own


def tests(pair, depth, comps):
    """paired Wilcoxon signed-rank tests over directed model pairs"""
    out = []
    pb = pair[pair.depth == depth]
    for arm in ["tv", "repl"]:
        q = pb[pb.arm == arm].pivot_table(index=["A", "B"], columns="method", values="acc")
        for x, y in comps:
            diff = q[x] - q[y]
            st = wilcoxon(q[x], q[y]) if len(diff) >= 6 and (diff != 0).any() else None
            out.append(dict(arm=arm, comparison=f"{x} − {y}", mean_diff=round(diff.mean(), 3),
                            pairs_positive=f"{int((diff > 0).sum())}/{len(diff)}",
                            wilcoxon_p=f"{st.pvalue:.1e}" if st else "n/a"))
    return pd.DataFrame(out).set_index("arm")


# =================================================================== 1. alignment + main transfer
md = []
a = pd.read_csv("results/alignment.csv")
a["ex"] = a.mknn - a.mknn_null
table(md, a.pivot_table(index="task", columns=["cond", "k"], values="ex").round(3),
      "Alignment (mutual-kNN above null), mean over 10 pairs")
p = pd.read_csv("results/alignment_depth_profile.csv")
p["c"] = p.cond + p.k.astype(str)
w = p.pivot_table(index=["A", "B", "task", "depth"], columns="c", values="ex").reset_index()
w["gain"] = w["true4"] - w["shuf4"]
table(md, w.pivot_table(index="depth", columns="task", values="gain").round(3), "Alignment gain (true − shuffled, k=4) by depth")
r = pd.read_csv("results/alignment_first_letter_resid.csv")
r["c"] = r.cond + "_k" + r.k.astype(str)
table(md, r.pivot_table(index="mode", columns="c", values="ex").round(3), "first_letter: raw vs answer-residualised alignment")

d = pd.read_parquet("results/exp_transfer.parquet")
meta = json.load(open("results/exp_transfer_meta.json"))
cross = d[d.A != d.B]
own = d[(d.A == d.B) & (d.method == "self")]
pair = cross.groupby(["A", "B", "depth", "method", "arm"]).correct.mean().rename("acc").reset_index()
ownp = own.groupby(["B", "depth", "arm"]).correct.mean().rename("own").reset_index()
tab = pair.pivot_table(index=["arm", "depth"], columns="method", values="acc").join(ownp.groupby(["arm", "depth"]).own.mean())
table(md, tab.round(3), "Transfer accuracy by depth (mean over 20 directed pairs); own = recipient's own state/vector")
tvm = pair[(pair.method == "icl") & (pair.arm == "tv")].groupby("depth").acc.mean()
best = float(tvm.idxmax())
md.append(f"\nBest depth for task-vector transfer with the icl map: **{best}**\n")
pb = pair[pair.depth == best]
rows = []
for arm in ["tv", "repl"]:
    q = pb[pb.arm == arm].pivot_table(index=["A", "B"], columns="method", values="acc")
    for x, y in [("icl", "shuf"), ("shuf", "icl_loto"), ("icl_loto", "zs"), ("shuf", "generic512"),
                 ("generic512", "generic128"), ("icl_loto", "generic512"), ("icl", "rand")]:
        diff = q[x] - q[y]
        st = wilcoxon(q[x], q[y]) if (diff != 0).any() else None
        rows.append(dict(arm=arm, comparison=f"{x} − {y}", mean_diff=round(diff.mean(), 3),
                         pairs_positive=f"{int((diff > 0).sum())}/{len(diff)}", wilcoxon_p=f"{st.pvalue:.1e}" if st else "n/a"))
table(md, pd.DataFrame(rows).set_index("arm"), f"Paired comparisons over 20 directed model pairs at depth {best}")
ct = cross[(cross.depth == best) & (cross.arm == "tv")].groupby(["task", "method"]).correct.mean().unstack()
ot = own[(own.depth == best) & (own.arm == "tv")].groupby("task").correct.mean()
icl_acc = pd.DataFrame({n: v["icl_by_task"] for n, v in meta["acc"].items()}).mean(axis=1)
order = ct["icl"].sort_values(ascending=False).index
table(md, ct.join(ot.rename("own_tv")).join(icl_acc.rename("donor_4shot_acc")).loc[order].round(3),
      f"Per-task task-vector transfer at depth {best}")
mm = pb[(pb.arm == "tv") & (pb.method == "icl")].merge(ownp[(ownp.arm == "tv") & (ownp.depth == best)][["B", "own"]], on="B")
mm["norm"] = mm.acc / mm.own
names = list(meta["acc"])
table(md, mm.pivot_table(index="A", columns="B", values="norm").reindex(index=names, columns=names).round(2),
      "Donor × recipient: icl-map task-vector transfer / recipient's own")
table(md, pd.DataFrame({n: {k: v for k, v in meta["acc"][n].items() if k != "icl_by_task"} for n in names}).T.round(3),
      "Per-model accuracy (zero-shot, 4-shot) and # generic words")
open("results/summary_tables.md", "w").write("# Summary tables (generated by make_tables.py)\n" + "\n".join(md))

# =================================================================== 2. follow-ups: vocabulary, generic scaling, 7B
md = ["# Follow-up experiments: tables\n\nGenerated by `make_tables.py`. Accuracies are means over directed model pairs; "
      "`own` = the recipient's own 4-shot state (repl) or task vector (tv).\n"]
d, pair, own = load_transfer("vocab")
tab = pair.pivot_table(index=["arm", "depth"], columns="method", values="acc").join(own.groupby(["arm", "depth"]).own.mean())
table(md, tab.round(3), "Vocabulary test: transfer accuracy by depth (20 directed pairs)")
table(md, tests(pair, 0.8, [("copy_out", "copy_in"), ("copy_out", "shuf"), ("icl", "copy_out"),
                            ("copy_out_loto", "copy_in_loto"), ("copy_out", "copy_out_loto"), ("copy_in", "zs")]),
      "Vocabulary test: paired comparisons at depth 0.8 (20 directed pairs)")
ct = d[(d.A != d.B) & (d.depth == 0.8)].groupby(["arm", "task", "method"]).correct.mean().unstack()
table(md, ct[["icl", "shuf", "copy_out", "copy_out_loto", "copy_in", "zs"]].round(3), "Vocabulary test: per task at depth 0.8")

d, pair, own = load_transfer("genscale")
gmeta = json.load(open("results/exp_transfer_genscale_meta.json"))
sizes = gmeta["gen_sizes"]
words = gmeta["acc"][next(iter(gmeta["acc"]))]["generic_words"]
wps = words / max(sizes)  # nested subsets of the same snippets
rows = []
for arm in ["tv", "repl"]:
    for dd in [128, 512]:
        for n in sizes:
            g = pair[(pair.method == f"generic{dd}_n{n}") & (pair.arm == arm)].acc
            rows.append(dict(arm=arm, dim=dd, snippets=n, words=round(n * wps), acc=round(g.mean(), 3)))
table(md, pd.DataFrame(rows).set_index(["arm", "dim"]), f"Generic-text scaling at depth 0.8 (total {words} words)")
big = f"generic512_n{max(sizes)}"
table(md, tests(pair, 0.8, [("icl", big), (big, f"generic512_n{min(sizes)}"), (big, f"generic128_n{max(sizes)}")]),
      "Generic scaling: paired comparisons (20 directed pairs)")

d, pair, own = load_transfer("7b")
m7 = json.load(open("results/exp_transfer_7b_meta.json"))
M = ["icl", "shuf", "copy_out", "generic512", "icl_loto", "copy_in", "zs", "rand"]
tab = pair.pivot_table(index=["arm", "depth"], columns="method", values="acc").join(own.groupby(["arm", "depth"]).own.mean())
table(md, tab.round(3), "7B pair: transfer accuracy by depth (mean of 2 directed pairs)")
per = pair.merge(own, on=["B", "depth", "arm"])
table(md, per[per.method.isin(M)].pivot_table(index=["arm", "depth", "A", "B"], columns="method", values="acc").round(3),
      "7B pair: each direction")
rows = []
dd = d[(d.A != d.B) & (d.depth == 0.8)]
for arm in ["tv", "repl"]:
    w = dd[dd.arm == arm].pivot_table(index=["A", "B", "item"], columns="method", values="correct")
    for x, y in [("icl", "shuf"), ("shuf", "generic512"), ("copy_out", "copy_in"), ("icl", "zs")]:
        b, c = int(((w[x] == 1) & (w[y] == 0)).sum()), int(((w[x] == 0) & (w[y] == 1)).sum())
        rows.append(dict(arm=arm, comparison=f"{x} − {y}", mean_diff=round((w[x] - w[y]).mean(), 3),
                         only_x=b, only_y=c, p=f"{binomtest(b, b + c).pvalue:.1e}" if b + c else "n/a"))
table(md, pd.DataFrame(rows).set_index("arm"), "7B pair: exact McNemar tests over items (both directions pooled), depth 0.8")
table(md, pd.DataFrame({n: {k: v for k, v in m7["acc"][n].items() if k != "icl_by_task"} for n in m7["acc"]}).T.round(3),
      "7B models: zero-shot / 4-shot accuracy")
open("results/summary_tables_ext.md", "w").write("\n".join(md))

# =================================================================== 3. learned maps
LEARN = ["procrustes", "pca_affine", "ridge", "mlp", "e2e"]
SRC = ["zs", "generic", "copy_out", "shuf", "icl"]
md = ["# Learned maps vs PCA + Procrustes: tables\n\nGenerated by `make_tables.py` from `results/exp_learned_*.parquet`. "
      "`own` = recipient's own 4-shot state (repl) or task vector (tv). Learners other than `e2e` see no answer labels.\n"]


def load_learned(files):
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pair = d[d.A != d.B].groupby(["A", "B", "depth", "source", "learner", "arm"]).correct.mean().rename("acc").reset_index()
    own = d[(d.A == d.B) & (d.learner == "self")].groupby(["B", "depth", "arm"]).correct.mean().rename("own").reset_index()
    return d, pair, own


small = sorted(f for f in glob.glob("results/exp_learned_*.parquet") if not f.endswith(("_7b.parquet", "_smoke.parquet")))
d, pair, own = load_learned(small)
npairs = pair[["A", "B"]].drop_duplicates().shape[0]
D = 0.8
for arm in ["tv", "repl"]:
    t = pair[pair.arm == arm].pivot_table(index=["depth", "source"], columns="learner", values="acc")
    t = t[[l for l in LEARN if l in t.columns]].join(own[own.arm == arm].groupby("depth").own.mean(), on="depth")
    table(md, t.round(3), f"{arm}: accuracy by depth, fitting data and learner (mean over {npairs} pairs)")
rows = []
pb = pair[pair.depth == D]
for arm in ["tv", "repl"]:
    for s in SRC:
        q = pb[(pb.arm == arm) & (pb.source == s)].pivot_table(index=["A", "B"], columns="learner", values="acc")
        for lrn in LEARN[1:]:
            if lrn not in q:
                continue
            diff = q[lrn] - q["procrustes"]
            st = wilcoxon(q[lrn], q["procrustes"]) if (diff != 0).any() else None
            rows.append(dict(arm=arm, source=s, comparison=f"{lrn} − procrustes", mean_diff=round(diff.mean(), 3),
                             pairs_positive=f"{int((diff > 0).sum())}/{len(diff)}", wilcoxon_p=f"{st.pvalue:.1e}" if st else "n/a"))
table(md, pd.DataFrame(rows).set_index(["arm", "source"]), f"Each learner vs the Procrustes baseline at depth {D} ({npairs} pairs)")
c = pair[(pair.learner == "e2e")].groupby(["arm"]).acc.mean()
table(md, c.round(3).to_frame("acc"), "e2e map (depth 0.8): repl_zsin = donor zero-shot state fed through the trained map (task-free input)")
lg = pd.DataFrame([l for f in small for l in json.load(open(f.replace(".parquet", "_meta.json")))["log"]])
if len(lg):
    table(md, lg.ridge_alpha.value_counts().rename_axis("alpha").rename("fits").to_frame(), "Ridge alpha chosen by inner CV (icl source, depth 0.8)")
    table(md, lg[["e2e_epochs", "e2e_best_val"]].describe().round(3), "e2e training: epochs run and best held-out CE")

d, pair, own = load_learned(["results/exp_learned_7b.parquet"])
for arm in ["tv", "repl"]:
    t = pair[pair.arm == arm].pivot_table(index=["depth", "source"], columns="learner", values="acc")
    t = t[[l for l in LEARN if l in t.columns]].join(own[own.arm == arm].groupby("depth").own.mean(), on="depth")
    table(md, t.round(3), f"7B pair (Qwen2.5-7B ↔ OLMo-2-7B), {arm}: mean of both directions")
dd = d[(d.A != d.B) & (d.depth == 0.8)]
rows = []
for arm in ["tv", "repl"]:
    for s in SRC:
        w = dd[(dd.arm == arm) & (dd.source == s)].pivot_table(index=["A", "B", "item"], columns="learner", values="correct")
        for lrn in LEARN[1:]:
            if lrn not in w:
                continue
            b_, c_ = int(((w[lrn] == 1) & (w.procrustes == 0)).sum()), int(((w[lrn] == 0) & (w.procrustes == 1)).sum())
            rows.append(dict(arm=arm, source=s, comparison=f"{lrn} − procrustes", mean_diff=round((w[lrn] - w.procrustes).mean(), 3),
                             only_learner=b_, only_procrustes=c_, p=f"{binomtest(b_, b_ + c_).pvalue:.1e}" if b_ + c_ else "n/a"))
table(md, pd.DataFrame(rows).set_index(["arm", "source"]), "7B pair: exact McNemar tests vs Procrustes over items, depth 0.8")
table(md, pair[pair.learner == "e2e"].groupby(["A", "B", "arm"]).acc.mean().unstack().round(3), "7B pair: e2e map per direction")
open("results/summary_tables_learned.md", "w").write("\n".join(md))
print("wrote results/summary_tables.md, results/summary_tables_ext.md, results/summary_tables_learned.md")
