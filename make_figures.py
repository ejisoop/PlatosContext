"""Every figure, from the files in results/ (no GPU needed). Writes PDF (vector) and PNG versions to figures/.

  fig1_result          headline result: task-vector transfer for the key fitting sets
  fig2_fitdata         every fitting set at depth 0.8, both arms
  fig3_alignment       alignment vs number of demonstrations, gain by depth, answer-residualised alignment
  fig4_learned         learned maps x fitting data at depth 0.8
  fig5_e2e_curve       training / validation curves of the map trained through the recipient
  fig6_depth           transfer vs patching depth
  fig7_pertask         per-task task-vector transfer
  fig8_pairmatrix      donor x recipient matrix
  fig9_genscale        generic-text scaling
  fig10_7b             7B cross-family pair, per direction
  fig11_learned_depth  learners on 4-shot data, by depth

Error bars / bands: 95% percentile bootstrap over directed model pairs (2,000 resamples, seed 0).
usage: python make_figures.py [--out figures]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="figures")
OUT = ap.parse_args().out
os.makedirs(OUT, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, REF = "#191919", "#555555", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.3,
    "lines.markersize": 3.2, "figure.dpi": 200, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})
rng = np.random.default_rng(0)
W = 5.5  # text width (in)


def boot(x, n=2000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.nan, np.nan
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.pdf/.png")


# ------------------------------------------------------------------ alignment vs demonstrations
a = pd.read_csv("results/alignment.csv")
a["ex"] = a.mknn - a.mknn_null
p = pd.read_csv("results/alignment_depth_profile.csv")
r = pd.read_csv("results/alignment_first_letter_resid.csv")
tasks = ["spanish", "plural", "uppercase", "first_letter", "last_letter"]
fig = plt.figure(figsize=(W, 3.25))
gs = fig.add_gridspec(2, 10, height_ratios=[1, 1.05], hspace=0.75, wspace=1.2)
for j, t in enumerate(tasks):
    ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
    g = a[a.task == t]
    k0 = g[g.k == 0].groupby(["A", "B"]).ex.mean()
    for ci, cond, lab in [(0, "true", "correct demos"), (1, "shuf", "shuffled demos")]:
        ks, m, lo, hi = [0], [k0.mean()], [boot(k0)[0]], [boot(k0)[1]]
        for k in [1, 2, 4, 8, 16]:
            v = g[(g.cond == cond) & (g.k == k)].ex
            ks.append(k); m.append(v.mean()); l_, h_ = boot(v); lo.append(l_); hi.append(h_)
        ax.plot(ks, m, "-o", color=C[ci], label=lab)
        ax.fill_between(ks, lo, hi, color=C[ci], alpha=0.18, lw=0)
    ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 4, 16]); ax.set_xticklabels([0, 1, 4, 16])
    ax.set_ylim(0.15, 0.7); ax.set_title(t.replace("_", " "))
    ax.set_xlabel("demos $k$")
    if j == 0:
        ax.set_ylabel("mutual-$k$NN\nabove null")
    else:
        ax.set_yticklabels([])
    if j == 4:
        ax.legend(loc="upper left", handlelength=1.2)
fig.text(0.0, 0.97, "(a)", fontweight="bold")
# (b) gain by depth
ax = fig.add_subplot(gs[1, 0:5])
p["c"] = p.cond + p.k.astype(str)
w = p.pivot_table(index=["A", "B", "task", "depth"], columns="c", values="ex").reset_index()
w["gain"] = w["true4"] - w["shuf4"]
for ci, t in enumerate(tasks):
    s = w[w.task == t].groupby("depth").gain
    m = s.mean(); ci_ = np.array([boot(s.get_group(d)) for d in m.index])
    ax.plot(m.index, m.values, "-o", color=C[ci], label=t.replace("_", " "))
    ax.fill_between(m.index, ci_[:, 0], ci_[:, 1], color=C[ci], alpha=0.12, lw=0)
ax.axhline(0, color=REF, lw=0.8)
ax.set_xlabel("relative depth (matched across models)"); ax.set_ylabel("gain, $k{=}4$\n(correct $-$ shuffled)")
ax.legend(loc="upper left", ncol=1, handlelength=1.2)
fig.text(0.0, 0.47, "(b)", fontweight="bold")
# (c) residualised first letter
ax = fig.add_subplot(gs[1, 6:10])
conds = [("true", 0, "k=0"), ("shuf", 4, "shuf\nk=4"), ("true", 4, "correct\nk=4"), ("shuf", 16, "shuf\nk=16"), ("true", 16, "correct\nk=16")]
x = np.arange(len(conds)); bw = 0.38
for mi, (mode, lab, col) in enumerate([("raw", "raw states", C[0]), ("resid", "class means removed", C[2])]):
    ys, lo, hi = [], [], []
    for cond, k, _ in conds:
        v = r[(r["mode"] == mode) & (r.cond == cond) & (r.k == k)].ex
        ys.append(v.mean()); l_, h_ = boot(v); lo.append(l_); hi.append(h_)
    ys, lo, hi = map(np.array, (ys, lo, hi))
    ax.bar(x + (mi - 0.5) * bw, ys, bw * 0.92, color=col, label=lab)
    ax.errorbar(x + (mi - 0.5) * bw, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=INK2, lw=0.7, capsize=1.2)
ax.set_xticks(x); ax.set_xticklabels([c[2] for c in conds], fontsize=6)
ax.set_ylabel("first letter: mutual-$k$NN\nabove null"); ax.set_ylim(0, 0.78)
ax.legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.8)
fig.text(0.52, 0.47, "(c)", fontweight="bold")
save(fig, "fig3_alignment")

# ------------------------------------------------------------------ transfer by fitting data
d = pd.read_parquet("results/exp_transfer.parquet")
v = pd.read_parquet("results/exp_transfer_vocab.parquet")
v = v[v.method.str.startswith("copy")]
d = pd.concat([d, v], ignore_index=True)
pair = d[d.A != d.B].groupby(["A", "B", "depth", "method", "arm"]).correct.mean().rename("acc").reset_index()
own = d[(d.A == d.B) & (d.method == "self")].groupby(["B", "depth", "arm"]).correct.mean().rename("acc").reset_index()
own_pair = pair[pair.method == "icl"][["A", "B", "depth", "arm"]].merge(own, on=["B", "depth", "arm"])  # own, per directed pair
own_pair["method"] = "own"
pair = pd.concat([pair, own_pair], ignore_index=True)

M = [("own", "recipient's own (bound)", REF, "--"), ("icl", "4-shot map", C[0], "-"),
     ("shuf", "shuffled map", C[1], "-"), ("copy_out", "answer-copy map", C[2], "-"),
     ("generic512", "generic-text map (rank 512)", C[3], "-"), ("icl_loto", "other-tasks map", C[4], "-"),
     ("zs", "zero-shot map", C[6], "-"), ("rand", "random rotation", INK2, ":")]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.05), sharey=True)
for ax, arm, ttl in [(axes[0], "tv", "(a) task vector added (one vector per task)"),
                     (axes[1], "repl", "(b) state replaced (per-query donor state)")]:
    for mth, lab, col, ls in M:
        g = pair[(pair.method == mth) & (pair.arm == arm)].groupby("depth").acc
        m = g.mean(); ci_ = np.array([boot(g.get_group(x)) for x in m.index])
        ax.plot(m.index, m.values, ls, marker="o", color=col, label=lab)
        ax.fill_between(m.index, ci_[:, 0], ci_[:, 1], color=col, alpha=0.15, lw=0)
    ax.set_title(ttl, loc="left"); ax.set_xlabel("relative depth $d$ of the patched layer")
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
axes[0].set_ylabel("recipient accuracy\n(zero-shot prompt)")
axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.6)
save(fig, "fig6_depth")

# fitting-data summary at depth 0.8
D = 0.8
F = [("zs", "zero-shot map"), ("rand", "random rotation"), ("copy_in", "input-copy map"),
     ("copy_in_loto", "input-copy, task held out"), ("copy_out_loto", "answer-copy, task held out"),
     ("icl_loto", "other-tasks map"), ("generic128", "generic-text map (rank 128)"),
     ("generic512", "generic-text map (rank 512)"), ("copy_out", "answer-copy map"),
     ("shuf", "shuffled map"), ("icl", "4-shot map"), ("own", "recipient's own (bound)")]
CAT = {"zs": C[6], "rand": INK2, "copy_in": C[2], "copy_in_loto": C[2], "copy_out_loto": C[2], "copy_out": C[2],
       "icl_loto": C[4], "generic128": C[3], "generic512": C[3], "shuf": C[1], "icl": C[0], "own": REF}
fig, axes = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
for ax, arm, ttl in [(axes[0], "tv", "(a) task vector"), (axes[1], "repl", "(b) state replacement")]:
    y = np.arange(len(F))
    for i, (mth, lab) in enumerate(F):
        s = pair[(pair.method == mth) & (pair.arm == arm) & (pair.depth == D)].acc
        lo, hi = boot(s)
        hatch = "////" if mth.endswith("loto") else None
        ax.barh(i, s.mean(), 0.72, color=CAT[mth], alpha=0.9 if mth != "own" else 0.5, hatch=hatch,
                edgecolor="white" if hatch else None, lw=0)
        ax.errorbar(s.mean(), i, xerr=[[s.mean() - lo], [hi - s.mean()]], fmt="none", ecolor=INK, lw=0.7, capsize=1.2)
        ax.text(hi + 0.012, i, f"{s.mean():.2f}", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in F])
    ax.set_xlim(0, 1.0); ax.set_title(ttl, loc="left"); ax.set_xlabel(f"recipient accuracy, depth {D}")
    ax.grid(axis="y", visible=False)
save(fig, "fig2_fitdata")

# ------------------------------------------------------------------ learned maps
import glob
dl = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("results/exp_learned_[ab].parquet"))], ignore_index=True)
pl = dl[dl.A != dl.B].groupby(["A", "B", "depth", "source", "learner", "arm"]).correct.mean().rename("acc").reset_index()
ol = dl[(dl.A == dl.B) & (dl.learner == "self")].groupby(["depth", "arm"]).correct.mean()
SRC = [("zs", "zero-shot"), ("generic", "generic-\ntext"), ("copy_out", "answer-\ncopy"),
       ("shuf", "shuffled"), ("icl", "4-shot")]
LRN = [("procrustes", "PCA + rotation (baseline)"), ("pca_affine", "PCA + affine"), ("ridge", "full affine (ridge)"),
       ("mlp", "MLP"), ("e2e", "affine, trained through\nrecipient (uses labels)")]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
for ax, arm, ttl in [(axes[0], "tv", "(a) task vector"), (axes[1], "repl", "(b) state replacement")]:
    x = np.arange(len(SRC)); bw = 0.16
    for li, (lrn, lab) in enumerate(LRN):
        ys, lo, hi = [], [], []
        for s, _ in SRC:
            g = pl[(pl.source == s) & (pl.learner == lrn) & (pl.arm == arm) & (pl.depth == D)].acc
            ys.append(g.mean() if len(g) else np.nan)
            l_, h_ = boot(g) if len(g) else (np.nan, np.nan); lo.append(l_); hi.append(h_)
        ys, lo, hi = map(np.array, (ys, lo, hi)); ok = np.isfinite(ys)
        ax.bar((x + (li - 2) * bw)[ok], ys[ok], bw * 0.92, color=C[li], label=lab)
        ax.errorbar((x + (li - 2) * bw)[ok], ys[ok], yerr=[ys[ok] - lo[ok], hi[ok] - ys[ok]], fmt="none", ecolor=INK2, lw=0.6)
    ax.axhline(ol[(D, arm)], ls="--", color=REF, lw=1, label="recipient's own")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in SRC], fontsize=6); ax.set_title(ttl, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel(f"recipient accuracy, depth {D}")
axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.2)
save(fig, "fig4_learned")

# ------------------------------------------------------------------ e2e training curves
if os.path.exists("results/e2e_curves.parquet"):
    e = pd.read_parquet("results/e2e_curves.parquet")
    # train CE in row `epoch` was computed before that epoch's step, i.e. after epoch-1 steps: realign
    tr = e[e.epoch > 0][["A", "B", "epoch", "train_ce"]].assign(epoch=lambda x: x.epoch - 1)
    e = e.drop(columns="train_ce").merge(tr, on=["A", "B", "epoch"], how="left")
    big = e.A == "qwen3_1p7b"
    G = [(e[~big], "16 other pairs", "-"), (e[big], "4 pairs, donor Qwen3-1.7B", "--")]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.75), gridspec_kw=dict(wspace=0.45))
    GC = {"16 other pairs": C[0], "4 pairs, donor Qwen3-1.7B": C[7]}

    def curve(ax, x, c, col, ls, lab=None):
        g = x.dropna(subset=[c]).groupby("epoch")[c]
        m = g.mean(); ci_ = np.array([boot(g.get_group(k)) for k in m.index])
        ax.plot(m.index, m.values, ls, color=col, label=lab, lw=1.1)
        ax.fill_between(m.index, ci_[:, 0], ci_[:, 1], color=col, alpha=0.13, lw=0)

    for x, lab, _ in G:
        curve(axes[0], x, "train_ce", GC[lab], ":")
        curve(axes[0], x, "val_ce", GC[lab], "-")
        curve(axes[1], x, "test_acc", GC[lab], "-", lab)
    axes[0].set_yscale("log"); axes[0].set_ylabel("answer-token CE (nats)")
    axes[0].set_title("(a) cross-entropy", loc="left")
    axes[1].set_ylabel("held-out fold accuracy"); axes[1].set_title("(b) accuracy", loc="left"); axes[1].set_ylim(0.2, 0.75)
    for ax in axes[:2]:
        ax.set_xlabel("epoch")
    st = e.groupby(["A", "B"]).agg(stop=("stop_epoch", "first"), big=("A", lambda a: a.iloc[0] == "qwen3_1p7b"))
    bins = np.arange(0.5, e.epoch.max() + 2.5, 3)
    axes[2].hist([st[~st.big].stop, st[st.big].stop], bins=bins, stacked=True, color=[C[0], C[7]])
    axes[2].set_xlabel("stopping epoch (40 = never)"); axes[2].set_ylabel("# directed pairs")
    axes[2].set_title("(c) early stopping", loc="left"); axes[2].set_ylim(0, 5.8); axes[2].set_yticks(range(5))
    axes[2].legend(*axes[1].get_legend_handles_labels(), loc="upper right", fontsize=5.5, handlelength=1.4)
    save(fig, "fig5_e2e_curve")

# ------------------------------------------------------------------ 7B pair, per direction 
d7 = pd.read_parquet("results/exp_transfer_7b.parquet")
p7 = d7[(d7.A != d7.B) & (d7.depth == D)].groupby(["A", "B", "method", "arm"]).correct.mean().rename("acc").reset_index()
o7 = d7[(d7.A == d7.B) & (d7.method == "self") & (d7.depth == D)].groupby(["B", "arm"]).correct.mean()
F7 = [m for m in F if m[0] not in ("generic128", "copy_in_loto", "copy_out_loto")]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
names = {"qwen25_7b": "Qwen2.5-7B", "olmo2_7b": "OLMo-2-7B"}
for ax, arm, ttl in [(axes[0], "tv", "(a) task vector"), (axes[1], "repl", "(b) state replacement")]:
    y = np.arange(len(F7)); bh = 0.38
    for di, (A, B) in enumerate([("olmo2_7b", "qwen25_7b"), ("qwen25_7b", "olmo2_7b")]):
        vals = []
        for mth, _ in F7:
            vals.append(o7[(B, arm)] if mth == "own" else
                        p7[(p7.A == A) & (p7.B == B) & (p7.method == mth) & (p7.arm == arm)].acc.mean())
        ax.barh(y + (di - 0.5) * bh, vals, bh * 0.92, color=[C[0], C[1]][di], label=f"{names[A]} $\\to$ {names[B]}")
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in F7]); ax.set_xlim(0, 1)
    ax.set_title(ttl, loc="left"); ax.set_xlabel(f"recipient accuracy, depth {D}"); ax.grid(axis="y", visible=False)
axes[1].legend(loc="lower right")
save(fig, "fig10_7b")

# ------------------------------------------------------------------ Figure 1, panel (b): headline result
H = [("own", "recipient's own", REF), ("icl", "4-shot map", C[0]), ("copy_out", "answer-copy map", C[2]),
     ("copy_in", "input-copy map", C[2]), ("zs", "zero-shot map", C[6]), ("rand", "random rotation", INK2)]
fig, ax = plt.subplots(figsize=(1.95, 1.75))
for i, (mth, lab, col) in enumerate(H):
    s_ = pair[(pair.method == mth) & (pair.arm == "tv") & (pair.depth == D)].acc
    lo, hi = boot(s_)
    ax.barh(i, s_.mean(), 0.7, color=col, alpha=0.55 if mth in ("own", "copy_in") else 0.95, lw=0)
    ax.errorbar(s_.mean(), i, xerr=[[s_.mean() - lo], [hi - s_.mean()]], fmt="none", ecolor=INK, lw=0.7, capsize=1.2)
    ax.text(hi + 0.02, i, f"{s_.mean():.2f}", va="center", fontsize=6, color=INK2)
ax.set_yticks(range(len(H))); ax.set_yticklabels([l for _, l, _ in H]); ax.invert_yaxis()
ax.set_xlim(0, 0.75); ax.set_xticks([0, 0.25, 0.5]); ax.grid(axis="y", visible=False)
ax.set_xlabel("recipient accuracy\n(task vector, 20 pairs)")
save(fig, "fig1_result")

# ------------------------------------------------------------------ per-task transfer
NM = {"qwen25_0p5b": "Qwen2.5-0.5B", "qwen25_1p5b": "Qwen2.5-1.5B", "qwen3_0p6b": "Qwen3-0.6B",
      "qwen3_1p7b": "Qwen3-1.7B", "lfm2_1p2b": "LFM2-1.2B"}
dt = d[(d.depth == D) & (d.arm == "tv")]
pt = dt[dt.A != dt.B].groupby(["A", "B", "task", "method"]).correct.mean().rename("acc").reset_index()
ot = dt[(dt.A == dt.B) & (dt.method == "self")].groupby("task").correct.mean()
PM = [("icl", "4-shot map", C[0]), ("shuf", "shuffled map", C[1]), ("copy_out", "answer-copy map", C[2]),
      ("generic512", "generic-text map (rank 512)", C[3]), ("zs", "zero-shot map", C[6])]
order = pt[pt.method == "icl"].groupby("task").acc.mean().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(W, 2.1))
x = np.arange(len(order)); bw = 0.16
for mi, (mth, lab, col) in enumerate(PM):
    g = pt[pt.method == mth].groupby("task").acc
    m = g.mean().reindex(order); ci_ = np.array([boot(g.get_group(t)) for t in order])
    ax.bar(x + (mi - 2) * bw, m.values, bw * 0.92, color=col, label=lab)
    ax.errorbar(x + (mi - 2) * bw, m.values, yerr=[m.values - ci_[:, 0], ci_[:, 1] - m.values], fmt="none", ecolor=INK2, lw=0.5)
ax.scatter(x, ot.reindex(order).values, marker="_", s=260, color=INK, lw=1.6, label="recipient's own", zorder=3)
ax.set_xticks(x); ax.set_xticklabels([t.replace("_", " ") for t in order], rotation=25, ha="right"); ax.grid(axis="x", visible=False)
ax.set_ylabel(f"recipient accuracy, depth {D}"); ax.set_ylim(0, 1)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.27))
save(fig, "fig7_pertask")

# ------------------------------------------------------------------ donor x recipient matrix
mm = pair[(pair.method == "icl") & (pair.arm == "tv") & (pair.depth == D)].set_index(["A", "B"]).acc
ow = own[(own.arm == "tv") & (own.depth == D)].set_index("B").acc
names = list(NM)
Mx = np.full((5, 5), np.nan)
for i, a in enumerate(names):
    for j, b in enumerate(names):
        if a != b:
            Mx[i, j] = mm[(a, b)] / ow[b]
fig, ax = plt.subplots(figsize=(3.3, 2.6))
cm = plt.get_cmap("Blues").copy(); cm.set_bad("#f3f3f3")
im = ax.imshow(np.ma.masked_invalid(Mx), cmap=cm, vmin=0, vmax=1.1)
for i in range(5):
    for j in range(5):
        if np.isfinite(Mx[i, j]):
            ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if Mx[i, j] > 0.7 else INK)
ax.set_xticks(range(5)); ax.set_xticklabels([NM[n] for n in names], rotation=30, ha="right")
ax.set_yticks(range(5)); ax.set_yticklabels([NM[n] for n in names]); ax.grid(False)
ax.set_xlabel("recipient"); ax.set_ylabel("donor")
fig.colorbar(im, ax=ax, fraction=0.046, label="transfer / recipient's own")
save(fig, "fig8_pairmatrix")

# ------------------------------------------------------------------ generic-text scaling
import json
gs = pd.read_parquet("results/exp_transfer_genscale.parquet")
gmeta = json.load(open("results/exp_transfer_genscale_meta.json"))
sizes = gmeta["gen_sizes"]; wps = list(gmeta["acc"].values())[0]["generic_words"] / max(sizes)
gp = gs[gs.A != gs.B].groupby(["A", "B", "method", "arm"]).correct.mean().rename("acc").reset_index()
go = gs[(gs.A == gs.B) & (gs.method == "self")].groupby("arm").correct.mean()
fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
xs = [n * wps for n in sizes]
for ax, arm, ttl in [(axes[0], "tv", "(a) task vector"), (axes[1], "repl", "(b) state replacement")]:
    ax.axhline(go[arm], ls="--", color=REF, lw=1, label="recipient's own")
    ax.axhline(gp[(gp.method == "icl") & (gp.arm == arm)].acc.mean(), color=C[0], lw=1.1, label="4-shot map (432 prompts)")
    for ci, dd in [(1, 128), (3, 512)]:
        ys, lo, hi = [], [], []
        for n in sizes:
            g = gp[(gp.method == f"generic{dd}_n{n}") & (gp.arm == arm)].acc
            ys.append(g.mean()); l_, h_ = boot(g); lo.append(l_); hi.append(h_)
        ax.plot(xs, ys, "-o", color=C[ci], label=f"generic-text map (rank {dd})")
        ax.fill_between(xs, lo, hi, color=C[ci], alpha=0.15, lw=0)
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(xs); ax.set_xticklabels([f"{x/1000:.0f}k" for x in xs])
    ax.set_xlabel("WikiText words in fit (log scale)"); ax.set_title(ttl, loc="left")
axes[0].set_ylabel("recipient accuracy, depth 0.8"); axes[0].set_ylim(0, 0.85)
axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.5)
save(fig, "fig9_genscale")

# ------------------------------------------------------------------ learners on 4-shot data by depth
fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
LD = [("procrustes", "PCA + rotation"), ("pca_affine", "PCA + affine"), ("ridge", "full affine (ridge)"), ("mlp", "MLP")]
for ax, arm, ttl in [(axes[0], "tv", "(a) task vector"), (axes[1], "repl", "(b) state replacement")]:
    o = ol.xs(arm, level="arm")
    ax.plot(o.index, o.values, "--", color=REF, lw=1, label="recipient's own")
    for li, (lrn, lab) in enumerate(LD):
        g = pl[(pl.arm == arm) & (pl.source == "icl") & (pl.learner == lrn)].groupby("depth").acc
        m = g.mean(); ci_ = np.array([boot(g.get_group(k)) for k in m.index])
        ax.plot(m.index, m.values, "-o", color=C[li], label=lab)
        ax.fill_between(m.index, ci_[:, 0], ci_[:, 1], color=C[li], alpha=0.13, lw=0)
    e8 = pl[(pl.arm == arm) & (pl.source == "icl") & (pl.learner == "e2e")].acc
    ax.plot([0.8], [e8.mean()], "*", color=C[4], ms=7, label="trained through recipient (0.8 only)")
    ax.set_xticks([0.7, 0.8, 0.9]); ax.set_xlabel("relative depth $d$ of the patched layer"); ax.set_title(ttl, loc="left")
axes[0].set_ylabel("recipient accuracy (4-shot data)")
axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.5)
save(fig, "fig11_learned_depth")
