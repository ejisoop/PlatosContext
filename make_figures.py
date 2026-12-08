"""Figures + statistics for the write-up. CPU only.

fig1_alignment_vs_k.png      cross-model mutual-kNN excess vs #demos, true vs shuffled (alignment.csv)
fig2_gain_by_depth.png       true-minus-shuffled alignment gain by relative depth (q2_depth_profile.csv)
fig3_transfer_vs_depth.png   transfer accuracy vs depth per map type, tv and repl arms (exp_transfer.parquet)
fig4_transfer_by_task.png    per-task transfer at the best depth, normalised by recipient's own
fig5_pair_matrix.png         donor x recipient matrix of normalised tv transfer (icl map)
results/summary_tables.md    all numbers behind the figures + paired tests over model pairs
"""
import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# reference categorical palette (light), fixed order; neutral gray for reference lines
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 150,
})
os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(0)
md = []
SUF = os.environ.get("SUF", "")


def boot_ci(x, n=2000):
    x = np.asarray(x, float)
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(b, [2.5, 97.5])


def table(df, title):
    md.append(f"\n### {title}\n\n" + df.to_markdown() + "\n")


# ---------- fig 1: alignment vs k ----------
a = pd.read_csv("results/alignment.csv")
a["ex"] = a.mknn - a.mknn_null
tasks_noun = ["spanish", "plural", "uppercase", "first_letter", "last_letter"]
fig, axes = plt.subplots(1, 5, figsize=(13, 2.8), sharey=True)
for ax, t in zip(axes, tasks_noun):
    g = a[a.task == t]
    k0 = g[g.k == 0].ex.mean()
    for ci, cond, lab in [(0, "true", "correct demos"), (1, "shuf", "shuffled demos")]:
        s = g[(g.cond == cond) & (g.k > 0)].groupby("k").ex
        ks = [0] + list(s.mean().index)
        m = [k0] + list(s.mean().values)
        lo = [k0] + [boot_ci(s.get_group(k))[0] for k in s.mean().index]
        hi = [k0] + [boot_ci(s.get_group(k))[1] for k in s.mean().index]
        ax.plot(ks, m, "-o", color=C[ci], label=lab)
        ax.fill_between(ks, lo, hi, color=C[ci], alpha=0.15, lw=0)
    ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 2, 4, 8, 16]); ax.set_xticklabels([0, 1, 2, 4, 8, 16])
    ax.set_title(t.replace("_", " "), fontsize=10); ax.set_xlabel("# demos (k)")
axes[0].set_ylabel("mutual-kNN above null")
axes[-1].legend(loc="upper left", fontsize=8)
fig.suptitle("Cross-model alignment rises with correct in-context demos (5 models, 10 pairs; 95% CI over pairs)", fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig("figures/fig1_alignment_vs_k.png"); plt.close(fig)
table(a.pivot_table(index="task", columns=["cond", "k"], values="ex").round(3), "Alignment (mutual-kNN above null), mean over 10 pairs")

# ---------- fig 2: gain by depth ----------
p = pd.read_csv("results/q2_depth_profile.csv")
p["c"] = p.cond + p.k.astype(str)
w = p.pivot_table(index=["A", "B", "task", "depth"], columns="c", values="ex").reset_index()
w["gain"] = w["true4"] - w["shuf4"]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for ci, t in enumerate(tasks_noun):
    s = w[w.task == t].groupby("depth").gain.mean()
    ax.plot(s.index, s.values, "-o", color=C[ci], label=t.replace("_", " "))
ax.axhline(0, color=REF, lw=1)
ax.set_xlabel("relative depth"); ax.set_ylabel("alignment gain, k=4\n(correct − shuffled demos)")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("The gain appears only in late layers", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig("figures/fig2_gain_by_depth.png"); plt.close(fig)
table(w.pivot_table(index="depth", columns="task", values="gain").round(3), "Alignment gain (true − shuffled, k=4) by depth")
r = pd.read_csv("results/q2_first_letter_resid.csv")
r["c"] = r.cond + "_k" + r.k.astype(str)
table(r.pivot_table(index="mode", columns="c", values="ex").round(3), "first_letter: raw vs answer-residualised alignment")

# ---------- transfer experiment ----------
if os.path.exists(f"results/exp_transfer{SUF}.parquet"):
    d = pd.read_parquet(f"results/exp_transfer{SUF}.parquet")
    meta = json.load(open(f"results/exp_transfer{SUF}_meta.json"))
    cross = d[d.A != d.B]
    own = d[(d.A == d.B) & (d.method == "self")]
    METHODS = [("icl", "map fit on 4-shot states (same task)"), ("shuf", "4-shot, shuffled answers (same task)"),
               ("icl_loto", "4-shot, other tasks only"), ("generic512", "generic text (WikiText, 512-d)"),
               ("zs", "zero-shot states")]
    pair = cross.groupby(["A", "B", "depth", "method", "arm"]).correct.mean().rename("acc").reset_index()
    ownp = own.groupby(["B", "depth", "arm"]).correct.mean().rename("own").reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, arm, ttl in [(axes[0], "tv", "Task-vector transfer (one vector per task, added)"),
                         (axes[1], "repl", "State replacement (per-query donor state)")]:
        o = ownp[ownp.arm == arm].groupby("depth").own.mean()
        ax.plot(o.index, o.values, "--", color=REF, lw=1.5, label="recipient's own (upper bound)")
        for ci, (mth, lab) in enumerate(METHODS):
            s = pair[(pair.method == mth) & (pair.arm == arm)]
            g = s.groupby("depth").acc
            m = g.mean(); ci_ = np.array([boot_ci(g.get_group(x)) for x in m.index])
            ax.plot(m.index, m.values, "-o", color=C[ci], label=lab)
            ax.fill_between(m.index, ci_[:, 0], ci_[:, 1], color=C[ci], alpha=0.15, lw=0)
        ax.set_title(ttl, fontsize=10, loc="left"); ax.set_xlabel("relative depth of patch")
    axes[0].set_ylabel("recipient accuracy (zero-shot prompt)")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Cross-model transfer of in-context task information (5 models, 20 directed pairs, 9 tasks, 5-fold CV; 95% CI over pairs)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig("figures/fig3_transfer_vs_depth.png"); plt.close(fig)
    tab = pair.pivot_table(index=["arm", "depth"], columns="method", values="acc")
    tab = tab.join(ownp.groupby(["arm", "depth"]).own.mean())
    table(tab.round(3), "Transfer accuracy by depth (mean over 20 directed pairs); own = recipient's own state/vector")

    # best depth = argmax of icl tv mean
    tvm = pair[(pair.method == "icl") & (pair.arm == "tv")].groupby("depth").acc.mean()
    best = float(tvm.idxmax())
    md.append(f"\nBest depth for task-vector transfer with the icl map: **{best}**\n")

    # paired tests over the 20 directed pairs at best depth
    pb = pair[pair.depth == best]
    tests = []
    for arm in ["tv", "repl"]:
        q = pb[pb.arm == arm].pivot_table(index=["A", "B"], columns="method", values="acc")
        for x, y in [("icl", "shuf"), ("shuf", "icl_loto"), ("icl_loto", "zs"), ("shuf", "generic512"),
                     ("generic512", "generic128"), ("icl_loto", "generic512"), ("icl", "rand")]:
            diff = q[x] - q[y]
            st = wilcoxon(q[x], q[y]) if (diff != 0).any() else None
            tests.append(dict(arm=arm, comparison=f"{x} − {y}", mean_diff=round(diff.mean(), 3),
                              pairs_positive=f"{int((diff > 0).sum())}/{len(diff)}",
                              wilcoxon_p=f"{st.pvalue:.1e}" if st else "n/a"))
    table(pd.DataFrame(tests).set_index("arm"), f"Paired comparisons over 20 directed model pairs at depth {best}")

    # fig 4: per-task, normalised by own, tv arm at best depth
    ct = cross[(cross.depth == best) & (cross.arm == "tv")].groupby(["task", "method"]).correct.mean().unstack()
    ot = own[(own.depth == best) & (own.arm == "tv")].groupby("task").correct.mean()
    icl_acc = pd.DataFrame({n: v["icl_by_task"] for n, v in meta["acc"].items()}).mean(axis=1)
    order = ct["icl"].sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(order)); wbar = 0.15
    for ci, (mth, lab) in enumerate(METHODS):
        ax.bar(x + (ci - 2) * wbar, ct.loc[order, mth], width=wbar * 0.9, color=C[ci], label=lab)
    ax.scatter(x, ot.loc[order], marker="_", s=900, color=INK, lw=2, label="recipient's own task vector", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([t.replace("_", " ") for t in order])
    ax.set_ylabel("recipient accuracy"); ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_title(f"Task-vector transfer per task at depth {best} (mean over 20 pairs)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig("figures/fig4_transfer_by_task.png"); plt.close(fig)
    t4 = ct.join(ot.rename("own_tv")).join(icl_acc.rename("donor_4shot_acc"))
    table(t4.loc[order].round(3), f"Per-task task-vector transfer at depth {best}")

    # fig 5: donor x recipient matrix, icl tv normalised by recipient's own tv
    mm = pb[(pb.arm == "tv") & (pb.method == "icl")].merge(
        ownp[(ownp.arm == "tv") & (ownp.depth == best)][["B", "own"]], on="B")
    mm["norm"] = mm.acc / mm.own
    names = list(meta["acc"])
    M = mm.pivot_table(index="A", columns="B", values="norm").reindex(index=names, columns=names)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ); cmap.set_bad("#f3f3f3")
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(M.values, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            v = M.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
    lab = [n.replace("_", " ").replace("p", ".") for n in names]
    ax.set_xticks(range(len(names))); ax.set_xticklabels(lab, rotation=30, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(lab); ax.grid(False)
    ax.set_xlabel("recipient"); ax.set_ylabel("donor")
    fig.colorbar(im, ax=ax, fraction=0.046, label="transfer / recipient's own")
    ax.set_title(f"Task-vector transfer, 4-shot map, depth {best}", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig("figures/fig5_pair_matrix.png"); plt.close(fig)
    table(M.round(2), "Donor × recipient: icl-map task-vector transfer / recipient's own")
    table(pd.DataFrame({n: {k: v for k, v in meta["acc"][n].items() if k != "icl_by_task"} for n in names}).T.round(3),
          "Per-model accuracy (zero-shot, 4-shot) and # generic words")

open("results/summary_tables.md", "w").write("# Summary tables (generated by make_figures.py)\n" + "\n".join(md))
print("ok; figures:", sorted(os.listdir("figures")))
