"""Ablation figure for the poster (panel 10), read straight from the results folder.

Left: pooling variants (temporal attention = Reformer LSH).
Right: temporal-attention variants (pooling = MSSTAN).
Solid bars = ABIDE, hatched bars = ADHD-200. Bars show the mean AUC over repeats;
error bars are the standard deviation across repeats (same as summarize.py).
Runs that are missing are drawn as "pending".

Usage (from the msstan_pyg folder):
  python fig_ablation.py --results results --out figures/fig_ablation.png
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

INK, QUIET, GRID = "#1f2328", "#57606a", "#d0d7de"
TEAL, CORAL, NAVY, VIOLET = "#2a9d8f", "#e76f51", "#264653", "#7b61ff"

# (bar label, ABIDE run folder, ADHD-200 run folder, colour)
POOL = [
    ("MSSTAN\npooling", "P2_paper_t176", "H_msstan", NAVY),
    ("TopK", "P2_pool_topk", "H_topk", TEAL),
    ("SAG", "P2_pool_sag", "H_sag", TEAL),
    ("ASAP", "P2_pool_asap", "H_asap", TEAL),
    ("Mod A\nscale", "P2_pool_learnscale", "H_learnscale", CORAL),
    ("Mod A\nsubject", "P2_pool_learnsubj_v2", "H_learnsubj_v2", CORAL),
]
TEMP = [
    ("Reformer\n(MSSTAN)", "P2_paper_t176", "H_msstan", NAVY),
    ("Full\nattention", "B_full", "H_msstan_full", VIOLET),
    ("Soft LSH\nfeatures", "B_featlsh", "H_msstan_featlsh", VIOLET),
    ("Module B\ntopology", "B_topolsh", "H_msstan_topolsh", CORAL),
]


def auc_stats(res_dir, run):
    """Mean and std (across repeats) of the per-repeat mean AUC, in %. None if missing."""
    files = glob.glob(os.path.join(res_dir, run, "r*_f*.json"))
    if not files:
        return None
    rows = [json.load(open(f)) for f in files]
    reps = sorted({r["repeat"] for r in rows})
    per_rep = np.array([np.mean([r["auc"] for r in rows if r["repeat"] == rp]) for rp in reps])
    if per_rep.max() <= 1:
        per_rep = 100 * per_rep
    sd = per_rep.std(ddof=1) if len(per_rep) > 1 else 0.0
    return per_rep.mean(), sd, len(reps)


def panel(ax, rows, res_dir, title, ymin, ymax):
    w = 0.38
    for i, (lab, a_run, h_run, col) in enumerate(rows):
        for off, run, alpha, hatch in ((-w / 2, a_run, 0.95, None), (w / 2, h_run, 0.45, "//")):
            s = auc_stats(res_dir, run)
            if s is None:
                ax.text(i + off, ymin + 0.6, "pending", rotation=90, ha="center", va="bottom",
                        fontsize=13, color=QUIET)
                print(f"  missing: {run}")
                continue
            m, sd, n = s
            ax.bar(i + off, m, w, yerr=sd, color=col, alpha=alpha, hatch=hatch, edgecolor="white",
                   capsize=4, error_kw=dict(lw=1.5, ecolor=INK))
            print(f"  {lab.replace(chr(10), ' '):22s} {run:22s} {m:6.2f} ± {sd:4.2f}  ({n} repeats)")
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=15)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("AUC (%)")
    ax.set_title(title, loc="left", fontsize=19, fontweight="bold", pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.patch.set_alpha(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures/fig_ablation.png")
    ap.add_argument("--ymin", type=float, default=54)
    ap.add_argument("--ymax", type=float, default=68)
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": QUIET,
                         "font.size": 17})
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [6, 4]})
    print("Pooling:")
    panel(axes[0], POOL, args.results, "Pooling (temporal = Reformer LSH)", args.ymin, args.ymax)
    print("Temporal:")
    panel(axes[1], TEMP, args.results, "Temporal attention (pooling = MSSTAN)", args.ymin, args.ymax)
    axes[1].legend(handles=[Patch(color=QUIET, label="ABIDE"),
                            Patch(facecolor=QUIET, alpha=0.45, hatch="//", edgecolor="white",
                                  label="ADHD-200")],
                   frameon=False, fontsize=15, loc="upper right")
    fig.tight_layout(w_pad=3)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.patch.set_alpha(0)
    fig.savefig(args.out, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
