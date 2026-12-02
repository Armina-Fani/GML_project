"""cheks which brain regions Module A prioritizes for patients vs. controls?

Needs a per-subject Module A run trained with --save_regions, which stores, for every
test subject and branch, each region's mean normalized score rank over the subject's
windows (0 = the region the scorer ranks first, 1 = last) and its mean keep weight.

Rank is the primary measure. Keep weight depends on the subject's ratio as well as
on the region, and because patients and controls get different ratios (Figure 2),
comparing keep weights would mostly repeat the ratio difference. Rank asks the
separate question of WHICH regions the scorer puts first.

For each branch and region: patient vs. control Mann-Whitney U test on the subject's
priority (1 - rank, averaged over repeats), rank-biserial effect size (positive =
ranked higher for patients), and Benjamini-Hochberg FDR correction over all
branch x region tests. The test is repeated within the largest site for regions that
survive correction.

Usage:
  python analyze_regions.py --run results/abide/moduleA_subject_v2 --data abide176.pt \
      --name ABIDE --pos_name ASD --out regions_abide.png --csv regions_abide.csv

Region names assume the time-series columns follow the standard AAL order (regions
1-90 = cerebral regions, Precentral_L first), as in the PCP and Athena releases.
Pass --names_file (one name per line) to override.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import torch
from scipy.stats import mannwhitneyu

INK, QUIET, GRID, TEAL, CORAL = "#1f2328", "#57606a", "#d0d7de", "#2a9d8f", "#e76f51"

_AAL_BASE = ["Precentral", "Frontal_Sup", "Frontal_Sup_Orb", "Frontal_Mid", "Frontal_Mid_Orb",
             "Frontal_Inf_Oper", "Frontal_Inf_Tri", "Frontal_Inf_Orb", "Rolandic_Oper", "Supp_Motor_Area",
             "Olfactory", "Frontal_Sup_Medial", "Frontal_Med_Orb", "Rectus", "Insula", "Cingulum_Ant",
             "Cingulum_Mid", "Cingulum_Post", "Hippocampus", "ParaHippocampal", "Amygdala", "Calcarine",
             "Cuneus", "Lingual", "Occipital_Sup", "Occipital_Mid", "Occipital_Inf", "Fusiform",
             "Postcentral", "Parietal_Sup", "Parietal_Inf", "SupraMarginal", "Angular", "Precuneus",
             "Paracentral_Lobule", "Caudate", "Putamen", "Pallidum", "Thalamus", "Heschl", "Temporal_Sup",
             "Temporal_Pole_Sup", "Temporal_Mid", "Temporal_Pole_Mid", "Temporal_Inf"]
AAL90 = [f"{b}_{s}" for b in _AAL_BASE for s in ("L", "R")]


def bh_fdr(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def mwu(a, b):
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return p, 2 * u / (len(a) * len(b)) - 1


def load(run_dir, data_path):
    files = sorted(glob.glob(os.path.join(run_dir, "r*_f*.json")))
    acc = {}
    for f in files:
        r = json.load(open(f))
        if "region_rank" not in r:
            raise SystemExit(f"{f} has no region_rank: rerun with --pool learnable --save_regions")
        for i, lab, rk, kp in zip(r["test_idx"], r["test_labels"], r["region_rank"], r["region_keep"]):
            e = acc.setdefault(i, {"label": lab, "rank": [], "keep": []})
            e["rank"].append(rk); e["keep"].append(kp)
    idx = np.array(sorted(acc))
    d = torch.load(data_path)
    sites = np.array([str(d.get("site", ["NA"] * len(d["y"]))[i]) for i in idx])
    return {"label": np.array([acc[i]["label"] for i in idx]), "site": sites,
            "priority": 1 - np.array([np.mean(acc[i]["rank"], 0) for i in idx]),   # [subj, branch, region]
            "keep": np.array([np.mean(acc[i]["keep"], 0) for i in idx]), "n_files": len(files)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--name", default="ABIDE")
    p.add_argument("--pos_name", default="ASD")
    p.add_argument("--names_file", default=None)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--out", default="regions.png")
    p.add_argument("--csv", default="regions.csv")
    args = p.parse_args()

    D = load(args.run, args.data)
    nb, nr = D["priority"].shape[1:]
    names = [l.strip() for l in open(args.names_file)] if args.names_file else (AAL90 if nr == 90 else [f"region_{i + 1}" for i in range(nr)])
    pos, neg = D["label"] == 1, D["label"] == 0
    print(f"{args.name}: {len(D['label'])} subjects ({pos.sum()} {args.pos_name}, {neg.sum()} control), "
          f"{nb} branches x {nr} regions, {D['n_files']} fold files")

    rows = []
    for b in range(nb):
        for j in range(nr):
            x = D["priority"][:, b, j]
            pv, r = mwu(x[pos], x[neg])
            kp, kr = mwu(D["keep"][pos, b, j], D["keep"][neg, b, j])
            rows.append({"branch": b + 1, "region": names[j], "j": j,
                         "priority_" + args.pos_name: x[pos].mean(), "priority_control": x[neg].mean(),
                         "r": r, "p": pv, "keep_r": kr, "keep_p": kp})
    q = bh_fdr([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = qq

    sites, counts = np.unique(D["site"], return_counts=True)
    big = sites[np.argmax(counts)]
    m_big = D["site"] == big
    for b in range(nb):
        sel = sorted([r for r in rows if r["branch"] == b + 1], key=lambda r: -abs(r["r"]))[:args.top]
        print(f"\n=== branch {b + 1}: regions with the largest {args.pos_name}-control difference in priority")
        print(f"  {'region':<22}{'r':>7}{'q (FDR)':>10}   ranked higher for   within {big} (r, p)")
        for r in sel:
            within = ""
            if r["q"] < 0.05 and (m_big & pos).sum() >= 5 and (m_big & neg).sum() >= 5:
                x = D["priority"][:, b, r["j"]]
                pw, rw = mwu(x[m_big & pos], x[m_big & neg])
                within = f"{rw:+.2f}, {pw:.2g}"
            who = args.pos_name if r["r"] > 0 else "control"
            print(f"  {r['region']:<22}{r['r']:>+7.2f}{r['q']:>10.2g}   {who:<19}{within}")
        print(f"  regions with q < 0.05 in this branch: {sum(1 for r in rows if r['branch'] == b + 1 and r['q'] < 0.05)} of {nr}")

    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "j"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "j"})
    print(f"\nsaved {args.csv}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": QUIET, "ytick.color": QUIET, "axes.edgecolor": QUIET})
    fig, axes = plt.subplots(1, nb, figsize=(5.2 * nb, 0.36 * args.top + 1.9), sharex=True)
    fig.patch.set_alpha(0)
    lim = max(abs(r["r"]) for r in rows) * 1.15
    for b, ax in enumerate(np.atleast_1d(axes)):
        sel = sorted([r for r in rows if r["branch"] == b + 1], key=lambda r: -abs(r["r"]))[:args.top][::-1]
        ys = np.arange(len(sel))
        for y, r in zip(ys, sel):
            ax.barh([y], [r["r"]], color=CORAL if r["r"] > 0 else TEAL, height=0.68,
                    alpha=0.95 if r["q"] < 0.05 else 0.35)
            if r["q"] < 0.05:
                ax.text(r["r"] + (0.02 if r["r"] > 0 else -0.02) * lim, y - 0.1, "*",
                        va="center", ha="left" if r["r"] > 0 else "right", fontsize=12, color=INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["region"].replace("_", " ") for r in sel], fontsize=9)
        ax.axvline(0, color=QUIET, lw=1)
        ax.set_xlim(-lim, lim)
        ax.set_title(f"Branch {b + 1}", loc="left", fontsize=12.5, fontweight="bold", pad=8)
        ax.set_xlabel("effect size r")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.6)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.patch.set_alpha(0)
    fig.text(0.01, -0.01, f"{args.name}: regions with the largest difference in how highly Module A ranks them for "
             f"{args.pos_name} subjects (orange, r > 0) vs. controls (teal, r < 0).\n"
             "Faded bars: not significant after FDR correction across all branches and regions; * = q < 0.05.",
             fontsize=9.5, color=QUIET, ha="left", va="top")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(args.out, dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.15)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
