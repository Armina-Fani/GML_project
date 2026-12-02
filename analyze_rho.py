"""What do Module A's learned pooling ratios tell us?

Reads the per-fold JSON files that train.py writes for --pool learnable runs.
Each fold file holds, for every test subject, the learned ratio of each of the
three branches (rho_per_subject), the subject's index in the dataset (test_idx)
and label (test_labels), plus the per-epoch mean ratio during training (rho_trace).

Every subject is tested once per repeat, so its ratio is averaged over repeats
(10 values per subject with --repeats 10) before any comparison.

Analyses
  1. Per-subject ratios, patients vs. controls, per branch and per dataset:
     group means, Mann-Whitney U test, and rank-biserial effect size.
  2. Per-subject ratios, ABIDE vs. ADHD-200, per branch (same test).
  3. Site check: Kruskal-Wallis test of the ratio across acquisition sites, per
     branch, and the same patient/control test repeated within the largest site.
  4. Per-scale runs: how each branch's ratio moves during training (rho_trace).

Usage (from the msstan_pyg folder, after the runs have finished):
  python analyze_rho.py \
      --subject_runs results/P2_pool_learnsubj results/H_learnsubj \
      --data abide176.pt adhd172.pt --names ABIDE ADHD-200 \
      --scale_runs results/P2_pool_learnscale results/H_learnscale \
      --out rho_analysis.png --csv rho_per_subject.csv

--scale_runs is optional; pass only the runs that exist. Positive labels are
ASD for ABIDE and ADHD for ADHD-200 (label 1 in the .pt files).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import torch
from scipy.stats import kruskal, mannwhitneyu

INK, QUIET = "#1f2328", "#57606a"
TEAL, CORAL, GOLD, NAVY, VIOLET = "#2a9d8f", "#e76f51", "#e9c46a", "#264653", "#7b61ff"


def load_subject_run(run_dir, data_path):
    """Per-subject ratio averaged over repeats -> dict of arrays."""
    files = sorted(glob.glob(os.path.join(run_dir, "r*_f*.json")))
    if not files:
        raise SystemExit(f"no fold results in {run_dir}")
    d = torch.load(data_path)
    sites = d.get("site", ["NA"] * len(d["y"]))
    acc = {}
    for f in files:
        r = json.load(open(f))
        if "rho_per_subject" not in r:
            raise SystemExit(f"{f} has no rho_per_subject: is this a --pool learnable run?")
        for idx, lab, rho in zip(r["test_idx"], r["test_labels"], r["rho_per_subject"]):
            acc.setdefault(idx, {"label": lab, "rhos": []})["rhos"].append(rho)
    idx = np.array(sorted(acc))
    rho = np.array([np.mean(acc[i]["rhos"], 0) for i in idx])          # [subjects, 3]
    reps = np.array([len(acc[i]["rhos"]) for i in idx])
    lab = np.array([acc[i]["label"] for i in idx])
    site = np.array([str(sites[i]) for i in idx])
    return {"idx": idx, "rho": rho, "label": lab, "site": site, "reps": reps, "n_files": len(files)}


def mwu(a, b):
    """Mann-Whitney U, two-sided, with rank-biserial effect size (positive = a larger)."""
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return p, 2 * u / (len(a) * len(b)) - 1


def describe(name, R, pos_name):
    print(f"\n=== {name}: {len(R['idx'])} subjects, ratio averaged over {R['reps'].min()}-{R['reps'].max()} "
          f"repeats ({R['n_files']} fold files)")
    pos, neg = R["label"] == 1, R["label"] == 0
    print(f"  {'branch':<8}{pos_name + ' mean':>14}{'control mean':>14}{'diff':>9}{'p (MWU)':>11}{'effect r':>10}")
    out = []
    for b in range(R["rho"].shape[1]):
        a, c = R["rho"][pos, b], R["rho"][neg, b]
        p, r = mwu(a, c)
        out.append((b + 1, a.mean(), c.mean(), p, r))
        print(f"  {b + 1:<8}{a.mean():>14.3f}{c.mean():>14.3f}{a.mean() - c.mean():>+9.3f}{p:>11.2g}{r:>+10.2f}")
    print(f"  spread across subjects (SD) per branch: {np.round(R['rho'].std(0), 3).tolist()}")

    sites, counts = np.unique(R["site"], return_counts=True)
    if len(sites) > 1:
        print("  site check (Kruskal-Wallis across sites):")
        for b in range(R["rho"].shape[1]):
            groups = [R["rho"][R["site"] == s, b] for s in sites if (R["site"] == s).sum() >= 5]
            if len(groups) > 1:
                h, p = kruskal(*groups)
                print(f"    branch {b + 1}: H = {h:.1f}, p = {p:.2g}  ({len(groups)} sites with >= 5 subjects)")
        big = sites[np.argmax(counts)]
        m = R["site"] == big
        if (R["label"][m] == 1).sum() >= 5 and (R["label"][m] == 0).sum() >= 5:
            print(f"  within the largest site ({big}, {m.sum()} subjects), {pos_name} vs control:")
            for b in range(R["rho"].shape[1]):
                p, r = mwu(R["rho"][m & pos, b], R["rho"][m & neg, b])
                print(f"    branch {b + 1}: p = {p:.2g}, effect r = {r:+.2f}")
    return out


def load_trace(run_dir):
    traces = []
    for f in sorted(glob.glob(os.path.join(run_dir, "r*_f*.json"))):
        t = json.load(open(f)).get("rho_trace")
        if t:
            traces.append(np.array(t))
    if not traces:
        return None
    L = min(len(t) for t in traces)                 # folds stop at different epochs
    return np.stack([t[:L] for t in traces])        # [folds, epochs, 3]


def figure(results, names, pos_names, traces, trace_names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": QUIET, "ytick.color": QUIET, "axes.edgecolor": QUIET})
    n_top = len(results)
    ncols = n_top + (1 if traces else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.6), squeeze=False)
    axes = axes[0]
    fig.patch.set_alpha(0)
    rng = np.random.default_rng(0)

    for k, (R, name, pos_name) in enumerate(zip(results, names, pos_names)):
        ax = axes[k]
        for b in range(3):
            for g, (mask, col, dx) in enumerate([(R["label"] == 0, TEAL, -0.18), (R["label"] == 1, CORAL, 0.18)]):
                vals = R["rho"][mask, b]
                x = b + 1 + dx
                vp = ax.violinplot(vals, positions=[x], widths=0.32, showextrema=False)
                for body in vp["bodies"]:
                    body.set_facecolor(col); body.set_alpha(0.25); body.set_edgecolor("none")
                ax.scatter(x + rng.uniform(-0.06, 0.06, len(vals)), vals, s=5, color=col, alpha=0.45, lw=0)
                ax.plot([x - 0.12, x + 0.12], [np.median(vals)] * 2, color=INK, lw=2)
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["branch 1\n(init 0.4)", "branch 2\n(init 0.6)", "branch 3\n(init 0.8)"])
        ax.set_ylabel("learned ratio ρ (share of regions kept)")
        ax.set_ylim(0, 1)
        ax.set_title(f"{name}: per-subject ratios", loc="left", fontsize=12.5, fontweight="bold", pad=10)
        ax.scatter([], [], color=TEAL, label="control"); ax.scatter([], [], color=CORAL, label=pos_name)
        ax.legend(frameon=False, loc="lower right", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#d0d7de", lw=0.6)
        ax.patch.set_alpha(0)

    if traces:
        ax = axes[-1]
        cols = [VIOLET, GOLD, NAVY]
        styles = ["-", "--"]
        for t, tname, ls in zip(traces, trace_names, styles):
            m, s = t.mean(0), t.std(0)
            ep = np.arange(len(m))
            for b in range(3):
                ax.plot(ep, m[:, b], color=cols[b], lw=2, ls=ls,
                        label=f"branch {b + 1}" if tname == trace_names[0] else None)
                ax.fill_between(ep, m[:, b] - s[:, b], m[:, b] + s[:, b], color=cols[b], alpha=0.12, lw=0)
        if len(traces) > 1:
            for tname, ls in zip(trace_names, styles):
                ax.plot([], [], color=QUIET, ls=ls, label=tname)
        ax.set_xlabel("training epoch"); ax.set_ylabel("learned ratio ρ")
        ax.set_ylim(0, 1)
        ax.set_title("Per-scale ratios during training", loc="left", fontsize=12.5, fontweight="bold", pad=10)
        ax.legend(frameon=False, fontsize=9.5, loc="lower right", ncol=2 if len(traces) > 1 else 1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#d0d7de", lw=0.6)
        ax.patch.set_alpha(0)

    fig.tight_layout(w_pad=3)
    fig.savefig(out, dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.15)
    print(f"\nsaved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject_runs", nargs="+", required=True)
    p.add_argument("--data", nargs="+", required=True, help=".pt file for each subject run, same order")
    p.add_argument("--names", nargs="+", default=None)
    p.add_argument("--pos_names", nargs="+", default=None, help="name of label 1 per dataset (default ASD, ADHD)")
    p.add_argument("--scale_runs", nargs="*", default=[])
    p.add_argument("--scale_names", nargs="*", default=None)
    p.add_argument("--out", default="rho_analysis.png")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    names = args.names or [os.path.basename(r.rstrip("/")) for r in args.subject_runs]
    pos_names = args.pos_names or (["ASD", "ADHD"] + ["patient"] * 10)[:len(names)]
    results = [load_subject_run(r, d) for r, d in zip(args.subject_runs, args.data)]
    for R, n, pn in zip(results, names, pos_names):
        describe(n, R, pn)

    if len(results) == 2:
        print(f"\n=== {names[0]} vs {names[1]} (all subjects, per branch)")
        for b in range(3):
            a, c = results[0]["rho"][:, b], results[1]["rho"][:, b]
            pv, r = mwu(a, c)
            print(f"  branch {b + 1}: {a.mean():.3f} vs {c.mean():.3f}  p = {pv:.2g}, effect r = {r:+.2f}")

    traces, tnames = [], []
    for i, run in enumerate(args.scale_runs):
        t = load_trace(run)
        if t is not None:
            traces.append(t)
            tnames.append((args.scale_names or names)[i] if i < len(args.scale_names or names) else run)
            print(f"\n=== per-scale trace {run}: start {np.round(t[:, 0].mean(0), 3).tolist()} "
                  f"-> end {np.round(t[:, -1].mean(0), 3).tolist()} over {t.shape[1]} epochs")

    figure(results, names, pos_names, traces, tnames, args.out)

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "subject_index", "label", "site", "repeats", "rho_branch1", "rho_branch2", "rho_branch3"])
            for R, n in zip(results, names):
                for i in range(len(R["idx"])):
                    w.writerow([n, int(R["idx"][i]), int(R["label"][i]), R["site"][i], int(R["reps"][i]),
                                *np.round(R["rho"][i], 4)])
        print(f"saved {args.csv}")


if __name__ == "__main__":
    main()
