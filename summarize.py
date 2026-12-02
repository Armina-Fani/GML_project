"""Aggregate per-fold JSONs into a markdown table: python summarize.py results"""

import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results"
keys = ["acc", "sen", "spe", "f1", "auc"]
print("| run | folds | " + " | ".join(keys) + " | learned rho | pair share |")
print("|---|---|" + "---|" * len(keys) + "---|---|")
for run in sorted(glob.glob(os.path.join(root, "*")) + glob.glob(os.path.join(root, "*", "*"))):
    files = glob.glob(os.path.join(run, "r*_f*.json"))
    if not files:
        continue
    res = [json.load(open(f)) for f in files]
    cells = [f"{100 * np.mean([r[k] for r in res]):.2f} ± {100 * np.std([r[k] for r in res]):.2f}" for k in keys]
    rho = ""
    if "rho_mean" in res[0]:
        rho = ", ".join(f"{v:.2f}" for v in np.mean([r["rho_mean"] for r in res], 0))
    reps = sorted({r.get("repeat", 0) for r in res})
    if len(reps) > 1:   #mean over folds within a repeat then mean ± std across repeats
        cells = []
        for k in keys:
            per_rep = [np.mean([r[k] for r in res if r.get("repeat", 0) == rp]) for rp in reps]
            cells.append(f"{100 * np.mean(per_rep):.2f} ± {100 * np.std(per_rep):.2f}")
    share = f"{np.mean([r['pair_share'] for r in res]):.2f}" if "pair_share" in res[0] else ""
    print(f"| {os.path.relpath(run, root)} | {len(res)} | " + " | ".join(cells) + f" | {rho} | {share} |")
