"""Static FC + logistic regression baseline, on the same folds as train.py.

Each subject's whole-scan Pearson FC matrix is Fisher z-transformed, its 4,005
upper-triangle values are standardized, and an L2-regularized logistic regression
is fit with the regularization strength chosen by inner 5-fold cross-validation
on the training fold only.

Two protocols:

  original:
      python static_baseline.py --data abide176.pt
      -> stratified 10-fold, one repeat, AUC from predicted probabilities,
         std across folds.

  matched to the graph models (--split kfold --auc_from pred --repeats 10):
      python static_baseline.py --data abide176.pt --split kfold --auc_from pred --repeats 10
      -> plain shuffled KFold with the same split seeds as train.py, AUC from hard
         0/1 predictions, mean over folds within each repeat, then mean +/- std
         across repeats (as summarize.py reports the graph models).

Add --csv results/static.csv to save per-fold results.
"""
import argparse
import csv

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = [25, 50, 100, 125, 150, 175, 200, 225, 250, 275]   #same as train.py


def features(ts):
    N = ts.shape[2]
    iu = np.triu_indices(N, k=1)
    X = []
    for s in ts:
        fc = np.nan_to_num(np.corrcoef(s.T))
        X.append(np.arctanh(np.clip(fc, -0.999, 0.999))[iu])
    return np.stack(X)


def metrics(prob, y, auc_from):
    pred = (prob >= 0.5).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    score = pred if auc_from == "pred" else prob
    auc = roc_auc_score(y, score) if len(np.unique(y)) > 1 else float("nan")
    return {"acc": (tp + tn) / len(y), "sen": tp / max(tp + fn, 1), "spe": tn / max(tn + fp, 1),
            "f1": f1_score(y, pred, zero_division=0), "auc": auc}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--split", choices=["stratified", "kfold"], default="stratified")
    p.add_argument("--auc_from", choices=["prob", "pred"], default="prob")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    d = torch.load(args.data)
    ts, y = d["ts"].numpy(), d["y"].numpy()
    X = features(ts)
    print(f"{args.data}: {len(y)} subjects, {X.shape[1]} features, label-1 fraction {y.mean():.2f}")
    print(f"protocol: split={args.split}, repeats={args.repeats}, AUC from {args.auc_from}")

    keys = ["acc", "sen", "spe", "f1", "auc"]
    rows = []
    for r in range(args.repeats):
        cv = KFold if args.split == "kfold" else StratifiedKFold
        seed = SEEDS[r % len(SEEDS)] if args.repeats > 1 or args.split == "kfold" else 25
        splitter = cv(args.folds, shuffle=True, random_state=seed)
        for f, (tr, te) in enumerate(splitter.split(X, y)):
            clf = make_pipeline(StandardScaler(),
                                LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=5, max_iter=2000))
            clf.fit(X[tr], y[tr])
            m = metrics(clf.predict_proba(X[te])[:, 1], y[te], args.auc_from)
            m.update(repeat=r, fold=f)
            rows.append(m)
            print(f"repeat {r} fold {f}: acc {m['acc']:.3f} auc {m['auc']:.3f}")

    if args.repeats > 1:     #mean over folds within each repeat, then mean +/- std across repeats
        per_rep = {k: [np.mean([x[k] for x in rows if x["repeat"] == r]) for r in range(args.repeats)] for k in keys}
        how = "across repeats"
    else:
        per_rep = {k: [x[k] for x in rows] for k in keys}
        how = "across folds"
    print(f"\nSTATIC FC + LOGREG (mean +/- std {how}):")
    print("  " + "  ".join(f"{k} {100 * np.mean(v):.2f} +/- {100 * np.std(v):.2f}" for k, v in per_rep.items()))

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["repeat", "fold"] + keys)
            w.writeheader()
            for x in rows:
                w.writerow({k: x[k] for k in ["repeat", "fold"] + keys})
        print(f"saved {args.csv}")


if __name__ == "__main__":
    main()
