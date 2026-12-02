"""Build a compact dataset file: one ROI time series per subject plus labels.

Dynamic graphs (sliding-window FC + thresholded adjacency) are NOT precomputed;
they are built on the GPU at train time by graphs.py. This keeps the dataset
file tiny (~70 MB for ABIDE) and lets you change window/step/threshold
without re-running this script.

 abide      Downloads ABIDE-I preprocessed (PCP, CPAC pipeline, AAL atlas) via nilearn.

Output: a .pt file with keys ts [S, L, N] float32, y [S] long, site, subject, meta.
"""
import argparse
import glob
import os

import numpy as np
import torch


def parse_slice(s):
    a, b = s.split(":")
    return slice(int(a) if a else None, int(b) if b else None)


def load_abide(args):
    from nilearn.datasets import fetch_abide_pcp

    ds = fetch_abide_pcp(
        data_dir=args.download_dir,
        pipeline="cpac",
        band_pass_filtering=True,
        global_signal_regression=False,
        derivatives=["rois_aal"],
        quality_checked=True,
    )
    pheno = ds.phenotypic
    if not hasattr(pheno, "iloc"):  #older nilearn returns a recarray
        import pandas as pd
        pheno = pd.DataFrame(pheno)
    series, labels, sites, subjects = [], [], [], []
    for i, ts in enumerate(ds.rois_aal):
        row = pheno.iloc[i]
        series.append(np.asarray(ts, dtype=np.float32))
        labels.append(1 if int(row["DX_GROUP"]) == 1 else 0)  #DX_GROUP: 1 = ASD, 2 = control
        sites.append(str(row["SITE_ID"]))
        subjects.append(str(row["SUB_ID"]))
    return series, labels, sites, subjects


def read_ts_file(path, mat_key):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.load(path)
    if ext == ".mat":
        from scipy.io import loadmat
        return loadmat(path)[mat_key]
    delim = "," if ext == ".csv" else None
    return np.loadtxt(path, delimiter=delim)


def load_folder(args):
    import pandas as pd

    lab = pd.read_csv(args.labels_csv)
    lab["subject"] = lab["subject"].astype(str)
    files = sorted(
        f for f in glob.glob(os.path.join(args.ts_dir, "**", "*"), recursive=True)
        if os.path.splitext(f)[1].lower() in {".npy", ".mat", ".txt", ".1d", ".csv"}
    )
    series, labels, sites, subjects = [], [], [], []
    missing = 0
    for _, row in lab.iterrows():
        match = [f for f in files if row["subject"] in os.path.basename(f)]
        if not match:
            missing += 1
            continue
        ts = read_ts_file(match[0], args.mat_key).astype(np.float32)
        if args.time_axis == 1:
            ts = ts.T
        series.append(ts)
        labels.append(int(row["label"]))
        sites.append(str(row["site"]) if "site" in row else "NA")
        subjects.append(row["subject"])
    if missing:
        print(f"[warn] {missing} subjects in the CSV had no matching time-series file")
    return series, labels, sites, subjects


def make_synthetic(args):
    """Two groups; group 1 has extra shared signal in 12 ROIs during part of the scan."""
    rng = np.random.default_rng(0)
    S, L, N = args.synthetic_subjects, args.total_len, 90
    series, labels = [], []
    for s in range(S):
        y = s % 2
        ts = rng.standard_normal((L, N)).astype(np.float32)
        if y == 1:
            shared = rng.standard_normal((L, 1)).astype(np.float32)
            on = np.zeros((L, 1), np.float32)
            on[L // 3 : 2 * L // 3] = 1.0
            ts[:, :12] += 0.8 * shared * on
        series.append(ts)
        labels.append(y)
    return series, labels, ["synth"] * S, [f"s{s}" for s in range(S)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["abide", "folder", "synthetic"], required=True)
    p.add_argument("--out", required=True, help="output .pt file")
    p.add_argument("--total_len", type=int, default=230,
                   help="keep subjects with >= this many timepoints, truncate to it (MSSTAN uses 230)")
    p.add_argument("--rois", default="0:90", help="ROI column slice; AAL cerebral regions are 0:90")
    p.add_argument("--download_dir", default="./abide_raw")
    p.add_argument("--ts_dir")
    p.add_argument("--labels_csv", help="CSV with columns subject,label[,site]")
    p.add_argument("--mat_key", default="ROISignals", help="variable name inside .mat files")
    p.add_argument("--time_axis", type=int, default=0, help="0 if files are time x ROI, 1 if ROI x time")
    p.add_argument("--synthetic_subjects", type=int, default=120)
    args = p.parse_args()

    loader = {"abide": load_abide, "folder": load_folder, "synthetic": make_synthetic}[args.source]
    series, labels, sites, subjects = loader(args)
    roi = parse_slice(args.rois)
    series = [s[:, roi] for s in series]

    lengths = np.array([s.shape[0] for s in series])
    print(f"loaded {len(series)} subjects, {series[0].shape[1]} ROIs")
    print("timepoints  min/25%/50%/75%/max:", np.percentile(lengths, [0, 25, 50, 75, 100]).astype(int))
    for L in (100, 150, 176, 196, 230, 280):
        print(f"  subjects with >= {L:3d} timepoints: {(lengths >= L).sum()}")

    keep = [i for i, s in enumerate(series)
            if s.shape[0] >= args.total_len and np.isfinite(s).all()]
    dropped = len(series) - len(keep)
    print(f"keeping {len(keep)} subjects (dropped {dropped} too short or non-finite) at total_len={args.total_len}")

    ts = torch.tensor(np.stack([series[i][: args.total_len] for i in keep]))
    y = torch.tensor([labels[i] for i in keep], dtype=torch.long)
    flat = ts.std(dim=1) < 1e-8
    if flat.any():
        print(f"[warn] {int(flat.any(1).sum())} subjects have constant ROIs; their correlations are set to 0")
    print(f"class balance: {int((y == 0).sum())} label-0 / {int((y == 1).sum())} label-1")

    torch.save({
        "ts": ts, "y": y,
        "site": [sites[i] for i in keep],
        "subject": [subjects[i] for i in keep],
        "meta": vars(args),
    }, args.out)
    print(f"saved {args.out}  ts shape {tuple(ts.shape)}")


if __name__ == "__main__":
    main()
