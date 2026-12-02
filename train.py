"""Train/evaluate MSSTAN-PyG with repeated stratified k-fold CV.

Model selection uses an inner validation split by default (--select val).
--select test reproduces the original MSSTAN code, which picks the checkpoint
with the lowest TEST loss. 

Results go to <out_dir>/<run_name>/: one JSON per (repeat, fold) and summary.json.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from graphs import build_batch
from model import MSSTANPyG

SEEDS = [25, 50, 100, 125, 150, 175, 200, 225, 250, 275]   #using the same split seeds as in msstan

def get_args():
    p = argparse.ArgumentParser()
    #for the data and graphs
    p.add_argument("--data", required=True, help=".pt file from prepare_data.py")
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.2)
    #for the model architecture
    p.add_argument("--encoder", choices=["gps", "gin"], default="gps")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--spatial_layers", type=int, default=1)
    p.add_argument("--heads", type=int, default=1)
    p.add_argument("--spatial_dropout", type=float, default=0.0)
    p.add_argument("--pool", choices=["msstan", "topk", "sag", "asap", "learnable"], default="msstan")
    p.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.5, 0.7],
                   help="fixed ratios, or initial ratios for --pool learnable")
    p.add_argument("--rho_mode", choices=["scale", "subject"], default="scale")
    p.add_argument("--save_regions", action="store_true",
                   help="--pool learnable: save each test subject's per-region rank and keep weight per branch")
    p.add_argument("--scorer", choices=["gin", "graphconv"], default="gin",
                   help="node scorer for --pool learnable: gin = MSSTAN's, graphconv = SAGPool's")
    p.add_argument("--temporal", choices=["lsh", "full", "featlsh", "topolsh"], default="lsh",
                   help="lsh = Reformer (MSSTAN); full = dense attention; featlsh = our soft LSH hashing the "
                        "pooled features; topolsh = Module B, soft LSH hashing a structure-only window embedding")
    p.add_argument("--n_buckets", type=int, default=8, help="featlsh/topolsh: buckets per hash round (even)")
    p.add_argument("--n_hashes", type=int, default=4, help="featlsh/topolsh: hash rounds")
    p.add_argument("--hash_tau", type=float, default=0.5, help="featlsh/topolsh: bucket softmax temperature")
    p.add_argument("--hash_hard", action="store_true", help="featlsh/topolsh: one-hot buckets, straight-through grads")
    p.add_argument("--topo_dim", type=int, default=32, help="topolsh: topology embedding size")
    p.add_argument("--topo_layers", type=int, default=2, help="topolsh: GIN layers in the topology encoder")
    p.add_argument("--temporal_heads", type=int, default=1)
    p.add_argument("--bucket_size", type=int, default=0, help="0 = ceil(T/2), as in MSSTAN")
    p.add_argument("--nhid", type=int, default=32)
    p.add_argument("--nclass", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    #implementation of Module A
    p.add_argument("--budget", type=float, default=0.0, help="weight of mean(rho) penalty")
    p.add_argument("--rho_lr", type=float, default=1e-2, help="learning rate for the ratio parameters")
    p.add_argument("--temp_start", type=float, default=0.3)
    p.add_argument("--temp_end", type=float, default=0.05)
    p.add_argument("--temp_epochs", type=int, default=100, help="epochs to anneal temperature over")
    #optimization parameters
    p.add_argument("--loss", choices=["focal", "ce"], default="focal")
    p.add_argument("--flood", type=float, default=0.0,
                   help="flood regularization level b (paper: 0.5 with CE); 0 = off")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    #other protocol
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--repeats", type=int, default=1, help="number of CV repeats (MSSTAN uses 10)")
    p.add_argument("--only_folds", type=int, nargs="*", default=None, help="run a subset, e.g. for job arrays")
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--select", choices=["val", "test"], default="val",
                   help="test = original MSSTAN protocol: train on the full training fold, keep the lowest-test-loss epoch")
    p.add_argument("--split", choices=["stratified", "kfold"], default="stratified",
                   help="kfold = plain shuffled KFold, as in the original code")
    p.add_argument("--auc_from", choices=["prob", "pred"], default="prob",
                   help="pred = AUC from hard 0/1 predictions, as in the original code")
    p.add_argument("--seed", type=int, default=125)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--run_name", default=None)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def focal_loss(logits, y, gamma=2.0):
    logp = F.log_softmax(logits, -1).gather(1, y[:, None]).squeeze(1)
    return (-(1 - logp.exp()) ** gamma * logp).mean()


def run_epoch(model, ts, y, idx, args, device, train, optimizer=None):
    model.train(train)
    order = idx[torch.randperm(len(idx))] if train else idx
    tot_loss, probs, labels, rhos, shares = 0.0, [], [], [], []
    for i in range(0, len(order), args.batch_size):
        b = order[i:i + args.batch_size]
        if train and len(b) < 2:
            continue
        g = build_batch(ts[b].to(device), args.window, args.step, args.threshold)
        yb = y[b].to(device)
        with torch.set_grad_enabled(train):
            logits, rho = model(g)
            loss = focal_loss(logits, yb) if args.loss == "focal" else F.cross_entropy(logits, yb)
            total = loss + (args.budget * rho.mean() if rho is not None and args.budget > 0 else 0)
            if args.flood > 0:
                total = (total - args.flood).abs() + args.flood
            if train:
                optimizer.zero_grad()
                total.backward()
                optimizer.step()
        tot_loss += loss.item() * len(b)
        probs.append(F.softmax(logits, -1)[:, 1].detach().cpu())
        labels.append(yb.cpu())
        if rho is not None:
            rhos.append(rho.detach().cpu())
        if getattr(model, "topo_share", None) is not None:
            shares.append(model.topo_share)
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    rho = torch.cat(rhos).numpy() if rhos else None
    model.epoch_share = float(np.mean(shares)) if shares else None
    return tot_loss / len(labels), probs, labels, rho

AUC_FROM = "prob"

def metrics(probs, labels):
    pred = (probs >= 0.5).astype(int)
    tp = ((pred == 1) & (labels == 1)).sum(); tn = ((pred == 0) & (labels == 0)).sum()
    fp = ((pred == 1) & (labels == 0)).sum(); fn = ((pred == 0) & (labels == 1)).sum()
    auc = roc_auc_score(labels, pred if AUC_FROM == "pred" else probs) if len(np.unique(labels)) > 1 else float("nan")
    return {"acc": float((tp + tn) / len(labels)),
            "sen": float(tp / max(tp + fn, 1)), "spe": float(tn / max(tn + fp, 1)),
            "f1": float(f1_score(labels, pred, zero_division=0)), "auc": float(auc)}


@torch.no_grad()
def collect_regions(model, ts, idx, args, device):
    """Per test subject and branch, each region's mean normalized score rank (0 = top)
    and mean weight over the subject's windows are saved in the same subject order as idx."""
    model.eval()
    pools = list(model.pools)
    for p in pools:
        p.record = True
    ranks, keeps = [], []
    for i in range(0, len(idx), args.batch_size):
        b = idx[i:i + args.batch_size]
        g = build_batch(ts[b].to(device), args.window, args.step, args.threshold)
        model(g)
        B, T, N = g["B"], g["T"], g["N"]
        ranks.append(torch.stack([p.last_rank.view(B, T, N).mean(1) for p in pools], 1).cpu())
        keeps.append(torch.stack([p.last_keep.view(B, T, N).mean(1) for p in pools], 1).cpu())
    for p in pools:
        p.record = False
    r, k = torch.cat(ranks), torch.cat(keeps)          # [subjects, branches, regions]
    return r.numpy().round(4).tolist(), k.numpy().round(4).tolist()


def run_fold(args, ts, y, tr, va, te, num_windows, device, log):
    torch.manual_seed(args.seed)
    model = MSSTANPyG(ts.shape[2], num_windows, args).to(device)
    ratio_params = [p for n, p in model.named_parameters() if "base_logit" in n or ".gate." in n]
    ids = {id(p) for p in ratio_params}
    other = [p for p in model.parameters() if id(p) not in ids]
    groups = [{"params": other}]
    if ratio_params:
        groups.append({"params": ratio_params, "lr": args.rho_lr, "weight_decay": 0.0})
    opt = torch.optim.Adam(groups, lr=args.lr, weight_decay=args.weight_decay)
    sel_idx = te if args.select == "test" else va
    best, best_loss, bad, best_epoch = None, float("inf"), 0, 0
    rho_trace = []
    for ep in range(args.epochs):
        frac = min(ep / max(args.temp_epochs, 1), 1.0)
        model.set_temperature(args.temp_start * (args.temp_end / args.temp_start) ** frac)
        t0 = time.time()
        tr_loss, tr_p, tr_y, tr_rho = run_epoch(model, ts, y, tr, args, device, True, opt)
        sel_loss, sel_p, sel_y, _ = run_epoch(model, ts, y, sel_idx, args, device, False)
        if tr_rho is not None:
            rho_trace.append(tr_rho.mean(0).round(4).tolist())
        if sel_loss < best_loss:
            best_loss, bad, best_epoch = sel_loss, 0, ep
            best = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if not args.quiet:
            rho_s = f" rho={np.round(tr_rho.mean(0), 3).tolist()}" if tr_rho is not None else ""
            if getattr(model, "epoch_share", None) is not None:
                rho_s += f" pair_share={model.epoch_share:.3f}"
            log(f"  ep {ep:3d} train_loss {tr_loss:.4f} acc {metrics(tr_p, tr_y)['acc']:.3f} | "
                f"{args.select}_loss {sel_loss:.4f} auc {metrics(sel_p, sel_y)['auc']:.3f}{rho_s} "
                f"({time.time() - t0:.1f}s)")
        if bad >= args.patience:
            break
    model.load_state_dict(best)
    _, te_p, te_y, te_rho = run_epoch(model, ts, y, te, args, device, False)
    res = metrics(te_p, te_y)
    res["best_epoch"] = best_epoch
    if getattr(model, "epoch_share", None) is not None:
        res["pair_share"] = model.epoch_share   # mean prob. two windows share a bucket (1 = full attention)
    if te_rho is not None:
        res["rho_mean"] = te_rho.mean(0).tolist()
        res["rho_per_subject"] = te_rho.tolist()
        res["rho_trace"] = rho_trace
    res["test_idx"] = te.tolist()
    res["test_labels"] = te_y.tolist()
    res["test_probs"] = [round(float(v), 5) for v in te_p]   # predicted P(label 1), same order as test_idx
    if args.save_regions and args.pool == "learnable":
        res["region_rank"], res["region_keep"] = collect_regions(model, ts, te, args, device)
    return res


def main():
    args = get_args()
    global AUC_FROM
    AUC_FROM = args.auc_from
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.load(args.data)
    ts, y = d["ts"].float(), d["y"].long()
    num_windows = (ts.shape[1] - args.window) // args.step + 1

    name = args.run_name or f"{args.pool}_{args.temporal}" + (f"_{args.rho_mode}_b{args.budget}" if args.pool == "learnable" else "")
    out = os.path.join(args.out_dir, name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "args.json"), "w"), indent=2)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    log(f"device={device} subjects={len(y)} windows/subject={num_windows} nodes={ts.shape[2]} run={name}")
    all_res = []
    for r in range(args.repeats):
        cv = KFold if args.split == "kfold" else StratifiedKFold
        skf = cv(args.folds, shuffle=True, random_state=SEEDS[r % len(SEEDS)])
        for f, (trval, te) in enumerate(skf.split(np.zeros(len(y)), y.numpy())):
            if args.only_folds is not None and f not in args.only_folds:
                continue
            if args.select == "test":      # original protocol: no validation split
                tr, va = trval, te
            else:
                tr, va = train_test_split(trval, test_size=args.val_frac, stratify=y[trval].numpy(),
                                          random_state=SEEDS[r % len(SEEDS)])
            log(f"repeat {r} fold {f}: train {len(tr)} val {len(va)} test {len(te)}")
            res = run_fold(args, ts, y, torch.tensor(tr), torch.tensor(va), torch.tensor(te),
                           num_windows, device, log)
            res.update(repeat=r, fold=f)
            json.dump(res, open(os.path.join(out, f"r{r}_f{f}.json"), "w"))
            log(f"repeat {r} fold {f} TEST " + " ".join(f"{k} {res[k]:.4f}" for k in ["acc", "sen", "spe", "f1", "auc"])
                + (f" rho {np.round(res['rho_mean'], 3).tolist()}" if "rho_mean" in res else ""))
            all_res.append(res)

    summary = {k: [float(np.mean([r[k] for r in all_res])), float(np.std([r[k] for r in all_res]))]
               for k in ["acc", "sen", "spe", "f1", "auc"]}
    if "rho_mean" in all_res[0]:
        summary["rho_mean"] = np.mean([r["rho_mean"] for r in all_res], 0).tolist()
    summary["n_folds_run"] = len(all_res)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    log("SUMMARY " + json.dumps(summary))


if __name__ == "__main__":
    main()
