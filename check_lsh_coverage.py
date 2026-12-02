"""How sparse is MSSTAN's Reformer LSH attention at our sequence lengths?

Runs reformer_pytorch's own LSHAttention (the class behind LSHSelfAttention, which
model.py uses for --temporal lsh) with MSSTAN's settings: 8 hash rounds and a bucket
size of ceil(T/2), the sequence padded the same way model.TemporalAttention pads it.
It asks Reformer to return its attention matrix and measures the fraction of
window pairs (i != j) that receive nonzero attention, i.e. the pairs it did NOT skip.

Coverage does not depend on the input values: with only two buckets per round,
the sorted sequence is split into two chunks, and Reformer lets every chunk attend
to itself and to its neighbouring chunk, which together is the whole sequence.
Random inputs are therefore enough; --data uses real window vectors instead.

Usage:
    python check_lsh_coverage.py --out lsh_coverage.png
    python check_lsh_coverage.py --out lsh_coverage.png --seeds 50
"""
import argparse
import math

import numpy as np
import torch
from reformer_pytorch.reformer_pytorch import LSHAttention

DIM = 180          # 2H, the size of each window vector entering temporal attention
N_HASHES = 8       # MSSTAN / model.py setting


def coverage(T, bucket, n_hashes=N_HASHES, seeds=20, batch=16, return_matrix=False):
    """Fraction of off-diagonal window pairs with nonzero attention, averaged over random inputs."""
    chunk = 2 * bucket
    Tp = math.ceil(T / chunk) * chunk          # padding rule from model.TemporalAttention
    fracs, example = [], None
    for s in range(seeds):
        torch.manual_seed(s)
        attn = LSHAttention(bucket_size=bucket, n_hashes=n_hashes, causal=False, return_attn=True)
        qk = torch.randn(batch, Tp, DIM)
        v = torch.randn(batch, Tp, DIM)
        mask = torch.zeros(batch, Tp, dtype=torch.bool)
        mask[:, :T] = True
        with torch.no_grad():
            _, A, _ = attn(qk, v, input_mask=mask)
        A = A[:, :T, :T]
        off = ~torch.eye(T, dtype=torch.bool)
        fracs.append((A > 0)[:, off].float().mean().item())
        if example is None:
            example = A[0].numpy()
    out = (float(np.mean(fracs)), Tp // bucket)
    return out + ((example,) if return_matrix else ())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="lsh_coverage.png")
    p.add_argument("--seeds", type=int, default=20)
    args = p.parse_args()

    print("MSSTAN setting (bucket size = ceil(T/2), 8 hash rounds):")
    for T in (39, 66, 37):
        b = math.ceil(T / 2)
        cov, nb = coverage(T, b, seeds=args.seeds)
        print(f"  T={T:2d} windows  bucket size={b:2d}  buckets per round={nb}  "
              f"window pairs attended={cov:.1%}")

    T = 39
    sweep = [2, 4, 5, 8, 10, 13, 20]
    rows = []
    print(f"\nBucket-size sweep at T={T}:")
    for b in sweep:
        cov, nb = coverage(T, b, seeds=args.seeds)
        rows.append((b, nb, cov))
        print(f"  bucket size={b:2d}  buckets per round={nb:2d}  window pairs attended={cov:.1%}")

    _, _, A_msstan = coverage(T, 20, seeds=1, return_matrix=True)
    _, _, A_small = coverage(T, 4, seeds=1, return_matrix=True)
    cov_small = [r for r in rows if r[0] == 4][0][2]
    make_figure(A_msstan, A_small, rows, T, args.out, cov_small)
    print(f"\nsaved {args.out}")


def make_figure(A_msstan, A_small, rows, T, out, cov_small):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    INK, QUIET, CORAL, TEAL, VIOLET = "#1f2328", "#57606a", "#e76f51", "#2a9d8f", "#7b61ff"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": QUIET, "ytick.color": QUIET, "axes.edgecolor": QUIET})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    fig.patch.set_alpha(0)

    def heat(ax, A, col, title, sub):
        on = (A > 0).astype(float)
        ax.imshow(on, cmap=ListedColormap(["#f3f4f6", col]), vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", color=INK, pad=22)
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=QUIET, va="bottom")
        ax.set_xlabel("window attended to", fontsize=10)
        ax.set_ylabel("window", fontsize=10)
        ax.set_xticks([0, T - 1]); ax.set_xticklabels(["1", str(T)])
        ax.set_yticks([0, T - 1]); ax.set_yticklabels(["1", str(T)])
        ax.patch.set_alpha(0)

    heat(axes[0], A_msstan, CORAL, "MSSTAN setting", "bucket size 20 → 2 buckets: 100% of pairs attended")
    heat(axes[1], A_small, TEAL, "Smaller buckets", f"bucket size 4 → 10 buckets: {cov_small:.0%} of pairs (8 rounds)")

    ax = axes[2]
    b = [r[0] for r in rows]; cov = [100 * r[2] for r in rows]
    ax.plot(b, cov, color=VIOLET, lw=2.4, marker="o", ms=7, mfc=VIOLET, mec="white", zorder=3)
    ax.scatter([20], [cov[-1]], s=140, color=CORAL, edgecolor="white", zorder=4)
    ax.annotate("MSSTAN", (20, cov[-1]), xytext=(-62, -30), textcoords="offset points",
                fontsize=10.5, color=CORAL, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=CORAL, lw=1.2))
    ax.set_xlabel(f"bucket size (T = {T} windows, 8 hash rounds)", fontsize=10)
    ax.set_ylabel("window pairs attended (%)", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_xticks(b)
    ax.set_title("Coverage vs. bucket size", fontsize=12.5, fontweight="bold", loc="left", color=INK, pad=22)
    ax.text(0, 1.02, "share of window pairs Reformer does not skip", transform=ax.transAxes,
            fontsize=10, color=QUIET, va="bottom")
    ax.grid(axis="y", color="#d0d7de", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.patch.set_alpha(0)

    fig.text(0.01, -0.03, "Coloured cells: pairs that receive nonzero attention, combined over 8 hash rounds. The blank diagonal is Reformer's rule that a window does not attend to itself.",
             fontsize=9.5, color=QUIET, ha="left")
    fig.tight_layout(w_pad=3)
    fig.savefig(out, dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.15)


if __name__ == "__main__":
    main()
