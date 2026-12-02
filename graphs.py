"""Turn ROI time series into PyG batches of dynamic brain graphs, on the GPU.

For each subject: slide a window over time, compute the Pearson FC matrix of each
window, keep the top `threshold` fraction of edges (same rule as MSSTAN's
get_Pearson_fc), and use FC rows as node features. All B*T window graphs in a
mini-batch are packed into one disjoint PyG graph (x, edge_index, batch).
"""
import torch
from torch_geometric.utils import dense_to_sparse


def sliding_fc(ts, window, step):
    """ts [B, L, N] -> FC [B, T, N, N] with T = (L - window) // step + 1."""
    w = ts.unfold(1, window, step)                      # [B, T, N, window]
    w = w - w.mean(-1, keepdim=True)
    w = w / (w.norm(dim=-1, keepdim=True) + 1e-8)
    fc = w @ w.transpose(-1, -2)                        # [B, T, N, N]
    return torch.nan_to_num(fc.clamp(-1, 1))


def threshold_adj(fc, threshold):
    """Keep edges whose correlation is in the top `threshold` fraction of the
    upper triangle of each window's FC (MSSTAN rule); no self-loops."""
    N = fc.shape[-1]
    iu = torch.triu_indices(N, N, offset=1, device=fc.device)
    vals = fc[..., iu[0], iu[1]]                        # [B, T, E_full]
    k = int(threshold * vals.shape[-1])
    thr = vals.topk(k + 1, dim=-1).values[..., -1]      # (k+1)-th largest, as in MSSTAN
    adj = fc > thr[..., None, None]
    adj = adj & ~torch.eye(N, dtype=torch.bool, device=fc.device)
    return adj


@torch.no_grad()
def build_batch(ts, window, step, threshold):
    """ts [B, L, N] on device -> dict with PyG tensors for B*T graphs."""
    B, L, N = ts.shape
    fc = sliding_fc(ts, window, step)                   # [B, T, N, N]
    T = fc.shape[1]
    adj = threshold_adj(fc, threshold)
    G = B * T
    x = fc.reshape(G * N, N)                            # node features = FC row
    edge_index, _ = dense_to_sparse(adj.reshape(G, N, N).float())  # offsets handled per graph
    batch = torch.arange(G, device=ts.device).repeat_interleave(N)
    return {"x": x, "edge_index": edge_index, "batch": batch,
            "num_graphs": G, "B": B, "T": T, "N": N}
