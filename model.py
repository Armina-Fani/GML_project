"""MSSTAN re-implemented in PyTorch Geometric, plus Module A and B

Pipeline per subject:
  window graphs --[spatial GNN encoder]--> node embeddings
               --[3 parallel pooling branches]--> 3 graph embeddings per window
               --[temporal attention per branch]--> summed, averaged over time --> MLP --> logits

Pooling options (--pool):
  msstan    GIN scorer + tanh + hard top-k, x * score   (reimplemantion of MSSTAN's SelfAttentionPooling)
  topk      torch_geometric TopKPooling
  sag       torch_geometric SAGPooling
  asap      torch_geometric ASAPooling  
  learnable Module A: GIN scorer + soft rank-based top-k with a learned retention ratio
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GINConv, GPSConv, GraphConv, MLP, ASAPooling, SAGPooling, TopKPooling,
                                global_add_pool, global_max_pool, global_mean_pool)
from torch_geometric.nn.pool.select.topk import topk
from torch_geometric.utils import to_dense_batch


def gin(in_dim, hid, out_dim):
    return GINConv(MLP([in_dim, hid, out_dim], norm="batch_norm"), train_eps=True)


# ---------------------------------------------------------------- spatial encoder
class SpatialEncoder(nn.Module):
    """GPS layers: local GIN message passing over the thresholded FC graph plus
    global multi-head attention within each window graph. 'gin' drops the global part."""

    def __init__(self, in_dim, hidden, layers=1, heads=1, dropout=0.0, kind="gps"):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.kind = kind
        self.layers = nn.ModuleList()
        for _ in range(layers):
            if kind == "gps":
                self.layers.append(GPSConv(hidden, gin(hidden, hidden, hidden), heads=heads, dropout=dropout))
            else:
                self.layers.append(gin(hidden, hidden, hidden))

    def forward(self, x, edge_index, batch):
        x = self.inp(x)
        for layer in self.layers:
            x = layer(x, edge_index, batch) if self.kind == "gps" else F.relu(layer(x, edge_index)) + x
        return x


# ---------------------------------------------------------------- pooling branches
def readout(x, batch, num_graphs):
    return torch.cat([global_mean_pool(x, batch, num_graphs), global_max_pool(x, batch, num_graphs)], -1)


class MSSTANPool(nn.Module):
    """MSSTAN's SelfAttentionPooling: GIN score, tanh, keep top ratio*N nodes, scale by score."""

    def __init__(self, hidden, ratio):
        super().__init__()
        self.ratio = ratio
        self.score = gin(hidden, hidden // 2, 1)

    def forward(self, x, edge_index, batch, num_graphs, **_):
        s = torch.tanh(self.score(x, edge_index).view(-1))
        perm = topk(s, self.ratio, batch)
        h = x[perm] * s[perm].unsqueeze(-1)
        return readout(h, batch[perm], num_graphs), {}


class PyGPool(nn.Module):
    """Wrap PyG's TopK / SAG / ASAP pooling with the same mean+max readout."""

    def __init__(self, hidden, ratio, kind):
        super().__init__()
        self.kind = kind
        self.pool = {"topk": TopKPooling, "sag": SAGPooling, "asap": ASAPooling}[kind](hidden, ratio)

    def forward(self, x, edge_index, batch, num_graphs, **_):
        out = self.pool(x, edge_index, batch=batch)
        h, b = out[0], out[3]   # (x, edge_index, edge_attr/weight, batch, perm, ...)
        return readout(h, b, num_graphs), {}


class LearnableRatioPool(nn.Module):
    """Module A. Scores nodes with a GIN (as MSSTAN), but replaces hard top-k with a
    soft, rank-based mask whose cut-off rho is learned:

        m_i = sigmoid((rho - rank_i / N) / temperature)

    rank_i = 0 for the highest-scoring node. As temperature -> 0 this becomes hard
    top-(rho*N); at moderate temperature, the classification loss sends gradient to rho
    through the nodes near the cut-off.

    rho modes:
      scale    one learned ratio per branch (shared by all subjects)
      subject  per-branch base ratio + a gate that shifts it per subject, from the
               subject's mean node embedding over all of its windows.
    """

    def __init__(self, hidden, init_ratio, mode="scale", rho_min=0.05, scorer="gin"):
        super().__init__()
        self.mode, self.rho_min = mode, rho_min
        #'gin': MSSTAN's scorer; 'graphconv': SAGPool's scorer (PyG SAGPooling default, one GraphConv layer)
        self.score = gin(hidden, hidden // 2, 1) if scorer == "gin" else GraphConv(hidden, 1)
        p = (init_ratio - rho_min) / (1 - rho_min)
        self.base_logit = nn.Parameter(torch.tensor(math.log(p / (1 - p))))
        if mode == "subject":
            self.gate = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)   #starts at init_ratio
        self.temperature = 0.3

    def forward(self, x, edge_index, batch, num_graphs, B=None, T=None, **_):
        s = torch.tanh(self.score(x, edge_index).view(-1))

        if self.mode == "subject":
            subj = batch // T                                         #window graph -> subject id
            summary = global_mean_pool(x, subj, B)                    #[B, H]
            logit = self.base_logit + self.gate(summary).view(-1)     #[B]
            logit = logit.repeat_interleave(T)                        #[G]
        else:
            logit = self.base_logit.expand(num_graphs)
        rho = self.rho_min + (1 - self.rho_min) * torch.sigmoid(logit)  #[G]

        dense_s, valid = to_dense_batch(s, batch, fill_value=-2.0)   #[G, N]
        n_nodes = valid.sum(1, keepdim=True).float()
        rank = dense_s.argsort(1, descending=True).argsort(1).float() / n_nodes
        m_dense = torch.sigmoid((rho.unsqueeze(1) - rank) / self.temperature)
        if getattr(self, "record", False):          #region analysis: per window, per region
            self.last_rank, self.last_keep = rank.detach(), m_dense.detach()
        m = m_dense[valid]                                            #back to node level

        h = x * s.unsqueeze(-1)
        mean = global_add_pool(m.unsqueeze(-1) * h, batch, num_graphs) / \
            global_add_pool(m.unsqueeze(-1), batch, num_graphs).clamp_min(1e-6)
        mx = global_max_pool(h + torch.log(m + 1e-6).unsqueeze(-1), batch, num_graphs)
        return torch.cat([mean, mx], -1), {"rho": rho}


#temporal attention
class TemporalAttention(nn.Module):
    """'lsh' = Reformer LSH self-attention (as MSSTAN); 'full' = standard multi-head attention."""

    def __init__(self, dim, heads, kind, bucket_size, n_hashes=8):
        super().__init__()
        self.kind, self.bucket_size = kind, bucket_size
        if kind == "lsh":
            from reformer_pytorch import LSHSelfAttention
            self.attn = LSHSelfAttention(dim=dim, heads=heads, bucket_size=bucket_size,
                                         n_hashes=n_hashes, causal=False)
        else:
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, seq, **_):                           # seq [B, T, D]
        B, T, D = seq.shape
        if self.kind == "full":
            return self.attn(seq, seq, seq, need_weights=False)[0], torch.ones(B, T, dtype=torch.bool, device=seq.device)
        chunk = 2 * self.bucket_size
        Tp = math.ceil(T / chunk) * chunk
        mask = torch.zeros(B, Tp, dtype=torch.bool, device=seq.device)
        mask[:, :T] = True
        seq = F.pad(seq, (0, 0, 0, Tp - T))
        return self.attn(seq, input_mask=mask)[:, :T], mask[:, :T]


# ---------------------------------------------------------------- Module B: topology-aware LSH
class TopologyEncoder(nn.Module):
    """Structure-only embedding of each window graph.

    Node features are just the ROI identity (a learned embedding per brain region), and
    message passing runs over the thresholded edges, so the result depends only on WHICH
    regions are connected in that window, not on the FC values the spatial encoder sees.
    Two windows get similar embeddings when their binary connectome topology is similar.
    """

    def __init__(self, num_nodes, dim, layers=2):
        super().__init__()
        self.roi = nn.Embedding(num_nodes, dim)
        self.convs = nn.ModuleList(gin(dim, dim, dim) for _ in range(layers))

    def forward(self, edge_index, batch, num_graphs, N):
        node_id = torch.arange(batch.numel(), device=batch.device) % N
        h = self.roi(node_id)
        for conv in self.convs:
            h = F.relu(conv(h, edge_index)) + h
        return global_add_pool(h, batch, num_graphs) / N            #[G, dim]


class SoftLSHAttention(nn.Module):
    """Deterministic, differentiable LSH attention over the window sequence.

    Each window gets a hash key (topology embedding for 'topolsh', its own pooled feature
    vector for 'featlsh'). As in Reformer, keys are L2-normalised and projected with fixed
    random rotations R (one per hash round): bucket logits = [kR, -kR]. Instead of a hard
    argmax, a softmax with temperature tau gives soft bucket assignments P, and

        S_ij = mean over hash rounds of  P_i . P_j     (probability windows i, j share a bucket)

    enters attention as a bias log(S_ij): windows that hash together attend to each other,
    others are (softly) masked. Gradients flow into the hash keys, so the topology encoder
    learns what structure is worth bucketing on. Rotations are fixed buffers, so unlike
    Reformer the same input always hashes the same way (no noise in validation loss).
    --hash_hard uses one-hot buckets with a straight-through gradient instead.
    """

    def __init__(self, dim, key_dim, heads, n_buckets, n_hashes, tau, hard=False):
        super().__init__()
        assert n_buckets % 2 == 0, "n_buckets must be even"
        self.heads, self.tau, self.hard = heads, tau, hard
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.register_buffer("R", torch.randn(n_hashes, key_dim, n_buckets // 2))
        self.last_share = None

    def forward(self, seq, hash_key=None, **_):            #seq [B, T, D], hash_key [B, T, K]
        B, T, D = seq.shape
        key = seq if hash_key is None else hash_key
        #center within each subject's sequence: hash on how a window differs from that subject's
        #other windows, not on the component all its windows share (else everything hashes together)
        key = F.normalize(key - key.mean(1, keepdim=True), dim=-1)
        logits = torch.einsum("btk,hkn->bthn", key, self.R)
        logits = torch.cat([logits, -logits], -1)                   #[B, T, H, n_buckets]
        P = F.softmax(logits / self.tau, -1)
        if self.hard:
            P = F.one_hot(P.argmax(-1), P.shape[-1]).float() + P - P.detach()
        S = torch.einsum("bihn,bjhn->bij", P, P) / P.shape[2]        #[B, T, T] in [0, 1]
        self.last_share = S.detach().mean()

        q, k, v = self.qkv(seq).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(D // self.heads) + torch.log(S + 1e-6).unsqueeze(1)
        o = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(o), torch.ones(B, T, dtype=torch.bool, device=seq.device)


#full model
class MSSTANPyG(nn.Module):
    def __init__(self, num_nodes, num_windows, args):
        super().__init__()
        H = args.hidden
        self.encoder = SpatialEncoder(num_nodes, H, args.spatial_layers, args.heads,
                                      args.spatial_dropout, args.encoder)
        self.pools = nn.ModuleList()
        for r in args.ratios:
            if args.pool == "msstan":
                self.pools.append(MSSTANPool(H, r))
            elif args.pool == "learnable":
                self.pools.append(LearnableRatioPool(H, r, args.rho_mode, scorer=getattr(args, 'scorer', 'gin')))
            else:
                self.pools.append(PyGPool(H, r, args.pool))
        bucket = args.bucket_size if args.bucket_size > 0 else math.ceil(num_windows / 2)
        self.temporal_kind = args.temporal
        if args.temporal in ("topolsh", "featlsh"):
            key_dim = args.topo_dim if args.temporal == "topolsh" else 2 * H
            self.temporal = nn.ModuleList(
                SoftLSHAttention(2 * H, key_dim, args.temporal_heads, args.n_buckets, args.n_hashes,
                                 args.hash_tau, args.hash_hard) for _ in args.ratios)
        else:
            self.temporal = nn.ModuleList(
                TemporalAttention(2 * H, args.temporal_heads, args.temporal, bucket) for _ in args.ratios)
        self.topo = TopologyEncoder(num_nodes, args.topo_dim, args.topo_layers) if args.temporal == "topolsh" else None
        self.topo_share = None
        self.head = nn.Sequential(
            nn.Linear(2 * H, args.nhid), nn.ReLU(), nn.Dropout(args.dropout),
            nn.Linear(args.nhid, args.nhid // 2), nn.ReLU(), nn.Dropout(args.dropout),
            nn.Linear(args.nhid // 2, args.nclass))

    def set_temperature(self, t):
        for p in self.pools:
            if isinstance(p, LearnableRatioPool):
                p.temperature = t

    def forward(self, g):
        B, T = g["B"], g["T"]
        x = self.encoder(g["x"], g["edge_index"], g["batch"])
        topo_key = None
        if self.topo is not None:                 # one structure embedding per window, shared by all scales
            topo_key = self.topo(g["edge_index"], g["batch"], g["num_graphs"], g["N"]).view(B, T, -1)
        out, rhos, shares = 0, [], []
        for pool, temporal in zip(self.pools, self.temporal):
            z, info = pool(x, g["edge_index"], g["batch"], g["num_graphs"], B=B, T=T)
            seq, mask = temporal(z.view(B, T, -1), hash_key=topo_key)
            out = out + seq
            if getattr(temporal, "last_share", None) is not None:
                shares.append(temporal.last_share)
            if "rho" in info:
                rhos.append(info["rho"].view(B, T).mean(1))      #per-subject ratio for this branch
        self.topo_share = torch.stack(shares).mean().item() if shares else None
        m = mask.unsqueeze(-1).float()
        pooled = (out * m).sum(1) / m.sum(1)
        logits = self.head(pooled)
        rho = torch.stack(rhos, 1) if rhos else None             #[B, n_branches]
        return logits, rho
