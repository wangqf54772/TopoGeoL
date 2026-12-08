import math

import torch
from torch import nn
from torch.nn import functional as F


@torch.sparse.check_sparse_tensor_invariants()
def propagation(train_positives, n_drugs, n_nodes):
    """Symmetric degree normalization, with both edge directions and self-loops."""
    d, p = train_positives.T
    p = p + n_drugs
    nodes = torch.arange(n_nodes, device=d.device)
    row = torch.cat((d, p, nodes))
    col = torch.cat((p, d, nodes))
    inv_degree = torch.bincount(row, minlength=n_nodes).float().rsqrt()
    return torch.sparse_coo_tensor(
        torch.stack((row, col)), inv_degree[row] * inv_degree[col], (n_nodes, n_nodes)
    ).coalesce()


class CrossScaleBlock(nn.Module):
    """Pre-LN token mixing, with one self-attention and one FFN residual."""

    def __init__(self, d, heads, dropout, attention_dropout):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, dropout=attention_dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        qkv = self.attn_norm(tokens)
        mixed, _ = self.attention(qkv, qkv, qkv, need_weights=False)
        tokens = tokens + self.dropout(mixed)
        return tokens + self.dropout(self.ffn(tokens))


class TopoGeoL(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.hidden_dim
        self.hops = args.hops
        self.eta = 0.1
        self.beta = args.beta
        self.rho = 0.3 
        self.temperature = args.temperature
        self.mpil_temperature = 0.2

        self.drug_prior = nn.Linear(512, d)
        self.target_prior = nn.Linear(1024, d)
        self.hop_projection = nn.Linear(d + args.pe_dim, d)
        self.cross_scale = nn.Sequential(*(
            CrossScaleBlock(d, args.heads, dropout=0.3, attention_dropout=0.1) for _ in range(2)
        ))

        self.scale_score = nn.Linear(d, 1, bias=False)
        self.readout_norm = nn.LayerNorm(d)
        self.type_gates = nn.Parameter(torch.zeros(2, d))  # sigmoid(0) = 0.5
        self.drug_contrast = nn.Linear(d, 128)
        self.target_contrast = nn.Linear(d, 128)
        self.scorer = nn.Sequential(
            nn.Linear(4 * d, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )
        std = 0.02 / math.sqrt(2)
        for module in (self.hop_projection, self.scale_score, *self.cross_scale.modules()):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.normal_(module.in_proj_weight, std=std)
                nn.init.zeros_(module.in_proj_bias)

    def encode(self, drug_features, target_features, pe, graph):
        x = torch.cat((self.drug_prior(drug_features), self.target_prior(target_features)))
        n_drugs = drug_features.shape[0]

        hop = torch.cat((x, pe), dim=-1)
        hops = [hop]
        for _ in range(self.hops):
            hop = torch.sparse.mm(graph, hop)
            hops.append(hop)
        tokens = self.hop_projection(torch.stack(hops, dim=1))

        mixed = self.cross_scale(tokens)
        neighbors = mixed[:, 1:]
        coefficients = self.scale_score(neighbors).softmax(dim=1)
        z_graph = self.readout_norm(mixed[:, 0] + (coefficients * neighbors).sum(dim=1))

        drug_gate, target_gate = self.type_gates.sigmoid()
        mix = torch.cat((
            torch.lerp(z_graph[:n_drugs], x[:n_drugs], drug_gate),
            torch.lerp(z_graph[n_drugs:], x[n_drugs:], target_gate),
        ))
        local = (1 - self.eta) * mix + self.eta * torch.sparse.mm(graph, mix)
        blocks = []
        for values in (local[:n_drugs], local[n_drugs:]):
            unit = F.normalize(values, dim=-1)
            attention = (unit @ unit.T / self.temperature).softmax(dim=-1)
            blocks.append(values + self.beta * (attention @ values))
        drug_z, target_z = (z_graph + self.rho * torch.cat(blocks)).split(
            (n_drugs, target_features.shape[0])
        )
        return drug_z, target_z

    def score(self, drug_z, target_z, pairs):
        drug = drug_z[pairs[:, 0]]
        target = target_z[pairs[:, 1]]
        pair_features = torch.cat((drug, target, drug - target, drug * target), dim=-1)
        return self.scorer(pair_features).squeeze(-1)

    def mpil(self, drug_z, target_z, positive_mask, drug_anchors, target_anchors):
        drug = F.normalize(self.drug_contrast(drug_z), dim=-1)
        target = F.normalize(self.target_contrast(target_z), dim=-1)
        logits = drug @ target.T / self.mpil_temperature
        positives = logits.masked_fill(~positive_mask, -torch.inf)
        d = logits[drug_anchors].logsumexp(1) - positives[drug_anchors].logsumexp(1)
        p = logits[:, target_anchors].logsumexp(0) - positives[:, target_anchors].logsumexp(0)
        return (d.mean() + p.mean()) / 2
