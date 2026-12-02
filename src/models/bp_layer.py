"""
Core Novel Method H3 (PhishBP):
GNN Encoder + Differentiable Loopy Belief Propagation Layer with learnable
per-relation 2x2 compatibility potentials (Ψ_r) and learnable per-relation
damping, trained end-to-end.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


def log_sum_exp(x: torch.Tensor, dim: int) -> torch.Tensor:
    m = x.max(dim=dim, keepdim=True).values
    return (x - m).exp().sum(dim=dim, keepdim=True).log() + m


class BPMessagePassingLayer(nn.Module):
    """
    Differentiable Loopy Belief Propagation in log domain.
    Learns:
      - 2x2 compatibility potential matrix Ψ_r for each relation r
      - Per-relation damping factor α_r ∈ (0, 1)
    """

    def __init__(self, num_relations: int, num_iterations: int = 5, damping: float = 0.5):
        super().__init__()
        self.num_relations = num_relations
        self.num_iterations = num_iterations
        self.damping = damping

        # Learnable log-potentials: shape (num_relations, 2, 2)
        # Initialized with homophily prior: higher diagonal weights
        initial_psi = torch.zeros(num_relations, 2, 2)
        for r in range(num_relations):
            initial_psi[r] = torch.tensor([[1.5, -1.5], [-1.5, 1.5]])
        self.log_psi = nn.Parameter(initial_psi)

        # Learnable per-relation damping logits initialized to logit(damping)
        clamped_d = min(max(damping, 1e-3), 1.0 - 1e-3)
        init_logit = math.log(clamped_d / (1.0 - clamped_d))
        self.damping_logits = nn.Parameter(torch.full((num_relations,), init_logit))

    def forward(self, log_priors: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor):
        """
        Args:
            log_priors: (N, 2) tensor from GNN or seed logits
            edge_index: (2, E) undirected edge indices
            edge_type: (E,) relation type id
        Returns:
            log_beliefs: (N, 2) posterior log-beliefs
        """
        N = log_priors.size(0)
        E = edge_index.size(1)

        if E == 0:
            return log_priors - log_sum_exp(log_priors, dim=1)

        src, dst = edge_index[0], edge_index[1]
        full_src = torch.cat([src, dst], dim=0)
        full_dst = torch.cat([dst, src], dim=0)
        full_etype = torch.cat([edge_type, edge_type], dim=0)
        num_dir_edges = 2 * E

        # Directed messages: (2E, 2)
        log_msgs = torch.zeros((num_dir_edges, 2), device=log_priors.device)

        # Vectorized edge-neighborhood message passing
        rev_idx = torch.cat([
            torch.arange(E, 2 * E, device=edge_index.device),
            torch.arange(0, E, device=edge_index.device),
        ])

        alpha_e = torch.sigmoid(self.damping_logits[full_etype]).unsqueeze(-1)  # (2E, 1)

        for _ in range(self.num_iterations):
            # Sum incoming messages per node: (N, 2)
            node_incoming = torch.zeros((N, 2), device=log_priors.device)
            node_incoming.index_add_(0, full_dst, log_msgs)

            # Incoming to source node 's' minus the reverse message (from d -> s)
            s = full_src
            inc_to_s = node_incoming[s] - log_msgs[rev_idx]  # (2E, 2)
            factor_s = log_priors[s] + inc_to_s             # (2E, 2)

            # Apply relation potential: log_psi is (R, 2, 2) -> full_etype maps to (2E, 2, 2)
            psi_e = self.log_psi[full_etype]                 # (2E, 2, 2)
            joint = psi_e + factor_s.unsqueeze(2)            # (2E, 2, 2)

            # Marginalize out source x_s via log-sum-exp -> new message for x_d
            new_msg = log_sum_exp(joint, dim=1).squeeze(1)   # (2E, 2)
            new_msg = new_msg - log_sum_exp(new_msg, dim=1)

            # Apply learned per-relation damping
            log_msgs = alpha_e * new_msg + (1.0 - alpha_e) * log_msgs

        # Final belief aggregation
        node_incoming = torch.zeros((N, 2), device=log_priors.device)
        node_incoming.index_add_(0, full_dst, log_msgs)
        log_beliefs = log_priors + node_incoming
        log_beliefs = log_beliefs - log_sum_exp(log_beliefs, dim=1)
        return log_beliefs


class ResidualSAGEEncoder(nn.Module):
    """
    2-layer Residual GraphSAGE Encoder with LayerNorm, GELU, and Dropout.
    Produces node-level 2-class prior logits informed by local 2-hop neighborhoods.
    """

    def __init__(self, in_features: int, hidden_dim: int, dropout: float = 0.25):
        super().__init__()
        self.input_proj = nn.Linear(in_features, hidden_dim)
        self.conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2 if hidden_dim >= 4 else hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2 if hidden_dim >= 4 else hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.input_proj(x))
        h1 = self.norm1(h + F.dropout(F.gelu(self.conv1(h, edge_index)), p=self.dropout, training=self.training))
        h2 = self.norm2(h1 + F.dropout(F.gelu(self.conv2(h1, edge_index)), p=self.dropout, training=self.training))
        return self.head(h2)


class PhishBPHybridH3(nn.Module):
    """
    End-to-end H3 Hybrid Model:
    GNN Encoder (or MLP fallback) -> Initial Log-Prior Beliefs -> Differentiable BP Layer -> Posteriors
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_relations: int,
        bp_iters: int = 5,
        damping: float = 0.5,
        use_gnn: bool = True,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.use_gnn = use_gnn
        if use_gnn:
            self.encoder = ResidualSAGEEncoder(in_features, hidden_dim, dropout=dropout)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),
            )
        self.bp_layer = BPMessagePassingLayer(
            num_relations=num_relations,
            num_iterations=bp_iters,
            damping=damping,
        )

    def encode_priors(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        logits = self.encoder(x, edge_index) if self.use_gnn else self.encoder(x)
        return F.log_softmax(logits, dim=-1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor):
        # 1. GNN / Feature encoder generates node-level log-priors
        log_priors = self.encode_priors(x, edge_index)

        # 2. End-to-end BP message passing refines priors with graph topology and learned potentials
        log_beliefs = self.bp_layer(log_priors, edge_index, edge_type)
        return log_beliefs
