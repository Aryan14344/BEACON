"""
PhishBP Industrial Deep Architecture
=====================================
Multi-Modal Deep Phishing Detection Network combining:
  1. Deep Character-level CNN (Multi-scale 1D Convolutions with kernels 3, 5, 7, 9)
     Captures character-level typosquatting, homoglyphs, and orthographic evasion.
  2. Dense Infrastructure & DNS Telemetry Stream
  3. Cross-Feature Fusion Projection
  4. Differentiable Loopy Belief Propagation Layer with Learnable Relational Potentials
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.bp_layer import BPMessagePassingLayer, ResidualSAGEEncoder


# Printable ASCII character vocabulary for URL tokenization
CHAR_VOCAB = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "-._~:/?#[]@!$&'()*+,;=%"
    "\\\"^`{|} \t"
)
CHAR_TO_IDX = {c: i + 2 for i, c in enumerate(CHAR_VOCAB)}  # 0: PAD, 1: UNK
VOCAB_SIZE = len(CHAR_TO_IDX) + 2
MAX_URL_LEN = 200


def tokenize_url(url: str, max_len: int = MAX_URL_LEN) -> torch.Tensor:
    """
    Converts a raw URL string into a fixed-length character integer tensor.
    """
    indices = [CHAR_TO_IDX.get(c, 1) for c in url[:max_len]]
    if len(indices) < max_len:
        indices += [0] * (max_len - len(indices))
    return torch.tensor(indices, dtype=torch.long)


def batch_tokenize_urls(urls: list[str], max_len: int = MAX_URL_LEN) -> torch.Tensor:
    """
    Batches an array of URL strings into a (B, max_len) tensor.
    """
    return torch.stack([tokenize_url(u, max_len) for u in urls], dim=0)


class MultiScaleCharCNN(nn.Module):
    """
    Multi-Scale Character-level 1D-CNN Encoder.
    Extracts orthographic, lexical, and brand-mimicking patterns across
    multiple n-gram windows (3, 5, 7, 9).
    """
    def __init__(self, vocab_size: int = VOCAB_SIZE, embed_dim: int = 64, out_dim: int = 256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Parallel Multi-Scale Convolutions
        self.conv3 = nn.Sequential(
            nn.Conv1d(embed_dim, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2)
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(embed_dim, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2)
        )
        self.conv7 = nn.Sequential(
            nn.Conv1d(embed_dim, 96, kernel_size=7, padding=3),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2)
        )
        self.conv9 = nn.Sequential(
            nn.Conv1d(embed_dim, 96, kernel_size=9, padding=4),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2)
        )

        total_channels = 96 * 4  # 384
        self.conv_fuse = nn.Sequential(
            nn.Conv1d(total_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(1)
        )

        self.fc = nn.Sequential(
            nn.Linear(256, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.35)
        )

    def forward(self, x_char: torch.Tensor) -> torch.Tensor:
        # x_char: (B, L)
        emb = self.embedding(x_char).transpose(1, 2)  # (B, embed_dim, L)
        
        c3 = self.conv3(emb)
        c5 = self.conv5(emb)
        c7 = self.conv7(emb)
        c9 = self.conv9(emb)
        
        cat = torch.cat([c3, c5, c7, c9], dim=1)  # (B, 384, L/2)
        pooled = self.conv_fuse(cat).squeeze(-1)   # (B, 256)
        return self.fc(pooled)                   # (B, out_dim)


class DeepPhishBPHybrid(nn.Module):
    """
    Industrial-Grade Dual-Stream PhishBP Model:
      Stream A: MultiScaleCharCNN over raw character sequences (256-dim)
      Stream B: Dense MLP over 21-dim DNS/lexical features (64-dim)
      Fusion  : Cross-stream projection (320 -> 128 -> 2 priors)
      Graph   : Differentiable Loopy Belief Propagation with learned per-relation potentials
    """
    def __init__(
        self,
        num_features: int = 21,
        char_embed_dim: int = 64,
        char_out_dim: int = 256,
        tabular_hidden: int = 64,
        num_relations: int = 2,
        bp_iters: int = 5,
        damping: float = 0.5
    ):
        super().__init__()
        # Stream 1: Character CNN
        self.char_encoder = MultiScaleCharCNN(
            vocab_size=VOCAB_SIZE,
            embed_dim=char_embed_dim,
            out_dim=char_out_dim
        )
        
        # Stream 2: Tabular DNS/Lexical Stream
        self.tabular_encoder = nn.Sequential(
            nn.Linear(num_features, tabular_hidden),
            nn.LayerNorm(tabular_hidden),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        # Graph Fusion Head (Residual GraphSAGE over fused multi-modal representations)
        combined_dim = char_out_dim + tabular_hidden
        self.gnn_fusion = ResidualSAGEEncoder(
            in_features=combined_dim,
            hidden_dim=128,
            dropout=0.3,
        )

        # Stream 3: Differentiable BP Message Passing Layer
        self.bp_layer = BPMessagePassingLayer(
            num_relations=num_relations,
            num_iterations=bp_iters,
            damping=damping,
        )

        # Post-hoc temperature scaling parameter (1.0 = unscaled)
        self.temperature = nn.Parameter(torch.ones(1))

    def encode_priors(
        self,
        x_char: torch.Tensor,
        x_tab: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        char_feat = self.char_encoder(x_char)
        tab_feat = self.tabular_encoder(x_tab)
        fused = torch.cat([char_feat, tab_feat], dim=-1)
        logits = self.gnn_fusion(fused, edge_index)
        return F.log_softmax(logits / self.temperature.clamp(min=0.1), dim=-1)

    def forward(
        self,
        x_char: torch.Tensor,
        x_tab: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through Dual-Stream Char-CNN + Tabular + Residual GraphSAGE + Differentiable BP.
        """
        log_priors = self.encode_priors(x_char, x_tab, edge_index)
        if edge_index.size(1) > 0:
            log_beliefs = self.bp_layer(log_priors, edge_index, edge_type)
        else:
            log_beliefs = log_priors
        return log_beliefs

    def predict_priors(self, x_char: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        """Single-node prior inference without graph edges."""
        empty_ei = torch.zeros((2, 0), dtype=torch.long, device=x_char.device)
        return self.encode_priors(x_char, x_tab, empty_ei)
