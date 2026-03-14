"""
model_transformer.py
====================
SOLARIS Temporal Transformer for solar irradiance forecasting.

Architecture
────────────
  Input (B, W, F)
      │
  Linear projection → d_model
      │
  + Positional Encoding (learnable sinusoidal)
      │
  × N Transformer Encoder Layers
  │   ├─ Multi-Head Self-Attention
  │   ├─ Add & Norm
  │   ├─ Feed-Forward (GELU)
  │   └─ Add & Norm
      │
  Global Average Pooling  →  (B, d_model)
      │
  Projection Head  →  (B, n_outputs)

Also implements:
  - LSTMForecaster   (baseline)
  - LinearForecaster (baseline)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Positional Encoding ────────────────────────────────────────────────────────
class SinusoidalPositionalEncoding(nn.Module):
    """
    Classic fixed sinusoidal positional encoding (Vaswani et al., 2017).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)                     # (L, D)
        pos = torch.arange(0, max_len).unsqueeze(1).float()    # (L, 1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))             # (1, L, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)"""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ── Feed-Forward Block ─────────────────────────────────────────────────────────
class FeedForward(nn.Module):
    """Position-wise FFN with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ── Encoder Layer ──────────────────────────────────────────────────────────────
class TransformerEncoderLayer(nn.Module):
    """
    Pre-LN Transformer encoder layer (better training stability than post-LN).

    Pre-LN:  x → LayerNorm → Attention → residual
                 LayerNorm → FFN       → residual
    """

    def __init__(
        self,
        d_model:  int,
        n_heads:  int,
        d_ff:     int,
        dropout:  float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.ff    = FeedForward(d_model, d_ff, dropout)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + self.drop(attn_out)

        # FFN with residual
        x = x + self.ff(self.norm2(x))
        return x


# ── Physics-Aware Input Projection ────────────────────────────────────────────
class PhysicsAwareInputProjection(nn.Module):
    """
    Splits the input into two streams:
      1. Physics stream   — operates on clear_sky_ghi + cos_zenith
      2. Data stream      — operates on all remaining features
    Both are projected to d_model/2 and concatenated.

    This is the Physics Embedding Module (PEM) described in the SOLARIS proposal.
    """

    def __init__(
        self,
        n_features:    int,
        d_model:       int,
        physics_idxs:  list[int],   # column indices of clear_sky_ghi, cos_zenith
    ):
        super().__init__()
        self.physics_idxs = physics_idxs
        n_physics = len(physics_idxs)
        n_data    = n_features - n_physics

        half = d_model // 2
        self.physics_proj = nn.Linear(n_physics, half)
        self.data_proj    = nn.Linear(n_data,    d_model - half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F)"""
        mask = torch.ones(x.shape[-1], dtype=torch.bool, device=x.device)
        mask[self.physics_idxs] = False

        phys_in = x[..., self.physics_idxs]   # (B, T, n_physics)
        data_in = x[..., mask]                 # (B, T, n_data)

        phys_out = self.physics_proj(phys_in)  # (B, T, d/2)
        data_out = self.data_proj(data_in)     # (B, T, d/2)

        return torch.cat([phys_out, data_out], dim=-1)  # (B, T, d_model)


# ── Main SOLARIS Transformer ──────────────────────────────────────────────────
class SOLARISTransformer(nn.Module):
    """
    SOLARIS: Physics-Informed Temporal Transformer for solar irradiance
    forecasting.

    Parameters
    ----------
    n_features     : Number of input features (e.g. 12)
    d_model        : Transformer hidden dimension (e.g. 128)
    n_heads        : Number of attention heads (e.g. 8)
    n_layers       : Number of encoder layers (e.g. 4)
    d_ff           : Feed-forward inner dimension (e.g. 256)
    dropout        : Dropout rate
    input_window   : Length of input sequence
    n_outputs      : Forecast targets (1 for single-horizon, 3 for multi)
    physics_idxs   : Feature column indices for physics stream
    """

    def __init__(
        self,
        n_features:   int,
        d_model:      int   = 128,
        n_heads:      int   = 8,
        n_layers:     int   = 4,
        d_ff:         int   = 256,
        dropout:      float = 0.1,
        input_window: int   = 48,
        n_outputs:    int   = 1,
        physics_idxs: list[int] = None,
    ):
        super().__init__()
        self.d_model   = d_model
        self.n_outputs = n_outputs

        # ── Input projection (physics-aware or simple linear) ──
        if physics_idxs is not None and len(physics_idxs) > 0:
            self.input_proj = PhysicsAwareInputProjection(
                n_features, d_model, physics_idxs
            )
        else:
            self.input_proj = nn.Linear(n_features, d_model)

        # ── Positional encoding ──
        self.pos_enc = SinusoidalPositionalEncoding(
            d_model, max_len=input_window + 1, dropout=dropout
        )

        # ── Transformer encoder stack ──
        self.encoder = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)

        # ── Output head ──
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_outputs),
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform for linear layers; zero bias."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, T, F)  — batch of input sequences

        Returns
        -------
        out : (B, n_outputs)  — forecast values
        """
        # Project to d_model
        x = self.input_proj(x)          # (B, T, d_model)

        # Add positional encoding
        x = self.pos_enc(x)

        # Encoder layers
        for layer in self.encoder:
            x = layer(x)
        x = self.norm_out(x)

        # Global average pooling over time dimension
        x = x.mean(dim=1)               # (B, d_model)

        # Forecast head
        out = self.head(x)              # (B, n_outputs)
        return out


# ── Baselines ─────────────────────────────────────────────────────────────────
class LSTMForecaster(nn.Module):
    """
    Bidirectional LSTM baseline.

    Parameters mirror SOLARISTransformer for fair comparison.
    """

    def __init__(
        self,
        n_features:   int,
        hidden_size:  int   = 128,
        n_layers:     int   = 2,
        dropout:      float = 0.1,
        n_outputs:    int   = 1,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size   = n_features,
            hidden_size  = hidden_size,
            num_layers   = n_layers,
            dropout      = dropout if n_layers > 1 else 0.0,
            batch_first  = True,
            bidirectional= bidirectional,
        )
        d = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d // 2, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)    # h: (n_layers*(1+bi), B, H)
        h_top = h[-1]               # last layer, last direction
        return self.head(h_top)


class LinearForecaster(nn.Module):
    """
    Flat linear regression baseline.
    Flattens the input window and applies a single linear layer.
    """

    def __init__(self, n_features: int, input_window: int, n_outputs: int = 1):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear  = nn.Linear(n_features * input_window, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.flatten(x))


class VanillaTransformer(nn.Module):
    """
    Vanilla Transformer — same as SOLARIS but without the physics-aware
    input projection (simple linear projection instead).
    """

    def __init__(
        self,
        n_features:   int,
        d_model:      int   = 128,
        n_heads:      int   = 8,
        n_layers:     int   = 4,
        d_ff:         int   = 256,
        dropout:      float = 0.1,
        input_window: int   = 48,
        n_outputs:    int   = 1,
    ):
        super().__init__()
        # Reuse SOLARISTransformer with physics_idxs=None → plain Linear projection
        self._model = SOLARISTransformer(
            n_features   = n_features,
            d_model      = d_model,
            n_heads      = n_heads,
            n_layers     = n_layers,
            d_ff         = d_ff,
            dropout      = dropout,
            input_window = input_window,
            n_outputs    = n_outputs,
            physics_idxs = None,
        )

    def forward(self, x):
        return self._model(x)


# ── Parameter count helper ─────────────────────────────────────────────────────
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Quick sanity check ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    B, T, F = 4, 48, 12

    # Feature indices for clear_sky_ghi (idx 11) and cos_zenith (idx 10)
    phys_idxs = [10, 11]

    model = SOLARISTransformer(
        n_features   = F,
        d_model      = 128,
        n_heads      = 8,
        n_layers     = 4,
        d_ff         = 256,
        dropout      = 0.1,
        input_window = T,
        n_outputs    = 1,
        physics_idxs = phys_idxs,
    )

    x   = torch.randn(B, T, F)
    out = model(x)
    print(f"SOLARIS output shape : {out.shape}")          # (4, 1)
    print(f"SOLARIS parameters   : {count_parameters(model):,}")

    lstm = LSTMForecaster(F, hidden_size=128, n_layers=2)
    print(f"LSTM   output shape  : {lstm(x).shape}")
    print(f"LSTM   parameters    : {count_parameters(lstm):,}")

    linear = LinearForecaster(F, T)
    print(f"Linear output shape  : {linear(x).shape}")

    vanilla = VanillaTransformer(F, d_model=128, n_heads=8, n_layers=4,
                                  input_window=T)
    print(f"Vanilla output shape : {vanilla(x).shape}")
