"""
mlp.py — Feed-Forward Network (FFN) variants

Implements:
  - GELUFeedForward   (baseline, standard Transformer FFN)
  - SwiGLUFeedForward (Stage 3 upgrade — LLaMA-style gated MLP)

Theory:
  Standard FFN:
      FFN(x) = GELU(x · W1) · W2     [two projections]

  SwiGLU:
      FFN(x) = (SiLU(x · W1) ⊗ (x · W2)) · W3   [three projections, one is a gate]
      - W1: gate projection  (d_model → hidden)
      - W2: value projection (d_model → hidden)
      - W3: output projection (hidden → d_model)
      - SiLU(z) = z * sigmoid(z)  (smooth, non-monotonic)

  The gating mechanism (⊗ = element-wise multiply) lets the network
  selectively suppress or amplify information — empirically improves
  validation perplexity with the same parameter budget when the hidden
  dim is reduced by ~2/3 (to keep param count equivalent).

  Used in: PaLM, LLaMA, LLaMA-2, Mistral, Gemma, Falcon.

Reference: https://arxiv.org/abs/2002.05202 (Noam Shazeer, "GLU Variants Improve Transformer")
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GELUFeedForward(nn.Module):
    """
    Standard 2-layer FFN with GELU activation.

    FFN(x) = GELU(x · W1 + b1) · W2 + b2

    Canonical expansion ratio is 4x: hidden_dim = 4 * d_model.

    Args:
        d_model (int): Input/output feature dimension.
        expansion (int): Hidden layer expansion factor. Default: 4.
        dropout (float): Dropout probability on hidden activations.
        bias (bool): Whether to use bias terms.
    """

    def __init__(
        self,
        d_model: int,
        expansion: int = 4,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        hidden = d_model * expansion
        self.w1 = nn.Linear(d_model, hidden, bias=bias)
        self.w2 = nn.Linear(hidden, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        return self.dropout(self.w2(F.gelu(self.w1(x))))


class SwiGLUFeedForward(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    FFN(x) = (SiLU(W_gate · x)  ⊗  (W_val · x))  ·  W_out

    Parameter budget note:
      Standard FFN with expansion=4:   2 × (d_model × 4*d_model) params
      SwiGLU with hidden = (2/3)*4*d_model = ~2.67*d_model keeps parity.
      We default hidden_dim = int(2/3 * 4 * d_model) rounded to nearest multiple
      of 256 for hardware efficiency.

    Args:
        d_model (int): Input/output feature dimension.
        hidden_dim (int | None): Hidden size. If None, uses 2/3 * 4 * d_model
                                 rounded to nearest multiple of 256.
        dropout (float): Dropout on the output.
        bias (bool): Whether to use bias in linear layers.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = None,
        dropout: float = 0.0,
        bias: bool = False,  # LLaMA uses no bias
    ):
        super().__init__()
        if hidden_dim is None:
            # 2/3 * 4 * d_model, rounded to multiple of 256
            hidden_dim = int(2 / 3 * 4 * d_model)
            hidden_dim = math.ceil(hidden_dim / 256) * 256

        self.w_gate = nn.Linear(d_model, hidden_dim, bias=bias)  # gate branch
        self.w_val  = nn.Linear(d_model, hidden_dim, bias=bias)  # value branch
        self.w_out  = nn.Linear(hidden_dim, d_model, bias=bias)  # output projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        gate = F.silu(self.w_gate(x))   # SiLU(W_gate · x)
        val  = self.w_val(x)            # W_val · x
        return self.dropout(self.w_out(gate * val))  # element-wise gate


def get_ffn(ffn_type: str, d_model: int, **kwargs) -> nn.Module:
    """
    Factory function — returns the requested FFN module.

    Args:
        ffn_type: "gelu" | "swiglu"
        d_model: Feature dimension.
        **kwargs: Passed to the FFN constructor (e.g., dropout, expansion).

    Returns:
        Instantiated FFN module.
    """
    ffn_type = ffn_type.lower()
    if ffn_type == "gelu":
        return GELUFeedForward(d_model, **kwargs)
    elif ffn_type == "swiglu":
        return SwiGLUFeedForward(d_model, **kwargs)
    else:
        raise ValueError(
            f"Unknown ffn_type='{ffn_type}'. Choose 'gelu' or 'swiglu'."
        )
