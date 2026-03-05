"""
__init__.py for src/model — exposes public API.
"""

from .transformer import DecoderTransformer
from .norms import LayerNorm, RMSNorm, get_norm
from .mlp import GELUFeedForward, SwiGLUFeedForward, get_ffn
from .rope import RoPECache, apply_rope, precompute_rope_freqs
from .cache import KVCache, KVCacheManager

__all__ = [
    "DecoderTransformer",
    "LayerNorm",
    "RMSNorm",
    "get_norm",
    "GELUFeedForward",
    "SwiGLUFeedForward",
    "get_ffn",
    "RoPECache",
    "apply_rope",
    "precompute_rope_freqs",
    "KVCache",
    "KVCacheManager",
]
