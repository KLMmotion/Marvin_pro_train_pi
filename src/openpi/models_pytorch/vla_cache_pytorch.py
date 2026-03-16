"""VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching.

Based on: https://vla-cache.github.io/
Paper: VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching [NeurIPS 2025]

VLA-Cache reduces computational overhead by adaptively caching and reusing static visual tokens
across frames. It exploits temporal continuity in robotic manipulation to identify minimally
changed tokens between adjacent frames and reuse their cached key-value representations.
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List


class VLACache:
    """VLA-Cache manager that stores and manages cached KV representations across frames."""
    
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Initialize VLA-Cache.
        
        Args:
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            head_dim: Dimension of each attention head
            device: Device to store cache on
            dtype: Data type for cache
        """
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        
        # Cache storage: {layer_idx: (cached_keys, cached_values, cached_token_indices)}
        self.cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        
        # Previous frame's vision embeddings for similarity computation
        self.prev_vision_embeddings: Optional[torch.Tensor] = None
        
    def clear(self):
        """Clear all cached data."""
        self.cache = {}
        self.prev_vision_embeddings = None
    
    def update_cache(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        vision_token_indices: torch.Tensor,
    ):
        """
        Update cache for a specific layer.
        
        Args:
            layer_idx: Layer index
            key_states: Key states [B, num_vision_tokens, num_heads, head_dim]
            value_states: Value states [B, num_vision_tokens, num_heads, head_dim]
            vision_token_indices: Indices of vision tokens that were cached [B, num_cached_tokens]
        """
        self.cache[layer_idx] = (
            key_states.clone().detach(),
            value_states.clone().detach(),
            vision_token_indices.clone().detach(),
        )
    
    def get_cached_kv(
        self,
        layer_idx: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Get cached KV for a specific layer.
        
        Returns:
            (cached_keys, cached_values, cached_token_indices) or None if not cached
        """
        return self.cache.get(layer_idx, None)


def compute_token_similarity(
    prev_embeddings: torch.Tensor,
    curr_embeddings: torch.Tensor,
    method: str = "cosine",
) -> torch.Tensor:
    """
    Compute similarity between previous and current frame's vision token embeddings.
    
    Args:
        prev_embeddings: Previous frame embeddings [B, num_vision_tokens, D]
        curr_embeddings: Current frame embeddings [B, num_vision_tokens, D]
        method: Similarity method ("cosine", "l2", "dot")
    
    Returns:
        similarity: Token-wise similarity scores [B, num_vision_tokens]
    """
    if method == "cosine":
        prev_norm = F.normalize(prev_embeddings, p=2, dim=-1)
        curr_norm = F.normalize(curr_embeddings, p=2, dim=-1)
        similarity = (prev_norm * curr_norm).sum(dim=-1)  # [B, num_vision_tokens]
    elif method == "l2":
        # Use negative L2 distance as similarity (higher = more similar)
        l2_dist = torch.norm(curr_embeddings - prev_embeddings, p=2, dim=-1)
        # Normalize to [0, 1] range (inverse distance)
        max_dist = l2_dist.max()
        similarity = 1.0 - (l2_dist / (max_dist + 1e-8))
    elif method == "dot":
        similarity = (prev_embeddings * curr_embeddings).sum(dim=-1)
    else:
        raise ValueError(f"Unknown similarity method: {method}")
    
    return similarity


def identify_static_tokens(
    similarity_scores: torch.Tensor,
    cache_ratio: float = 0.7,
    min_tokens: int = 1,
) -> torch.Tensor:
    """
    Identify static tokens based on similarity scores.
    
    Args:
        similarity_scores: Token-wise similarity scores [B, num_vision_tokens]
        cache_ratio: Ratio of tokens to cache (0.0 to 1.0)
        min_tokens: Minimum number of tokens to cache
    
    Returns:
        static_mask: Boolean mask indicating static tokens [B, num_vision_tokens]
    """
    B, num_vision_tokens = similarity_scores.shape
    
    num_cache = max(min_tokens, int(num_vision_tokens * cache_ratio))
    num_cache = min(num_cache, num_vision_tokens)
    
    # Select top-k most similar tokens (static tokens)
    _, top_indices = torch.topk(similarity_scores, k=num_cache, dim=-1)  # [B, num_cache]
    
    # Create static mask
    static_mask = torch.zeros(B, num_vision_tokens, dtype=torch.bool, device=similarity_scores.device)
    batch_indices = torch.arange(B, device=similarity_scores.device)[:, None]  # [B, 1]
    static_mask[batch_indices, top_indices] = True
    
    return static_mask


def apply_vla_cache(
    prev_vision_embeddings: Optional[torch.Tensor],
    curr_vision_embeddings: torch.Tensor,
    prev_kv_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    num_vision_tokens: int,
    cache_ratio: float = 0.7,
    similarity_method: str = "cosine",
    similarity_threshold: float = 0.95,
    enabled: bool = True,
    min_tokens: int = 1,
) -> Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """
    Apply VLA-Cache: identify static tokens and prepare for KV cache reuse.
    
    Args:
        prev_vision_embeddings: Previous frame's vision embeddings [B, num_vision_tokens, D] or None
        curr_vision_embeddings: Current frame's vision embeddings [B, num_vision_tokens, D]
        prev_kv_cache: Previous frame's KV cache {layer_idx: (keys, values, token_indices)}
        num_vision_tokens: Number of vision tokens
        cache_ratio: Ratio of tokens to cache (0.0 to 1.0)
        similarity_method: Method to compute similarity ("cosine", "l2", "dot")
        similarity_threshold: Minimum similarity threshold for caching
        enabled: Whether to apply VLA-Cache
        min_tokens: Minimum number of tokens to cache
    
    Returns:
        static_mask: Boolean mask indicating static tokens [B, num_vision_tokens]
        cached_kv: Dictionary of cached KV for static tokens {layer_idx: (keys, values, token_indices)}
    
    Example:
        >>> prev_emb = torch.randn(1, 256, 768)
        >>> curr_emb = torch.randn(1, 256, 768)
        >>> static_mask, cached_kv = apply_vla_cache(
        ...     prev_emb, curr_emb, None, num_vision_tokens=256, cache_ratio=0.7
        ... )
    """
    if not enabled or prev_vision_embeddings is None or prev_kv_cache is None:
        # First frame or disabled: no caching
        static_mask = torch.zeros(
            curr_vision_embeddings.shape[0],
            num_vision_tokens,
            dtype=torch.bool,
            device=curr_vision_embeddings.device,
        )
        return static_mask, {}
    
    # Compute similarity between previous and current frame
    similarity_scores = compute_token_similarity(
        prev_vision_embeddings,
        curr_vision_embeddings,
        method=similarity_method,
    )  # [B, num_vision_tokens]
    
    # Identify static tokens
    static_mask = identify_static_tokens(
        similarity_scores,
        cache_ratio=cache_ratio,
        min_tokens=min_tokens,
    )  # [B, num_vision_tokens]
    
    # Extract cached KV for static tokens
    cached_kv = {}
    for layer_idx, (prev_keys, prev_values, prev_indices) in prev_kv_cache.items():
        # prev_keys: [B, num_prev_tokens, num_heads, head_dim]
        # prev_values: [B, num_prev_tokens, num_heads, head_dim]
        # prev_indices: [B, num_prev_tokens] - indices of tokens in previous frame
        
        # Map current static tokens to previous frame indices
        # For now, assume token positions are aligned (same indices)
        # In practice, you might need more sophisticated matching
        
        # Get indices of static tokens in current frame
        B = static_mask.shape[0]
        static_indices_list = []
        cached_keys_list = []
        cached_values_list = []
        
        for b in range(B):
            batch_static_mask = static_mask[b]  # [num_vision_tokens]
            batch_static_indices = torch.where(batch_static_mask)[0]  # [num_static]
            
            # Match with previous frame indices (assuming alignment)
            # In practice, you might need to match based on spatial position or other criteria
            matched_prev_indices = batch_static_indices  # Simplified: assume same indices
            
            # Extract cached KV for matched tokens
            if len(matched_prev_indices) > 0:
                # Find which previous tokens correspond to current static tokens
                # This is a simplified version - in practice, you'd need proper matching
                cached_keys_list.append(prev_keys[b, matched_prev_indices])  # [num_static, num_heads, head_dim]
                cached_values_list.append(prev_values[b, matched_prev_indices])
                static_indices_list.append(matched_prev_indices)
            else:
                cached_keys_list.append(torch.empty(0, prev_keys.shape[2], prev_keys.shape[3], device=prev_keys.device))
                cached_values_list.append(torch.empty(0, prev_values.shape[2], prev_values.shape[3], device=prev_values.device))
                static_indices_list.append(torch.empty(0, dtype=torch.long, device=prev_keys.device))
        
        # Stack across batch
        cached_keys = torch.stack(cached_keys_list, dim=0)  # [B, num_static, num_heads, head_dim]
        cached_values = torch.stack(cached_values_list, dim=0)
        cached_indices = torch.stack(static_indices_list, dim=0)  # [B, num_static]
        
        cached_kv[layer_idx] = (cached_keys, cached_values, cached_indices)
    
    return static_mask, cached_kv
























