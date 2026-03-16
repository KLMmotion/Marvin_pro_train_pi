# coding=utf-8
# Cache utilities for transformers_replace
from typing import Optional, Tuple
from dataclasses import dataclass
import torch


class Cache:
    """Base class for key-value cache."""
    
    def get_seq_length(self) -> int:
        """Get the sequence length of the cache."""
        raise NotImplementedError
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        raise NotImplementedError


class DynamicCache(Cache):
    """Dynamic cache that grows as needed."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def __iter__(self):
        """Iterate over the cache."""
        for layer_idx in range(len(self.key_cache)):
            yield (self.key_cache[layer_idx], self.value_cache[layer_idx])
    
    def __len__(self):
        """Get the number of layers in the cache."""
        return len(self.key_cache)
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class MambaCache(Cache):
    """Cache for Mamba models."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    
    def to_legacy_cache(self) -> Tuple[Tuple[torch.Tensor], ...]:
        """Convert to legacy cache format."""
        return tuple((self.key_cache[i], self.value_cache[i]) for i in range(len(self.key_cache)))


class StaticCache(Cache):
    """Static cache with fixed size."""
    
    def __init__(self, cache_shape: Tuple[int, ...], num_layers: int, dtype: torch.dtype = torch.float32):
        self.key_cache: list = []
        self.value_cache: list = []
        self.cache_shape = cache_shape
        self.num_layers = num_layers
        self.dtype = dtype
        
        # Initialize cache for all layers
        for _ in range(num_layers):
            self.key_cache.append(torch.zeros(cache_shape, dtype=dtype))
            self.value_cache.append(torch.zeros(cache_shape, dtype=dtype))
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        if layer_idx < len(self.key_cache):
            # For static cache, we typically overwrite at specific positions
            # This is a simplified implementation
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class MambaCache(Cache):
    """Cache for Mamba models."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class HybridCache(Cache):
    """Hybrid cache combining static and dynamic caches."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class MambaCache(Cache):
    """Cache for Mamba models."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class OffloadedCache(Cache):
    """Offloaded cache that stores cache on CPU to save GPU memory."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            # Move to GPU if needed
            key = self.key_cache[layer_idx]
            value = self.value_cache[layer_idx]
            if key is not None and value is not None:
                return (key.cuda() if key.device.type == 'cpu' else key, 
                        value.cuda() if value.device.type == 'cpu' else value)
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        key = self.key_cache[layer_idx]
        if key is None:
            return 0
        return key.shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # Move to CPU for storage
        key_states_cpu = key_states.cpu()
        value_states_cpu = value_states.cpu()
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states_cpu
            self.value_cache[layer_idx] = value_states_cpu
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states_cpu], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states_cpu], dim=-2)
        
        # Return GPU tensors for computation
        return (self.key_cache[layer_idx].cuda(), self.value_cache[layer_idx].cuda())


class EncoderDecoderCache(Cache):
    """Cache for encoder-decoder models."""
    
    def __init__(self):
        self.encoder_key_cache: list = []
        self.encoder_value_cache: list = []
        self.decoder_key_cache: list = []
        self.decoder_value_cache: list = []
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the encoder cache for a specific layer."""
        if len(self.encoder_key_cache) <= layer_idx:
            return 0
        return self.encoder_key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Determine if this is encoder or decoder based on cache_kwargs
        is_decoder = cache_kwargs.get("is_decoder", False) if cache_kwargs else False
        
        if is_decoder:
            # Update decoder cache
            while len(self.decoder_key_cache) <= layer_idx:
                self.decoder_key_cache.append(None)
                self.decoder_value_cache.append(None)
            
            if self.decoder_key_cache[layer_idx] is None:
                self.decoder_key_cache[layer_idx] = key_states
                self.decoder_value_cache[layer_idx] = value_states
            else:
                self.decoder_key_cache[layer_idx] = torch.cat([self.decoder_key_cache[layer_idx], key_states], dim=-2)
                self.decoder_value_cache[layer_idx] = torch.cat([self.decoder_value_cache[layer_idx], value_states], dim=-2)
            
            return self.decoder_key_cache[layer_idx], self.decoder_value_cache[layer_idx]
        else:
            # Update encoder cache
            while len(self.encoder_key_cache) <= layer_idx:
                self.encoder_key_cache.append(None)
                self.encoder_value_cache.append(None)
            
            if self.encoder_key_cache[layer_idx] is None:
                self.encoder_key_cache[layer_idx] = key_states
                self.encoder_value_cache[layer_idx] = value_states
            else:
                self.encoder_key_cache[layer_idx] = torch.cat([self.encoder_key_cache[layer_idx], key_states], dim=-2)
                self.encoder_value_cache[layer_idx] = torch.cat([self.encoder_value_cache[layer_idx], value_states], dim=-2)
            
            return self.encoder_key_cache[layer_idx], self.encoder_value_cache[layer_idx]


class HybridChunkedCache(Cache):
    """Hybrid chunked cache for efficient memory usage."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class MambaCache(Cache):
    """Cache for Mamba models."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class OffloadedHybridCache(Cache):
    """Offloaded hybrid cache combining CPU storage with GPU computation."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            # Move to GPU if needed
            key = self.key_cache[layer_idx]
            value = self.value_cache[layer_idx]
            if key is not None and value is not None:
                return (key.cuda() if key.device.type == 'cpu' else key, 
                        value.cuda() if value.device.type == 'cpu' else value)
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        key = self.key_cache[layer_idx]
        if key is None:
            return 0
        return key.shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # Move to CPU for storage
        key_states_cpu = key_states.cpu()
        value_states_cpu = value_states.cpu()
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states_cpu
            self.value_cache[layer_idx] = value_states_cpu
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states_cpu], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states_cpu], dim=-2)
        
        # Return GPU tensors for computation
        return (self.key_cache[layer_idx].cuda(), self.value_cache[layer_idx].cuda())


@dataclass
class QuantizedCacheConfig:
    """Configuration for quantized cache."""
    bits: int = 8
    group_size: int = 64
    symmetric: bool = True


class HQQQuantizedCache(Cache):
    """HQQ (Half-Quadratic Quantization) quantized cache."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class MambaCache(Cache):
    """Cache for Mamba models."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

class OffloadedStaticCache(Cache):
    """Offloaded static cache that stores cache on CPU to save GPU memory."""
    
    def __init__(self, cache_shape: Tuple[int, ...], num_layers: int, dtype: torch.dtype = torch.float32):
        self.key_cache: list = []
        self.value_cache: list = []
        self.cache_shape = cache_shape
        self.num_layers = num_layers
        self.dtype = dtype
        
        # Initialize cache for all layers on CPU
        for _ in range(num_layers):
            self.key_cache.append(torch.zeros(cache_shape, dtype=dtype, device='cpu'))
            self.value_cache.append(torch.zeros(cache_shape, dtype=dtype, device='cpu'))
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            # Move to GPU if needed
            key = self.key_cache[layer_idx]
            value = self.value_cache[layer_idx]
            if key is not None and value is not None:
                return (key.cuda() if key.device.type == 'cpu' else key, 
                        value.cuda() if value.device.type == 'cpu' else value)
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        if layer_idx < len(self.key_cache):
            # Move to CPU for storage
            self.key_cache[layer_idx] = key_states.cpu()
            self.value_cache[layer_idx] = value_states.cpu()
        return (self.key_cache[layer_idx].cuda(), self.value_cache[layer_idx].cuda())


class QuantoQuantizedCache(Cache):
    """Quanto quantized cache."""
    
    def __init__(self):
        self.key_cache: list = []
        self.value_cache: list = []
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class SlidingWindowCache(Cache):
    """Sliding window cache for efficient memory usage."""
    
    def __init__(self, window_size: int = 512):
        self.key_cache: list = []
        self.value_cache: list = []
        self.window_size = window_size
    
    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the key and value cache for a specific layer."""
        if layer_idx < len(self.key_cache):
            return (self.key_cache[layer_idx], self.value_cache[layer_idx])
        return None, None
    
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Get the sequence length of the cache for a specific layer."""
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
    
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update the cache with new key and value states."""
        # Ensure the cache has enough layers
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        
        # If this is the first update for this layer, initialize the cache
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # Concatenate new states with existing cache
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
            
            # Apply sliding window: keep only the last window_size tokens
            if self.key_cache[layer_idx].shape[-2] > self.window_size:
                self.key_cache[layer_idx] = self.key_cache[layer_idx][..., -self.window_size:, :]
                self.value_cache[layer_idx] = self.value_cache[layer_idx][..., -self.window_size:, :]
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


@dataclass
class StaticCacheConfig:
    """Configuration for static cache."""
    max_batch_size: int = 1
    max_cache_len: int = 2048

