import math

import torch
import torch.nn as nn

from mt.modules.transformer.cache import KVCache


class MultiHeadAttention(nn.Module):
    """Multi-head attention module.

    Proposed in A. Vaswani et al., "Attention is all you need," in NeurIPS, 2017, pp. 5998-6008.

    """

    def __init__(
        self,
        hidden_size: int,
        d_k: int,
        num_heads: int,
        num_kv_heads: int,
        dropout_rate: float,
        query_bias: bool = False,
        key_bias: bool = False,
        value_bias: bool = False,
        output_bias: bool = False,
    ):
        super().__init__()
        self.h = num_heads
        self.h_kv = num_kv_heads
        self.dropout_rate = dropout_rate
        self.hidden_size = hidden_size
        self.d_k = d_k
        self.w_q = nn.Linear(hidden_size, self.h * self.d_k, bias=query_bias)
        self.w_k = nn.Linear(hidden_size, self.h_kv * self.d_k, bias=key_bias)
        self.w_v = nn.Linear(hidden_size, self.h_kv * self.d_k, bias=value_bias)
        self.w_o = nn.Linear(self.h * self.d_k, hidden_size, bias=output_bias)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """

        Args:
            q (torch.Tensor): Query tensor (batch_size, target_sequence_length, hidden_size).
            k (torch.Tensor): Key tensor (batch_size, source_sequence_length, hidden_size).
            v (torch.Tensor): Value tensor (batch_size, source_sequence_length, hidden_size).
            mask (torch.Tensor): Mask tensor (batch_size, target_sequence_length, source_sequence_length).

        Returns:
            torch.Tensor: Output tensor (batch_size, target_sequence_length, hidden_size).
        """
        q, k, v = self._forward_qkv(q, k, v)
        x = self._forward_attention(
            q, k, v, mask, scale=1 / math.sqrt(self.d_k), enable_gqa=self.h_kv < self.h
        )
        return x

    def forward_with_cache(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
        cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, KVCache]:
        """Compute self-attention while appending projected keys and values to a cache.

        Args:
            q (torch.Tensor): Query tensor (batch_size, target_sequence_length, hidden_size).
            k (torch.Tensor): New key tensor (batch_size, source_sequence_length, hidden_size).
            v (torch.Tensor): New value tensor (batch_size, source_sequence_length, hidden_size).
            mask (torch.Tensor): Mask tensor covering both cached and new keys
                (batch_size, target_sequence_length, cached_length + source_sequence_length).
            cache (KVCache | None): Previously projected keys and values.

        Returns:
            tuple[torch.Tensor, KVCache]: Attention output and the updated projected KV cache.
        """
        q, k, v = self._forward_qkv(q, k, v)
        if cache is not None:
            k = torch.cat([cache.key, k], dim=2)
            v = torch.cat([cache.value, v], dim=2)

        x = self._forward_attention(
            q, k, v, mask, scale=1 / math.sqrt(self.d_k), enable_gqa=self.h_kv < self.h
        )
        return x, KVCache(key=k, value=v)

    def forward_with_static_cache(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
        cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, KVCache]:
        """Compute cross-attention while reusing a cache for an unchanged source sequence.

        This is intended for decoder cross-attention, where the encoder keys and values remain
        unchanged across autoregressive decoding steps.

        Args:
            q (torch.Tensor): Query tensor (batch_size, target_sequence_length, hidden_size).
            k (torch.Tensor): Key tensor (batch_size, source_sequence_length, hidden_size).
            v (torch.Tensor): Value tensor (batch_size, source_sequence_length, hidden_size).
            mask (torch.Tensor): Mask tensor
                (batch_size, target_sequence_length, source_sequence_length).
            cache (KVCache | None): Previously projected source keys and values. When provided,
                ``k`` and ``v`` are not projected again.

        Returns:
            tuple[torch.Tensor, KVCache]: Attention output and the projected source KV cache.
        """
        q = self._forward_q(q)
        if cache is None:
            k, v = self._forward_kv(k, v)
            cache = KVCache(key=k, value=v)
        else:
            k, v = cache.key, cache.value

        x = self._forward_attention(
            q,
            k,
            v,
            mask,
            scale=1 / math.sqrt(self.d_k),
            enable_gqa=self.h_kv < self.h,
        )
        return x, cache

    def _forward_qkv(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Linear projection for query, key, and value.

        Args:
            q (torch.Tensor): Query tensor (batch_size, target_sequence_length, hidden_size).
            k (torch.Tensor): Key tensor (batch_size, source_sequence_length, hidden_size).
            v (torch.Tensor): Value tensor (batch_size, source_sequence_length, hidden_size).

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple of query, key, and value tensors
                - query: (batch_size, num_heads, target_sequence_length, d_k),
                - key: (batch_size, num_key_value_heads, source_sequence_length, d_k),
                - value: (batch_size, num_key_value_heads, source_sequence_length, d_k).
        """
        return self._forward_q(q), *self._forward_kv(k, v)

    def _forward_q(self, q: torch.Tensor) -> torch.Tensor:
        """Project queries and split the hidden dimension into attention heads.

        Args:
            q (torch.Tensor): Query tensor
                (batch_size, target_sequence_length, hidden_size).

        Returns:
            torch.Tensor: Projected query tensor
                (batch_size, num_heads, target_sequence_length, d_k).
        """
        batch_size, sequence_length = q.shape[:2]
        return (
            self.w_q(q)
            .view(batch_size, sequence_length, self.h, self.d_k)
            .transpose(1, 2)
        )

    def _forward_kv(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project keys and values and split the hidden dimension into KV heads.

        Args:
            k (torch.Tensor): Key tensor
                (batch_size, source_sequence_length, hidden_size).
            v (torch.Tensor): Value tensor
                (batch_size, source_sequence_length, hidden_size).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Projected key and value tensors, each with shape
                (batch_size, num_kv_heads, source_sequence_length, d_k).
        """
        batch_size, sequence_length = k.shape[:2]
        k = (
            self.w_k(k)
            .view(batch_size, sequence_length, self.h_kv, self.d_k)
            .transpose(1, 2)
        )
        v = (
            self.w_v(v)
            .view(batch_size, sequence_length, self.h_kv, self.d_k)
            .transpose(1, 2)
        )
        return k, v

    def _forward_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
        scale: float,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        """Scaled dot-product attention.

        Args:
            q (torch.Tensor): Query tensor (batch_size, num_heads, target_sequence_length, d_k).
            k (torch.Tensor): Key tensor (batch_size, num_key_value_heads, source_sequence_length, d_k).
            v (torch.Tensor): Value tensor (batch_size, num_key_value_heads, source_sequence_length, d_k).
            mask (torch.Tensor): Mask tensor (batch_size, target_sequence_length, source_sequence_length).
            scale (float): Scaling factor for attention scores.
            enable_gqa (bool): Enable grouped query attention.

        Returns:
            torch.Tensor: Attention output tensor (batch_size, target_sequence_length, hidden_size).
        """
        x = nn.functional.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            attn_mask=mask[:, None, :, :],
            dropout_p=self.dropout_rate if self.training else 0.0,
            is_causal=False,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        x = x.transpose(1, 2).flatten(2, -1)
        x = self.w_o(x)
        return x
