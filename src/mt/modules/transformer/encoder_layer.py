from typing import Any

import torch
import torch.nn as nn


class EncoderLayer(nn.Module):
    """Pre-normalized Transformer encoder layer."""

    def __init__(
        self,
        mha: nn.Module,
        mha_norm: nn.Module,
        ffn: nn.Module,
        ffn_norm: nn.Module,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        self.mha = mha
        self.mha_norm = mha_norm
        self.mha_dropout = nn.Dropout(dropout_rate)
        self.ffn = ffn
        self.ffn_norm = ffn_norm
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """

        Args:
            x (torch.Tensor): Embedding tensor (batch_size, sequence_length, hidden_size).
            mask (torch.Tensor): Attention mask (batch_size, sequence_length, sequence_length).
            **kwargs: Additional arguments passed to the attention module.

        Returns:
            torch.Tensor: Output tensor with the same shape as ``x``.
        """
        residual = x
        x = self.mha_norm(x)
        x = residual + self.mha_dropout(self.mha(x, x, x, mask, **kwargs))

        residual = x
        x = self.ffn_norm(x)
        x = residual + self.ffn_dropout(self.ffn(x))
        return x
