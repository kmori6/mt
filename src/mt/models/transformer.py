import math

import torch
import torch.nn as nn

from mt.modules.transformer.cache import DecoderLayerCache
from mt.modules.transformer.decoder import Decoder
from mt.modules.transformer.decoder_layer import DecoderLayer
from mt.modules.transformer.encoder import Encoder
from mt.modules.transformer.encoder_layer import EncoderLayer
from mt.modules.transformer.feed_forward import FeedForward
from mt.modules.transformer.multi_head_attention import MultiHeadAttention
from mt.modules.transformer.positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    """Pre-normalized encoder-decoder Transformer for sequence-to-sequence modeling."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout_rate: float = 0.1,
        max_length: int = 4096,
        label_smoothing: float = 0.1,
        ignore_token_id: int = -100,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, but got {d_model}.")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, but got {num_heads}.")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model must be divisible by num_heads, but got {d_model} and {num_heads}.")

        d_k = d_model // num_heads  # d_k = d_v = d_model / h (as per paper)
        self.d_model = d_model
        self.ignore_token_id = ignore_token_id

        self.embedding = nn.Embedding(vocab_size, d_model)
        # Tensor2Tensor initializes shared token embeddings with std=d_model**-0.5;
        # PyTorch's nn.Embedding default (std=1) produces severely overconfident
        # initial logits when embeddings and the output projection share weights.
        # https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/layers/modalities.py
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model**-0.5)
        self.positional_encoding = PositionalEncoding(d_model, max_length)
        self.dropout = nn.Dropout(dropout_rate)

        # Encoder
        self.encoder = Encoder(
            layers=[
                EncoderLayer(
                    mha=MultiHeadAttention(
                        hidden_size=d_model,
                        d_k=d_k,
                        num_heads=num_heads,
                        num_kv_heads=num_heads,
                        dropout_rate=dropout_rate,
                    ),
                    mha_norm=nn.LayerNorm(d_model),
                    ffn=FeedForward(
                        input_size=d_model,
                        hidden_size=d_ff,
                        dropout_rate=dropout_rate,
                        activation=nn.ReLU(),
                    ),
                    ffn_norm=nn.LayerNorm(d_model),
                    dropout_rate=dropout_rate,
                )
                for _ in range(num_layers)
            ],
            final_norm=nn.LayerNorm(d_model),
        )

        # Decoder
        self.decoder = Decoder(
            layers=[
                DecoderLayer(
                    self_mha=MultiHeadAttention(
                        hidden_size=d_model,
                        d_k=d_k,
                        num_heads=num_heads,
                        num_kv_heads=num_heads,
                        dropout_rate=dropout_rate,
                    ),
                    self_mha_norm=nn.LayerNorm(d_model),
                    cross_mha=MultiHeadAttention(
                        hidden_size=d_model,
                        d_k=d_k,
                        num_heads=num_heads,
                        num_kv_heads=num_heads,
                        dropout_rate=dropout_rate,
                    ),
                    cross_mha_norm=nn.LayerNorm(d_model),
                    ffn=FeedForward(
                        input_size=d_model,
                        hidden_size=d_ff,
                        dropout_rate=dropout_rate,
                        activation=nn.ReLU(),
                    ),
                    ffn_norm=nn.LayerNorm(d_model),
                    dropout_rate=dropout_rate,
                )
                for _ in range(num_layers)
            ],
            final_norm=nn.LayerNorm(d_model),
        )

        self.linear = nn.Linear(d_model, vocab_size, bias=False)
        self.linear.weight = self.embedding.weight

        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=ignore_token_id,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """

        Args:
            input_ids: Source sequence (batch_size, src_seq_len).
            attention_mask: Source mask (batch_size, src_seq_len).
            decoder_input_ids: Target sequence (batch_size, tgt_seq_len).
            decoder_attention_mask: Target mask (batch_size, tgt_seq_len).
            labels: Target labels (batch_size, tgt_seq_len).

        Returns:
            dict[str, torch.Tensor]: Scalar loss and token accuracy.
        """
        memory = self.encode(input_ids, attention_mask)
        target_length = decoder_input_ids.shape[1]
        self_attention_mask = decoder_attention_mask[:, None, :].expand(-1, target_length, -1).bool().tril()
        cross_attention_mask = attention_mask[:, None, :].expand(-1, target_length, -1).bool()
        x_tgt = self.dropout(self.embed(decoder_input_ids))
        output = self.decoder(memory, x_tgt, cross_attention_mask, self_attention_mask)
        logits = self.logits(output)

        loss = self.loss_fn(logits.flatten(0, 1), labels.flatten())
        valid_mask = labels != self.ignore_token_id
        acc = (logits.argmax(dim=-1)[valid_mask] == labels[valid_mask]).float().mean()

        return {"loss": loss, "acc": acc}

    def embed(self, token_ids: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Embed input token IDs.

        Args:
            token_ids (torch.Tensor): Input token IDs (batch_size, seq_len).
            offset (int): Position of the first token in ``token_ids``.

        Returns:
            torch.Tensor: Embedded tokens (batch_size, seq_len, d_model).
        """
        x = self.embedding(token_ids) * math.sqrt(self.d_model)
        x = x + self.positional_encoding(x, offset=offset)
        return x

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode source sequence.

        Args:
            input_ids (torch.Tensor): Source token IDs (batch_size, src_seq_len).
            attention_mask (torch.Tensor): Source mask (batch_size, src_seq_len).

        Returns:
            torch.Tensor: Encoder output (batch_size, src_seq_len, d_model).
        """
        src_attention_mask = attention_mask[:, None, :].expand(-1, input_ids.shape[1], -1).bool()
        x_src = self.embed(input_ids)
        x_src = self.dropout(x_src)
        return self.encoder(x_src, src_attention_mask)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    @torch.inference_mode()
    def predict(
        self,
        x_enc: torch.Tensor,
        x_dec: torch.Tensor,
        attention_mask: torch.Tensor,
        caches: list[DecoderLayerCache],
    ) -> tuple[torch.Tensor, list[DecoderLayerCache]]:
        """Predict next token given encoder output and current decoder input.

        Args:
            x_enc (torch.Tensor): Encoder output (batch_size, src_seq_len, d_model).
            x_dec (torch.Tensor): Current decoder input (batch_size, 1, d_model).
            attention_mask (torch.Tensor): Source attention mask (batch_size, src_seq_len).
            caches (list[DecoderLayerCache]): Decoder layer caches for auto-regressive decoding.

        Returns:
            tuple[torch.Tensor, list[DecoderLayerCache]]: Decoder output and updated caches.
        """
        return self.decoder.predict(x_enc, x_dec, attention_mask, caches)
