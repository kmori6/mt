from dataclasses import dataclass
from typing import Protocol

import torch

from mt.modules.transformer.cache import DecoderLayerCache, KVCache


@dataclass(frozen=True, slots=True)
class BeamSearchResult:
    """Best sequence and its length-normalized log-probability."""

    token_ids: list[int]
    score: float


class BeamSearchDecoder(Protocol):
    """Model operations required by :class:`BeamSearch`."""

    def embed(self, token_ids: torch.Tensor, offset: int = 0) -> torch.Tensor: ...

    def logits(self, x: torch.Tensor) -> torch.Tensor: ...

    def predict(
        self,
        x_enc: torch.Tensor,
        x_dec: torch.Tensor,
        attention_mask: torch.Tensor,
        caches: list[DecoderLayerCache],
    ) -> tuple[torch.Tensor, list[DecoderLayerCache]]: ...


class BeamSearch:
    def __init__(self, decoder: BeamSearchDecoder, bos_token_id: int, eos_token_id: int) -> None:
        self.decoder = decoder
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    @staticmethod
    def _length_penalty(generated_length: int, alpha: float) -> float:
        # Length penalty used by the Transformer paper via GNMT.
        # https://arxiv.org/abs/1609.08144
        return ((5.0 + generated_length) / 6.0) ** alpha

    @staticmethod
    def _select_caches(
        caches: list[DecoderLayerCache],
        parent_indices: torch.Tensor,
    ) -> list[DecoderLayerCache]:
        """Select and reorder the batch dimension of each decoder-layer cache."""
        return [
            DecoderLayerCache(
                self_attention=KVCache(
                    key=cache.self_attention.key.index_select(0, parent_indices),
                    value=cache.self_attention.value.index_select(0, parent_indices),
                ),
                cross_attention=KVCache(
                    key=cache.cross_attention.key.index_select(0, parent_indices),
                    value=cache.cross_attention.value.index_select(0, parent_indices),
                ),
            )
            for cache in caches
        ]

    @torch.inference_mode()
    def search(
        self,
        x_enc: torch.Tensor,
        attention_mask: torch.Tensor,
        beam_size: int,
        length_buffer: int,
        length_penalty: float,
    ) -> BeamSearchResult:
        """Decode one encoded source sequence with batched beam search.

        Args:
            x_enc: Encoder output of shape ``(1, src_len, d_model)``.
            attention_mask: Source attention mask of shape ``(1, src_len)``.
            beam_size: Number of active hypotheses retained per step.
            length_buffer: Extra decoding steps added to the non-padding source length.
            length_penalty: Non-negative exponent in
                ``((5 + generated_length) / 6) ** length_penalty``.

        Returns:
            Best completed hypothesis, or the best active hypothesis if no EOS
            token was generated. ``token_ids`` includes BOS and, when completed, EOS.
        """
        if beam_size < 1:
            raise ValueError(f"beam_size must be >= 1, but got {beam_size}.")
        if length_buffer < 0:
            raise ValueError(f"length_buffer must be >= 0, but got {length_buffer}.")
        if length_penalty < 0:
            raise ValueError(f"length_penalty must be >= 0, but got {length_penalty}.")
        if x_enc.ndim != 3 or x_enc.shape[0] != 1:
            raise ValueError(f"x_enc must have shape (1, src_len, d_model), but got {tuple(x_enc.shape)}.")
        expected_mask_shape = (1, x_enc.shape[1])
        if attention_mask.shape != expected_mask_shape:
            raise ValueError(
                f"attention_mask must have shape {expected_mask_shape}, but got {tuple(attention_mask.shape)}."
            )
        if attention_mask.device != x_enc.device:
            raise ValueError("x_enc and attention_mask must be on the same device.")

        source_length = int(attention_mask.bool().sum().item())
        if source_length == 0:
            raise ValueError("attention_mask must contain at least one source token.")

        device = x_enc.device
        max_steps = source_length + length_buffer
        max_sequence_length = max_steps + 1  # BOS plus generated tokens.
        alive_token_ids = torch.full(
            (1, max_sequence_length),
            self.eos_token_id,
            dtype=torch.long,
            device=device,
        )
        alive_token_ids[0, 0] = self.bos_token_id
        alive_log_probs = torch.zeros(1, dtype=torch.float32, device=device)
        alive_caches: list[DecoderLayerCache] = []

        finished_token_ids = torch.full(
            (beam_size, max_sequence_length),
            self.eos_token_id,
            dtype=torch.long,
            device=device,
        )
        finished_scores = torch.full((beam_size,), -torch.inf, dtype=torch.float32, device=device)
        finished_lengths = torch.zeros(beam_size, dtype=torch.long, device=device)

        generated_length = 0
        for position in range(max_steps):
            num_alive = alive_token_ids.shape[0]
            last_token_ids = alive_token_ids[:, position : position + 1]
            x_dec = self.decoder.embed(last_token_ids, offset=position)
            x_dec, step_caches = self.decoder.predict(
                x_enc.expand(num_alive, -1, -1),
                x_dec,
                attention_mask.expand(num_alive, -1),
                alive_caches,
            )
            logits = self.decoder.logits(x_dec)[:, -1, :].float()
            vocab_size = logits.shape[-1]
            if vocab_size <= beam_size:
                raise ValueError(f"vocab_size must be greater than beam_size, but got {vocab_size} <= {beam_size}.")

            candidate_log_probs = torch.log_softmax(logits, dim=-1) + alive_log_probs[:, None]
            generated_length = position + 1
            penalty = self._length_penalty(generated_length, length_penalty)
            flat_candidate_scores = (candidate_log_probs / penalty).flatten()
            num_candidates = min(2 * beam_size, flat_candidate_scores.numel())
            top_scores, top_indices = torch.topk(flat_candidate_scores, num_candidates)
            flat_candidate_log_probs = candidate_log_probs.flatten()
            top_log_probs = flat_candidate_log_probs.index_select(0, top_indices)
            parent_indices = torch.div(top_indices, vocab_size, rounding_mode="floor")
            next_token_ids = top_indices.remainder(vocab_size)

            candidate_token_ids = alive_token_ids.index_select(0, parent_indices).clone()
            candidate_token_ids[:, position + 1] = next_token_ids
            is_finished = next_token_ids.eq(self.eos_token_id)

            # Keep the best completed hypotheses seen across all steps.
            new_finished_scores = top_scores.masked_fill(~is_finished, -torch.inf)
            combined_finished_scores = torch.cat((finished_scores, new_finished_scores))
            combined_finished_token_ids = torch.cat((finished_token_ids, candidate_token_ids))
            new_lengths = torch.full(
                (num_candidates,),
                generated_length,
                dtype=torch.long,
                device=device,
            )
            combined_finished_lengths = torch.cat((finished_lengths, new_lengths))
            finished_scores, finished_indices = torch.topk(combined_finished_scores, beam_size)
            finished_token_ids = combined_finished_token_ids.index_select(0, finished_indices)
            finished_lengths = combined_finished_lengths.index_select(0, finished_indices)

            # EOS candidates do not consume an active-beam slot. Selecting from
            # 2 * beam_size candidates keeps beam_size live hypotheses.
            alive_candidate_scores = top_scores.masked_fill(is_finished, -torch.inf)
            _, alive_indices = torch.topk(alive_candidate_scores, beam_size)
            alive_token_ids = candidate_token_ids.index_select(0, alive_indices)
            alive_log_probs = top_log_probs.index_select(0, alive_indices)
            alive_parent_indices = parent_indices.index_select(0, alive_indices)
            alive_caches = self._select_caches(step_caches, alive_parent_indices)

            # The maximum-length penalty is an upper bound for every alive
            # sequence because future log-probabilities cannot be positive.
            best_finished_score = finished_scores[0]
            best_alive_upper_bound = alive_log_probs.max() / self._length_penalty(max_steps, length_penalty)
            can_stop = torch.isfinite(best_finished_score) & (best_finished_score >= best_alive_upper_bound)
            if bool(can_stop):
                break

        if torch.isfinite(finished_scores[0]):
            best_length = int(finished_lengths[0].item())
            return BeamSearchResult(
                token_ids=finished_token_ids[0, : best_length + 1].tolist(),
                score=float(finished_scores[0].item()),
            )

        alive_scores = alive_log_probs / self._length_penalty(generated_length, length_penalty)
        best_alive_index = int(alive_scores.argmax().item())
        return BeamSearchResult(
            token_ids=alive_token_ids[best_alive_index, : generated_length + 1].tolist(),
            score=float(alive_scores[best_alive_index].item()),
        )
