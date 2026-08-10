import torch
from pytest import approx

from mt.decoding.beam_search import BeamSearch, BeamSearchResult
from mt.modules.transformer.cache import DecoderLayerCache, KVCache


class _FakeDecoder:
    def __init__(self) -> None:
        self.offsets: list[int] = []
        self.attention_masks: list[torch.Tensor] = []

    def embed(self, token_ids: torch.Tensor, offset: int = 0) -> torch.Tensor:
        self.offsets.append(offset)
        return torch.zeros(*token_ids.shape, 2, device=token_ids.device)

    def predict(
        self,
        x_enc: torch.Tensor,
        x_dec: torch.Tensor,
        attention_mask: torch.Tensor,
        caches: list[DecoderLayerCache],
    ) -> tuple[torch.Tensor, list[DecoderLayerCache]]:
        self.attention_masks.append(attention_mask)
        return x_dec, caches

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((*x.shape[:-1], 3), float("-inf"), device=x.device)
        next_token_id = 1 if len(self.offsets) == 1 else 2
        logits[..., next_token_id] = 0.0
        return logits


def test_beam_search_passes_position_offset_to_decoder() -> None:
    decoder = _FakeDecoder()
    searcher = BeamSearch(decoder=decoder, bos_token_id=0, eos_token_id=2)
    attention_mask = torch.tensor([[True, False]])

    hypothesis = searcher.search(
        x_enc=torch.zeros(1, 2, 2),
        attention_mask=attention_mask,
        beam_size=1,
        length_buffer=1,
        length_penalty=1.0,
    )

    assert isinstance(hypothesis, BeamSearchResult)
    assert hypothesis.token_ids == [0, 1, 2]
    assert hypothesis.score == approx(0.0)
    assert decoder.offsets == [0, 1]
    assert all(torch.equal(mask, attention_mask) for mask in decoder.attention_masks)


class _BatchedDecoder:
    def __init__(self) -> None:
        self.position = 0
        self.batch_sizes: list[int] = []
        self.cache_batch_sizes: list[int] = []

    def embed(self, token_ids: torch.Tensor, offset: int = 0) -> torch.Tensor:
        self.position = offset
        return token_ids.float().unsqueeze(-1)

    def predict(
        self,
        x_enc: torch.Tensor,
        x_dec: torch.Tensor,
        attention_mask: torch.Tensor,
        caches: list[DecoderLayerCache],
    ) -> tuple[torch.Tensor, list[DecoderLayerCache]]:
        batch_size = x_dec.shape[0]
        self.batch_sizes.append(batch_size)
        assert x_enc.shape[0] == batch_size
        assert attention_mask.shape[0] == batch_size

        new_value = x_dec[:, None, :, :]
        if caches:
            self.cache_batch_sizes.append(caches[0].self_attention.key.shape[0])
            self_key = torch.cat((caches[0].self_attention.key, new_value), dim=2)
            cross_attention = caches[0].cross_attention
        else:
            self_key = new_value
            cross_attention = KVCache(key=new_value, value=new_value)
        cache = DecoderLayerCache(
            self_attention=KVCache(key=self_key, value=self_key),
            cross_attention=cross_attention,
        )
        return x_dec, [cache]

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        logits = torch.full((batch_size, 1, 4), -20.0, device=x.device)
        if self.position == 0:
            logits[:, :, 1] = 0.0
            logits[:, :, 2] = -0.1
        elif self.position == 1:
            previous_token_ids = x[:, 0, 0].long()
            logits[torch.arange(batch_size, device=x.device), 0, previous_token_ids] = 0.0
            logits[:, :, 1].clamp_min_(-2.0)
            logits[:, :, 2].clamp_min_(-2.0)
        else:
            logits[:, :, 3] = 0.0
        return logits


def test_beam_search_batches_beams_and_reorders_caches() -> None:
    decoder = _BatchedDecoder()
    searcher = BeamSearch(decoder=decoder, bos_token_id=0, eos_token_id=3)

    result = searcher.search(
        x_enc=torch.zeros(1, 1, 2),
        attention_mask=torch.ones(1, 1, dtype=torch.bool),
        beam_size=2,
        length_buffer=2,
        length_penalty=0.6,
    )

    assert result.token_ids[0] == 0
    assert result.token_ids[-1] == 3
    assert decoder.batch_sizes == [1, 2, 2]
    assert decoder.cache_batch_sizes == [2, 2]


def test_beam_search_uses_gnmt_length_penalty() -> None:
    assert BeamSearch._length_penalty(generated_length=1, alpha=0.6) == approx(1.0)
    assert BeamSearch._length_penalty(generated_length=7, alpha=0.6) == approx(2.0**0.6)
