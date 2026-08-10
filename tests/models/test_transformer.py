from typing import cast

import torch

from mt.models.transformer import Transformer
from mt.modules.transformer.cache import DecoderLayerCache
from mt.modules.transformer.decoder_layer import DecoderLayer
from mt.modules.transformer.encoder_layer import EncoderLayer


def test_transformer_initializes_layers_independently() -> None:
    model = Transformer(
        vocab_size=16,
        d_model=4,
        num_layers=2,
        num_heads=2,
        d_ff=8,
        dropout_rate=0.0,
    )
    first_encoder_layer = cast(EncoderLayer, model.encoder.layers[0])
    second_encoder_layer = cast(EncoderLayer, model.encoder.layers[1])
    first_decoder_layer = cast(DecoderLayer, model.decoder.layers[0])
    second_decoder_layer = cast(DecoderLayer, model.decoder.layers[1])
    first_encoder_weight = first_encoder_layer.mha.w_q.weight
    second_encoder_weight = second_encoder_layer.mha.w_q.weight
    first_decoder_weight = first_decoder_layer.self_mha.w_q.weight
    second_decoder_weight = second_decoder_layer.self_mha.w_q.weight

    assert first_encoder_weight.data_ptr() != second_encoder_weight.data_ptr()
    assert not torch.equal(first_encoder_weight, second_encoder_weight)
    assert first_decoder_weight.data_ptr() != second_decoder_weight.data_ptr()
    assert not torch.equal(first_decoder_weight, second_decoder_weight)
    torch.testing.assert_close(
        model.embedding.weight.std(),
        torch.tensor(model.d_model**-0.5),
        rtol=0.2,
        atol=0.0,
    )


def test_transformer_forward_handles_padding_and_propagates_gradients() -> None:
    ignore_token_id = 99
    model = Transformer(
        vocab_size=16,
        d_model=4,
        num_layers=1,
        num_heads=2,
        d_ff=8,
        dropout_rate=0.0,
        label_smoothing=0.0,
        ignore_token_id=ignore_token_id,
    )

    outputs = model(
        input_ids=torch.tensor([[3, 4, 0], [5, 0, 0]]),
        attention_mask=torch.tensor([[1, 1, 0], [1, 0, 0]]),
        decoder_input_ids=torch.tensor([[1, 6, 7], [1, 8, 0]]),
        decoder_attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]),
        labels=torch.tensor([[6, 7, 2], [8, 2, ignore_token_id]]),
    )

    assert outputs.keys() == {"loss", "acc"}
    assert outputs["loss"].shape == ()
    assert outputs["acc"].shape == ()
    assert torch.isfinite(outputs["loss"])
    assert 0.0 <= outputs["acc"] <= 1.0
    assert model.loss_fn.ignore_index == ignore_token_id
    assert model.loss_fn.reduction == "mean"
    assert model.linear.weight.data_ptr() == model.embedding.weight.data_ptr()

    outputs["loss"].backward()
    assert model.embedding.weight.grad is not None


def test_transformer_cached_decoder_matches_causal_forward() -> None:
    model = Transformer(
        vocab_size=16,
        d_model=4,
        num_layers=2,
        num_heads=2,
        d_ff=8,
        dropout_rate=0.0,
        max_length=8,
    ).eval()
    source_ids = torch.tensor([[3, 4, 0]])
    source_mask = torch.tensor([[True, True, False]])
    target_ids = torch.tensor([[1, 6, 7, 2]])

    encoder_outputs = model.encode(source_ids, source_mask)
    decoder_inputs = model.embed(target_ids)
    cross_attention_mask = source_mask[:, None, :].expand(-1, target_ids.shape[1], -1)
    causal_mask = torch.ones(1, 4, 4, dtype=torch.bool).tril()
    expected = model.decoder(
        encoder_outputs,
        decoder_inputs,
        cross_attention_mask,
        causal_mask,
    )

    caches: list[DecoderLayerCache] = []
    step_outputs = []
    cross_cache_pointers = []
    for position in range(target_ids.shape[1]):
        step_input = model.embed(target_ids[:, position : position + 1], offset=position)
        step_output, caches = model.predict(encoder_outputs, step_input, source_mask, caches)
        step_outputs.append(step_output)
        cross_cache_pointers.append(
            [(cache.cross_attention.key.data_ptr(), cache.cross_attention.value.data_ptr()) for cache in caches]
        )

    torch.testing.assert_close(torch.cat(step_outputs, dim=1), expected)
    assert len(caches) == 2
    assert all(cache.self_attention.key.shape[2] == 4 for cache in caches)
    assert all(cache.cross_attention.key.shape[2] == 3 for cache in caches)
    assert all(pointers == cross_cache_pointers[0] for pointers in cross_cache_pointers)
