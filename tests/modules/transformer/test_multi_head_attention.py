import math

import torch

from mt.modules.transformer.multi_head_attention import MultiHeadAttention


def test_multi_head_attention_computation_mask_and_gradient() -> None:
    module = MultiHeadAttention(
        hidden_size=4,
        d_k=2,
        num_heads=2,
        num_kv_heads=2,
        dropout_rate=0.0,
    )
    query = torch.randn(2, 3, 4, requires_grad=True)
    key = torch.randn(2, 4, 4, requires_grad=True)
    value = torch.randn(2, 4, 4, requires_grad=True)
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    mask[:, 0, -1] = False

    outputs = module(query, key, value, mask)

    with torch.no_grad():
        projected_query, projected_key, projected_value = module._forward_qkv(query, key, value)
        scores = projected_query @ projected_key.transpose(-2, -1) / math.sqrt(module.d_k)
        scores = scores.masked_fill(~mask[:, None, :, :], float("-inf"))
        attention = torch.softmax(scores, dim=-1)
        expected = attention @ projected_value
        expected = module.w_o(expected.transpose(1, 2).flatten(2))
    torch.testing.assert_close(outputs, expected)
    assert outputs.shape == query.shape

    outputs.sum().backward()
    assert query.grad is not None
    assert key.grad is not None
    assert value.grad is not None
    assert all(parameter.grad is not None for parameter in module.parameters())
