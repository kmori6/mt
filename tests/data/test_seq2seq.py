import torch
from torch.utils.data import DataLoader

from mt.data.seq2seq import Seq2SeqCollator


def test_seq2seq_collator_with_dataloader():
    samples = [
        {
            "input_ids": [0, 10, 11],
            "attention_mask": [1, 1, 1],
            "decoder_input_ids": [1, 20, 21, 2],
            "decoder_attention_mask": [1, 1, 1, 1],
            "labels": [1, 20, 21, 2],
        },
        {
            "input_ids": [12, 13],
            "attention_mask": [1, 1],
            "decoder_input_ids": [1, 30, 2],
            "decoder_attention_mask": [1, 1, 1],
            "labels": [1, 30, 2],
        },
    ]
    dataloader = DataLoader(
        samples,
        batch_size=2,
        shuffle=False,
        collate_fn=Seq2SeqCollator(pad_token_id=99, ignore_token_id=-100),
    )

    batch = next(iter(dataloader))

    torch.testing.assert_close(batch["input_ids"], torch.tensor([[0, 10, 11], [12, 13, 99]]))
    torch.testing.assert_close(
        batch["attention_mask"],
        torch.tensor([[True, True, True], [True, True, False]]),
    )
    torch.testing.assert_close(batch["decoder_input_ids"], torch.tensor([[1, 20, 21], [1, 30, 99]]))
    torch.testing.assert_close(
        batch["decoder_attention_mask"],
        torch.tensor([[True, True, True], [True, True, False]]),
    )
    torch.testing.assert_close(batch["labels"], torch.tensor([[20, 21, 2], [30, 2, -100]]))
