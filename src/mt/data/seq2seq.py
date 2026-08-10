import torch
from torch.nn.utils.rnn import pad_sequence


class Seq2SeqCollator:
    def __init__(self, pad_token_id: int, ignore_token_id: int = -100):
        self.pad_token_id = pad_token_id
        self.ignore_token_id = ignore_token_id

    def __call__(self, samples: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        input_ids, attention_masks = [], []
        decoder_input_ids, decoder_attention_masks, labels = [], [], []

        for sample in samples:
            source_ids = torch.as_tensor(sample["input_ids"], dtype=torch.long)
            source_mask = torch.as_tensor(sample["attention_mask"], dtype=torch.bool)
            target_ids = torch.as_tensor(sample["decoder_input_ids"], dtype=torch.long)
            target_mask = torch.as_tensor(sample["decoder_attention_mask"], dtype=torch.bool)

            input_ids.append(source_ids)
            attention_masks.append(source_mask)
            decoder_input_ids.append(target_ids[:-1])
            decoder_attention_masks.append(target_mask[:-1])
            labels.append(target_ids[1:])

        batch = {
            "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id),
            "attention_mask": pad_sequence(attention_masks, batch_first=True, padding_value=False),
            "decoder_input_ids": pad_sequence(
                decoder_input_ids,
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "decoder_attention_mask": pad_sequence(
                decoder_attention_masks,
                batch_first=True,
                padding_value=False,
            ),
            "labels": pad_sequence(labels, batch_first=True, padding_value=self.ignore_token_id),
        }
        return batch
