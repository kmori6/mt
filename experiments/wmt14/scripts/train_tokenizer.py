import argparse
import os
from pathlib import Path

from tokenizers import Regex, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC, Replace, Sequence, Strip
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = ["[BOS]", "[EOS]", "[UNK]", "[PAD]"]

# ByteLevel maps every byte value to one of 256 visible symbols. Seeding the
# complete alphabet makes arbitrary UTF-8 input representable without [UNK].
# API: https://huggingface.co/docs/tokenizers/v0.22.2/api/pre-tokenizers
# NMT background: https://arxiv.org/abs/1909.03341
BYTE_ALPHABET = ByteLevel.alphabet()
MIN_VOCAB_SIZE = len(BYTE_ALPHABET) + len(SPECIAL_TOKENS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    args = parser.parse_args()
    if args.vocab_size < MIN_VOCAB_SIZE:
        parser.error(f"--vocab_size must be at least {MIN_VOCAB_SIZE} for byte-level BPE")

    os.makedirs(Path(args.out_dir), exist_ok=True)

    # vocab_size includes both the initial alphabet and special tokens;
    # initial_alphabet also retains bytes absent from the training corpus.
    # https://huggingface.co/docs/tokenizers/v0.22.2/api/trainers
    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        initial_alphabet=BYTE_ALPHABET,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

    # Preserve case and punctuation while canonicalizing Unicode and whitespace.
    # This normalizer is serialized with the tokenizer and reused at inference.
    # https://huggingface.co/docs/tokenizers/v0.22.2/api/normalizers
    tokenizer.normalizer = Sequence(
        [
            NFKC(),
            Replace(Regex(r"\s+"), " "),
            Strip(),
        ]
    )

    # Apply GPT-2-style byte-level pre-tokenization, then use the matching
    # decoder to reconstruct readable UTF-8 text.
    # Pre-tokenizer: https://huggingface.co/docs/tokenizers/v0.22.2/api/pre-tokenizers
    # Decoder: https://huggingface.co/docs/tokenizers/v0.22.2/api/decoders
    tokenizer.pre_tokenizer = ByteLevel()
    tokenizer.decoder = ByteLevelDecoder()
    tokenizer.train(files=[args.text_path], trainer=trainer)

    # Add BOS and EOS around every encoded source or target sequence.
    # https://huggingface.co/docs/tokenizers/v0.22.2/api/post-processors
    tokenizer.post_processor = TemplateProcessing(
        single="[BOS] $A [EOS]",
        special_tokens=[
            ("[BOS]", tokenizer.token_to_id("[BOS]")),
            ("[EOS]", tokenizer.token_to_id("[EOS]")),
        ],
    )
    # save tokenizer
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(args.out_dir)


if __name__ == "__main__":
    main()
