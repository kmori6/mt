import math
from logging import getLogger
from pathlib import Path
from typing import cast

import hydra
import torch
import torch.nn as nn
from datasets import DatasetDict, load_dataset
from omegaconf import DictConfig
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from mt.data.seq2seq import Seq2SeqCollator
from mt.models.transformer import Transformer
from mt.training import LinearWarmupDecayLR, Trainer, TrainerArguments

logger = getLogger(__name__)
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]


def resolve_experiment_path(path: str) -> Path:
    """Resolve a config path relative to the WMT14 experiment directory."""
    resolved_path = Path(path).expanduser()
    return resolved_path if resolved_path.is_absolute() else EXPERIMENT_DIR / resolved_path


def validate_tokenizer(tokenizer: PreTrainedTokenizerBase, expected_vocab_size: int) -> int:
    """Validate the tokenizer assumptions required for seq2seq training."""
    actual_vocab_size = len(tokenizer)
    if actual_vocab_size != expected_vocab_size:
        raise ValueError(f"Tokenizer vocabulary size must be {expected_vocab_size}, but got {actual_vocab_size}.")

    missing_tokens = [
        name
        for name, token_id in (
            ("bos_token", tokenizer.bos_token_id),
            ("eos_token", tokenizer.eos_token_id),
            ("pad_token", tokenizer.pad_token_id),
            ("unk_token", tokenizer.unk_token_id),
        )
        if token_id is None
    ]
    if missing_tokens:
        raise ValueError(f"Tokenizer must define: {', '.join(missing_tokens)}.")

    return cast(int, tokenizer.pad_token_id)


def select_amp_dtype(device: torch.device) -> torch.dtype:
    """Use bfloat16 when supported, otherwise use float16 on CUDA."""
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


@hydra.main(version_base=None, config_path="../config", config_name="transformer")
def main(config: DictConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.train.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.train.seed)
        torch.set_float32_matmul_precision("high")

    if config.dataset.max_length > config.model.max_length:
        raise ValueError("dataset.max_length must not exceed model.max_length.")

    # Load the local files produced by prepare_dataset.py. Relative paths in the
    # config are anchored to experiments/wmt14, regardless of the launch CWD.
    data_dir = resolve_experiment_path(config.dataset.data_dir)
    train_path = data_dir / config.dataset.train_file
    valid_path = data_dir / config.dataset.valid_file
    for data_path in (train_path, valid_path):
        if not data_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {data_path}")

    datasets = cast(
        DatasetDict,
        load_dataset(
            "json",
            data_files={"train": str(train_path), "validation": str(valid_path)},
            cache_dir=str(data_dir / ".cache"),
        ),
    )

    tokenizer_dir = resolve_experiment_path(config.tokenizer.tokenizer_dir)
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(tokenizer_dir),
    )
    pad_token_id = validate_tokenizer(tokenizer, config.model.vocab_size)

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        source = tokenizer(
            batch["src_text"],
            max_length=config.dataset.max_length,
            truncation=True,
        )
        target = tokenizer(
            batch["tgt_text"],
            max_length=config.dataset.max_length,
            truncation=True,
        )
        return {
            "input_ids": cast(list[list[int]], source["input_ids"]),
            "attention_mask": cast(list[list[int]], source["attention_mask"]),
            "decoder_input_ids": cast(list[list[int]], target["input_ids"]),
            "decoder_attention_mask": cast(list[list[int]], target["attention_mask"]),
        }

    tokenized_datasets = datasets.map(
        tokenize_batch,
        batched=True,
        batch_size=config.dataset.preprocessing_batch_size,
        remove_columns=datasets["train"].column_names,
        num_proc=config.dataset.num_proc,
        desc="Tokenizing WMT14",
    )

    collate_fn = Seq2SeqCollator(
        pad_token_id=pad_token_id,
        ignore_token_id=config.model.ignore_token_id,
    )
    num_workers = int(config.train.dataloader.num_workers)
    pin_memory = bool(config.train.dataloader.pin_memory) and device.type == "cuda"
    train_generator = torch.Generator().manual_seed(config.train.seed)
    train_dataloader = DataLoader(
        tokenized_datasets["train"],
        batch_size=config.train.dataloader.train_batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=collate_fn,
    )
    valid_dataloader = DataLoader(
        tokenized_datasets["validation"],
        batch_size=config.train.dataloader.valid_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=collate_fn,
    )

    # N=6, d_model=512, h=8, and d_ff=2048 follow Transformer Base.
    model = Transformer(
        vocab_size=config.model.vocab_size,
        d_model=config.model.d_model,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        d_ff=config.model.d_ff,
        dropout_rate=config.model.dropout_rate,
        max_length=config.model.max_length,
        label_smoothing=config.model.label_smoothing,
        ignore_token_id=config.model.ignore_token_id,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.train.optimizer.lr,
        weight_decay=config.train.optimizer.weight_decay,
    )
    optimizer_steps_per_epoch = math.ceil(len(train_dataloader) / config.train.grad_accum_steps)
    scheduler = LinearWarmupDecayLR(
        optimizer,
        total_steps=optimizer_steps_per_epoch * config.train.epochs,
        warmup_steps=config.train.scheduler.warmup_steps,
    )

    amp_dtype = select_amp_dtype(device)
    scaler = GradScaler(device.type, enabled=device.type == "cuda" and amp_dtype == torch.float16)
    train_model: nn.Module = cast(nn.Module, torch.compile(model)) if config.train.compile else model
    out_dir = resolve_experiment_path(config.train.out_dir)
    checkpoint_path = (
        resolve_experiment_path(config.train.checkpoint_path) if config.train.checkpoint_path is not None else None
    )
    args = TrainerArguments(
        device=device,
        out_dir=out_dir,
        epochs=config.train.epochs,
        checkpoint_path=checkpoint_path,
        grad_accum_steps=config.train.grad_accum_steps,
        max_norm=config.train.optimizer.max_grad_norm,
        log_steps=config.train.log_steps,
        amp_dtype=amp_dtype,
    )
    trainer = Trainer(
        model=train_model,
        train_dataloader=train_dataloader,
        valid_dataloader=valid_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        args=args,
    )
    logger.info(
        "Starting training: device=%s, amp=%s, vocab_size=%d, optimizer_steps_per_epoch=%d",
        device,
        amp_dtype,
        config.model.vocab_size,
        optimizer_steps_per_epoch,
    )
    if checkpoint_path is not None:
        trainer.load_checkpoint()
    trainer.train()


if __name__ == "__main__":
    main()
