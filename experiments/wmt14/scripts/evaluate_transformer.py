import json
from logging import getLogger
from pathlib import Path
from typing import cast

import hydra
import torch
from datasets import load_dataset
from omegaconf import DictConfig
from sacrebleu.metrics import BLEU
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from mt.decoding import BeamSearch
from mt.models.transformer import Transformer

logger = getLogger(__name__)
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]


def resolve_experiment_path(path: str) -> Path:
    """Resolve a config path relative to the WMT14 experiment directory."""
    resolved_path = Path(path).expanduser()
    return resolved_path if resolved_path.is_absolute() else EXPERIMENT_DIR / resolved_path


def validate_tokenizer(
    tokenizer: PreTrainedTokenizerBase,
    expected_vocab_size: int,
) -> tuple[int, int]:
    """Validate tokenizer properties required for autoregressive decoding."""
    actual_vocab_size = len(tokenizer)
    if actual_vocab_size != expected_vocab_size:
        raise ValueError(f"Tokenizer vocabulary size must be {expected_vocab_size}, but got {actual_vocab_size}.")
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define both bos_token_id and eos_token_id.")
    return cast(int, tokenizer.bos_token_id), cast(int, tokenizer.eos_token_id)


@torch.inference_mode()
def translate(
    model: Transformer,
    tokenizer: PreTrainedTokenizerBase,
    searcher: BeamSearch,
    src_text: str,
    device: torch.device,
    max_length: int,
    beam_size: int,
    length_buffer: int,
    length_penalty: float,
    amp_dtype: torch.dtype,
) -> str:
    """Translate one source sentence."""
    inputs = tokenizer(
        src_text,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=device.type == "cuda",
    ):
        x_enc = model.encode(inputs["input_ids"], inputs["attention_mask"])
        result = searcher.search(
            x_enc=x_enc,
            attention_mask=inputs["attention_mask"],
            beam_size=beam_size,
            length_buffer=length_buffer,
            length_penalty=length_penalty,
        )
    # BOS and EOS are removed by skip_special_tokens=True.
    text = cast(str, tokenizer.decode(result.token_ids, skip_special_tokens=True))
    return text.strip()


@hydra.main(version_base=None, config_path="../config", config_name="transformer")
def main(config: DictConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if device.type != "cuda" or torch.cuda.is_bf16_supported() else torch.float16

    data_dir = resolve_experiment_path(config.dataset.data_dir)
    test_path = data_dir / config.dataset.test_file
    tokenizer_dir = resolve_experiment_path(config.tokenizer.tokenizer_dir)
    model_path = resolve_experiment_path(config.evaluate.model_path)
    out_dir = resolve_experiment_path(config.evaluate.out_dir)
    for required_path in (test_path, tokenizer_dir, model_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required evaluation input not found: {required_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_dataset = load_dataset(
        "json",
        data_files={"test": str(test_path)},
        split="test",
        cache_dir=str(data_dir / ".cache"),
    )
    if len(test_dataset) == 0:
        raise ValueError("The test dataset must not be empty.")

    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(tokenizer_dir),
    )
    bos_token_id, eos_token_id = validate_tokenizer(tokenizer, config.model.vocab_size)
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
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    searcher = BeamSearch(
        decoder=model,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )

    hypotheses: list[str] = []
    references: list[str] = []
    with (
        (out_dir / "ref.txt").open("w", encoding="utf-8") as reference_file,
        (out_dir / "hyp.txt").open("w", encoding="utf-8") as hypothesis_file,
    ):
        for sample in tqdm(test_dataset, desc="Evaluating", dynamic_ncols=True):
            reference = cast(str, sample["tgt_text"])
            source = cast(str, sample["src_text"])
            hypothesis = translate(
                model=model,
                tokenizer=tokenizer,
                searcher=searcher,
                src_text=source,
                device=device,
                max_length=config.dataset.max_length,
                beam_size=config.evaluate.beam_size,
                length_buffer=config.evaluate.length_buffer,
                length_penalty=config.evaluate.length_penalty,
                amp_dtype=amp_dtype,
            )
            references.append(reference)
            hypotheses.append(hypothesis)
            reference_file.write(f"{reference}\n")
            hypothesis_file.write(f"{hypothesis}\n")

    bleu = BLEU()
    bleu_score = bleu.corpus_score(hypotheses, [references])
    signature = f"BLEU|{bleu.get_signature()}"
    metrics = {
        "bleu": bleu_score.score,
        "signature": signature,
        "brevity_penalty": bleu_score.bp,
        "length_ratio": bleu_score.ratio,
        "hypothesis_length": bleu_score.sys_len,
        "reference_length": bleu_score.ref_len,
        "precisions": bleu_score.precisions,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)
        metrics_file.write("\n")
    logger.info("%s = %.2f", signature, bleu_score.score)


if __name__ == "__main__":
    main()
