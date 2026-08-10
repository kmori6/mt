# Machine Translation

A compact research repository for neural machine translation. It provides reusable PyTorch components under `src/mt`
and keeps dataset-specific workflows self-contained under `experiments/`.

The current WMT14 German-to-English experiment uses a byte-level BPE tokenizer and an encoder-decoder Transformer. Its
model dimensions follow Transformer Base from [Attention Is All You Need](https://arxiv.org/abs/1706.03762), while the
implementation uses pre-norm layers.

## Structure

```text
src/mt/             Reusable data, model, decoding, and training code
experiments/wmt14/  WMT14 configuration and scripts
tests/              Unit tests corresponding to the reusable code
```

Experiment datasets, tokenizers, checkpoints, metrics, and plots are generated under
`experiments/*/{data,results}/` and are not committed.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --group dev
```

## WMT14 experiment

Run the workflow from the experiment directory:

```bash
cd experiments/wmt14

# Download WMT14 and prepare train, validation, and test files.
uv run scripts/prepare_dataset.py --out_dir data --src_lang de --tgt_lang en

# Train and save an 8,000-token byte-level BPE tokenizer.
uv run scripts/train_tokenizer.py \
  --text_path data/train.txt \
  --out_dir results/tokenizer \
  --vocab_size 8000

# Train the Transformer using config/transformer.yaml.
uv run scripts/train_transformer.py

# Decode the test set with beam search and compute SacreBLEU.
uv run scripts/evaluate_transformer.py
```

Training writes checkpoints, metric history, and plots to `results/transformer/`. Evaluation writes hypotheses,
references, and `metrics.json` to `results/evaluation/`.

## Development

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy --ignore-missing-imports .
uv run pytest
```
