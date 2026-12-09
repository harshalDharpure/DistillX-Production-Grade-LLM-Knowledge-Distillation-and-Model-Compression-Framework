# DistillX

**A research toolkit for exploring how larger language models can teach smaller models.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/) ![Status](https://img.shields.io/badge/status-research%20prototype-orange) ![Tests](https://img.shields.io/badge/tests-unittest-informational)

DistillX brings together the mathematical foundations, dataset utilities, and experimental training paths needed to study knowledge distillation for language models. Its initial focus is technical tasks such as Python, AI systems, inference, and mathematical reasoning.

> **Project status:** This is an early-stage research prototype, not a production-ready framework. The dependency-free core has unit tests; the optional model-training paths have **not yet been validated against real checkpoints**. No LLM quality, speedup, or compression results are claimed. See the [server handoff](SERVER_HANDOFF.md) for the full implementation roadmap.

## How it fits together

```mermaid
flowchart LR
    A["Tasks and trusted answers"] --> B["Grouped train / validation / test splits"]
    B --> C["Teacher response generation"]
    C --> D["Verification and provenance"]
    D --> E["Student distillation"]
    E --> F["Independent evaluation"]
    F --> G["Compression and serving benchmarks"]
    H["Reference loss math and tests"] --> E
    I["Untouched test set"] -.-> F
```

The diagram shows the **intended end-to-end workflow**. Dataset utilities, loss functions, and a synthetic experiment are implemented; teacher generation and student training are experimental. Independent model evaluation, compression, and serving benchmarks remain roadmap items.

## What's in the repository

| Component | Current status |
| --- | --- |
| Distillation math | Tested reference softmax, cross-entropy, forward/reverse KL, masking, entropy, agreement, and forward-KL gradient |
| Data utilities | JSONL verification by exact match, grouped splits, checksums, and exact-prompt contamination checks |
| Synthetic experiment | Reproducible categorical example; does not measure language-model performance |
| Local teacher and training | Experimental Hugging Face generation, response SFT, online KL, on-policy, and difficulty-conditioned temperature paths; unvalidated with actual model checkpoints |
| Evaluation helpers | Exact-match scoring and paired-bootstrap utility; no independent model inference runner yet |
| Production workflows | Quantization, robust verification, checkpoint resume, serving, and comprehensive benchmarks are planned |

## Quick start

The core requires Python 3.10 or later and no third-party packages. From the project directory:

```bash
# Linux / macOS
export PYTHONPATH=src
python -m unittest discover -s tests -v
python -m distillx.cli toy --output artifacts/toy.json
python -m distillx.cli data verify --dataset experiments/examples.jsonl --output artifacts/verified.jsonl
python -m distillx.cli data split --dataset experiments/examples.jsonl --output-dir artifacts/splits
```

On PowerShell, use `$env:PYTHONPATH="src"` instead of `export PYTHONPATH=src`. Install the package with `pip install -e .` to use the `distillx` command directly.

Each input is a JSONL record with a `prompt`, `response`, optional independently trusted `answer`, and optional `group_id`. Exact matching is a narrow check; it is not a general verifier. Use problem-family group IDs to prevent related tasks leaking between splits, and never execute generated code without a separately secured sandbox.

## Distillation objective

For a student distribution `q` and teacher distribution `p`, the standard forward-KL loss is:

```text
L = alpha * CE(reference, student)
    + (1 - alpha) * T? * KL(p_teacher,T || q_student,T)
```

The loss is normalized over supervised response tokens. Direct token-level KL requires matching token IDs and aligned positions: equal vocabulary sizes or a shared model family are not sufficient. The current tokenizer fingerprint is only a partial guard and needs stronger validation before real experiments. Numerical details and the gradient are described in [architecture.md](docs/architecture.md).

## Experimental model workflows

Install a PyTorch build appropriate for your hardware, then run `pip install -e ".[models]"`. Replace the placeholder model revisions in the JSON configs with immutable commit SHAs. Verify the model licenses, tokenizers, chat templates, context limits, and available memory before running.

```bash
python -m distillx.cli teacher generate --config configs/teacher.json
python -m distillx.cli train response --config configs/train.json
python -m distillx.cli train logits --config configs/train.json
python -m distillx.cli train on-policy --config configs/train.json
python -m distillx.cli train adaptive --config configs/train.json
python -m distillx.cli evaluate --dataset artifacts/verified.jsonl
```

These commands are independent experimental entry points, not a fully automated pipeline. The verifier labels records but does not filter them; `evaluate` scores existing responses and does not generate predictions from a student model. Use separate output directories and independently graded held-out data. The included examples are smoke tests, not a benchmark.

## Project layout

```text
src/distillx/       Losses, data utilities, experimental model workflows and CLI
configs/            Example teacher and training configurations
experiments/        Small example dataset
tests/              Standard-library unit tests
artifacts/          Synthetic and data-processing example outputs
docs/               Architecture, mathematics, scope and references
SERVER_HANDOFF.md   Server setup and detailed completion roadmap
```

## Roadmap

1. Validate the model backend with tiny real checkpoints and correct chat-template alignment.
2. Add stronger verification, dataset provenance, semantic leakage checks, and resumable training.
3. Implement cached logits, hidden-feature distillation, and controlled adaptive experiments.
4. Evaluate students and teacher independently on held-out problem families.
5. Add quantization, production serving benchmarks, quality?cost comparisons, and model cards.

For detailed acceptance criteria and a server setup guide, see [SERVER_HANDOFF.md](SERVER_HANDOFF.md). The research references are listed in [docs/architecture.md](docs/architecture.md).
