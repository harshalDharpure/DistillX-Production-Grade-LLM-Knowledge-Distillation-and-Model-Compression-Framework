# DistillX

DistillX is an early-stage distillation research toolkit. The dependency-free core includes categorical loss math, exact-answer dataset verification, grouped splitting, contamination checks and a reproducible synthetic training example. An optional Hugging Face backend provides experimental generation and training paths; these have not been tested with real models here. It is **not yet a production LLM training or serving platform**. See [requirements and architecture](docs/architecture.md) for the implementation status and missing work.

Run from the repository root (Python 3.10+):

```powershell
$env:PYTHONPATH="src"
python -m distillx.cli toy --output artifacts/toy.json
python -m distillx.cli data verify --dataset experiments/examples.jsonl --output artifacts/verified.jsonl
python -m distillx.cli data split --dataset experiments/examples.jsonl --output-dir artifacts/splits
python -m unittest discover -s tests -v
```

For installation, `pip install -e .` exposes `distillx`. Data is JSONL with `prompt`, `response`, optional exact `answer`, and optional `group_id`. Exact matches are a narrow check, not a general correctness verifier. Never execute model-generated code as part of verification without a separately secured sandbox. Split by problem family using `group_id`; exact-prompt contamination checks cannot detect paraphrases or benchmark leakage.

The toy experiment does not require model downloads and makes no LLM performance claim. Its output is generated locally and should not be presented as evidence of model compression, capabilities, or production performance.

## Experimental model workflows

Install `pip install -e ".[models]"` with a PyTorch build appropriate for your platform. Replace the placeholder revisions in the JSON configuration files with immutable model commit SHAs and confirm licenses, hardware memory, precision and tokenizer compatibility. Example commands:

```powershell
python -m distillx.cli teacher generate --config configs/teacher.json
python -m distillx.cli train response --config configs/train.json
python -m distillx.cli train logits --config configs/train.json
python -m distillx.cli train on-policy --config configs/train.json
python -m distillx.cli train adaptive --config configs/train.json
python -m distillx.cli evaluate --dataset artifacts/verified.jsonl
```

Evaluation requires held-out independently specified answers. The example file is a smoke test, not an independent benchmark. The 6 GB GPU detected on the development machine may not fit both example models during training; memory use depends on model, sequence length and precision. Full-parameter training, generated samples and tokenizer alignment should be validated on the intended hardware before relying on them. No checkpoint resume, mixed precision, quantization, streaming benchmark, safety sandbox, or production serving is implemented.
