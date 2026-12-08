# DistillX: Project Explanation and Server Handoff

This document describes the repository as it exists now, how to transfer it to a server, and the work required to complete the original project. It is a handoff and implementation plan, not a claim that a production system or a trained student model already exists.

## 1. Project goal

DistillX aims to transfer useful instruction-following and technical problem-solving behavior from a larger **teacher** language model to a smaller **student** model. The initial domain is AI engineering, inference, Python, PyTorch, mathematics, and technical debugging. The intended result is a reproducible framework that can train, independently evaluate, compress, and benchmark student models against both their original baseline and the teacher.

Distillation and quantization are different: distillation changes what a model learns during training; quantization changes numerical precision for storage or inference. Both may affect quality and cost, and both must be measured.

The original requested scope includes response and sequence-level distillation, teacher-logit training with forward and reverse KL, reasoning and on-policy distillation, adaptive supervision, quantization, independent evaluation, and production inference benchmarking. The current repository is a starting point for this work, not a completed implementation of it.

## 2. Current state

### Implemented and tested without external dependencies

- Stable categorical softmax and log-softmax, cross-entropy, forward and reverse KL, entropy, agreement, masked objectives, and an analytic gradient for forward-KL distillation: `src/distillx/losses.py`.
- JSONL reading/writing, exact-answer verification, deterministic group splits, exact prompt contamination detection, and SHA-256 file manifests: `src/distillx/data.py`.
- A small categorical training demonstration: `src/distillx/toy.py` and `artifacts/toy.json`. It is **not** an LLM training result.
- Exact-match scoring and a paired-bootstrap helper: `src/distillx/evaluation.py`.
- Eleven standard-library unit tests passed on the original machine. Re-run them on the server; they do not establish correctness of the untested model backend.

### Present as experimental code; not validated with real model checkpoints

- Hugging Face model/tokenizer loading, simple tokenizer fingerprint and compatibility checks: `src/distillx/models.py`.
- Single-example-at-a-time local teacher generation, deterministic per-sample seed and append-based resume keys: `src/distillx/teacher.py`.
- Full-parameter response SFT, online forward/reverse token KL, sampled student trajectories, and difficulty-conditioned temperature: `src/distillx/training.py`.
- JSON example configurations in `configs/teacher.json` and `configs/train.json`. Their model revision values are placeholders and must be replaced with actual immutable commit IDs.

These paths need review and integration testing before use. In particular, tokenizer fingerprinting does **not** currently establish all normalization and encoding equivalence; response serialization should be checked against the model's full chat template, truncation currently skips examples, the training loop lacks resumption and mixed precision, and generated output is not automatically independently verified. Generation has no batching. The on-policy implementation is a minimal experiment, not a validated implementation of a particular published algorithm.

### Not yet implemented

Cached teacher logits and top-k reconstruction; hidden-feature distillation; robust task-specific verification and human review; full dataset provenance and semantic leakage checks; teacher error analyses; checkpoint/resume for training; distributed training; mixed precision; production-grade monitoring and failure handling; quantization workflows; serving integration and load testing; independent LLM benchmark runs; comparison graphs, model cards, manuscript, deployment package, interview Q&A, and evidence-backed resume statements. See the roadmap below for acceptance criteria.

## 3. Architecture and data flow

```text
Source tasks + trusted answers + family/group IDs
   -> versioned group splits (train / validation / untouched test)
   -> teacher generation on train split only
   -> task-specific correctness checks and provenance
   -> response SFT / aligned logit KD / on-policy and adaptive training
   -> select settings on validation data at matched budgets
   -> final independent evaluation on held-out test families
   -> optional quantization and serving benchmarks
   -> reproducible reports, model cards, and deployment artifacts
```

The `test` split must remain untouched for training, prompt generation, threshold tuning, and adaptive-policy selection. A prompt-level exact match check does not detect paraphrases, common benchmark examples, or related problem families; add family-level and semantic checks. Independently specified answers are essential: teacher agreement alone is not correctness.

## 4. Transfer to a Linux GPU server

Copy the **entire project directory**, including `src`, `configs`, `experiments`, `tests`, `docs`, `pyproject.toml`, and this handoff. Existing `artifacts` contain only smoke-test outputs and can be copied for reference. Avoid copying virtual environments, secrets, or model caches unless intentionally managed. For example, from a terminal with SSH access, replace the placeholders:

```bash
rsync -av --exclude='__pycache__' --exclude='.venv' \
  /path/to/distillx/ USER@SERVER:/path/to/distillx/
ssh USER@SERVER
cd /path/to/distillx
```

From Windows, use an installed SSH/SFTP client or an equivalent secure transfer method. Preserve the directory structure. If using Git, review the repository for credentials and large artifacts before committing; a remote repository and its credentials are not included here.

### Server prerequisites

- Linux, Python 3.10 or newer, sufficient disk for model weights, checkpoints, datasets and logs, and a compatible NVIDIA driver if using CUDA.
- A GPU with enough VRAM for the chosen models, sequence length, optimizer state and teacher forward pass. The source machine had a 6 GB RTX 3050; this is not evidence that the example teacher and student fit concurrently. Start with small models and profile actual peak use. CPU can run very small smoke tests but may be slow.
- Internet access to install packages and obtain model weights, or pre-staged packages and models in an offline environment. Follow each model's license and access terms.
- For the requested vLLM/SGLang serving experiments, use a separately verified compatible Linux, GPU, driver, runtime, and engine combination. Version and hardware requirements change; consult current official installation documentation.

Example bootstrap (adjust the PyTorch installation to the server's supported CUDA build):

```bash
cd /path/to/distillx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install a suitable PyTorch build following https://pytorch.org/get-started/locally/
python -m pip install -e '.[models]'
python -m unittest discover -s tests -v
python -m distillx.cli toy --output artifacts/server-toy.json
nvidia-smi
python -c 'import torch; print("torch", torch.__version__, "CUDA available", torch.cuda.is_available())'
```

The optional dependency spec is intentionally broad; after selecting a working stack, save an exact dependency lock, Python version, driver/runtime versions, GPU model and commands in the run manifest. `pip freeze` can record the installed environment, but platform-specific packages require verification when reproduced elsewhere.

## 5. Current commands and data format

The CLI uses **JSON** configuration files, not the YAML examples from the original brief. Run `python -m distillx.cli --help` for the current command list.

```bash
python -m distillx.cli data verify --dataset experiments/examples.jsonl --output artifacts/verified.jsonl
python -m distillx.cli data split --dataset experiments/examples.jsonl --output-dir artifacts/splits --seed 42
python -m distillx.cli evaluate --dataset artifacts/verified.jsonl
```

Records are JSON objects, one per line, for example:

```json
{"group_id":"memory-family-1","prompt":"How many bytes are in 1 KiB?","response":"1024","answer":"1024"}
```

`answer` is a trusted reference, `response` is a candidate, and `group_id` identifies a family that must stay together. `difficulty` may be a number from 0 to 1 for the experimental adaptive trainer. Verification currently compares normalized strings; it does not prove correctness for free-form, mathematical, or code answers. Its statuses are `verified`, `rejected`, `unverified`, and `invalid`. The tiny example dataset is a smoke test; its validation split can be empty and its scores must not be reported as model quality.

For a first real integration test, prepare separate small train and validation files, pin real model revisions, and edit copies of the example configs. A minimal generation configuration needs `model`, `revision`, `input`, `output`, and `device`; training needs `student`, `student_revision`, `dataset`, `output`, and `device`. Logit, on-policy and adaptive modes also need `teacher` and `teacher_revision`.

```bash
python -m distillx.cli teacher generate --config configs/teacher.json
python -m distillx.cli data verify --dataset artifacts/generated.jsonl --output artifacts/generated-checked.jsonl
python -m distillx.cli train response --config configs/train.json
python -m distillx.cli train logits --config configs/train.json
python -m distillx.cli train on-policy --config configs/train.json
python -m distillx.cli train adaptive --config configs/train.json
```

These are experimental entry points, not a fully automated pipeline. Before training, explicitly construct a training JSONL containing the intended records; the verifier labels records but does **not** filter them. Set distinct output directories per run to avoid overwriting models. `evaluate` scores existing `response` fields; it does not generate predictions from a saved student. An inference-and-grading workflow must be added for independent student evaluation. Use only trusted training inputs; the present verifier deliberately does not execute generated code.

## 6. Mathematics and alignment requirements

For teacher distribution `p_T` and student distribution `q_T`, both computed at temperature `T`, the standard forward-KL objective is:

```text
L = alpha * CE(reference token, student logits)
    + (1 - alpha) * T^2 * KL(p_T || q_T)
```

Average over response tokens only. At `T=1`, teacher and student logits `[0, 0]`, target token 0, and `alpha=0.5`, the loss is approximately `0.34657359` and the student-logit gradient is `[-0.25, 0.25]`. The reference implementation is in `losses.py`; the experimental tensor version is in `training.py`. Add tests comparing tensor values and autograd gradients to the reference, including masks and extreme logits.

Direct token KL is valid only when teacher and student distributions refer to the same token IDs at the same positions. Identical vocabulary size or shared family name is insufficient. Verify vocabulary mappings, special IDs, tokenizer configuration and normalization, added tokens, encoding behavior, chat template, and actual input IDs for a diverse test set; also check model output dimensions. The current fingerprint is a partial guard and must be strengthened. If tokenization differs, use response/sequence distillation or implement and validate a suitable alignment method; do not silently compute token KL.

## 7. Completion roadmap and acceptance criteria

### Phase A: Establish a reliable model baseline

1. Select a feasible teacher and student and verify their actual model cards, licenses, context limits, architecture, precision, chat templates and revision SHAs. The supplied Qwen examples are candidates, not verified deployment choices. Record tokenizer fingerprints and compatibility evidence.
2. Create a locked environment and run tests on the server. Add a tiny-model integration fixture that exercises model loading, generation, response masking, a single optimization step, saving, reloading and inference. Add CPU and GPU tests where available.
3. Fix issues discovered in real integration, including template-consistent construction of full conversations and labels; validate that EOS and prompt tokens are masked correctly and that labels are shifted once. Confirm dropout/eval mode and frozen teacher gradients. Fail clearly on unsupported context lengths instead of silently losing material amounts of data.
4. Add structured logs, configuration and environment manifests, hardware information, memory measurements, model/dataset hashes, resolved revisions, error diagnostics, and deterministic seeds where feasible.

**Done when:** a pinned tiny student and teacher run an end-to-end offline smoke test, saved checkpoints reload, masks and alignment are tested, and all logs identify inputs and software. No claims about quality should be inferred from this test.

### Phase B: Dataset and teacher generation

1. Define a versioned schema covering prompt, reference, task type, group/family, source/license, teacher model/revision, sampling settings, generated response, verification result, difficulty and provenance. Separate teacher output from independent ground truth.
2. Collect or author appropriately licensed train, validation and test problems across mathematics, Python, PyTorch, AI systems, inference calculations, debugging and general knowledge. Assign entire problem families to a single split before generation; detect exact and near-duplicate or benchmark overlap, document limitations and audit examples manually.
3. Add batched generation, configurable sampling and multiple candidates, explicit deduplication/filter policies, atomic checkpointing and resume, cache keys covering all relevant config and model/tokenizer revisions, and provenance for both accepted and rejected candidates. Preserve enough information to study teacher errors.
4. Implement task-specific checking: numeric/equivalence checks for mathematics, vetted tests in an isolated and resource-limited sandbox for code, and explicit human review where automatic verification is unsuitable. Do not treat model confidence as proof of correctness or assume a long rationale is valid.

**Done when:** resuming a generation job cannot duplicate or silently change records; split and lineage checks pass; accepted, rejected and unverified records are traceable; and independent reviewers can reproduce verification decisions.

### Phase C: Training and distillation

1. Establish original-student and reference-answer SFT baselines; train teacher-response SFT and verified-response SFT using the same data and budgets where applicable. Add reasoning examples with independently checked final answers and, where possible, reviewed explanations. Treat sequence-level distillation as a clearly described dataset and training procedure.
2. Validate online forward and reverse KL against a numerical reference and `torch` autograd. Ensure teacher inference is frozen/no-grad, shifted token positions align, response-only masks normalize by the number of valid tokens, and teacher forward overhead is recorded. Add mixed precision only after hardware and numerical tests.
3. Add a cache containing aligned teacher logits or top-k probabilities, token IDs, response masks, temperature, model/tokenizer revision and checksums. For top-k storage retain omitted probability mass explicitly, e.g. as a coarsened tail bucket. Measure divergence and downstream quality against full-logit/online results on held-out samples; do not silently renormalize away the tail.
4. For hidden-feature distillation, specify which layer pairs, projections and architectures are supported, and add shape/alignment tests. Make incompatible models fail clearly.
5. Improve the on-policy loop: log rollout sampling policy and student checkpoint/version, response masks, teacher scoring contexts, KL direction, rollout seed, generated-token budgets and supervision. Evaluate on unseen families. Document that local per-context KL over sampled student prefixes is a specific approximation, not automatically equivalent to any full-sequence objective.
6. Implement fixed, scheduled and difficulty-adaptive temperatures and fixed/adaptive CE-KL mixtures. Define allowed difficulty signals and prevent test leakage; select policies only on validation. Compare at matched token or compute budgets and treat improvements as hypotheses until measured.
7. Add optimizer/scheduler/RNG/model checkpointing and resume, gradient accumulation, mixed precision where supported, training metrics, and OOM diagnostics. Add distributed integration only after the single-process workflow passes integration tests.

**Done when:** each training variant can be resumed and reproduced, token masks and gradients have meaningful tests, training manifests capture actual compute, and separate independent evaluation can load every checkpoint.

### Phase D: Evaluation and scientific comparisons

Implement an inference runner that generates answers from each checkpoint on the same untouched test examples and stores per-example predictions and independent grader outcomes. Track task families and general/domain breakdowns, coverage, failures and teacher errors. Implement paired confidence intervals over the same examples, specify the bootstrap unit and seed, and report absolute scores and paired differences with uncertainty. Report run-to-run variation and matched token/compute budgets. Avoid capability-retention percentages that conceal low baselines or incompatible metrics.

Required runs: original student; reference SFT; teacher-response SFT; verified teacher-response SFT; forward KL; reverse KL; reasoning-distilled; on-policy; adaptive; quantized student; original teacher. Include teacher generation and training cost in appropriate comparisons. Use validation for all hyperparameter and policy choices and preserve the final test set until the comparison plan is fixed.

**Done when:** independently graded, reproducible per-example outputs and a report exist for every required comparison, including failed or inconclusive runs. No numbers should be invented for missing runs.

### Phase E: Compression, inference and cost

1. Add reproducible BF16/FP16 baselines and supported INT8, INT4, AWQ and GPTQ workflows, plus optional KV-cache quantization where the selected engine supports it. Record tool versions, calibration data, quantization metadata, file sizes and actual peak memory. Quantized model format and engine support must be verified together.
2. Serve teacher and student using a compatible engine such as vLLM or SGLang. Benchmark identical workload distributions across prompt/output lengths and concurrency. Capture TTFT, TPOT, P50/P95/P99 latency, output tokens/sec, SLO goodput, peak GPU memory, utilization and error rates. Use streaming to measure TTFT/TPOT correctly; include warm-up and document sampling and workload.
3. Combine independently graded outcomes with serving cost to calculate cost per successful task. Report monetary unit, pricing assumptions, throughput and utilization, and amortization of teacher-generation and distillation-training costs over an explicitly stated number of future tasks.

**Done when:** benchmark scripts, workloads, raw metrics and reproducible summaries support every reported latency, memory, quality and cost claim.

### Phase F: Deliverables and deployment

Write model cards with intended use, data provenance, license, risks, evaluation and limitations. Produce quality/cost comparison plots from saved real results; a technical research manuscript with methods, results, uncertainty and negative findings; reproducibility and deployment instructions; at least 50 substantive distillation interview questions and answers; and resume statements grounded only in measured completed work. Add CI and appropriate integration tests, and document configuration, security, operations, monitoring and rollback for the intended deployment.

**Done when:** another engineer can reproduce the results and deploy the tested artifact from the documented configuration, and every requested deliverable is present with no fabricated results.

## 8. Known practical risks

- GPU memory is highly sensitive to optimizer state, full-parameter training, sequence length and both models being resident. Profile the actual workload and consider parameter-efficient training, smaller models, or larger GPUs; do not assume a specific VRAM requirement without measuring.
- `models.py` checks a partial tokenizer fingerprint only. Add normalization and actual encoding tests before KL experiments.
- Generation resume is append-based rather than transactional. Interrupted writes, changed input/config, duplicate text, and concurrent writers require additional handling.
- The model backend currently lacks automated real-model coverage and can fail due to package/API/model differences. Treat it as code to validate and improve, not as a proven implementation.
- Exact matching can mark semantically equivalent responses wrong and can accept superficial matches. Use graders appropriate to each task.
- The example generation config reads a smoke-test dataset containing answers; design prompts carefully and avoid leaking answers into model inputs. Separate split files and references before research runs.
- Installing packages and downloading weights requires network access and sufficient storage; package and model licenses must be reviewed in the deployment context.

## 9. References to review

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)
- [DistilBERT](https://arxiv.org/abs/1910.01108)
- [MiniLLM](https://arxiv.org/abs/2306.08543)
- [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [AWQ](https://arxiv.org/abs/2306.00978) and [GPTQ](https://arxiv.org/abs/2210.17323)
- The original brief also supplied [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) as an on-policy reference. Verify its title and relevance before citing it as such.
- Consult current [PyTorch installation](https://pytorch.org/get-started/locally/), [Transformers](https://huggingface.co/docs/transformers/), [vLLM](https://docs.vllm.ai/), and [SGLang](https://docs.sglang.ai/) documentation for the actual server stack.

## 10. Suggested first server session

1. Transfer the directory and create an isolated environment.
2. Run the 11 unit tests and the toy command; archive the outputs and system details.
3. Install and verify a compatible PyTorch/Transformers stack and GPU visibility.
4. Select a tiny pinned model pair; check licenses and full tokenizer compatibility, then write and run a genuine integration test.
5. Fix any integration issues, add checkpointing and independent evaluation, and only then scale to the desired teacher/student pair.
6. Build versioned datasets and execute the phased experiments above. Maintain a completion checklist with links to actual run artifacts.
