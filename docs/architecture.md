# Requirements and architecture

## Scope and status

Implemented: numerically stable categorical softmax and log-softmax, hard cross entropy, forward and reverse KL, entropy, token-masked combined objective, agreement, analytic forward-KL gradient, exact-answer verification, JSONL manifests and checksums, grouped deterministic splitting, exact prompt overlap checks, and a synthetic training experiment. Tests use Python's standard library. These primitives are reference implementations, not autograd/GPU kernels.

Implemented but not exercised with real models: local Hugging Face generation with per-sample resume keys; full-parameter response training, online forward/reverse KL, sampled on-policy trajectories and a difficulty-based temperature variant. The model paths require optional dependencies and pinned model revisions. They are experimental and have not been validated against real checkpoints in this environment. The generation path currently processes examples one at a time. Exact-match evaluation and paired bootstrap are available as utilities.

Not implemented: validation beyond exact matches, reference/human review, cached top-k logits, hidden features, training checkpoint resume, mixed precision, quantization, inference servers, latency benchmarks, independent LLM evaluation and full comparison reports. No model licenses, vocabulary compatibility, revisions, context limits, or hardware precision support have been verified for a particular deployment. Those checks are mandatory before running a real experiment. Same dimensions alone do not establish token alignment: compare full token-to-ID maps, special tokens, normalizers, chat templates and actual encoded contexts. Reject direct KL if they differ.

## Intended flow

Inputs and model revisions ? grouped train/validation/test manifests ? teacher generation and provenance ? trusted task-specific verification ? response SFT or aligned logit training ? validation-only policy selection ? untouched test evaluation ? serving and cost benchmark. Teacher errors and unverifiable explanations must remain visible. For generated programs, run trusted tests only in an isolated environment; the present verifier never executes code.

## Objective

L = ? CE(y, student) + (1??) T? KL(teacher_T || student_T), averaged over response tokens. For forward KL, the gradient with respect to student logits is ?(softmax(student)?one_hot(y)) + (1??)T(student_T?teacher_T). Reverse KL is available as a value but does not use this gradient. KL requires an identical token space and aligned prediction positions. Empty response masks are errors. Adaptive T and ? are hypotheses and must be selected on validation data with matched token or compute budgets.

At T=1, teacher logits [0,0], student logits [0,0], target 0, ?=0.5 yield CE=ln(2), KL=0, loss=0.34657359 and gradient [-0.25,0.25].

## Research and operational protocol

Compare original student, reference SFT, teacher SFT, verified teacher SFT, forward and reverse KL, reasoning, on-policy, adaptive, quantized student and teacher. Report absolute task scores and paired bootstrap confidence intervals on untouched, independently graded tasks. Match budgets and disclose seed variation. Record hashes, revisions, tokenizer and template fingerprints, configuration, environment, power/memory and wall-clock time. Report teacher generation overhead separately. Measure TTFT, TPOT, latency percentiles, throughput, goodput, errors, actual peak memory, and cost per correct task under comparable workloads; amortize training cost using explicit assumptions. No such LLM results have been collected here.

Top-k teacher storage requires an explicit tail model: for example, preserve aggregate omitted probability as an extra bucket and compute KL on the resulting coarsened distribution. This loses within-tail information and is generally a lower bound on full forward KL; evaluate approximation error against full logits on held-out data. Never silently renormalize top-k as though it were the full distribution.

## References

- Hinton et al., [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
- Kim and Rush, [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947).
- Sanh et al., [DistilBERT](https://arxiv.org/abs/1910.01108).
- Gu et al., [MiniLLM](https://arxiv.org/abs/2306.08543), reverse KL for generative LMs.
- [On-policy distillation reference supplied in brief](https://arxiv.org/abs/2306.13649): verify its title and relevance before treating it as evidence.
- Hsieh et al., [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301).
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
- [AWQ](https://arxiv.org/abs/2306.00978); [GPTQ](https://arxiv.org/abs/2210.17323).
