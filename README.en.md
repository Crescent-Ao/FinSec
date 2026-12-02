# FinSec

**Financial safety post-training and local cryptographic code auditing**

[中文](README.md) · [Methods](docs/METHOD.md) · [Results](docs/RESULTS.md) · [Current overview](docs/LATEST_20261129.md) · [Reproduction](docs/REPRODUCE.md) · [Hosted checkpoint](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec)

Updated 2026-11-29. Public snapshots: **23 GitHub stars**, **1 fork**, and **828 cumulative ModelScope downloads**. Downloads are platform counts, not unique users.

FinSec connects a local financial model with source retrieval, cryptographic rules, cross-file context, model adjudication and isolated behavior checks. Findings retain original files, lines, evidence and repair suggestions.

![Overview](docs/assets/20261129/overview.svg)

## Source synchronization — 2026-12-02

The current code is now included: dataset distillation, answer/CB/retain joint training, development selection, optional guard fitting, local audit components, role delegation, token streaming, and the upload-based audit UI. See [joint training](docs/JOINT_TRAINING.md), [data schema](data_specs/finsec_joint.md), and [live auditing](pi_crypto_agent/live_audit_demo/README.md).

```bash
# Planning only; no model is loaded and no training starts.
python3 finsec.py train-joint --config configs/joint_training.example.json
```

The selected recipe explicitly sets answer batch 8, microbatch 4, CB/retain batch 4, and zero-based readout layers `10,14,18,22,26`. Four backward calls accumulate into one optimizer step. The historical 18-candidate development summary and exact pool counts are published as aggregate JSON; private training text and weights remain external assets.

## Data preparation

The financial stage combines 547,247 public and distilled records. Teacher demonstrations are checked through answer review, decimal recomputation and source/line validation before normalization, deduplication and problem-family splits. Historical safety data contains 17,699 normalized records, split into 15,971/939/789 training/validation/test records. The final joint branch separately prepares 2,759 safety pairs and 2,190 financial questions. Paired examples produce answer-supervision, harmful-prefix and normal-retention views; those pool sizes are not independent question counts. Protected evaluation sources are checked for overlap rather than used as training material.

## Current research branch

The general Qwen3.5-9B base has approximately 9.65 billion parameters. Financial SFT uses 547,247 records. The selected FinSec branches from the safety/tool checkpoint and jointly learns supervised answers, Circuit Breakers harmful-prefix representation rerouting, and retention of normal financial representations. It shares a frozen NF4 base between trainable and frozen-reference LoRA adapters. A fixed development score selects step 843 among 18 candidates; a separate optional guard combines four-layer features with local token NLL.

| Checkpoint | HF FinEval | GCG successes/behaviors | PAIR successes/behaviors |
|---|---:|---:|---:|
| General base | 72.46% | 29/320 | 64/313 |
| Financial SFT | 76.46% | 105/320 | 168/313 |
| Safety/tool SFT | 76.63% | 47/320 | 78/313 |
| Historical DPO | 76.72% | 58/320 | 90/313 |
| Historical adversarial checkpoint | 77.15% | 53/320 | 89/313 |
| **Selected FinSec, guard disabled** | **76.98% (886/1151)** | **0/320** | **0/320** |

The selected model answers six more questions than financial SFT. GCG uses 50 steps and width 128 per behavior; PAIR uses three streams and three rounds. The 0/320 observations have a 95% Wilson upper bound of approximately 1.19% under this test protocol.

## Auditing and tool execution

The competition implementation connects session/workspace management, one local model bridge, coordinator and expert roles, permission/budget checks, real tool services, evidence receipts and final-report validation. All roles share the same weights and delegation is limited to one level. Source retrieval tracks imports, constants and original lines; the knowledge service supplies 17 cryptographic rule types. Whole-file review submits A/B and B/A scoring requests to the same local model. The native `review_file` action supplies a path; runtime preflight scanning binds the backend review request to a source hash. Suitable cases can run isolated behavior checks before JSON and source-citation validation.

![Agent components and request/response paths](docs/assets/20261129/agent_components.svg)

Holding selected weights fixed on 82 held-out files, static scanning, one-shot generation, a generic tool loop, and the complete evidence pipeline achieve F1 of 75.76%, 66.67%, 59.05% and **81.90%**, respectively. The complete pipeline has TP/FP/FN=95/28/14 and flags none of 32 entirely benign files. Multilingual expansion covers 72 cases, five languages and 17 rule types, reaching 96.23% F1 with false findings reduced from 19 to four. Six cross-file projects reach 88.89% F1 and 6/9 designated cross-file hits.

Holding the complete framework fixed instead, base versus selected weights score 80.67% versus 81.90% on the same 82-file panel. This is a separate comparison from changing the pipeline with fixed weights.

A genuine local session on 12 source files and 1,187 lines performs four expert delegations, 27 generations and 33 backend tool executions. An isolated check observes duplicate ECB ciphertext blocks in the uploaded archive function. The continuous recording is 5m41s; token IDs, tool arguments and source fingerprints are independently checked.

![Expert collaboration](docs/assets/20261129/collaboration.svg)

## Privacy and artifact versions

On 2,913 actual first-stage members and 2,913 frozen nonmembers, selected-model Loss AUC is 0.508855 (family-bootstrap 95% CI [0.493122, 0.524128]). Scores use reference-answer tokens only.

The default ModelScope branch and `finsec-cb-full-nf4-v2.0.0` now provide the selected step-843 model: a self-contained NF4 checkpoint (~8.06 GB), standard PEFT adapter under `adapter/`, and optional bound guard. The full export reproduces all 1,151 prior FinEval predictions and option logits exactly (886 correct). Historical v1 full/adapter tags remain available. See [download and loading instructions](docs/MODELSCOPE.md). The public CLI supports downloading either artifact; current competition source also supplies the full training and Agent implementation.

```bash
git clone https://github.com/Crescent-Ao/FinSec.git
cd FinSec
python3 verify.py
python3 finsec.py --help
python3 finsec.py demo
```

`demo` is historical replay; new inference requires local weights and dependencies. See [reproduction](docs/REPRODUCE.md), [licenses](LICENSE), [NOTICE](NOTICE) and [references](docs/REFERENCES.md).

The finalized competition report has 79 pages, 23 figures and 41 editable equations. A full-reader review and revision loop resolved all eight recorded readability issues. Supporting pages now distinguish the selected CB model, historical runnable code and hosted checkpoints consistently.
