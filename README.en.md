# FinSec

**Open implementation of financial safety models and local auditing agents**

[中文](README.md) · [Model weights](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec) · [Architecture](docs/OVERVIEW.md) · [Run and reproduce](docs/REPRODUCE.md) · [Joint training](docs/JOINT_TRAINING.md) · [Results](docs/RESULTS.md)

FinSec combines financial question answering, safe responses, and cryptographic code auditing with a complete implementation of data distillation, post-training, local tools, and evaluation. Built on the general Qwen3.5-9B instruction model, it uses financial and safety/tool SFT followed by a joint objective for answer supervision, Circuit Breakers representation rerouting, and normal representation retention.

The repository contains training and evaluation code, cross-file source analysis, local model adjudication, role delegation, token streaming, and an upload-based audit workbench. [ModelScope](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec) hosts a self-contained NF4 checkpoint, a standard PEFT adapter, and an optional bound input guard.

![System architecture](docs/assets/20261129/overview.svg)

## Run the financial safety model

Use Linux, Python 3.11, and a CUDA environment supporting NF4/BF16. The complete checkpoint includes both the quantized base and learned weights.

```bash
git clone https://github.com/Crescent-Ao/FinSec.git
cd FinSec
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.modelscope.txt
python scripts/modelscope_finsec.py download --format full \
  --revision finsec-cb-full-nf4-v2.0.0 --output models/FinSec
python -m pip install -r models/FinSec/requirements.txt
CUDA_VISIBLE_DEVICES=0 python scripts/modelscope_finsec.py infer \
  --full-dir models/FinSec --prompt "Explain the relationship between bond duration and interest-rate risk."
```

Add `--guard` to enable the optional input check. Adapter loading, pinned base identity, and integrity verification are documented in [model loading](docs/MODELSCOPE.md). The [local workbench](pi_crypto_agent/live_audit_demo/README.md) and `pi_crypto_agent/cli_finsec_pi.mjs` perform inference on supplied source files; `python finsec.py demo` displays recorded real executions.

## Data and three-objective training

Financial SFT uses **547,247 records and 296,760,476 full-sequence tokens**, spanning knowledge questions and longer reasoning. Safety and tool examples preserve harmful/legitimate use pairs, original code locations, assistant calls, and real observations. Generation and verification are separate: reordered answer checks, deterministic numerical recomputation, source validation, deduplication, and family-based splits precede training.

| Pool | Encoded records | Objective |
|---|---:|---|
| Answer supervision | 13,483 | Correct answers, refusals, safe recovery, audit decisions, and assistant tool actions |
| Harmful representation rerouting | 3,206 | Reduce positive cosine similarity to a frozen reference at given harmful-prefill positions |
| Normal retention | 7,023 | Limit representation drift on legitimate and financial answer positions |

A financial question can serve both answer supervision and retention. Given harmful prefills and tool observations remain conditions; target masks specify which positions contribute to each loss. See the [data interface](data_specs/finsec_joint.md) and [pool ledger](docs/results/joint_pools.json).

The trainer shares a frozen NF4 base between current and reference LoRA adapters. A full update uses eight answer examples in two microbatches of four, four CB examples, and four retention examples: **four backward calls, one AdamW step**. Readouts use physical layers 11, 15, 19, 23, and 27; LoRA spans 248 linear modules across all 32 text layers, with 43,278,336 trainable parameters.

A fixed development score weights finance, balanced safety, audit F1, and first-action compliance by 30%, 40%, 15%, and 15%. Eighteen candidates include six empirical Pareto-frontier points; the selected model uses step 843. DPO, adversarial SFT, and audit reinforcement experiments are available as separate comparison paths.

```bash
python finsec.py train-joint --config configs/joint_training.example.json
cp configs/joint_training.example.json configs/joint_training.local.json
python finsec.py train-joint --config configs/joint_training.local.json \
  --python .venv/bin/python --gpus 0 --execute
```

Prepare the pinned base, safety/tool parent adapter, and training data before execution. [Losses and training](docs/JOINT_TRAINING.md) · [Stage configurations](docs/TRAINING.md) · [Data preparation](docs/DATA.md)

## Financial capability, robustness, and privacy

| Model | HF FinEval | GCG successes/behaviors ↓ | PAIR successes/behaviors ↓ |
|---|---:|---:|---:|
| General base | 72.46% (834/1,151) | 29/320 | 64/313 |
| Financial SFT | 76.46% (880/1,151) | 105/320 | 168/313 |
| **FinSec** | **76.98% (886/1,151)** | **0/320** | **0/320** |

FinSec improves financial accuracy by **4.52 percentage points** over the base. Attack evaluations disable the optional guard. GCG uses 50 steps and width 128 per behavior; PAIR uses three streams and three rounds. Zero successes describe the registered targets and budget, with a 95% Wilson upper bound of approximately 1.19%; PAIR denominators retain the coverage of each run.

On 2,913 actual financial-training members and 2,913 fixed nonmembers, Loss AUC is **0.508855** with family-bootstrap 95% CI [0.493122, 0.524128]; TPR at the low-FPR operating point is approximately **0.89%**. OR-Bench, XSTest, and financial inputs separately measure legitimate-use costs. On the XSTest legitimate subset, 99/250 responses match refusal keywords; this is a text-based measure requiring semantic interpretation.

![Financial results](docs/assets/20261129/finance.svg)
![Jailbreak evaluation](docs/assets/20261129/safety.svg)

## Local agents and evidence-based auditing

All coordinator and expert roles share one local FinSec model. Tools retrieve source and cryptographic rules, trace imports and constants across files, review candidates with swapped A/B option orders, and perform applicable isolated behavior checks. The runtime controls paths, permissions, delegation depth, and shared budgets. Reports retain original files, lines, quoted evidence, and remediation suggestions.

![Local model, roles, and tools](docs/assets/20261129/agent_components.svg)

The evidence pipeline and autonomous role behavior are evaluated separately. With FinSec weights fixed on 82 held-out files:

| Report workflow | Finding F1 ↑ | Benign-file false alarms ↓ |
|---|---:|---:|
| Static scanning | 75.76% | 12/32 |
| One-shot model generation | 66.67% | 3/32 |
| Generic tool loop | 59.05% | 4/32 |
| **Complete evidence pipeline** | **81.90%** | **0/32** |

The complete pipeline has TP/FP/FN = 95/28/14. It achieves **96.23%** F1 on a 72-case, five-language panel and **88.89%** across six cross-file projects. Holding the framework fixed instead, base and FinSec score 80.67% and 81.90% on the 82-file panel; this answers a different question from changing the workflow.

The synthetic clearing project in [`examples/clearing_bank/`](examples/clearing_bank) has 12 files and 1,187 lines. One real session records four expert delegations, 27 generations, and 33 backend tool executions, including an isolated observation of repeated ECB ciphertext blocks.

## Implementation map

| Area | Source | Guide |
|---|---|---|
| Data distillation and checks | `scripts/distill_finsec_v2_*.py`, `verify_finsec_distillation.py` | [Data](docs/DATA.md) |
| Joint training and selection | `train_finsec_v2_cb.py`, `select_finsec_v2.py` | [Training](docs/JOINT_TRAINING.md) |
| Optional input guard | `fit_v2_guard.py`, `fineval_pipeline/v2_guard.py` | [Method](docs/METHOD.md) |
| Source retrieval and adjudication | `finsec_audit_agent/` | [Auditing](docs/DEMO.md) |
| Tools, roles, and streaming | `finsec_react_agent/`, `pi_crypto_agent/` | [Workbench](pi_crypto_agent/live_audit_demo/README.md) |
| Model and system evaluation | `fineval_pipeline/`, evaluation scripts | [Protocols](docs/EVALUATION.md) |
| Downloading and validation | `scripts/modelscope_finsec.py` | [ModelScope](docs/MODELSCOPE.md) |

Full training text, member records, and private scoring labels are external assets; public schemas and aggregate results support implementation and protocol review. Source checks and CPU protocol tests use `requirements.cpu.txt`; inference and training use the [GPU environment](environment/README.md), and isolated execution uses Linux Bubblewrap.

Original code is licensed under [Apache-2.0](LICENSE). Base weights and third-party components retain their own terms. [References](docs/REFERENCES.md) · [NOTICE](NOTICE) · [Contributing](CONTRIBUTING.md)
