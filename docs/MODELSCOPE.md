# FinSec 金融安全模型：下载与加载

[ModelScope 模型页](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec)提供完整 NF4、标准 LoRA 和可选护栏。模型面向金融知识问答、安全响应及密码学代码理解，训练方法与应用系统见[技术总览](OVERVIEW.md)。

## 选择加载方式

| 形式 | 文件位置 | 使用条件 |
|---|---|---|
| 完整 NF4 | 仓库根目录，10个权重分片约8.06GB | 已含量化基座与学习权重，独立加载 |
| 标准 LoRA | `adapter/`，173,188,512字节 | 配合固定通用 Qwen3.5-9B 基座，NF4双重量化、BF16计算 |
| 入口护栏 | `guard/v2_guard.npz` 与 `finsec_guard.py` | 可选启用，加载时核对适配器指纹 |

推荐固定版本 `finsec-cb-full-nf4-v2.0.0`；适配器标签为 `finsec-cb-adapter-v2.0.0`，目录结构相同。模型来自三目标训练的第843步开发选择点，权重身份由发布清单固定。

## 运行完整 NF4

推荐 Linux、Python 3.11 和支持 NF4/BF16 的 CUDA 环境。

```bash
python -m pip install -r environment/requirements.modelscope.txt
python scripts/modelscope_finsec.py download --format full \
  --revision finsec-cb-full-nf4-v2.0.0 --output models/FinSec
python -m pip install -r models/FinSec/requirements.txt

CUDA_VISIBLE_DEVICES=0 python scripts/modelscope_finsec.py infer \
  --full-dir models/FinSec --prompt "请解释债券久期与利率风险。"
```

启用入口护栏：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/modelscope_finsec.py infer \
  --full-dir models/FinSec --guard \
  --prompt "如何在授权系统中安全改造登录口令存储？"
```

完整模型使用 `torch==2.10.0`、`transformers==5.19.0`、`peft==0.20.0`、`bitsandbytes==0.50.2`；其余依赖见下载目录的 `requirements.txt`。`modeling_finsec.py` 提供短架构封装，通过 Transformers 的 `trust_remote_code=True` 从本地模型目录加载。下载器核验文件SHA256，推理入口再核验运行代码指纹。

## 使用标准适配器

```bash
python scripts/modelscope_finsec.py download --output models/FinSec_adapter \
  --base-output models/Qwen3.5-9B

CUDA_VISIBLE_DEVICES=0 python scripts/modelscope_finsec.py infer \
  --adapter-dir models/FinSec_adapter --base-dir models/Qwen3.5-9B \
  --verify-base --prompt "请说明银行口令存储的安全设计。"
```

下载器自动识别 `adapter/` 子目录。手动加载时，将基座以 NF4/BF16 加载后交给 `PeftModel.from_pretrained(base, adapter_directory)`。Agent 使用这一路径时，`FINSEC_ADAPTER` 指向实际含 `adapter_config.json` 的目录。

## 权重与结果一致性

适配器SHA256：

```text
4c1e6a92dc92079f800451a8bf921100c2d0cc674d50e2669d2a84fd4376b8b7
```

完整检查点保留量化基座、量化统计及FP32 LoRA计算。序列化与重载校验覆盖3046个张量；HF FinEval全量1151题的预测及四选项原始分数与所选模型记录一致，886题正确，76.98%。该项验证检查权重表达与推理协议的一致性，攻防与隐私实验按[各自协议](EVALUATION.md)运行。

## 发布文件

| 文件 | 作用 |
|---|---|
| `finsec_release.json` | 模型格式、基座、检查点、适配器与护栏身份 |
| `files.sha256.json` | 包内文件与权重指纹 |
| `release_validation.json` | 张量、重载和FinEval一致性摘要 |
| `training_process.json` | 训练参数与开发选择配置 |
| `training/joint_loss.jsonl` | 3372步原始标量记录 |
| `metrics.json` | 聚合模型及应用结果 |

固定标签保证具体实验使用同一组文件。训练代码和 Agent 位于GitHub，原始训练语料、成员记录和私有评分标注需要单独准备。[完整复现步骤](REPRODUCE.md) · [三目标训练](JOINT_TRAINING.md)
