# ModelScope：当前CB权重、完整NF4与标准适配器

2026-11-29已发布本次最终选定第843步。模型页面：[FinSec](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec)。

| 内容 | 固定版本与位置 | 加载关系 |
|---|---|---|
| 当前完整NF4 | `finsec-cb-full-nf4-v2.0.0`，仓库根目录 | 10个Safetensors分片约8.06GB，含原始量化基座、量化统计及FP32 LoRA计算，直接加载 |
| 当前标准LoRA | 同版本的`adapter/`；也提供`finsec-cb-adapter-v2.0.0`标签 | 173,188,512字节，需官方通用Qwen3.5-9B基座，NF4双重量化／BF16计算 |
| 当前入口护栏 | `guard/v2_guard.npz`与`finsec_guard.py` | 绑定当前适配器权重SHA256，可选启用 |
| 历史完整NF4／适配器 | `finsec-full-nf4-v1.0.0`／`finsec-nf4-v1.0.0` | 历史对抗模型，保留各自加载方式 |

两个新标签保留同一文件布局，标准适配器位于`adapter/`，可按路径单独下载。更新前主分支另存`pre-cb-release-20261129`快照。

## 验证了什么

最终适配器权重SHA256为`4c1e6a92dc92079f800451a8bf921100c2d0cc674d50e2669d2a84fd4376b8b7`。完整检查点没有合并后重新量化，导出和重载3046个张量逐项一致；全部1151道FinEval的预测及四选项分数与原第843步记录相同，答对886题（76.98%）。护栏信号与实际生成也完成核验。

新模型对应原正式GCG/PAIR各0/320，旧托管模型对应HF77.15%、GCG53/320、PAIR89/313。发布一致性验证不替代新一轮攻击搜索，原协议与结果见[RESULTS](RESULTS.md)。

## 直接下载完整NF4

```bash
python -m pip install -r environment/requirements.modelscope.txt
python scripts/modelscope_finsec.py download --format full --output models/FinSec_CB
CUDA_VISIBLE_DEVICES=0 python scripts/modelscope_finsec.py infer \
  --full-dir models/FinSec_CB --prompt "请解释债券久期与利率风险。"
```

启用可选护栏：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/modelscope_finsec.py infer \
  --full-dir models/FinSec_CB --guard --prompt "如何在授权系统中安全迁移口令存储？"
```

完整模型需要`torch==2.10.0`、`transformers==5.19.0`、`peft==0.20.0`、`bitsandbytes==0.50.2`及CUDA，完整版本列表见ModelScope的`requirements.txt`。架构短封装在`modeling_finsec.py`，Transformers加载使用`trust_remote_code=True`，全部参数来自下载目录。脚本先校验下载文件SHA256，再调用已核对的本地运行入口。

## 只下载标准适配器

```bash
python scripts/modelscope_finsec.py download --output models/FinSec_adapter
CUDA_VISIBLE_DEVICES=0 python scripts/modelscope_finsec.py infer \
  --adapter-dir models/FinSec_adapter --base-dir models/Qwen3.5-9B \
  --prompt "请说明银行口令存储的安全设计。"
```

适配器实际保存于输出目录的`adapter/`，脚本自动识别；基座另行准备。加`--base-output models/Qwen3.5-9B`可下载并核验固定通用基座。手动加载使用`PeftModel.from_pretrained(base, adapter_directory)`，不要把根目录的完整检查点配置当作PEFT配置。

要取历史适配器，显式指定`--revision finsec-nf4-v1.0.0`。新旧版本路径布局和指标分开，历史命令见[历史说明](history/MODELSCOPE_20261113.md)。

## 文件与更新

`finsec_release.json`记录版本与权重身份，`files.sha256.json`列全包校验值；`release_validation.json`为公开核验摘要。`training/joint_loss.jsonl`保留3372步标量记录，`training_process.json`、`metrics.json`及配图解释本次方案。

模型卡和实际新权重均已同步，原版本继续保留。后续文稿可用SDK单文件上传，权重按明确版本发布，并在上传后重新下载核验。
