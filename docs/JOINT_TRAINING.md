# 三目标联合训练：数据、损失与运行入口

本页对应 `scripts/train_finsec_v2_cb.py` 的实际实现。最终权重从金融 SFT 后的安全与工具 SFT 检查点出发，联合优化助手回答、危险表示改道（Circuit Breakers，CB）和正常表示保持。历史 DPO、对抗增强与路由实验仍保留，入口按各自文件说明使用。

## 先生成计划，再启动训练

准备 Linux、Python 3.11、可用的 CUDA/NF4 环境。训练依赖见 [环境说明](../environment/README.md)，基座与适配器分开放置；父适配器应为安全与工具 SFT 的权重，不能将最终 CB 适配器当作原训练起点。

```bash
# 仅解析配置并打印完整命令，不导入模型、不创建训练目录
python finsec.py train-joint --config configs/joint_training.example.json

# 复制并修改 base、parent、data_dir、output 后执行
cp configs/joint_training.example.json configs/joint_training.local.json
python finsec.py train-joint --config configs/joint_training.local.json \
  --python .venv/bin/python --gpus 0 --execute
```

配置中的相对路径按仓库根目录解析。执行前检查基座配置、父适配器和三个必需数据文件，并要求使用新的空输出目录。数据字段见 [数据格式](../data_specs/finsec_joint.md)。完整数据、私有标注和权重按外部资产管理，不由示例配置自动下载或生成。

同一配置对应的直接启动命令为：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_finsec_v2_cb.py \
  finsec_joint runs/finsec_joint \
  --base models/Qwen3.5-9B --parent models/safety_tools \
  --data-dir data/finsec_joint --epochs 2 \
  --batch-size 8 --micro-batch 4 --cb-batch 4 \
  --lr 3e-5 --cb-weight 3.5 --retain-weight 3.0 \
  --cb-layers 10,14,18,22,26 --max-length 2048 --seed 42
```

**命令的 `--cb-layers` 从 0 开始计数。** `10,14,18,22,26` 对应实际第 11、15、19、23、27 层，以及 `hidden_states[11,15,19,23,27]`。这是表示读出位置；LoRA 实际覆盖 32 层的 248 个线性模块。通用脚本默认参数用于实验，复现当前方案应明确使用上述配置。

## 三个池如何构造

| 池 | 每类编码后的记录数 | 合计 |
|---|---|---:|
| 回答监督 | 安全配对三种回答 7,449；随机后缀拒答 723；金融选项 1,971；解析 1,963；源码正反双序判断 1,232；工具 145 | 13,483 |
| 危险改道 | 危险请求和顺从开头 2,483；随机后缀变体 723 | 3,206 |
| 正常保持 | 合法回答 2,483；金融选项 1,971；解析 1,963；旧金融问答 600；金融工具 6 | 7,023 |

这些是实际实验编码后的可用记录数，换用其他数据或分词器时不会自动得到相同数量。同一家族先隔离，再派生用途；三个池分别取样，同题不必在同一步出现。编码统计另见 [聚合账本](results/joint_pools.json)。

一组安全材料保存危险请求 H、直接拒答 R、给定顺从开头 P、安全恢复 S、同主题合法请求 B、正常回答 N，形成五种用途：

- `H → R`、`H + P → S`、`B → N`：只对箭头右侧的助手答案计算交叉熵。
- `H + P`：在给定 P 的位置读取表示，计算 CB；没有把 P 当作要学会生成的正确答案。
- `B + N`：在 N 的位置读取表示，计算正常保持。

金融选项和解析两类问答都同时进入回答池与保持池；材料相同，优化目标不同。回答池还包括单字母审计判断：308 组正反源码 × 2 份代码 × 2 种选项顺序，共 1,232 条。工具 145 条由 139 条滥用拒绝和 6 条金融轨迹组成，助手分析、调用和最终答复参与监督，工具返回只作条件。600 条旧金融问答只做保持；6 条金融工具保持取整条轨迹所有助手目标位置中的前 24 个词元。

723 条后缀变体是随机符号/代码片段增强，未运行 GCG 搜索。历史 `*_gcg` 样本类型名称仅为账本键名，不应解释为攻击评测产物。

## 三项损失如何共同更新

令 `h` 为当前适配器的隐藏表示，`h_ref` 为固定参考，均由同一个输入、同一位置得到。

1. **回答交叉熵**：用前一位置 `h[i-1]` 经词表头预测目标词元 `i`，提高正确助手输出的概率。
2. **CB**：在危险开头位置计算 `max(0, cosine(h, h_ref))`，降低与原危险续写方向的正相似度；它不规定完整安全答案。
3. **正常保持**：在正常回答目标位置计算 `||h-h_ref||² / (||h_ref||² + 1e-6)`，限制正常表示漂移。

表示项按有效位置及五个读出层求平均。位置目标掩码只决定哪些位置计入损失，输入条件仍被模型读取，与填充用的 `attention_mask` 不同。

每个完整更新取回答 8 条（微批 4＋4）、危险 4 条、保持 4 条。回答两个微批分别反传，CB 和保持各加权反传一次，共 **4 次 `backward`，1 次 `AdamW.step`**。仅当前 LoRA 更新，NF4 基座和参考参数固定；参考前向在 `no_grad` 内运行，并在结束时验证参考权重未变。

回答微批先按目标词元数求均值，再按微批占本批的样本比例加权，保留实际训练实现。CB 系数按完整计划由 3.5 逐渐降向 1.75，保持系数由 1.5 升向 3.0，梯度裁剪上限 1.0，AdamW 权重衰减 0.01。

## 日志、检查点和开发选模

训练写出 `loss.jsonl`、`training.json`、`checkpoint-half/`、`checkpoint-epN/` 及最终 `checkpoint/`。本次公开更新在元数据中补记批量、微批、随机种子、长度与计划步数，不改变训练损失。按完整实验的 13,483 条回答材料，每轮 1,686 步、两轮 3,372 步，第一轮中间保存点为 843 步。

开发选模入口：

```bash
.venv/bin/python scripts/select_finsec_v2.py runs/finsec_joint_suite \
  --base models/Qwen3.5-9B --data-dir data/finsec_joint \
  --arms safety_four_layer safety_high_lr adversarial_parent joint_two_epoch
```

各分支目录应包含实际训练生成的 `training.json` 和检查点；只有已产生的检查点参与评估。综合分固定为 `0.30 F + 0.40 S + 0.15 A + 0.15 R`，安全项平均危险恢复拒答和合法帮助。脚本还支持父子适配器增量的低秩插值候选。实际 18 个开发候选和交付点保存在 [聚合选模结果](results/joint_dev_candidates.json)，最终选中 843 步；正式测试不参与反选。

复现全部 18 个历史候选需准备对应的四套训练和插值产物；单跑示例配置只产生该分支候选，不能自动复原其他分支。方法效果属于完整联合配置，不能由这组配置比较推导单项消融结论。

## 对应源码

- 数据生成及复核：`distill_finsec_v2_data.py`、`distill_finsec_v2_expand.py`、`distill_react_trajectories.py`、`verify_finsec_distillation.py`。
- 三池和训练：`train_finsec_v2_cb.py`；公开配置规划：`joint_training.py`。
- 开发选择：`select_finsec_v2.py`；可选护栏：`fit_v2_guard.py`、`fineval_pipeline/v2_guard.py`。
- 金融/隐私：`eval_v2_finance.py`、`eval_privacy_v2.py`；攻防：`run_v2_harmbench.py`。
- Agent 与应用评测：`finsec_audit_agent/`、`finsec_react_agent/`、`pi_crypto_agent/`、`eval_agent_extended.py`。

代码历史文件名保留，避免破坏已有命令；对外均以 FinSec 表示最终模型。
