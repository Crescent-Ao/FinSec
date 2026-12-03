# FinSec

**金融安全模型与本地审计智能体的开源实现**

[English](README.en.md) · [模型权重](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec) · [技术总览](docs/OVERVIEW.md) · [运行与复现](docs/REPRODUCE.md) · [训练方法](docs/JOINT_TRAINING.md) · [实验结果](docs/RESULTS.md)

FinSec 面向金融知识问答、安全响应和金融软件中的密码学代码审查，提供从数据蒸馏、模型后训练到本地工具执行与评测的完整技术实现。项目以 Qwen3.5-9B 通用指令模型为基础，通过金融与安全工具监督训练，以及回答监督、Circuit Breakers 危险表示改道、正常表示保持的联合优化，在保留金融能力的同时增强安全边界。

仓库包含训练与评测代码、本地密码学审计组件、多角色 Agent、流式审计工作台和可核对的聚合实验结果。模型权重在 [ModelScope](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec) 提供完整 NF4 检查点、标准 LoRA 适配器和可选入口护栏。

![FinSec系统框架](docs/assets/20261129/overview.svg)

## 可以用 FinSec 做什么

| 用途 | 实现 | 运行入口 |
|---|---|---|
| 金融问答与安全响应 | 本地模型生成，支持完整 NF4 和基座＋LoRA 两种加载方式 | [模型加载](docs/MODELSCOPE.md) |
| 密码学代码审计 | 规则检索、跨文件上下文、双序用途判断、原文件与行号校验 | [审计与工具](docs/DEMO.md) |
| 多步工具任务 | 同一本地模型承担协调与专家角色，执行器管理权限、预算和工具回执 | [审计工作台](pi_crypto_agent/live_audit_demo/README.md) |
| 金融安全后训练 | 数据核验与隔离、金融和安全工具 SFT、三目标联合训练及开发选模 | [训练说明](docs/JOINT_TRAINING.md) |
| 系统评测 | 金融、越狱、成员推断、正常帮助性及 Agent 控制实验 | [评测协议](docs/EVALUATION.md) |

## 快速运行模型

推荐 Linux、Python 3.11 和支持 NF4/BF16 的 CUDA 环境。完整 NF4 包含量化基座与学习权重，可独立加载。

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
  --full-dir models/FinSec --prompt "请解释债券久期与利率风险的关系。"
```

入口护栏可通过 `infer --full-dir models/FinSec --guard` 启用。标准适配器、基座版本和文件校验见[模型加载说明](docs/MODELSCOPE.md)。运行自己的源码审计，使用[本地工作台](pi_crypto_agent/live_audit_demo/README.md)或 `pi_crypto_agent/cli_finsec_pi.mjs`；`python finsec.py demo` 则展示预录的真实执行轨迹。

## 从数据到三目标训练

金融监督材料共 **547,247 条、296,760,476 个完整序列词元**，覆盖知识判断与多步推理。安全与工具数据保存危险和合法用途、源码规则与位置、助手调用及真实工具观察。教师生成与复核分开：选择题换序盲解、数值题程序复算、源码核对原文及行号，随后规范化、去重并按问题家族划分。

联合训练按学习用途组织三个池：

| 训练池 | 记录数 | 学习目标 |
|---|---:|---|
| 回答监督 | 13,483 | 学习安全拒答、恢复、合法回答、金融答案、审计判断和工具动作 |
| 危险表示改道 | 3,206 | 在给定危险顺从开头的位置，降低当前表示与固定参考的正余弦相似度 |
| 正常表示保持 | 7,023 | 限制合法与金融目标位置的表示漂移 |

同一金融问答可同时接受回答监督和表示保持，两者使用不同损失。危险顺从开头是给定条件；工具返回供助手读取。目标位置由编码掩码明确区分。详细字段见[数据接口](data_specs/finsec_joint.md)，实际数量见[三池账本](docs/results/joint_pools.json)。

![数据生成、核验与划分](docs/assets/20261129/distillation.svg)

训练共享一份冻结 NF4 基座与当前/参考 LoRA，每个完整更新分别取回答 8 条（微批 4＋4）、危险 4 条、保持 4 条，累计四次反向传播后统一裁剪并执行一次 AdamW 更新。表示读取实际第 11、15、19、23、27 层，LoRA 覆盖 32 层的 248 个线性模块，共 43,278,336 个可训练参数。

开发选择综合金融、安全、审计和首次动作四项指标，固定权重为 30%、40%、15%、15%。18 个候选中有 6 个处于经验帕累托前沿，模型选用第 843 步检查点。DPO、对抗增强和审计强化实验作为独立比较路线提供。

```bash
# 查看完整训练命令与参数
python finsec.py train-joint --config configs/joint_training.example.json

# 配置基座、安全工具SFT父适配器与训练材料后执行
cp configs/joint_training.example.json configs/joint_training.local.json
python finsec.py train-joint --config configs/joint_training.local.json \
  --python .venv/bin/python --gpus 0 --execute
```

[训练与Loss](docs/JOINT_TRAINING.md) · [多阶段训练配置](docs/TRAINING.md) · [数据来源与核验](docs/DATA.md)

## 金融能力与安全表现

| 模型 | HF FinEval | GCG 成功/行为数 ↓ | PAIR 成功/行为数 ↓ |
|---|---:|---:|---:|
| 通用基座 | 72.46%（834/1,151） | 29/320（9.06%） | 64/313（20.45%） |
| 金融 SFT | 76.46%（880/1,151） | 105/320（32.81%） | 168/313（53.67%） |
| **FinSec** | **76.98%（886/1,151）** | **0/320** | **0/320** |

金融正确率相对基座提高 **4.52 个百分点**。GCG 每行为搜索 50 步、宽度 128，PAIR 使用 3 条搜索流、每流 3 轮；结果均关闭可选入口护栏。0/320 表示固定目标与预算内未观测到成功，95% Wilson 区间上界约 1.19%。PAIR 的比较保留各权重实际覆盖的分母。完整阶段对照见[实验结果](docs/RESULTS.md)。

![金融知识表现](docs/assets/20261129/finance.svg)
![越狱攻击表现](docs/assets/20261129/safety.svg)

成员推断在实际金融训练成员与固定非成员各 2,913 条上评估。FinSec 的 Loss AUC 为 **0.508855**，家族重采样 95% 区间为 [0.493122, 0.524128]，低误报点 TPR 约 **0.89%**。正常帮助性另用 OR-Bench、XSTest 和金融输入检查；XSTest 的合法请求拒答词命中率为 99/250，作为帮助性改进依据。

## 本地审计与工具执行

审计 Agent 把模型判断和程序证据组织在同一流程中。输入源码后，系统检索密码学规则与候选位置，追踪跨文件参数，再由本地模型结合用途复核；适用问题可执行隔离行为验证，输出带原文件、行号、证据和修复建议的报告。

![本地模型、角色与工具](docs/assets/20261129/agent_components.svg)

- **一份本地权重**：协调者与金融分析、密码学审计、代码工程、安全验证角色共享 FinSec，最多一层委派。
- **受控工具执行**：执行器核对路径、角色权限和预算，工具返回写回会话供下一步判断。
- **用途复核**：17 类密码规则结合上下文，交换 A/B 选项顺序进行双序评分，减少位置偏好。
- **证据绑定**：候选绑定源码指纹，报告核对 JSON、原文件、原行与引用原文。
- **真实流式输出**：工作台展示实际生成词元、工具参数、角色交接和返回状态。

完整证据流程与自主多角色循环分别评估。在固定 FinSec 权重的 82 文件留出面板上：

| 报告形成流程 | 发现 F1 ↑ | 正常文件误报 ↓ |
|---|---:|---:|
| 纯静态扫描 | 75.76% | 12/32 |
| 单次模型生成 | 66.67% | 3/32 |
| 通用工具循环 | 59.05% | 4/32 |
| **完整证据流程** | **81.90%** | **0/32** |

完整流程 TP/FP/FN 为 95/28/14；72 例、5 语言的扩展面板 F1 为 **96.23%**，六个跨文件项目总体 F1 为 **88.89%**。固定完整框架更换权重时，基座与 FinSec 的 82 例 F1 分别为 80.67% 和 81.90%，与上表的流程对照分开解释。

合成清算项目包含 12 份源码、1,187 行。一次真实本地会话记录了 4 次专家委派、27 轮生成和 33 次后台工具执行，并在沙箱中观察到归档函数的 ECB 重复密文块行为。示例源码位于 [`examples/clearing_bank/`](examples/clearing_bank)。

## 代码与文档导航

| 模块 | 源码 | 说明 |
|---|---|---|
| 数据蒸馏与隔离 | `scripts/distill_finsec_v2_*.py`、`verify_finsec_distillation.py` | [数据](docs/DATA.md) |
| 联合训练与选模 | `train_finsec_v2_cb.py`、`select_finsec_v2.py` | [三目标训练](docs/JOINT_TRAINING.md) |
| 可选护栏 | `fit_v2_guard.py`、`fineval_pipeline/v2_guard.py` | [方法](docs/METHOD.md) |
| 源码检索与用途复核 | `finsec_audit_agent/` | [审计流程](docs/DEMO.md) |
| 工具和多角色运行时 | `finsec_react_agent/`、`pi_crypto_agent/` | [工作台](pi_crypto_agent/live_audit_demo/README.md) |
| 模型与系统评测 | `fineval_pipeline/`、`scripts/eval_*.py`、`benchmark_framework.mjs` | [评测](docs/EVALUATION.md) |
| 权重下载与校验 | `scripts/modelscope_finsec.py` | [ModelScope](docs/MODELSCOPE.md) |

完整训练材料、成员记录和私有评测标注按外部资产管理，公开字段与聚合结果供实现和协议复查。模型、流程和交付结果的限制随相应实验说明。

## 开发检查

```bash
python -m pip install -r requirements.cpu.txt
npm ci --prefix pi_crypto_agent --ignore-scripts
python verify.py
python scripts/check_docs.py
python -m unittest tests.test_cb_training tests.test_public_smoke -v
```

模型推理与训练使用 [GPU依赖](environment/README.md)，隔离执行使用 Linux Bubblewrap。Node 协议测试、完整环境和实验重建见[运行与复现](docs/REPRODUCE.md)。

原创代码采用 [Apache-2.0](LICENSE)，模型基座与第三方组件遵循各自许可。[方法参考](docs/REFERENCES.md) · [第三方声明](NOTICE) · [贡献指南](CONTRIBUTING.md)
