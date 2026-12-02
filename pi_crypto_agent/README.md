# 金融密码学代码审计 Pi-Agent

## 当前 FinSec-MAS 入口

从仓库根目录运行。单文件审计使用原始源码生成候选，按规则和例外条件调用同一个本地模型，以正反两种选项顺序复核，最后从原文件取行号和证据。JSON 同时返回候选、裁决和已确认的 findings。Python 裁决使用去除词法注释的代码视图，字符串与原始报告证据均保留。通用金融任务由 Pi 主控调度工具。

```bash
node pi_crypto_agent/cli_finsec_pi.mjs \
  --adapter outputs/security_hardening_20261109_v1/phase3_corrected_ingestion/adapter \
  --audit-file payment.py
```

### 连续对话和修复复查

从仓库根目录启动，可将 `--workspace` 指向要审计的本地项目。当前 Python worker 在整个会话中复用所选的本地权重。金融问答通过 Pi 的 ReAct 循环调用计算器、风险指标工具和本地知识库。对话保留最近六轮完整问答，文字总量上限 8,500 个字符，退出后清空。

```bash
node pi_crypto_agent/cli_finsec_pi.mjs --chat \
  --adapter outputs/security_hardening_20261109_v1/phase3_corrected_ingestion/adapter \
  --workspace .
```

可以先问“本金 10000 元，单利年利率 2%，一年利息是多少？”，再追问“本金、利率不变，改成三年呢？”。明确的计算请求会返回实际工具输入和结果。输入 `/lookup FIN_AML_KYC` 可查看本地手册条目。

| 会话操作 | 用途 |
|---|---|
| `/audit src` 或 `/audit src/payment.py` | 对指定目标建立审计快照，列出成功数、失败文件和发现编号。 |
| `/findings F1` | 查看原始路径、行号、证据和修复建议。也可以直接问“为什么 F1 有问题？” |
| `/findings 15` | 从偏移量 15 继续查看目录，每页至多 15 项。 |
| `/refs digest_report` | 在已审计文件中找同名标识符，返回相对路径、行号和片段。文件与快照不一致时提示重新审计。 |
| `/recheck` | 对当前目标重读源码，相同 SHA-256 的文件复用裁决。比较规则与证据文本，列出新增、仍检出、未再检出和无法对照的文件。 |
| `/reset`、`/exit` | 清空对话和快照，或结束进程。 |

审计支持 Python、Java、JavaScript、TypeScript、Go、C、C++、C# 的既有扩展名。目录模式逐文件分析，单个文件上限 64 KiB。扫描跳过符号链接以及 .git、node_modules、__pycache__ 和 .venv 系列目录。差异基于可读文件的审计结果；证据行的文本改变会影响匹配。切换审计快照会清除先前对话，避免把旧编号引用到新报告。

运行 `evaluate_finsec_pi.mjs --audit-only --adapter <适配器> --out-dir <新结果目录>` 可单独评估文件审计。报告中的 `audit_workflow` 标识协议，`model_forwards` 统计结构化裁决实际使用的选项评分次数。安全结论的准确性按规则和行号或基准规定的文件标签计分。通用主控的自由选工具能力需要单列评测。


使用真正的 `@mariozechner/pi-agent-core@0.73.1` 驱动工具循环，通过本地 Python 标准输入/输出桥调用本项目的 NF4 模型。固定旧命名空间版本是为了兼容当前 Node 22.16；上游现已迁移到 `earendil-works/pi`，当前新版本要求更新的 Node。依赖由 package-lock.json 固定。本实现没有调用 Pi 的外部模型提供商，也不会读取 DeepSeek Key。

## 核心判断与工具

`agent.mjs` 中的 Pi `Agent` 负责状态、工具参数校验、执行和返回结果。`native_worker.py` 复用 `fineval_pipeline.core.Backend`，加载原始 Qwen3.5-9B、NF4 双重量化、BF16 计算以及未合并 LoRA；各阶段只切换 adapter。没有把模型导出成 BF16 后混入 NF4 对比。

模型用 JSON 表达工具请求，例如 `{"tool":"search_code","arguments":{"query":"AES.new"}}`。桥将其转换为 Pi 的 toolCall，Pi 实际执行对应工具，再将结果返回同一个本地模型。它不是模型原生 function-call 模板的评测；这是统一的 JSON 工具协议。

| 工具 | 数据来源 | 用途 |
|---|---|---|
| read_source | 当前案例源码 | 返回带行号源码 |
| search_code | 当前案例源码 | 字面字符串检索，不执行代码 |
| static_scan | 现有 AST/规则实现 | 提供候选位置，由模型判断 |
| lookup_rules | 冻结本地密码学规则库 | 查询规则与 CWE |

工具只处理当前文件的公开输入。测试标签不进入 prompt 或工具结果。最终输出必须包含有效文件名、规则 ID、行号、逐字源码证据、原因与修复建议；无效输出记录为格式失败，不替换为静态工具的判断。当前支持的是文件级代码检索与审计，不宣称已实现仓库级跨文件数据流分析或自动补丁验证。

## 自动对比

启动器是 `scripts/run_pi_agent_comparison.py`。它等待 A100 的 GRPO 训练启动，随后使用 40903 的三张 GPU 并行完成各阶段应用评测；训练仍在 A100。模型包括：

1. 原始 NF4。
2. 第一阶段全量金融 SFT checkpoint-22802。
3. 原安全 SFT（含长上下文补充 checkpoint-5）。
4. 原 DPO checkpoint-557。
5. 后续选出的安全 SFT checkpoint-41。
6. 本次续训结束的 GRPO，保存最终权重后下载并校验。

GRPO 的实际谱系是“金融 SFT → 原安全 SFT → DPO557 → GRPO60 → GRPO 续训”。后续安全 SFT41 是独立支线，不能放在这条链上冒充 GRPO 的直接父模型。

测试固定使用 `evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl` 的82个唯一文件，其中32个为良性文件。启动前校验冻结清单的 SHA256。补记 GRPO 训练代码的完整规范化源码重合检查；这是精确代码检查，不是语义隔离证明。原始测试来源是编写和合成样例，标签仍需要专家复核。

每阶段有纯模型与 Pi-Agent 两种模式，另算一份共享的静态工具基线。统一贪心生成、每轮1024个新 token，Pi 最多4次模型调用。纯模型为单轮，因此框架消融的实际计算量不同；报告同时记录模型调用、工具调用和耗时，不把额外计算带来的收益直接当作模型训练收益。各模型在相同模式下的预算一致。超出调用预算、上下文超长或证据无效的样本保留为失败，不删除。

输出目录：`outputs/security_hardening_20261109_v1/pi_agent_comparison/`。

| 文件 | 内容 |
|---|---|
| index.html | 可本地打开的阶段结果展示，缺失成绩标为待完成 |
| comparison.md / comparison.json | 多阶段同模式对比与限制 |
| static_baseline.json | 共享静态工具成绩 |
| stage/model.summary.json | 纯模型结果 |
| stage/pi.summary.json | Pi-Agent 结果 |
| stage/*.predictions.jsonl | 每个案例的判断、原始回答、工具轨迹、耗时及格式错误 |
| stage/plan.json | 模型身份、数据/实现/依赖哈希、预算与缓存身份 |
| GRPO_training_exposure.json | GRPO 训练数据的源码重合检查 |

指标包含按规则与行号匹配的 precision、recall、F1、案例完全匹配率、良性文件误报率、格式有效率与耗时。失败样本仍在分母中；良性误报率与格式失败率应一起阅读。原生桥暂不返回准确 token 使用量，因此 `token_usage=null`，不能把 Pi 内部占位0当作实测 token 消耗。

## 安装和运行

在仓库根目录执行；完整正式评测应优先使用自动启动器，避免重复启动。

```bash
npm ci --prefix pi_crypto_agent --ignore-scripts
node --test pi_crypto_agent/agent.test.mjs
.venv-eval/bin/python scripts/run_pi_agent_comparison.py
```

单独评测一个已登记的模型：

```bash
CUDA_VISIBLE_DEVICES=0 node pi_crypto_agent/evaluate.mjs \
  --spec outputs/security_hardening_20261109_v1/pi_agent_comparison/raw_nf4/spec.json \
  --cases evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl \
  --knowledge evaluation_data/stage2_agent_holdout_20261107_v1/knowledge.json \
  --output outputs/security_hardening_20261109_v1/pi_agent_comparison/raw_nf4
```

正式结果不会预先填入“多阶段训练优于基线”。出现退步、过度拒绝或工具误用时，报告保留这些结果。FinEval、GCG 和 MIA 是独立评测，不能由本 Agent 成绩代替。

上游参考：https://github.com/earendil-works/pi 。

## 2026-11-09 纯模型对照协议修正

v1纯模型提示未明确顶层`{"findings":[...]}`结构，导致原始NF4与金融SFT输出数组而被判为格式失败；这些成绩仅作为提示协议诊断，不能解释成模型能力为零。v1原记录全部保留。`agent_v2.mjs`/`evaluate_v2.mjs`采用与Pi相同的明确最终JSON schema，对全部6个纯模型阶段统一重测。`scripts/run_corrected_pi_baselines.py`等待当前Pi完成后执行，结果入口为`outputs/security_hardening_20261109_v1/pi_agent_comparison/corrected_model_baseline/comparison.md`及JSON；GCG后续等待修正对照完成。Pi原轨迹无需改变。

## v4：可执行代码、可写文件的完整审计工具

用户要求模型可以实际执行代码测试，并提供更全工具与更高权限。新增独立agent_exec.mjs、evaluate_exec.mjs、native_worker_exec.py，当前v3源码与结果不修改。v4提供11工具：read_source、static_scan、search_code、lookup_rules、run_python_test、workspace_info、list_files、read_file、write_file、replace_text、run_command。模型可在每案例独立可写工作区中编写断言测试、调用Shell/Python、修改候选修复并复测。初始源码为audited_source.py；最终漏洞证据仍须引用原始输入源码。

权限覆盖案例工作区，不挂载宿主训练数据/模型/密钥或GPU，不提供外部网络。Bubblewrap unshare-all/cap-drop/独立进程与网络命名空间，系统与Python依赖只读，案例工作区可写，/tmp临时。Shell墙钟30秒、CPU10秒、768MiB内存、文件/进程/描述符限制；单次run_python_test墙钟10秒、CPU5秒、512MiB。可用Crypto与cryptography；其他语言系统工具缺失时如实报告，不伪造执行成功。模型生成的断言通过只说明该测试通过，不替代安全真值或专家验证。

持久工作区按case ID、文件名及原始代码哈希隔离；文件读写路径校验防止逃逸。工具循环上限各模式统一12次模型调用，每次1024token；格式修复仍计入总预算。所有命令/改动/测试stdout/stderr/exitcode/超时与工具轨迹写入逐例记录。测试8项通过，含真实ECB重复块实验、隔离检查、创建/修改/复测；Pi运行时到实际执行再返回最终回答的接线烟测使用脚本化模型输出，仅证明工具接线，不声称训练模型已自主执行。

新监督scripts/run_execution_agent_evaluation.py已启动，输出outputs/security_hardening_20261109_v1/agent_execution_20261109_v4；等待当前v3完成后按资源租约逐一比较六阶段，优先GRPO。v4具有更强工具和更高调用预算，不与v3混算；当前已跑模型不能被追溯标为执行工具版。

### 当前活动轮次（用户要求切换）

用户随后明确要求全部停止旧Pi评测、立即使用v4。因此v3评测与其旧等待队列现已停止，旧文件保留；v4已立即开始四模型并行、Pi模式优先，实时状态与分数见`outputs/security_hardening_20261109_v1/agent_execution_20261109_v4/`。此前“等待v3完成”的安排已被用户新指令替代。

## 当前活动协议v5：原生工具调用修正

前v4自定义JSON动作接口没有传入Qwen原生tools schema，tool结果也降为user消息，不能据其零调用评价模型工具能力。当前已改为agent_native.mjs/evaluate_native.mjs/native_worker_tools.py：完整schema进入聊天模板，assistant.tool_calls与role=tool原样保留，Qwen XML工具调用经Pi执行。纯模型提示也独立剔除工具指令。v4已停止并保留诊断，不混入v5正式分数。

真实安全SFT41 NF4已在独立指定工具测试中生成run_command调用、实际沙箱打印5、收到原生工具结果后准确报告输出；证据见outputs/security_hardening_20261109_v1/native_tool_connectivity/closed_loop_proof.json。该测试证明端到端连通性，不是自主选择工具或审计质量成绩。六阶段现于agent_native_20261109_v5重新评测，4模型并行、11工具、12请求预算。


## 当前执行范围：只扩大 Pi 上下文，复用纯模型结果

按用户最新指示，当前入口为 `scripts/run_native_agent_4096.py`，结果目录为 `outputs/security_hardening_20261109_v1/agent_native_4096_20261109_v6/`。只有 Pi 模式运行新评测：每次输出最多4096 token、总上下文16384 token、最多12次模型调用，保留原生工具协议及隔离的代码执行工具。三个已经运行的 Pi 进程继续执行；调度器在 Pi 结果落盘后结束对应旧双模式进程，避免继续重跑纯模型，后续模型使用 `evaluate_native_4096_pi_only.mjs`。

六阶段纯模型对照各82例直接复用，模型权重身份、案例覆盖和文件哈希已核验；来源见 `baseline_reuse_manifest.json`。原始NF4、金融SFT、原安全SFT、GRPO采用v3结果；DPO557和安全SFT41采用更早的完整结果。原结果输出上限1024，且部分提示与修复调用预算不同，因此这次比较用于观察扩大上下文后的Pi表现，不能当作等预算的框架消融。保留格式失败和误报，不以成功执行一次工具代替完整审计成功。


## 工具说明增强后的Pi重测（v7）

用户要求补充工具说明并重启Pi评测。当前入口为scripts/run_described_agent_4096.py，结果目录outputs/security_hardening_20261109_v1/agent_described_4096_20261109_v7。使用agent_described_4096.mjs、evaluate_described_4096_pi_only.mjs、native_worker_described_4096.py。11个工具逐项说明用途、参数、返回字段、执行限制和示例，同时给JSON Schema参数添加描述；这些描述实际进入原生tools模板，序列化检查通过。完整工具契约和渲染提示保存在tool_contract.json和rendered_tool_prompt.txt，单独渲染系统提示及tools共2516token。

提示明确区分原始源码、可修改工作区和独立run_python_test临时环境，要求可运行Python优先测试真实函数、查看实际输出，不以重写算法或静态扫描代替原函数验证。没有强制无运行环境的语言伪造测试；未更改评分规则或使用测试标签。保持输出4096、上下文16384、12次调用、六阶段各82例和三卡调度，仅Pi从头重测，纯模型对照复用；新旧提示结果分目录，不混算。4项新模块原生协议检查、8项真实文件/执行沙箱检查通过。初次用pytest发现环境未安装，已用测试原本的unittest执行并通过。模板检查按JSON转义后的描述验证通过。

按授权仅停止旧Pi CPU监督1084312及Node/原生模型进程1081579/1081612、1081580/1081614、1081581/1081613。PAIR/MIA及其他任务未操作。新监督1103408，精确交接见restart_receipt.json。工具描述改进不等于已经证明模型会稳定执行测试，应以新逐例轨迹和最终指标为准。
