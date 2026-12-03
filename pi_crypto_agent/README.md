# FinSec 本地多角色 Agent

该模块以一份本地 FinSec 权重连接角色调度、原生工具、证据回流和报告验证。金融问答与工程任务可由协调者分派给金融分析、密码学审计、代码工程或安全验证角色，各角色使用受限工具集并共享总体计算预算。

## 运行入口

命令行使用 `cli_finsec_pi.mjs`，后端为 `finsec_pi_worker.py`。准备模型与依赖后：

```bash
npm ci --prefix pi_crypto_agent --ignore-scripts
node pi_crypto_agent/cli_finsec_pi.mjs --python .venv-eval/bin/python \
  --base models/Qwen3.5-9B --adapter models/FinSec/adapter \
  --audit-file examples/ecb_demo.py
```

交互式金融与工程对话：

```bash
node pi_crypto_agent/cli_finsec_pi.mjs --python .venv-eval/bin/python \
  --base models/Qwen3.5-9B --adapter models/FinSec/adapter --chat
```

`--task`可直接提交单次任务，`--role`选择角色。参数和加载方法见[复现说明](../docs/REPRODUCE.md)。上传源码并观察真实词元、工具动作和专家交接，使用[可视化工作台](live_audit_demo/README.md)。

## 组件

| 组件 | 实现 | 职责 |
|---|---|---|
| 任务与会话循环 | `finsec_pi_agent.mjs` | 保存消息，解析模型动作，组织观察回流与结束状态 |
| 本地模型桥 | `cli_finsec_pi.mjs`、`finsec_pi_worker.py` | 通过JSONL传输生成、评分、校验与工具请求 |
| 协调与专家角色 | `runGeneralTask`及角色提示 | 任务拆解、最多一层委派、子任务证据返回 |
| 工具执行 | `finsec_react_agent/tools.py` | 路径、参数、角色权限和工作区检查 |
| 密码审计 | `finsec_audit_agent/` | 规则候选、跨文件上下文、双序用途判断 |
| 隔离运行 | `sandbox.py`、工作区工具 | Bubblewrap中的命令与Python行为检查 |
| 流式输出 | `token_stream.py` | 记录真实生成词元ID、文本快照及回调时刻 |
| 工作台 | `live_audit_demo/` | 源码上传、事件流、报告展示和原行校验 |

## 工具与权限

工具注册表包含金融计算、数值表分析、知识检索、工作区信息、文件列表、读取、代码搜索、写入、替换、命令、Python测试、静态扫描、整文件复核、候选裁决、行为验证和角色委派。执行器按角色允许的集合执行相应工具，验证参数和路径后才访问实际文件。

模型决定下一步动作；工具返回来源、原文、行号、状态和错误，统一写回会话。整文件复核先扫描并绑定源码哈希，防止对变化后的文件沿用旧判断。报告同时检查结构和引用证据，失败信息可作为真实反馈进入下一轮。

父子任务共享预算。模型生成、候选内部评分、入口护栏和后台工具执行分别计数；委派本身不引入另一份外部模型。系统保留预算耗尽、工具失败和最终校验未通过等运行状态。

## 密码学用途判断

规则目录包含17类密码学误用。候选检索追踪导入、常量和跨文件定义，由同一本地模型在两种A/B选项顺序下判断用途。把“确认误用”方向的logit分差对齐后求平均，大于零才接受候选。

模型判断保留原始证据坐标。分析视图可以去除独立注释，但交付中的文件、行号和证据仍回到输入源码；适用PoC另记真实行为观察及其覆盖范围。

## 评测

`benchmark_framework.mjs`与`evaluate_finsec_pi.mjs`提供框架及权重控制实验，金融工具和最终数值使用 `quant_benchmark.mjs`、`benchmark_chat_delivery.mjs` 检查。完整任务、私有参考与评分单位见[评测协议](../docs/EVALUATION.md)。

- 固定模型换流程：静态、一次生成、通用工具循环和完整证据流程。
- 固定流程换权重：检查模型训练对审计、金融和工具安全的影响。
- 自主角色行为：按真实生成、委派、工具返回及运行产物核对。

其他 `agent_*.mjs`、`evaluate_*.mjs` 保留具体比较实现，使用时应确认对应协议和参数。默认使用上述统一入口。

## 测试与依赖

```bash
python -m pip install -r requirements.cpu.txt
npm ci --prefix pi_crypto_agent --ignore-scripts
FINSEC_PYTHON=.venv-eval/bin/python node --test \
  pi_crypto_agent/*.test.mjs pi_crypto_agent/live_audit_demo/*.test.mjs
python -m unittest tests.test_finsec_audit_agent tests.test_react_evidence -v
```

模型推理需CUDA和[模型依赖](../environment/README.md)。工具协议及校验测试不加载权重；实际隔离执行需要Linux Bubblewrap和Python3.11。界面回放入口 `python finsec.py demo` 使用已保存轨迹，自己的源码使用本地模型执行新推理。
