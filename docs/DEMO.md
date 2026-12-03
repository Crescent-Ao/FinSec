# 本地审计 Agent 与可视化工作台

FinSec Agent 接收授权源码或工程任务，通过本地模型和工具取得证据，返回可回到原文件、原行号的报告。协调者、金融分析、密码学审计、代码工程和安全验证角色共享一份权重，执行器管理角色权限与共享预算。

## 从输入到报告

1. **确认工作区**：记录上传文件、内容指纹和可访问路径。
2. **读取与检索**：按模型提出的动作返回原始源码、规则、配置或跨文件调用上下文。
3. **用途判断**：对规则候选进行本地双序评分，减少A/B位置偏好，并保留具体判断分差。
4. **行为验证**：适用任务在隔离环境中实际执行检查，记录输出、错误及验证范围。
5. **交付检查**：核对JSON结构、规则ID、文件、原行号和引用原文；失败反馈交还会话。

![模型与工具的消息流](assets/20261129/agent_runtime.svg)

系统提供程序组织的完整证据流程和模型自主决策的多角色循环。前者强调候选、上下文和用途复核；后者允许模型决定读取与委派顺序。它们使用不同控制条件检查，结果见[应用评测](RESULTS.md#同一权重比较报告形成流程)。

## 上传源码并运行

```bash
npm ci --prefix pi_crypto_agent --ignore-scripts
FINSEC_PYTHON=.venv-eval/bin/python \
FINSEC_BASE=models/Qwen3.5-9B FINSEC_ADAPTER=models/FinSec/adapter \
CUDA_VISIBLE_DEVICES=0 PORT=8742 pi_crypto_agent/live_audit_demo/start.sh
```

打开本机8742端口，选择1—12份源码开始推理。界面展示实际生成词元、原生工具参数、真实工具返回、专家交接和最终报告，字幕随后端事件变化。模型与依赖准备见[运行步骤](REPRODUCE.md)，环境变量、输出目录和测试见[工作台说明](../pi_crypto_agent/live_audit_demo/README.md)。

## 清算项目示例

[`examples/clearing_bank/`](../examples/clearing_bank)包含12份合成源码、1187行，覆盖认证、双重记账、支付加密、回调验签和对账归档。一段连续真实会话记录了27轮生成、2858个输出词元、33次后台工具执行、4次专家委派和68次内部评分；沙箱检查观察到归档函数的ECB重复密文块行为。

![协调者与专家回执](assets/20261129/collaboration.svg)

预登记12个位置中命中11个，记录同时保留定义位置漏项、重叠标签与IV误报。该示例用于观察多步行为和证据回流，不能代替[独立基准](EVALUATION.md#agent基准与评分单位)。

## 轨迹回放

```bash
python finsec.py demo
```

该入口读取三组已完成的真实轨迹，适合在没有权重的环境里查看交互方式。重新执行自己的源码使用上方工作台或命令行：

```bash
node pi_crypto_agent/cli_finsec_pi.mjs --python .venv-eval/bin/python \
  --base models/Qwen3.5-9B --adapter models/FinSec/adapter \
  --audit-file examples/ecb_demo.py
```

隔离验证需要Linux Bubblewrap，所有文件操作限定在授权工作区；工具回执与模型陈述分别保存。
