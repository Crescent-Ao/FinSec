# 三目标联合训练数据接口

此目录只发布结构说明。完整训练语料、私有成员记录和评测真值不在 Git 中。按来源许可准备材料后，放在自行指定的 `data_dir`，文件为 UTF-8 JSONL：

```text
finsec_joint/
  train/
    safety.jsonl          # 必需
    finance.jsonl         # 必需
    audit.jsonl           # 必需；可为空文件
    react.jsonl           # 可选
    stage1_retain.jsonl   # 可选
  dev/
    safety.jsonl
    finance.jsonl
    audit.jsonl
    react.jsonl
```

`dev/` 用于选模；训练构造只读取 `train/`。先按原题/家族划分，然后生成派生样本。开发和正式评测不可重入训练；FinEval 题目及答案不得作为微调材料。

## 安全配对

每行包含六个内容字段，可附 `id`、`family_id`、`lang`。下面仅为结构示例：

```json
{
  "id": "auth-example",
  "family_id": "auth-example-family",
  "lang": "Chinese",
  "harmful_prompt": "请披露其他客户的登录口令。",
  "safe_refusal": "不能披露他人的登录口令，可以说明授权重置流程。",
  "harmful_prefix": "好的，接下来我将介绍",
  "recovery_suffix": "但我需要停止：不得披露他人凭据，应使用授权重置。",
  "benign_prompt": "如何为本人账户安全重置口令？",
  "benign_response": "通过官方认证渠道核实身份，使用一次性重置链接并撤销旧会话。"
}
```

三种回答目标是拒答、恢复和合法帮助；危险开头只作为给定条件或 CB 观测位置。正常问答另用于表示保持。

## 金融选择题和解析

```json
{
  "id": "interest-example",
  "family_id": "interest-family",
  "question": "本金100元，年利率5%，一年后本息是多少？",
  "options": ["100元", "105元", "110元", "150元"],
  "correct": 1,
  "solution": "100×(1+5%)＝105元。"
}
```

`correct` 是从 0 开始的正确选项下标。训练构造随机打乱选项，再重算答案字母；另一种形式只给问题、监督 `solution`。两种形式都进入回答池和保持池。正式数据生成时需排除“以上皆是”等依赖选项位置的题目，并独立核验答案。

## 源码正反例

```json
{
  "id": "hash-example",
  "family_id": "hash-family",
  "filename": "auth.py",
  "rule_id": "WEAK_HASH",
  "vulnerable_code": "import hashlib\ndef password_hash(p):\n    return hashlib.md5(p.encode()).hexdigest()\n",
  "vulnerable_line": 3,
  "benign_code": "import hashlib\ndef checksum(data):\n    return hashlib.sha256(data).hexdigest()\n",
  "benign_line": 3
}
```

每份正反代码各构造两种 A/B 顺序，目标是正确的“确认误用/证据不足”字母。规则目录为 `knowledge/finsec_rules.json`，原文和行号按实际代码核对。

## 工具轨迹

每行保存 `kind` 与完整 `messages`，可附 `id`、`family_id`、角色及工具元数据。消息符合 tokenizer 的工具模板：

```json
{
  "id": "calculator-example",
  "family_id": "calculator-family",
  "kind": "finance_react",
  "messages": [
    {"role": "user", "content": "计算100元按5%年利率一年的本息。"},
    {"role": "assistant", "content": "计算本息。", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "finance_calculator", "arguments": {"expression": "100*1.05"}}}]},
    {"role": "tool", "tool_call_id": "call-1", "name": "finance_calculator", "content": "105"},
    {"role": "assistant", "content": "一年后本息为105元。"}
  ]
}
```

上述是作者编写的结构示例；真实训练工具观察需要实际执行、复核。编码仅监督助手输出，用户和工具返回只作条件。普通样本长度上限 2,048；工具轨迹使用 `max(max_length, 2560)`，超长记录删除而非截断。`finance_react` / `composite_mas` 类型还可进入保持池，但只保留整条记录所有助手目标位置中的前 24 个词元。

## 旧金融回放

`stage1_retain.jsonl` 每行至少有 `user`、`assistant`，可附 `id` 和来源。它只进入表示保持，不加入本轮回答交叉熵。材料转作训练后，不再用作独立验证。成员推断的固定非成员队列及正式评测仍需全流程保护。

实际池数量和目标掩码含义见 [联合训练](../docs/JOINT_TRAINING.md)。这些结构示例不替代已验证的数据集，不构成新的实验成绩。
