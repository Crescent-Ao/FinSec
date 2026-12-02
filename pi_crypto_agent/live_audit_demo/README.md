# 真实源码上传与审计工作台

本界面将上传文件交给本地FinSec，实时显示实际生成词元、工具参数、委派和返回；没有定时模拟的前端打字。默认只监听 `127.0.0.1`。

## 启动

先安装推理依赖和Node依赖，准备通用基座、最终标准适配器；权重获取见 [ModelScope](../../docs/MODELSCOPE.md)。

```bash
npm ci --prefix pi_crypto_agent --ignore-scripts
FINSEC_PYTHON=.venv-eval/bin/python \
FINSEC_BASE=models/Qwen3.5-9B FINSEC_ADAPTER=models/FinSec/adapter \
CUDA_VISIBLE_DEVICES=0 PORT=8742 pi_crypto_agent/live_audit_demo/start.sh
```

适配器路径指向实际 `adapter_config.json` 所在目录。可选 `FINSEC_GUARD_NPZ` 指定与适配器指纹匹配的护栏；`DEMO_OUTPUT_DIR`指定本地上传文件和回执目录。输出文件不提交Git。

打开本机8742端口，上传1—12份源码。工具读取实际工作区，模型决定下一动作；最终报告逐项核对文件、原行号和证据。多角色仍共享一份本地模型，角色权限和总体预算由执行端控制。

## 合成项目

`examples/clearing_bank/`是12文件、约1187行的合成清算项目，不含真实客户材料。可以用它检查跨文件读取、密码规则复核和适用行为验证。模型自主运行会随实际输出变化，不保证每次路径和历史录像完全相同。

## 检查

```bash
python -m unittest tests.test_cb_training tests.test_finsec_audit_agent tests.test_react_evidence -v
FINSEC_PYTHON=.venv-eval/bin/python node --test \
  pi_crypto_agent/finsec_pi.test.mjs pi_crypto_agent/finsec_runtime.test.mjs \
  pi_crypto_agent/live_audit_demo/*.test.mjs
```

模型之外的工具和报告验证测试不加载权重。Python隔离执行要求Python3.11及Linux Bubblewrap；协议模拟只验证流程，不等于新模型评测。`record*.py`等脚本用于录制自己实际运行的界面，所需浏览器依赖见 `environment/requirements.demo.txt`。
