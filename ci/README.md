# CI 配置

活动工作流为 `.github/workflows/ci.yml`。`current-source-and-protocol.example.yml`是在此基础上补充三目标数据掩码、重构审计、证据回流及全部44项Node协议测试的新版配置，另安装Bubblewrap用于隔离工具验证。

本次推送凭据具有源码写入权限，但不具有GitHub的 `workflow` scope，因此新版先作为可审阅配置示例发布。仓库管理员可在具备工作流权限的环境中，将其复制到活动工作流。活动工作流未被本次代码更新改写；本次本地验证已实际执行新版列出的测试。
