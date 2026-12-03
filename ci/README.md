# CI 配置

活动工作流位于 `.github/workflows/ci.yml`，用于源码检查、文档链接与指标核对、CPU协议测试和Node工具协议测试。

`current-source-and-protocol.example.yml`提供扩展检查配置，覆盖三池目标掩码、审计用途判断、证据回流和全部Node测试，并安装Bubblewrap供隔离执行验证。仓库维护者可按运行环境选择所需配置；修改活动工作流需要GitHub账号或令牌具备相应工作流写入权限。
