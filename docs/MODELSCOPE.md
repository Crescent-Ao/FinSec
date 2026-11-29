# ModelScope：托管文件、最新模型与模型卡更新

模型页面：[aiops11/Qwen3.5-9B-FinSec](https://modelscope.cn/models/aiops11/Qwen3.5-9B-FinSec)。页面文稿与实际权重分开维护；2026-11-29的新模型卡已同步并通过公开下载核验，本次只更新README.md，其他仓库文件保持原样。

## 当前可以下载什么

| 对象 | 状态 | 对应实测 |
|---|---|---|
| `finsec-full-nf4-v1.0.0` | 已托管完整NF4，10分片约8.06GB，含全部权重，无需另配基座 | 历史对抗检查点：HF77.15%，GCG53/320，PAIR89/313 |
| `finsec-nf4-v1.0.0` | 既有LoRA适配器固定版本，基座另行准备 | 同一历史对抗检查点的适配器加载形式 |
| 最终FinSec，第843步 | 当前竞赛源码包提供约173MB适配器及入口护栏 | HF76.98%，关闭护栏GCG/PAIR各0/320 |

现有完整NF4与适配器版本有各自加载说明。将模型卡更新为最新研究介绍，不会自动把历史权重换成第843步模型。要发布最终权重，应另建明确版本并配套权重/护栏指纹及加载验证。

## 下载已托管完整NF4

```python
from modelscope_hub import HubApi
model_dir = HubApi(endpoint="https://modelscope.cn").download_repo(
    "aiops11/Qwen3.5-9B-FinSec", "model",
    revision="finsec-full-nf4-v1.0.0")
```

完整检查点的Transformers加载命令见模型卡。仓库中的`scripts/modelscope_finsec.py download`当前下载的是固定历史适配器，需独立基座；[历史适配器说明](history/MODELSCOPE_20261113.md)保留该命令的使用方式和完整性检查。

## 更新模型卡

网页方式：登录有写权限的账号，进入模型页面编辑模型卡（`README.md`），用准备好的更新稿替换后提交。保留文件格式和YAML头，并预览表格与加载示例。

SDK方式：安装`modelscope-hub==0.6.1`，用有写权限的访问令牌登录，通过`HubApi.upload_file`仅更新`README.md`。令牌可在[访问令牌设置](https://modelscope.cn/my/myaccesstoken)管理，调用时使用`getpass`隐藏输入。不要把整个训练目录当成模型卡目录上传。

本次随自用平台更新包提供`README.md`、`MODEL_CARD_UPDATE.md`及默认只检查、显式`--upload`才发布的`upload_model_card.py`。该稿保留现有托管模型的加载部分，并加入当前CB、数据蒸馏和Agent组件结果；它不含最终新权重。

下载计数按2026-11-29公开接口快照为828次，不等同于独立用户。最新方法和分母见[LATEST](LATEST_20261129.md)与[RESULTS](RESULTS.md)。
