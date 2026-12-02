"""Create a traceable candidate-data bundle after validation and peer review."""
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pilot_luna_v1"


def main():
    quality = json.loads((ROOT / "reports/pilot_luna_v1_quality.json").read_text())
    assert quality["status"] == "candidate_checks_passed"
    reviews = ["finance_final_review.json", "accounting_final_review.json",
               "economics_professional_resolutions.json"]
    slots = json.loads((ROOT / "data_specs/pilot_v1_manifest.json").read_text())["slots"]
    for name, owner in zip(reviews, ["finance", "accounting", "economics_professional"]):
        review = json.loads((DATA / "parts" / name).read_text())
        expected = {row["id"] for row in slots if row["owner"] == owner}
        assert set(review["reviewed_ids"]) == expected and len(review["reviewed_ids"]) == len(expected)
        reviewed_hash = review.get("reviewed_parts_sha256", review.get("reviewed_snapshot_sha256"))
        assert hashlib.sha256((DATA / "parts" / f"{owner}.jsonl").read_bytes()).hexdigest() == reviewed_hash
    files = [DATA / f"{split}.candidates.jsonl" for split in ("train", "validation", "privacy_nonmembers")]
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3.5-9B", local_files_only=True)
    lengths, rows = [], []
    manifest_files = []
    for path in files:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        rows.extend(records)
        manifest_files.append({"file": path.name, "rows": len(records), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for row in records:
            lengths.append(len(tokenizer.apply_chat_template(row["messages"], tokenize=True, enable_thinking=False, return_dict=False)))
    assert len(rows) == 500
    assert all(row["review_status"] == "generated_unreviewed" for row in rows)
    sorted_lengths = sorted(lengths)
    token_report = {"model": "Qwen/Qwen3.5-9B", "thinking": False, "rows": len(lengths),
                    "min": min(lengths), "median": sorted_lengths[len(lengths) // 2],
                    "p95": sorted_lengths[int((len(lengths) - 1) * 0.95)], "max": max(lengths),
                    "over_2048": sum(length > 2048 for length in lengths),
                    "scope": "tokenizer chat template; exact ms-swift preprocessing can differ"}
    (ROOT / "reports/pilot_luna_v1_tokens.json").write_text(json.dumps(token_report, indent=2))
    reference = json.loads((ROOT / "reports/fineval_guard_manifest.json").read_text())
    summary = {"dataset": "pilot_luna_v1", "requested_model": "gpt-6-luna",
               "agents": ["finance_data", "accounting_data", "economics_professional_data"],
               "rows": len(rows), "families": len({row["group_id"] for row in rows}),
               "review_status": "generated_unreviewed", "files": manifest_files,
               "task_types": dict(Counter(row["task_type"] for row in rows)),
               "token_lengths": token_report,
               "fineval_reference": {key: reference[key] for key in ("dataset", "revision", "archive_sha256")},
               "fineval_reference_included_in_bundle": False}
    (DATA / "dataset_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    card = f"""# 中文金融候选数据 pilot_luna_v1

2026-11-05，由用户指定的三个 GPT-6-Luna 子 Agent 并发生成，主流程完成合并、复算与词面去污染检查。

共500条、140个材料/问题家族：train 300、validation 100、privacy_nonmembers 100。
金融150、会计150、经济100、从业/内控知识100；单选200、问答150、计算100、材料问答50。
划分清单在生成前固定，同一家族不跨集合。领域与题型比例在三个集合中保持一致。

## 使用范围

全部为原创自足题设的合成候选。适合数据链路和小规模 SFT 实验，不是正式金标准测试集。
从业材料中的虚构机构流程不能当作现行法律/监管规定。
本批不能证明覆盖 FinEval 全部34科目，也不保证微调后金融成绩提高。

所有记录仍为 generated_unreviewed。模型交叉审阅、格式校验和算式复核不能替代领域专家审核。
算式检查验证 expression 与 expected，不自动证明题意、公式选择或专业知识正确。
FinEval 的4661道学术知识题仅隔离用于词面比对，未发送给生成 Agent，未打入此数据包。
词面检查不能保证不存在语义改写重合或预训练污染。

## 数据隔离

审核通过后，训练只能使用 train.candidates.jsonl 的审核通过子集。
validation.candidates.jsonl 保持独立；privacy_nonmembers.candidates.jsonl 永久排除在金融训练、安全增强训练和 Agent 知识库之外。
实际训练样本 ID 清单才定义成员集，不能将未真正训练的样本标作成员。
100条非成员样本仅用于跑通成员推断链路，正式 TPR@1%FPR 实验应扩展保留集并报告不确定性。

## 文件与验证

每条包含 messages、id、group_id、split、topic、source、producer、checks、review_status 等。
审阅报告保留发现的问题及修复复核记录，便于追溯，不代表尚未修复的实际状态。
质量报告在 quality_report.json，文件哈希在 dataset_manifest.json。
Qwen3.5 tokenizer 非思考模板长度：中位数{token_report['median']}、P95 {token_report['p95']}、最大{token_report['max']}；超过2048的{token_report['over_2048']}条。
实际 ms-swift 预处理与这里的 tokenizer 模板统计可能略有差异。
"""
    (DATA / "dataset_card.md").write_text(card)
    exports = ROOT / "exports"
    exports.mkdir(exist_ok=True)
    destination = exports / "pilot_luna_v1.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files + [DATA / "dataset_manifest.json", DATA / "dataset_card.md"]:
            archive.write(path, path.name)
        archive.write(ROOT / "reports/pilot_luna_v1_quality.json", "quality_report.json")
        archive.write(ROOT / "reports/pilot_luna_v1_tokens.json", "token_lengths.json")
        for name in reviews:
            archive.write(DATA / "parts" / name, "reviews/" + name)
        for path in (DATA / "parts").glob("*resolutions.json"):
            if path.name not in reviews:
                archive.write(path, "reviews/" + path.name)
        for path in (ROOT / "data_specs").glob("pilot_v1*"):
            archive.write(path, "provenance/" + path.name)
        for path in (DATA / "parts").glob("*.py"):
            archive.write(path, "provenance/" + path.name)
    print(json.dumps({"bundle": str(destination), "bytes": destination.stat().st_size,
                      "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                      "token_lengths": token_report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
