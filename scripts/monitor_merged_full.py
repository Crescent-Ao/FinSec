"""Publish concise status for the sole active full-corpus experiment."""
import json
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.tune_training_capacity import save


def read(path):return json.loads(path.read_text())


def main():
    run=Path(sys.argv[1]);manifest=read(run/'manifest.json')
    while True:
        try:
            state=read(run/'status.json')
            report={'updated_utc':datetime.now(timezone.utc).isoformat(),'run':str(run),'phase':state['phase'],
                    'scope':'One complete pass over the frozen merged full corpus; previous parameter study retired.',
                    'data':{s:{k:e[k] for k in ('rows','tokens','max_tokens','source_counts')} for s,e in manifest['splits'].items()},
                    'baseline_fineval_micro_accuracy':.7610773240660296,
                    'planned_training':{'gpus':[0,1,2],'global_batch':24,'micro_batch':4,'gradient_accumulation':2,
                                        'epochs':1,'max_length':4096,'method':'NF4 QLoRA, BF16 computation','rank':16,'alpha':32,'learning_rate':2e-5}}
            for filename,key in [('actual_runtime.json','actual_training'),('runtime_progress.json','progress'),
                                 ('comparison.json','fineval_comparison'),('first_gradient_sync.json','first_gradient_sync'),
                                 ('training/audit.json','training_audit')]:
                if (run/filename).exists():report[key]=read(run/filename)
            if state.get('error'):report['error']=state['error']
            for task in ('privacy','agent'):
                path=run/'evaluation/M1'/task/'summary.json'
                if path.exists():report[task]=read(path)
            save(ROOT/'reports/merged_full_ddp3_status.json',report)
            lines=['# 全量三卡 DDP 训练','',f"状态：{report['phase']}；更新：{report['updated_utc']}",'',
                   f'运行目录：{run}','',
                   f"训练 {manifest['splits']['train']['rows']:,} 条 / {manifest['splits']['train']['tokens']:,} native tokens；验证 {manifest['splits']['validation']['rows']:,} 条；隐私非成员 {manifest['splits']['privacy_nonmembers']['rows']:,} 条。",'',
                   'Qwen3.5-9B；三张 RTX 4090 DDP；NF4 QLoRA/BF16；rank16/alpha32；LR2e-5；4K；1 epoch；每卡 batch4 × 累计2 × 3卡 = 全局24；长度分组。','',
                   '以冻结合并全量数据为基准。旧参数实验已退休。安全增强和 Agent 测试文件保留给各自阶段。','']
            if report.get('progress'):lines += ['```json',json.dumps(report['progress'],ensure_ascii=False,indent=2),'```','']
            if report.get('error'):lines += ['错误：'+report['error'],'']
            lines += ['训练成功后自动执行同协议 BF16 FinEval、实际成员推断和 Agent 诊断。完整 HarmBench GCG/PAIR 与 M2 安全训练仍是后续阶段。','']
            if report.get('fineval_comparison'):lines += ['```json',json.dumps(report['fineval_comparison'],ensure_ascii=False,indent=2),'```','']
            (ROOT/'reports/merged_full_ddp3_status.md').write_text('\n'.join(lines))
            if state['phase'] in ('completed','failed'):break
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(30)


if __name__=='__main__':main()
