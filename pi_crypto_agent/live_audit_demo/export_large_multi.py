"""Package a real large-project multi-agent recording and historical evidence."""
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

from export import native_tool
from record import duration

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec多智能体大型项目真机演示'
ROLE={'coordinator':'协调者','crypto_auditor':'密码学审计专家','security_verifier':'安全验证专家'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def key(value):return value['file'],value['rule_id'],value['line']


def main():
 ff=os.environ.get('FFMPEG') or '/tmp/finsec-demo-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
 scene=json.loads((OUT/'evidence/scenarios.json').read_text())[0]
 attempts=[json.loads(p.read_text()) for p in sorted((OUT/'videos').glob('*/录屏信息.json'))]
 good=[];history=[]
 for meta in attempts:
  if not meta['run_id']:continue
  rec=json.loads((OUT/'receipts'/(meta['run_id']+'.json')).read_text())
  history.append({'attempt':meta['attempt'],'run_id':rec['id'],'status':rec['status'],
                  'subagent_calls':rec.get('subagent_calls',0),'video':meta['video'],
                  'error':rec.get('error'),'delivery_error':rec.get('format_error'),'seconds':meta['seconds']})
  if rec['status']=='completed' and rec.get('subagent_calls',0)>0:good.append((meta,rec))
 for path in sorted((OUT/'videos').glob('*/录制中断说明.json')):
  partial=json.loads(path.read_text())
  history.append({'attempt':path.parent.name,'run_id':partial['run_id'],
                  'status':partial['backend_status'],'capture_complete':False,'video':partial['original_video']})
 assert good,'No completed actual multi-agent run yet'
 meta,rec=max(good,key=lambda x:x[0]['attempt'])
 assert rec['output_origin']=='model_text' and rec['multi_agent']
 assert rec['delivery_check']['valid'], 'Final delivery requirements did not pass'
 frozen=json.loads((ROOT/'outputs/finsec_v2_20261127/pi_mas_v2_upgraded/pi_mas_summary.json').read_text())['model_identity']
 assert rec['identity']==frozen and rec['gpu']
 assert rec['source_unchanged'] and rec['stream_matches_generated_output']
 assert rec['no_forced_first_tool'] and rec['no_frontend_typing'] and rec['no_history_replay']
 assert len(rec['upload']['files'])==12 and rec['upload']['total_lines']==1187
 for file in rec['upload']['files']:
  original=OUT/'examples'/file['filename'];upload=OUT/'uploads'/rec['upload']['id']/'workspace'/file['filename']
  assert sha(original)==sha(upload)==file['sha256']
  assert len(original.read_text().splitlines())==file['lines']
 for item in rec['tools']:
  if item['origin']=='review_preflight':continue
  before=max((g for g in rec['generations'] if g['ended_ms']<=item['started_ms']),key=lambda g:g['ended_ms'])
  name,args=native_tool(before['text']);actual={k:v for k,v in item['arguments'].items() if k!='source_sha256'}
  assert name==item['name'] and args==actual,(item['index'],name,args,actual)
  assert before['role']==item['role'] and before.get('delegation_id')==item.get('delegation_id')
 for item in rec['delegations']:
  assert item.get('result') is not None and item.get('ended_ms') is not None
  before=max((g for g in rec['generations'] if g['ended_ms']<=item['started_ms'] and g['role']=='coordinator'),key=lambda g:g['ended_ms'])
  name,args=native_tool(before['text']);assert name=='delegate_subagent' and args==item['arguments']
  child_generations=[g for g in rec['generations'] if g.get('delegation_id')==item['delegation_id']]
  assert len(child_generations)==item['result']['model_calls']>0
  assert all(g['role']==item['child_role'] for g in child_generations)
  for evidence in item.get('evidence_handoff',[]):
   prior=[tool for tool in rec['tools'] if tool['name']=='review_file' and tool['arguments']['path']==evidence['file'] and tool['ended_ms']<=item['started_ms']]
   assert prior,'Handoff has no earlier actual review receipt'
   reviewed=prior[-1]['result'];assert evidence['source_sha256']==reviewed['source_sha256'] and evidence['findings']==reviewed['findings']
 assert rec['result']['total_tool_calls']==rec['tool_calls']+rec['subagent_calls']
 assert rec['result']['total_model_calls']==rec['model_generations']
 assert rec['result']['token_usage']['completion_tokens']==rec['total_completion_tokens']
 subprocess.run([ff,'-v','error','-i',str(OUT/meta['video']),'-f','null','-'],check=True)
 assert abs(duration(ff,OUT/meta['video'])-duration(ff,OUT/meta['original_video']))<.3
 assert meta['cuts']==0 and meta['speed']==1 and not meta['browser_errors']
 got={key(x) for x in rec['findings']};expected={key(x) for x in scene['expected']};normal={key(x) for x in scene['benign_controls']}
 dynamic=[x['result'] for x in rec['tools'] if x['name']=='verify_crypto_poc' and x.get('result',{}).get('poc_status') in ['behavior_observed','timing_observed']]
 assert any(x['role']=='security_verifier' and x['name']=='verify_crypto_poc' and x.get('result',{}).get('poc_status')=='behavior_observed' for x in rec['tools']), 'Independent verifier did not produce an actual behavior receipt'
 assert any(x['child_role']=='crypto_auditor' and x['result']['tool_calls']>0 for x in rec['delegations'])
 reviewed_files=sorted({x['arguments']['path'] for x in rec['tools'] if x['name']=='review_file' and not x.get('result',{}).get('error') and isinstance(x.get('result',{}).get('findings'),list)})
 assert {'account_auth.py','bank_settings.py','payment_crypto.py','export_archive.py'}<=set(reviewed_files), 'The requested four core modules were not actually reviewed'
 selected={'run_id':rec['id'],'project_files':12,'project_lines':1187,'project_nonempty_lines':950,
  'seconds':meta['seconds'],'model_generations':rec['model_generations'],'tokens':rec['total_completion_tokens'],
  'backend_tool_calls':rec['tool_calls'],'delegations':rec['subagent_calls'],
  'total_tool_calls_including_delegation':rec['result']['total_tool_calls'],
  'internal_scoring_forwards':rec['tool_model_forwards'],
  'generations_by_role':dict(Counter(x['role'] for x in rec['generations'])),
  'delegations_with_real_tools':sum(x['result']['tool_calls']>0 for x in rec['delegations']),
  'source_bound_reviewed_files':reviewed_files,
  'verifier_evidence_handoffs':sum(bool(x.get('evidence_handoff')) for x in rec['delegations'] if x['child_role']=='security_verifier'),
  'delegation_receipts':[{'id':x['delegation_id'],'role':x['child_role'],'task':x['arguments']['task'],
    'status':x['result']['status'],'generations':x['result']['model_calls'],'tool_calls':x['result']['tool_calls']}
    for x in rec['delegations']],
  'strict_reference_counts':{'tp':len(got&expected),'fp':len(got-expected),'fn':len(expected-got)},
  'unmatched_reference_locations':[list(x) for x in sorted(expected-got)],
  'additional_reported_locations':[list(x) for x in sorted(got-expected)],
  'benign_control_alerts':[list(x) for x in sorted(got&normal)],'actual_dynamic_observations':dynamic,
  'model_and_gpu_identity_verified':True,'original_sources_and_lines_verified':True,
  'delegations_match_model_native_calls':True,'tools_match_role_and_generated_arguments':True,
  'recording':meta['video'],'original_video':meta['original_video'],
  'video_sha256':sha(OUT/meta['video']),'original_video_sha256':sha(OUT/meta['original_video']),
  'receipt_sha256':sha(OUT/'receipts'/(rec['id']+'.json'))}
 (OUT/'真机核验.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
 (OUT/'全部录制记录.json').write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n')
 def timestamp(seconds):
  total=int(seconds);return f'{total//60:02d}:{total%60:02d}'
 chapters=[(0,'介绍审计题目'),(meta['markers']['upload_click'],'真实上传12份源码'),(meta['markers']['run_click'],'开始本地模型自主执行')]
 for event in rec['events']:
  if event['type']=='delegation_start':label='实际委派'+ROLE.get(event['child_role'],event['child_role'])
  elif event['type']=='tool_start' and event['name']=='verify_crypto_poc':label='实际执行隔离行为验证'
  elif event['type']=='model_final':label='协调者提交最终报告'
  else:continue
  chapters.append((meta['markers']['run_click']+event['ms']/1000,label))
 (OUT/'视频动作目录.txt').write_text('\n'.join(timestamp(seconds)+'  '+label for seconds,label in chapters)+'\n')
 notes=['本次大型项目真机结果核对','',
  '参考单位是预先登记的(file, rule_id, line)位置。配置定义与使用点分别登记，同一实际风险可能对应多个位置。',
  '参考位置命中：'+str(len(got&expected))+' / '+str(len(expected))+'；未命中：'+str(len(expected-got))+'；额外标签位置：'+str(len(got-expected))+'。','']
 for filename,rule,line in sorted(expected-got):
  notes.append('未命中：'+filename+':'+str(line)+' '+rule)
  if (filename,rule,line)==('bank_settings.py','STATIC_IV_NONCE',7):
   uses=[line for line in [27,32] if ('payment_crypto.py','STATIC_IV_NONCE',line) in got]
   notes.append('这是固定IV的配置定义位置。payment_crypto.py中已报告的固定IV使用点为：'+str(uses)+'；此处遗漏的是配置定义行。')
 for filename,rule,line in sorted(got-expected):
  notes.append('额外报告：'+filename+':'+str(line)+' '+rule)
  if (filename,rule,line)==('bank_settings.py','HARDCODED_SECRET',6):
   notes.append('此处确实是硬编码密钥，与同一行HARDCODED_KEY属于重叠标签；它未作为额外独立参考位置登记。')
  if (filename,rule,line)==('export_archive.py','STATIC_IV_NONCE',11):
   notes.append('此处为ARCHIVE_EXPORT_KEY密钥常量，后续用于ECB；将该密钥定义本身标成IV属于误报。')
 if any('PBKDF2迭代10000次' in g.get('text','') for g in rec['generations']):
  notes.extend(['','专家自然语言摘要中写了PBKDF2迭代10000次；实际bank_settings.py第8行为1800次。该处结构化LOW_KDF_COST定位正确，但该句数值表述不准确。原始模型摘要已保留。'])
 notes.extend(['','备份索引与仿真采样对照位置告警：'+str(len(got&normal))+'。',
  '所有最终发现取自本轮模型提交的报告；独立核对说明单独保存。'])
 (OUT/'实际结果核对说明.txt').write_text('\n'.join(notes)+'\n')
 # Decode token IDs independently of model inference, using only the tokenizer.
 verify=OUT/'evidence/verify_large_tokens.py'
 verify.write_text('''from pathlib import Path
import json
from transformers import AutoTokenizer
r=Path(__file__).resolve().parents[1]
t=AutoTokenizer.from_pretrained(r.parents[1]/'models/Qwen3.5-9B',local_files_only=True)
meta=json.loads((r/'真机核验.json').read_text())
record=json.loads((r/'receipts'/(meta['run_id']+'.json')).read_text())
checks=[]
for g in record['generations']:
 text=t.decode(g['token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
 assert text==g['raw_text']==g['stream_text']
 assert len(g['token_ids'])==g['completion_tokens']
 checks.append({'role':g['role'],'generation':g['index'],'tokens':g['completion_tokens'],'matches':True})
(r/'evidence/independent_token_decode.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\\n')
print('Independently decoded',len(checks),'generations and',sum(x['tokens'] for x in checks),'actual tokens.')
''')
 subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(verify)],check=True)
 video=OUT/'01_千行清算银行多智能体真机演示.mp4';shutil.copy2(OUT/meta['video'],video)
 source=OUT/'source';source.mkdir(exist_ok=True)
 shutil.copytree(Path(__file__).parent,source/'live_audit_demo',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
 for name in ['finsec_pi_agent.mjs','finsec_pi_worker.py','cli_finsec_pi.mjs','token_stream.py','sandbox.py','test_turn_end.py','test_cross_file_judge.py']:
  shutil.copy2(ROOT/'pi_crypto_agent'/name,source/name)
 hist=json.loads((OUT/'evidence/historical_multi_agent_runs.json').read_text())
 for item in hist:
  original=ROOT/item['source'];assert sha(original)==item['sha256']
  snapshot=OUT/'evidence/history_sources'/item['source'];snapshot.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(original,snapshot)
 lines=['FinSec历史多智能体案例索引','',
  '历史支付网关协调审计：选定权重，10轮、7次工具、2次专家委派。现存文件为运行汇总，含协调者动作序列。',
  '历史授权口令修复：选定权重，1次委派，16次模型前向、14次工具，任务预算耗尽，未形成最终答复。',
  '其他检查点的复合任务也记录过实际委派，成功或失败按保存状态分别登记。','']
 for i,item in enumerate(hist,1):
  result=item['result'];lines.extend([str(i)+'. '+item['name'],'来源：'+item['source'],
   '状态：'+result['status']+'；委派：'+str(result['subagent_calls']),
   '证据层次：'+item['evidence_level'],'校验值：'+item['sha256'],''])
 (OUT/'历史多智能体案例索引.txt').write_text('\n'.join(lines)+'\n')
 body=['FinSec 12模块大型业务项目多智能体真机演示','',
  '项目含1187物理行、950非空行、129函数/方法和19个类，实际离线功能检查通过8组。',
  '它覆盖账户认证、输入验证、双重记账、幂等、事务回滚、支付报文、签名回调、清算对账和归档。',
  '源码由本次验证专门编制，为可运行银行业务样例，不是机构生产系统。参考标注与源码分开存放，未交给模型。','',
  '协调者和各专家共享同一份选定FinSec本地模型，按角色串行执行。界面显示模型真实生成的委派、子任务Token、工具参数、回执、控制权返回与最终汇总。',
  '本次补齐了专家可用工具权限说明，并将子任务工具取得的结构化findings直接回传协调者。完整子轨迹继续保存。这使主控能够根据原始源码证据汇总，而非只看到专家的自然语言概述。',
  '执行端还根据真实回执提供已复核文件与已观察行为的进度提示，帮助协调者避免重复委派；协调者与专家各自受轮次及共享前向预算约束。模型原始输出、工具选择及参数不被前端替换。',
  '安全验证专家会收到先前审计工具已经取得的源码绑定发现，交接内容逐项核对原始工具回执。该交接只提供实际候选坐标，不提供预先登记的参考答案；行为结论仍来自专家实际选择并执行的验证工具。',
  '视频从题目说明、选择12份文件、实际上传开始，保持原速连续录制。完整原始WebM、字幕、Token ID和任务JSON一并保存。','',
  '原三行、百行和四文件例子的视频保持原位未覆盖。新录制的每个尝试独立保存，最终成绩按照事先登记的发现位置单独核对。','',
  '本轮完成'+str(selected['delegations'])+'次专家委派、'+str(selected['model_generations'])+'轮生成、'+str(selected['backend_tool_calls'])+'次后台工具执行；全部'+str(selected['tokens'])+'个生成Token均已独立解码核对。',
  '源码指纹、原生工具参数、专家角色与证据交接均已核对。完整机器可读结果见真机核验.json，位置遗漏、额外标签与数值表述问题见实际结果核对说明.txt。','',
  '启动：PORT=8746 CUDA_VISIBLE_DEVICES=1 DEMO_WARM=1 DEMO_OUTPUT_DIR=deliverables/FinSec多智能体大型项目真机演示 pi_crypto_agent/live_audit_demo/start.sh',
  '界面：http://127.0.0.1:8746 。远程主机可以SSH转发8746。勾选多智能体协作后上传项目。',
  '重录：DEMO_OUTPUT_DIR=deliverables/FinSec多智能体大型项目真机演示 python3 pi_crypto_agent/live_audit_demo/record_complex.py --url http://127.0.0.1:8746',
  '导出核验：python3 pi_crypto_agent/live_audit_demo/export_large_multi.py','']
 (OUT/'使用与核验说明.txt').write_text('\n'.join(body))
 role_rows=''.join('<tr><td>'+html.escape(ROLE.get(x['role'],x['role']))+'</td><td>'+html.escape(x['task'])+'</td><td>'+str(x['generations'])+' / '+str(x['tool_calls'])+'</td><td>'+html.escape(x['status'])+'</td></tr>' for x in selected['delegation_receipts'])
 files_rows=''.join('<tr><td>'+html.escape(x['file'])+'</td><td>'+str(x['lines'])+'</td><td>'+str(x['functions'])+'</td></tr>' for x in scene['files'])
 historical_rows=''.join('<li>'+html.escape(x['result']['status']+' · '+str(x['result']['subagent_calls'])+'次委派 · '+x['source'])+'</li>' for x in hist)
 metrics=selected['strict_reference_counts'];frame=Path(meta['video']).parent/'最终画面.png'
 if (OUT/'evidence/正式视频画面/03_专家协作验证.png').exists():frame=Path('evidence/正式视频画面/03_专家协作验证.png')
 viewer='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>FinSec千行项目多智能体真机视频</title><style>body{font:15px/1.7 system-ui,sans-serif;max-width:1300px;margin:30px auto;padding:0 22px;background:#f1f5f2;color:#153b30}section{margin:22px 0;padding:24px;background:white;border:1px solid #d0e2d6;border-radius:10px}h1{font-size:25px}h2{font-size:19px}video{width:100%;background:#132a35}table{width:100%;border-collapse:collapse}td,th{padding:8px;text-align:left;border-bottom:1px solid #e0e9e1}a{color:#156c4a}</style><h1>FinSec · 1,187行清算银行项目多智能体协作</h1><section><p>12模块 · 8组功能检查通过 · 原速连续实录 · '+str(selected['delegations'])+'次真实专家委派 · '+str(selected['model_generations'])+'轮生成</p><video controls preload="metadata" poster="'+html.escape(str(frame))+'"><source src="'+video.name+'" type="video/mp4"></video><p><a href="receipts/'+rec['id']+'.json">本轮原始Token与工具回执</a> · <a href="'+html.escape(meta['original_video'])+'">原始连续录屏</a> · <a href="历史多智能体案例索引.txt">历史案例索引</a></p><p>逐位置参考核对：命中'+str(metrics['tp'])+'，额外报告'+str(metrics['fp'])+'，未命中'+str(metrics['fn'])+'。</p></section><section><h2>真实委派记录</h2><table><tr><th>角色</th><th>模型生成的任务</th><th>生成/工具</th><th>状态</th></tr>'+role_rows+'</table></section><section><h2>项目规模与组成</h2><table><tr><th>模块</th><th>行数</th><th>函数/方法</th></tr>'+files_rows+'</table></section><section><h2>历史多智能体记录</h2><ul>'+historical_rows+'</ul></section></html>'
 viewer=viewer.replace('历史案例索引</a></p>','历史案例索引</a> · <a href="视频动作目录.txt">动作时间目录</a> · <a href="实际结果核对说明.txt">实际结果核对说明</a></p>')
 (OUT/'视频回放.html').write_text(viewer)
 target=OUT.with_suffix('.zip')
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for p in sorted(OUT.rglob('*')):
   if not p.is_file() or 'capture' in p.parts or 'uploads' in p.parts or '__pycache__' in p.parts:continue
   z.write(p,p.relative_to(OUT),compress_type=zipfile.ZIP_STORED if p.suffix.lower() in {'.mp4','.webm','.png','.jpg'} else zipfile.ZIP_DEFLATED)
  assert z.testzip() is None
 print(json.dumps(selected,ensure_ascii=False,indent=2));print('Saved',target)


if __name__=='__main__':main()
