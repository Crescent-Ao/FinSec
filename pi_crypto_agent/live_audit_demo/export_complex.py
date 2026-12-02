"""Verify complex live captures and retain every original attempt and receipt."""
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

from record import duration
from export import native_tool

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec复杂场景真机演示'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def key(item):return item['file'],item['rule_id'],item['line']


def inspect(meta,scene):
 record=json.loads((OUT/'receipts'/(meta['run_id']+'.json')).read_text())
 assert record['gpu'] and record['output_origin']=='model_text'
 assert record['no_forced_first_tool'] and record['no_frontend_typing'] and record['no_history_replay']
 assert record['source_unchanged'] and record['stream_matches_generated_output']
 assert record['result']['total_tool_calls']==record['tool_calls']
 sources={x['file']:x for x in scene['files']}
 for file in record['upload']['files']:
  original=OUT/sources[file['filename']]['path']
  uploaded=OUT/'uploads'/record['upload']['id']/'workspace'/file['filename']
  assert sha(original)==sha(uploaded)==file['sha256']
  assert len(original.read_text().splitlines())==file['lines']==meta['source_lines'][file['filename']]
 # No source or reference finding is embedded in the first user request.
 user=record['generations'][0]['messages'][-1]['content']
 for file in sources.values():assert (OUT/file['path']).read_text().strip() not in user
 for tool in record['tools']:
  if tool['origin']=='review_preflight':continue
  previous=max((g for g in record['generations'] if g['ended_ms']<=tool['started_ms']),key=lambda g:g['ended_ms'])
  name,args=native_tool(previous['text'])
  actual={k:v for k,v in tool['arguments'].items() if k!='source_sha256'}
  assert name==tool['name'] and args==actual,(tool['index'],name,args,actual)
  if tool['name']=='read_file':
   file=tool['arguments']['path'];assert tool['result']['total_lines']==sources[file]['lines']
 observed=[x for x in record['tools'] if x['name']=='verify_crypto_poc' and x.get('result',{}).get('poc_status') in ['behavior_observed','timing_observed']]
 # Strict declared locations remain separate from semantic root-cause coverage.
 got={key(x) for x in record['findings']};truth={key(x) for x in scene['expected']};controls={key(x) for x in scene['benign_controls']}
 misses=truth-got;extra=got-truth
 result={'scenario':scene['id'],'title':scene['title'],'run_id':record['id'],'status':record['status'],
   'files':{x['filename']:x['lines'] for x in record['upload']['files']},'seconds':meta['seconds'],
   'generations':record['model_generations'],'completion_tokens':record['total_completion_tokens'],
   'tool_calls':record['tool_calls'],'internal_model_scoring':record['tool_model_forwards'],
   'model_selected_tools':[x['name'] for x in record['tools'] if x['origin']=='model_tool_call'],
   'framework_preflight_calls':sum(x['origin']=='review_preflight' for x in record['tools']),
   'dynamic_observations':[x['result'] for x in observed],
   'strict_finding_counts':{'tp':len(got&truth),'fp':len(extra),'fn':len(misses)},
   'missed_locations':[list(x) for x in sorted(misses)],'extra_locations':[list(x) for x in sorted(extra)],
   'benign_control_alerts':[list(x) for x in sorted(got&controls)],
   'distinct_risk_rules_found':sorted({x['rule_id'] for x in record['findings']}),
   'delivery_feedback_events':sum(x['type']=='delivery_feedback' for x in record['events']),
   'source_and_line_counts_match':True,'tool_arguments_match_model_output':True,
   'stream_matches_actual_tokens':True,'continuous_real_speed_recording':True,
   'video':meta['video'],'original_video':meta['original_video'],'video_sha256':sha(OUT/meta['video']),
   'receipt_sha256':sha(OUT/'receipts'/(record['id']+'.json'))}
 if scene['id']=='reconciliation':
  mechanisms=[{'HARDCODED_KEY'},{'WEAK_HASH'},{'AES_ECB'},{'NONCRYPTO_RANDOM'}]
  result['risk_mechanisms_found']=sum(bool({x['rule_id'] for x in record['findings']}&x) for x in mechanisms)
  result['risk_mechanisms_total']=len(mechanisms)
 return result,record


def main():
 ff=os.environ.get('FFMPEG') or '/tmp/finsec-demo-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
 scenes=json.loads((OUT/'evidence/scenarios.json').read_text());by_id={s['id']:s for s in scenes}
 allmeta=[json.loads(p.read_text()) for p in sorted((OUT/'videos').glob('*/录屏信息.json'))]
 selected=[];history=[];records=[]
 frozen=json.loads((ROOT/'outputs/finsec_v2_20261127/pi_mas_v2_upgraded/pi_mas_summary.json').read_text())['model_identity']
 for meta in allmeta:
  if not meta['run_id']:history.append({'attempt':meta['attempt'],'scenario':meta['scenario'],'status':'capture_error','video':meta['video']});continue
  rec=json.loads((OUT/'receipts'/(meta['run_id']+'.json')).read_text())
  history.append({'run_id':rec['id'],'attempt':meta['attempt'],'scenario':meta['scenario'],'status':rec['status'],'video':meta['video'],
     'error':rec['format_error'] or rec['error']})
 for scene in scenes:
  options=[x for x in allmeta if x['scenario']==scene['id'] and x['run_id'] and not x['capture_error']]
  options=[x for x in options if json.loads((OUT/'receipts'/(x['run_id']+'.json')).read_text())['status']=='completed']
  assert options,scene['id']
  meta=max(options,key=lambda x:x['attempt']);result,rec=inspect(meta,scene)
  assert rec['identity']==frozen
  assert not meta['browser_errors'] and meta['speed']==1 and meta['cuts']==0
  if scene['id']=='reconciliation':assert result['dynamic_observations'],'Expected actual behavior verification'
  video=OUT/meta['video'];raw=OUT/meta['original_video'];subprocess.run([ff,'-v','error','-i',str(video),'-f','null','-'],check=True)
  assert abs(duration(ff,video)-duration(ff,raw))<.3
  short=OUT/(scene['stem']+'.mp4');shutil.copy2(video,short);result['download_video']=short.name
  selected.append(result);records.append(rec)
 # Independently decode token IDs without executing another model forward.
 verify=OUT/'evidence/verify_selected_tokens.py'
 verify.write_text('''from pathlib import Path
import json
from transformers import AutoTokenizer
r=Path(__file__).resolve().parents[1]
root=r.parents[1]
t=AutoTokenizer.from_pretrained(root/'models/Qwen3.5-9B',local_files_only=True)
summary=[]
for item in json.loads((r/'真机核验.json').read_text()):
 rec=json.loads((r/'receipts'/(item['run_id']+'.json')).read_text())
 for g in rec['generations']:
  text=t.decode(g['token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
  assert text==g['raw_text']==g['stream_text']
  assert len(g['token_ids'])==g['completion_tokens']
  assert [x['token_index'] for x in g['token_events']]==list(range(1,g['completion_tokens']+1))
  summary.append({'run_id':rec['id'],'generation':g['index'],'tokens':g['completion_tokens'],'match':True})
(r/'evidence/independent_token_decode.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\\n')
print('Independently verified',len(summary),'generations,',sum(x['tokens'] for x in summary),'actual tokens')
''')
 (OUT/'真机核验.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
 (OUT/'全部录制记录.json').write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n')
 subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(verify)],check=True)
 source=OUT/'source';source.mkdir(exist_ok=True)
 shutil.copytree(Path(__file__).parent,source/'live_audit_demo',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
 for name in ['finsec_pi_agent.mjs','finsec_pi_worker.py','cli_finsec_pi.mjs','token_stream.py','sandbox.py']:
  shutil.copy2(ROOT/'pi_crypto_agent'/name,source/name)
 shutil.copy2(ROOT/'finsec_react_agent/tools.py',source/'finsec_react_tools.py')
 shutil.copy2(ROOT/'finsec_audit_agent/sandbox_poc.py',source/'sandbox_poc.py')
 cards=[]
 for item in selected:
  data=next(s for s in scenes if s['id']==item['scenario']);scene_dir=Path(item['video']).parent
  rows=''.join('<li>'+html.escape(f"{f['file']} · {f['lines']} 行")+'</li>' for f in data['files'])
  metrics=item['strict_finding_counts'];remarks=[]
  if item['scenario']=='reconciliation':remarks.append('实际动态行为：'+html.escape(', '.join(x.get('evidence_tag','') for x in item['dynamic_observations'])))
  if item['extra_locations']:remarks.append('额外告警：'+html.escape(str(item['extra_locations'])))
  if item['missed_locations']:remarks.append('未命中的标注位置：'+html.escape(str(item['missed_locations'])))
  cards.append('<section><h2>'+html.escape(item['title'])+'</h2><ul>'+rows+'</ul><p>'+str(item['generations'])+' 轮生成 · '+str(item['tool_calls'])+' 次实际工具调用 · '+str(item['completion_tokens'])+' tokens · '+str(round(item['seconds'],1))+' 秒</p>'
   +'<video controls preload="metadata" poster="'+html.escape(str(scene_dir/'最终画面.png'))+'"><source src="'+html.escape(item['download_video'])+'" type="video/mp4"></video>'
   +'<p>逐位置参考匹配：找对 '+str(metrics['tp'])+'，多报 '+str(metrics['fp'])+'，未命中 '+str(metrics['fn'])+'。</p><p>'+'<br>'.join(remarks)+'</p>'
   +'<p><a href="receipts/'+item['run_id']+'.json">本轮回执与 Token</a> · <a href="'+html.escape(item['original_video'])+'">原始连续 WebM</a> · <a href="'+html.escape(str(scene_dir/'动作字幕.srt'))+'">动作字幕</a></p></section>')
 hist=''.join('<li>'+html.escape(x['scenario']+' · '+x['status'])+' · <a href="'+html.escape(x['video'])+'">查看保存录像</a></li>' for x in history)
 viewer='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>FinSec 复杂金融密码学场景真机演示</title><style>body{font:15px/1.7 system-ui,sans-serif;background:#f1f5f2;color:#183b32;max-width:1260px;margin:32px auto;padding:0 22px}section{background:white;border:1px solid #d3e2d8;padding:24px;border-radius:12px;margin:24px 0}h1{font-size:25px}h2{font-size:20px}video{width:100%;background:#152c37;border-radius:8px}a{color:#146e4f}p{overflow-wrap:anywhere}</style><h1>FinSec · 复杂金融密码学场景真机演示</h1><p>真实源码与项目上传，模型实时生成，自主选择工具，回执随事件显示。原速度连续录制。原始样例的末尾换行显示已统一，左侧行数与后端实际文件一致。</p>'+''.join(cards)+'<section><h2>全部录制尝试</h2><p>调试与失败记录均保留，下面可查看每次原始录像。</p><ul>'+hist+'</ul></section></html>'
 (OUT/'视频回放.html').write_text(viewer)
 report=['FinSec复杂场景真机验证与视频说明','',
  '原始三行样例已核对：确有3行，旧前端将末尾换行多画一行。现统一Python与前端的splitlines语义，显示总行数、非空行数和真实读取位置。','',
  '本次新增两个场景：115行对账模块，4文件126行支付网关。所有代码是为此次本地验证设计的样例，不是生产银行源码。',
  '单文件包含4类风险及正常MD5、仿真PRNG对照。项目将密钥、IV、PBKDF2次数放在配置文件中，并在调用处检验跨文件语义。参考标注与工具运行分开保存，没有发送给模型。','',
  '对账场景按漏洞机制与逐位置发现分别汇总：同一硬编码密钥的定义和使用是两个标注位置，不把两处算成两类漏洞。项目中固定盐是正常非秘密参数，不应标作硬编码秘密；实际模型的额外告警如实保留。','',
  '真机流程：介绍题目、选择上传、实时Token、原生工具调用、工具实际返回、模型最终报告和源码校验。模型选择的整文件复核包含执行端的哈希前置扫描，表中分别计数。动态验证只报告实际工具观察。',
  '录像不加速、不剪执行片段。每个尝试有独立目录，失败录像不覆盖。旧的三段短样例视频仍保留在 deliverables/FinSec金融密码学Agent真机演示/。','',
  '跨文件首轮产生了模型自己续写的工具文字，该轮校验失败且整段保存。运行时现按assistant回合结束token停止生成，并把真实交付错误反馈给同一Agent继续处理。单候选复核同步读取实际跨文件参数上下文。这些是执行层修正，未训练或更换模型。','',
  '启动：CUDA_VISIBLE_DEVICES=1 DEMO_WARM=1 DEMO_OUTPUT_DIR=deliverables/FinSec复杂场景真机演示 pi_crypto_agent/live_audit_demo/start.sh',
  '网址：http://127.0.0.1:8742，远程主机可用SSH转发8742。',
  '重录：python3 pi_crypto_agent/live_audit_demo/record_complex.py',
  '核验导出：python3 pi_crypto_agent/live_audit_demo/export_complex.py','']
 for x in selected:report.append(json.dumps({k:x[k] for k in ['title','files','seconds','generations','tool_calls','strict_finding_counts','missed_locations','extra_locations']},ensure_ascii=False))
 (OUT/'使用与核验说明.txt').write_text('\n'.join(report)+'\n')
 hashes={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.py','.mjs','.js','.css','.html','.mp4','.webm'] and 'capture' not in p.parts}
 (OUT/'evidence/artifact_sha256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2)+'\n')
 target=OUT.with_suffix('.zip')
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for p in sorted(OUT.rglob('*')):
   if not p.is_file() or 'capture' in p.parts or 'uploads' in p.parts or '__pycache__' in p.parts:continue
   z.write(p,p.relative_to(OUT))
  assert z.testzip() is None
 print(json.dumps(selected,ensure_ascii=False,indent=2));print('Saved bundle',target)


if __name__=='__main__':main()
