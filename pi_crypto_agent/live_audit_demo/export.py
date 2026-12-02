"""Verify true recordings and collect the source, receipts and playback files."""
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

from record import check_record,duration

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec金融密码学Agent真机演示'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def native_tool(text):
 match=re.search(r'<function=([A-Za-z_][A-Za-z_0-9]*)>([\s\S]*?)</function>',text)
 if match:
  args={}
  for name,value in re.findall(r'<parameter=([^>]+)>([\s\S]*?)</parameter>',match[2]):
   value=value.strip()
   try:args[name]=json.loads(value)
   except ValueError:args[name]=value
  return match[1],args
 match=re.search(r'<tool_call>\s*({[\s\S]*?})\s*</tool_call>',text)
 if match:
  data=json.loads(match[1]);return data.get('name',data.get('tool')),data.get('arguments',{})
 raise AssertionError('No native tool call found')


def main():
 ff=os.environ.get('FFMPEG') or '/tmp/finsec-demo-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
 subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(Path(__file__).with_name('verify_tokens.py'))],check=True)
 labels={x['id']:x for x in json.loads((OUT/'evidence/recording_examples.json').read_text())}
 frozen=json.loads((ROOT/'outputs/finsec_v2_20261127/pi_mas_v2_upgraded/pi_mas_summary.json').read_text())['model_identity']
 results=[]
 for path in sorted((OUT/'videos').glob('0*.json')):
  manifest=json.loads(path.read_text());run=json.loads((OUT/'receipts'/(manifest['run_id']+'.json')).read_text())
  check_record(run);assert run['identity']==frozen
  label=labels[manifest['case']];assert run['upload']['filename']==label['file']
  assert run['upload']['sha256']==label['sha256']==sha(OUT/'examples'/label['file'])
  got={(x['rule_id'],x['line']) for x in run['findings']};expected={(x['rule_id'],x['line']) for x in label['expected']}
  assert got==expected,(label['file'],got,expected)
  for tool in run['tools']:
   if tool['origin']=='review_preflight':continue
   previous=max((g for g in run['generations'] if g['ended_ms']<=tool['started_ms']),key=lambda g:g['ended_ms'])
   name,args=native_tool(previous['text'])
   assert name==tool['name'] and args==tool['arguments'],(name,args,tool)
  assert label['code'].strip() not in run['generations'][0]['messages'][-1]['content']
  video=OUT/'videos'/manifest['video'];original=OUT/'videos'/manifest['original_recording']
  subprocess.run([ff,'-v','error','-i',str(video),'-f','null','-'],check=True)
  assert abs(duration(ff,video)-duration(ff,original))<.3
  assert manifest['cuts']==0 and manifest['speed']==1 and not manifest['browser_errors']
  results.append({'file':label['file'],'run_id':run['id'],'seconds':manifest['seconds'],
    'model_generations':run['model_generations'],'tokens':run['total_completion_tokens'],
    'tools':[x['name'] for x in run['tools']],'internal_scoring_forwards':run['tool_model_forwards'],
    'findings':run['findings'],'matches_reference_rule_and_line':True,'real_gpu_process':run['gpu'],
    'model_identity_matches_benchmark':True,'final_output_is_model_generated':True,
    'tokens_independently_decoded':True,'all_model_tool_calls_match_generated_arguments':True,
    'source_unchanged':run['source_unchanged'],'continuous_recording':True,'speed':1,'cuts':0,
    'video_sha256':sha(video),'original_webm_sha256':sha(original),
    'receipt_sha256':sha(OUT/'receipts'/(run['id']+'.json'))})
 assert len(results)==3
 (OUT/'真机核验.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
 source=OUT/'source';source.mkdir(exist_ok=True)
 for name in ['finsec_pi_worker.py','cli_finsec_pi.mjs','finsec_pi_agent.mjs','token_stream.py','test_token_stream.py']:
  shutil.copy2(ROOT/'pi_crypto_agent'/name,source/name)
 shutil.copytree(Path(__file__).parent,source/'live_audit_demo',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
 source_hashes={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
 (OUT/'evidence/source_sha256.json').write_text(json.dumps(source_hashes,ensure_ascii=False,indent=2)+'\n')
 note='''FinSec 金融密码学 Agent · 自主审计真机演示

本交付只包含金融密码学源码审计。每段视频均从介绍题目、选择源码并真实上传开始，
记录本地选定模型实时生成 Token、自主请求工具、取得真实返回以及生成最终审计报告。
执行期间不剪辑、不加速、不回放历史事件。中文动作字幕直接来自当前发生的后台事件。

三段输入分别为银行登录口令、支付记录加密和备份非安全校验。
样例源码来自仓库已登记的审计样本，只将文件名改为业务名称，源码字节保持原样。
每个视频另附原始连续 WebM、MP4、中文字幕、截图和原始运行 JSON。
模型原始输出完整保留，包括工具参数、实际返回和最终报告措辞。

真实性核对：
1. 上传文件 SHA-256 与实例工作区、交付样例一致。
2. Token 在 model.generate 的真实逐步回调中发出，保存实际 token ID。
3. 使用本地 tokenizer 独立解码 ID，与流式文本和生成原文逐项比较。
4. Agent 自主选择工具，工具名与参数逐项匹配此前模型生成的原生调用。
5. 最终报告由模型继续生成，未用 review_file 结果替换最终回答。
6. 保存真实 GPU 进程、模型身份、调用顺序、时间戳和源码位置校验。
7. 工具内部 A/B 裁决是实际模型评分，单独显示，未伪装成文字生成。

界面启动（在仓库根目录）：
  CUDA_VISIBLE_DEVICES=1 DEMO_WARM=1 pi_crypto_agent/live_audit_demo/start.sh
本机地址：http://127.0.0.1:8742 。远程工作区可通过 SSH 转发 8742 端口。
选择一个 Python/Java/JS/TS/Go 源码文件，上传后点击“开始自主审计”。
输入文件仅在本次隔离工作区中供审计使用，工具执行返回与本轮 Token 同时显示。

重录：python3 pi_crypto_agent/live_audit_demo/record.py
导出：python3 pi_crypto_agent/live_audit_demo/export.py
录像依赖 Python Playwright + Chromium、FFmpeg。推理使用现有 .venv-eval 和本地权重。
可用 FFMPEG 环境变量指定编码器。已完成视频播放无需推理环境。

真机核验.json 和 evidence/independent_token_decode.json 保存核对结果。
receipts 中还保留初次取景运行，videos 中为最终交付的三段连续实录。
'''
 (OUT/'使用说明.txt').write_text(note)
 cards=[]
 for manifest_path,result in zip(sorted((OUT/'videos').glob('0*.json')),results):
  m=json.loads(manifest_path.read_text());stem=manifest_path.stem
  cards.append('<section><h2>'+html.escape(stem[3:])+'</h2><p>'+html.escape(result['file'])+' · '+str(result['model_generations'])+' 轮生成 · '+str(result['tokens'])+' tokens · '+str(round(result['seconds'],1))+' 秒</p>'
   +'<video controls preload="metadata" poster="videos/'+html.escape(stem)+'.png"><source src="videos/'+html.escape(m['video'])+'" type="video/mp4"></video>'
   +'<p><a href="receipts/'+m['run_id']+'.json">本轮真实回执</a> · <a href="videos/'+html.escape(m['original_recording'])+'">原始连续录屏</a> · <a href="videos/'+html.escape(stem)+'.srt">字幕</a></p></section>')
 viewer='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>FinSec 金融密码学 Agent 真机视频</title><style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:36px auto;background:#f2f5f3;color:#173039;padding:0 24px}h1{font-size:25px}p{color:#54715f;line-height:1.7}section{background:white;padding:22px;margin:28px 0;border:1px solid #d5e2d9;border-radius:12px}h2{font-size:19px}video{width:100%;background:#142a35;border-radius:7px}a{color:#146047}</style><h1>FinSec · 金融密码学 Agent 真机演示</h1><p>以下播放已完成的连续真机录屏：介绍题目 → 实际上传 → 模型实时输出 → 自主工具调用 → 模型最终报告。原速度，无执行片段剪辑。</p>'+''.join(cards)+'</html>'
 (OUT/'视频回放.html').write_text(viewer)
 target=OUT.with_suffix('.zip')
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for p in sorted(OUT.rglob('*')):
   if not p.is_file() or 'initial_capture' in p.parts or 'before_changes' in p.parts:continue
   if 'uploads' in p.parts:continue
   z.write(p,p.relative_to(OUT))
  assert z.testzip() is None
 print(json.dumps([{k:v for k,v in x.items() if k not in ['findings','real_gpu_process']} for x in results],ensure_ascii=False,indent=2))
 print('Bundle:',target)


if __name__=='__main__':main()
