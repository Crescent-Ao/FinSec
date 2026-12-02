"""Continuously record a fresh upload and autonomous run, at actual elapsed time.

No historic replay, fake model typing, time compression, or replacement results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec金融密码学Agent真机演示'
SCENES={
 'hash_bad':('01_银行口令存储审计','bank_login.py','题目一：审查银行账户登录模块，核对口令处理的密码学用法，报告真实问题、源码位置与修复建议。'),
 'ecb_bad':('02_支付记录加密审计','payment_record_cipher.py','题目二：审查支付记录的加密模块，核对所用分组模式和业务用途，报告问题位置、证据与修复建议。'),
 'hash_good':('03_备份校验用途审计','backup_checksum.py','题目三：审查备份文件校验模块，结合实际用途判断密码学调用是否应报告问题，并给出带源码依据的结论。'),
}


def stamp(seconds):
 n=max(0,round(seconds*1000));return f'{n//3600000:02}:{n//60000%60:02}:{n//1000%60:02},{n%1000:03}'


def duration(ffmpeg,path):
 result=subprocess.run([ffmpeg,'-i',str(path)],capture_output=True,text=True)
 h,m,s=re.search(r'Duration: (\d+):(\d+):([\d.]+)',result.stderr).groups()
 return int(h)*3600+int(m)*60+float(s)


def check_record(record):
 assert record['output_origin']=='model_text',record['output_origin']
 assert record['gpu'] and record['identity']['precision']=='nf4'
 assert record['no_forced_first_tool'] and record['no_frontend_typing'] and record['no_history_replay']
 assert record['source_unchanged'] and record['stream_matches_generated_output']
 assert record['model_generations']>=2 and record['tool_calls']>=1
 assert record['status']=='completed',(record['error'],record['format_error'],record['final_text'])
 for g in record['generations']:
  assert len(g['token_ids'])==g['completion_tokens']>0
  assert g['raw_text']==g['stream_text']
  assert g['token_events'][0]['ms']<g['token_events'][-1]['ms']<g['ended_ms']
 assert record['result']['total_tool_calls']==record['tool_calls']


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--url',default='http://127.0.0.1:8742');ap.add_argument('scenes',nargs='*',default=list(SCENES));args=ap.parse_args()
 ff=os.environ.get('FFMPEG') or '/tmp/finsec-demo-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
 for case in args.scenes:assert case in SCENES,case
 status=json.load(urlopen(args.url+'/status'));assert status['ready'] and not status['busy'],status
 with sync_playwright() as driver,tempfile.TemporaryDirectory(prefix='finsec-live-record-') as folder:
  browser=driver.chromium.launch()
  for case in args.scenes:
   stem,filename,prompt=SCENES[case];captions=[];errors=[];markers={};origin=time.monotonic()
   context=browser.new_context(viewport={'width':1920,'height':1080},record_video_dir=folder,
      record_video_size={'width':1920,'height':1080},locale='zh-CN',timezone_id='Asia/Shanghai',device_scale_factor=1)
   page=context.new_page();page.on('pageerror',lambda error:errors.append(str(error)))
   page.expose_binding('captureSubtitle',lambda source,text:captions.append({'seconds':time.monotonic()-origin,'text':text}))
   page.add_init_script('''document.addEventListener('DOMContentLoaded',()=>{
     const subtitle=document.getElementById('subtitle');let previous='';
     const observer=new MutationObserver(()=>{const text=subtitle.textContent;if(text!==previous){previous=text;window.captureSubtitle(text);}});
     observer.observe(subtitle,{childList:true,subtree:true,characterData:true});
   });''')
   page.goto(args.url,wait_until='networkidle');page.evaluate('document.fonts.ready')
   page.locator('#task').fill(prompt);page.wait_for_timeout(4200)
   page.locator('#file').set_input_files(str(OUT/'examples'/filename));page.wait_for_timeout(2000)
   markers['upload_click']=time.monotonic()-origin;page.locator('#upload').click();page.wait_for_function('!!document.body.dataset.uploaded')
   markers['upload_complete']=time.monotonic()-origin;page.wait_for_timeout(2200)
   markers['run_click']=time.monotonic()-origin;page.locator('#run').click()
   print('LIVE',case,'upload',page.locator('body').get_attribute('data-uploaded'),flush=True)
   page.wait_for_function('!!document.body.dataset.finished || !!document.body.dataset.error',timeout=600000)
   markers['run_complete']=time.monotonic()-origin
   runid=page.locator('body').get_attribute('data-finished')
   if not runid:raise RuntimeError(page.locator('body').get_attribute('data-error'))
   record=json.load(urlopen(args.url+'/receipts/'+runid+'.json'))
   print('RESULT',case,runid,record['status'],record['model_generations'],record['tool_calls'],record['total_completion_tokens'],record['findings'],flush=True)
   page.wait_for_timeout(1800)
   if not page.locator('#result-panel').is_hidden():
    page.locator('#result-panel').scroll_into_view_if_needed()
    page.evaluate('window.scrollTo(0,document.documentElement.scrollHeight)')
   page.wait_for_timeout(6500)
   page.screenshot(path=str(OUT/'videos'/(stem+'.png')))
   markers['capture_end']=time.monotonic()-origin
   video=page.video;context.close();original=video.path()
   webm=OUT/'videos'/(stem+'.原始连续录屏.webm');video.save_as(str(webm))
   mp4=OUT/'videos'/(stem+'.mp4')
   subprocess.run([ff,'-hide_banner','-loglevel','error','-y','-i',str(webm),'-c:v','libx264','-preset','veryfast',
      '-threads','3','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],check=True)
   seconds=duration(ff,mp4);assert abs(seconds-markers['capture_end'])<3,(seconds,markers)
   cues=[]
   for i,cue in enumerate(captions):
    begin=min(seconds,cue['seconds']);end=min(seconds,captions[i+1]['seconds'] if i+1<len(captions) else seconds)
    if end>begin:cues.append(f'{len(cues)+1}\n{stamp(begin)} --> {stamp(end)}\n{cue["text"]}\n')
   (OUT/'videos'/(stem+'.srt')).write_text('\n'.join(cues)+'\n')
   manifest={'case':case,'run_id':runid,'video':mp4.name,'original_recording':webm.name,'receipt':'../receipts/'+runid+'.json',
      'recording':'continuous Chromium recording of fresh upload, true streaming generation and actual tool execution',
      'speed':1,'cuts':0,'markers':markers,'seconds':seconds,'width':1920,'height':1080,
      'video_sha256':hashlib.sha256(mp4.read_bytes()).hexdigest(),'caption_count':len(cues),'browser_errors':errors}
   (OUT/'videos'/(stem+'.json')).write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
   assert not errors,errors;check_record(record)
  browser.close()


if __name__=='__main__':main()
