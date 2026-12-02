"""Record each fresh complex audit under its own immutable attempt directory."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import signal
import tempfile
import time
from urllib.request import urlopen
import uuid

from playwright.sync_api import sync_playwright
from record import stamp,duration

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('DEMO_OUTPUT_DIR',str(ROOT/'deliverables/FinSec复杂场景真机演示'))).resolve()


def main():
 def interrupted(signum,frame):raise RuntimeError('录制进程收到终止信号 '+str(signum))
 signal.signal(signal.SIGTERM,interrupted)
 parser=argparse.ArgumentParser();parser.add_argument('cases',nargs='*');parser.add_argument('--url',default='http://127.0.0.1:8742');args=parser.parse_args()
 scenes=json.loads((OUT/'evidence/scenarios.json').read_text());wanted=args.cases or [s['id'] for s in scenes]
 ff=os.environ.get('FFMPEG') or '/tmp/finsec-demo-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
 with sync_playwright() as driver:
  browser=driver.chromium.launch()
  for scene in [s for s in scenes if s['id'] in wanted]:
   status=json.load(urlopen(args.url+'/status'));assert status['ready'] and not status['busy'],status
   attempt=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
   dest=OUT/'videos'/(scene['stem']+'_'+attempt);dest.mkdir(parents=True)
   captions=[];errors=[];markers={};origin=time.monotonic()
   context=browser.new_context(viewport={'width':1920,'height':1080},record_video_dir=str(dest/'capture'),
      record_video_size={'width':1920,'height':1080},locale='zh-CN',timezone_id='Asia/Shanghai')
   page=context.new_page();page.on('pageerror',lambda err:errors.append(str(err)))
   page.expose_binding('captureSubtitle',lambda source,text:captions.append({'seconds':time.monotonic()-origin,'text':text}))
   def capture_runtime(source,event):
    print('RUNTIME',event,flush=True)
    with (dest/'实时角色事件.jsonl').open('a') as log:log.write(json.dumps(event,ensure_ascii=False)+'\n')
   page.expose_binding('captureRuntime',capture_runtime)
   page.add_init_script('''document.addEventListener('DOMContentLoaded',()=>{
    const subtitle=document.getElementById('subtitle');let previous='';new MutationObserver(()=>{
     const text=subtitle.textContent;if(text!==previous){previous=text;window.captureSubtitle(text);}
    }).observe(subtitle,{childList:true,subtree:true,characterData:true});
    window.addEventListener('finsec-runtime',e=>window.captureRuntime(e.detail));});''')
   saved_exception=None;record=None
   try:
    page.goto(args.url,wait_until='networkidle');page.evaluate('document.fonts.ready');page.locator('#task').fill(scene['instruction']);
    page.locator('#task').evaluate('element=>{element.setSelectionRange(0,0);element.scrollTop=0;element.blur()}')
    if scene.get('multi_agent'):page.locator('#multi-agent').check()
    page.wait_for_timeout(5500)
    paths=[str(OUT/f['path']) for f in scene['files']];page.locator('#file').set_input_files(paths)
    page.wait_for_function('document.querySelectorAll("#source .line").length > 0')
    first=scene['files'][0];assert page.locator('#source .line').count()==first['lines']
    page.wait_for_timeout(2300)
    if len(paths)>1:
     for file in scene['files'][1:]:
      page.locator('#source-select').select_option(file['file']);assert page.locator('#source .line').count()==file['lines'];page.wait_for_timeout(1300)
     page.locator('#source-select').select_option(first['file'])
    markers['upload_click']=time.monotonic()-origin;page.locator('#upload').click();page.wait_for_function('!!document.body.dataset.uploaded')
    markers['upload_complete']=time.monotonic()-origin;page.wait_for_timeout(2200)
    markers['run_click']=time.monotonic()-origin;page.locator('#run').click();print('START',scene['id'],attempt,flush=True)
    page.wait_for_function('!!document.body.dataset.finished||!!document.body.dataset.error',timeout=1800000)
    markers['run_complete']=time.monotonic()-origin;rid=page.locator('body').get_attribute('data-finished')
    if not rid:raise RuntimeError(page.locator('body').get_attribute('data-error'))
    record=json.load(urlopen(args.url+'/receipts/'+rid+'.json'))
    print('RESULT',scene['id'],rid,record['status'],'generations',record['model_generations'],'tools',record['tool_calls'],'tokens',record['total_completion_tokens'],flush=True)
    print('DELEGATIONS',record.get('subagent_calls',0),[(x['child_role'],x.get('result',{}).get('status')) for x in record.get('delegations',[])],flush=True)
    for item in record['findings']:print('FINDING',item['file'],item['rule_id'],item['line'],flush=True)
    page.wait_for_timeout(2000)
    if not page.locator('#result-panel').is_hidden():
     page.locator('#result-panel').scroll_into_view_if_needed();page.evaluate('window.scrollTo(0,document.documentElement.scrollHeight)');page.wait_for_timeout(9000)
    page.screenshot(path=str(dest/'最终画面.png'),full_page=False)
    page.screenshot(path=str(dest/'完整页面.png'),full_page=True)
   except Exception as err:
    saved_exception=repr(err);print('CAPTURE_ERROR',saved_exception,flush=True)
    try:page.screenshot(path=str(dest/'中断画面.png'))
    except Exception:pass
   finally:
    markers['capture_end']=time.monotonic()-origin;video=page.video;context.close()
    webm=dest/'原始连续录屏.webm';video.save_as(str(webm))
    mp4=dest/'真机演示.mp4'
    subprocess.run([ff,'-v','error','-y','-i',str(webm),'-c:v','libx264','-preset','veryfast','-threads','3','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],check=True)
    seconds=duration(ff,mp4);cues=[]
    for i,cue in enumerate(captions):
     end=min(seconds,captions[i+1]['seconds'] if i+1<len(captions) else seconds)
     if end>cue['seconds']:cues.append(f'{len(cues)+1}\n{stamp(cue["seconds"])} --> {stamp(end)}\n{cue["text"]}\n')
    (dest/'动作字幕.srt').write_text('\n'.join(cues)+'\n')
    meta={'scenario':scene['id'],'title':scene['title'],'attempt':attempt,'run_id':record['id'] if record else None,
          'video':str(mp4.relative_to(OUT)),'original_video':str(webm.relative_to(OUT)),'seconds':seconds,
          'markers':markers,'speed':1,'cuts':0,'browser_errors':errors,'capture_error':saved_exception,
          'source_lines':{f['file']:f['lines'] for f in scene['files']},'video_sha256':hashlib.sha256(mp4.read_bytes()).hexdigest()}
    (dest/'录屏信息.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    if record:(dest/'本轮回执.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print('SAVED',mp4,'seconds',seconds,flush=True)
   assert saved_exception is None,saved_exception
   assert not errors,errors
  browser.close()


if __name__=='__main__':main()
