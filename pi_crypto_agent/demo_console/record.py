"""Record fresh browser sessions, then inspect selected receipts on screen."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.request import urlopen
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec实机演示'
SCENES={'compound':'01_复利终值','drawdown':'02_最大回撤','audit':'03_摘要用途审计'}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--url',default='http://127.0.0.1:8741');ap.add_argument('scenes',nargs='*',default=list(SCENES));args=ap.parse_args()
    ff=os.environ.get('FFMPEG') or shutil.which('ffmpeg')
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    out=OUT/'videos';out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as driver, tempfile.TemporaryDirectory(prefix='finsec-record-') as tmp:
        browser=driver.chromium.launch()
        for scenario in args.scenes:
            stem=SCENES[scenario]; print('RECORD',scenario,flush=True)
            ctx=browser.new_context(viewport={'width':1440,'height':900},record_video_dir=tmp,record_video_size={'width':1440,'height':900},locale='zh-CN',timezone_id='Asia/Shanghai',device_scale_factor=1)
            time_origin=time.monotonic();markers={}
            def mark(name): markers[name]=round(time.monotonic()-time_origin,3)
            page=ctx.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(args.url,wait_until='networkidle');page.locator('[data-scene="'+scenario+'"]').click()
            page.evaluate('document.fonts.ready');page.wait_for_timeout(1900)
            mark('click');page.locator('#run').click()
            page.wait_for_function('!!document.body.dataset.finished',timeout=300000)
            mark('result');rid=page.locator('body').get_attribute('data-finished')
            record=json.load(urlopen(args.url+'/runs/'+rid+'.json'))
            print('RESULT',rid,record['outcome'],record['answer'],flush=True)
            page.wait_for_timeout(2300)
            pick=[]
            if scenario=='audit':
                for item in record['events']:
                    if item['stage'] in ('file','validation') or (item['stage']=='receipt' and item['detail']['name']=='review_file'):pick.append(item)
            else:
                pick=[item for item in record['events'] if item['stage'] in ('model','tool','receipt')]
            if record['outcome']!='failed':
                for item in [*pick,record['events'][-1]]:
                    page.locator('.ev[data-i="'+str(item['n']-1)+'"]').click()
                    mark('event_'+str(item['n']));page.wait_for_timeout(2600 if scenario=='audit' else 3000)
            page.screenshot(path=str(out/(stem+'.png')))
            video=page.video;ctx.close()
            path_in=video.path()
            tmpvideo=out/(stem+'.part.mp4')
            subprocess.run([ff,'-hide_banner','-loglevel','error','-y','-i',str(path_in),'-c:v','libx264','-preset','veryfast','-threads','3','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(tmpvideo)],check=True)
            assert not errors,errors
            if record['outcome']!='verified' or not record['gpu'] or not record['model_generations']:
                tmpvideo.rename(out/(stem+'.未通过.'+rid[:8]+'.mp4'))
                raise RuntimeError('未通过独立核验，保留实际回执和录像')
            tmpvideo.replace(out/(stem+'.mp4'))
            (out/(stem+'.json')).write_text(json.dumps({'video':stem+'.mp4','receipt':'../receipts/'+rid+'.json','id':rid,'scenario':scenario,'recording':'Chromium live capture, followed by inspection of the same session','capture_markers':markers,'width':1440,'height':900},ensure_ascii=False,indent=2)+'\n')
        browser.close()
if __name__=='__main__': main()
