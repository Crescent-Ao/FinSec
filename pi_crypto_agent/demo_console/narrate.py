"""Add local Mandarin narration at actual recording markers. Keep the original image track."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave
import sys
from piper import PiperVoice, SynthesisConfig

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec实机演示/videos'
FF=os.environ['FFMPEG']
VOICE=os.environ['PIPER_MODEL']
scripts={
'compound':[('start','这是一笔按年计息的复利存款。'),('click','智能体根据本金、年利率和期限，生成计算器的参数。'),('result','工具返回的数值已经通过独立核验。'),('tool','这里可以查看实际算式。六次方对应六个计息年度。'),('receipt','五万元本金，到期本利和为六万五千一百一十三元零一分。')],
'drawdown':[('start','这次核对四期资产净值的最大回撤。'),('click','智能体向金融表格工具传入四期净值。'),('result','工具已经返回最大回撤。'),('tool','从一百一十二跌到九十八，是这组数据中最大的峰谷跌幅。'),('receipt','工具返回负零点一二五。界面同时显示百分数，负百分之十二点五。')],
'audit':[('start','两个文件都用了同一种摘要算法。'),('click','先审查口令存储。智能体请求整文件复核，框架先扫描候选。'),('second','接着审查旧备份校验。工具顺序相同，代码用途不同。'),('result','两份文件的结果都通过了规则和行号核验。'),('first_review','第一份源码用于保存口令。模型复核后，在第三行报告弱摘要。'),('last_review','第二份只用于旧备份校验。这个样例的最终发现为空。')]
}
def stamp(t):
    n=int(round(t*1000));return f'{n//3600000:02}:{n//60000%60:02}:{n//1000%60:02},{n%1000:03}'
def dur(p):
    text=subprocess.run([FF,'-i',str(p)],stderr=subprocess.PIPE,text=True).stderr
    h,m,s=re.search(r'Duration: (\d+):(\d+):([\d.]+)',text).groups();return int(h)*3600+int(m)*60+float(s)
def main():
    voice=PiperVoice.load(VOICE)
    for manifest in sorted(OUT.glob('0*.json')):
        m=json.loads(manifest.read_text());sc=m['scenario']
        if 'capture_markers' not in m or sc not in sys.argv[1:] and sys.argv[1:]:continue
        rec=json.loads((OUT/m['receipt']).read_text());ev=rec['events'];marks=m['capture_markers'];ts={'start':.2,'click':marks['click']+.55,'result':marks['result']+.15}
        if sc=='audit':
            files=[x for x in ev if x['stage']=='file']
            reviews=[x for x in ev if x['stage']=='receipt' and x['detail']['name']=='review_file']
            ts.update(second=marks['click']+files[-1]['ms']/1000+.15,first_review=marks['event_'+str(reviews[0]['n'])],last_review=marks['event_'+str(reviews[-1]['n'])])
        else:
            for stage in ['tool','receipt']:
                ts[stage]=marks['event_'+str(next(x for x in ev if x['stage']==stage)['n'])]
        p=OUT/m['video'];length=dur(p);sr=voice.config.sample_rate
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);track=bytearray(int(length*sr)*2);subs=[]
            cues=scripts[sc]
            for i,(key,words) in enumerate(cues):
                offset=ts[key];stop=ts[cues[i+1][0]]-.08 if i+1<len(cues) else length-.1
                wav=folder/'phrase.wav'
                with wave.open(str(wav),'wb') as w:
                    voice.synthesize_wav(words,w,syn_config=SynthesisConfig(length_scale=.94,volume=.86))
                with wave.open(str(wav),'rb') as w: seconds=w.getnframes()/w.getframerate()
                speed=max(1,seconds/max(.3,stop-offset));raw=subprocess.check_output([FF,'-loglevel','error','-i',str(wav),'-af',f'atempo={speed:.4f}','-f','s16le','-ar',str(sr),'-ac','1','-'])
                start=int(offset*sr)*2;span=min(len(raw),int((stop-offset)*sr)*2)
                track[start:start+span]=raw[:span];subs.append(f'{i+1}\n{stamp(offset)} --> {stamp(offset+span/(2*sr))}\n{words}\n')
            voicepath=folder/'commentary.wav'
            with wave.open(str(voicepath),'wb') as w:w.setparams((1,2,sr,0,'NONE','not compressed'));w.writeframes(track)
            target=p.with_suffix('.mux.mp4')
            subprocess.run([FF,'-loglevel','error','-y','-i',str(p),'-i',str(voicepath),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','96k','-movflags','+faststart',str(target)],check=True)
            target.replace(p);p.with_suffix('.srt').write_text('\n'.join(subs)+'\n')
            m['narration']='Mandarin, locally synthesized from verified event timings';m['seconds']=length;manifest.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
            print(sc,round(length,2),'s,',len(subs),'cues',flush=True)
if __name__=='__main__':main()
