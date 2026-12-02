"""Make a browser-only evidence viewer and verify the three illustrated runs."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'deliverables/FinSec实机演示'
style="""
*{box-sizing:border-box}body{margin:0;background:#f1f4ef;color:#1a3c33;font:16px/1.6 "Noto Sans CJK SC","Microsoft YaHei",sans-serif}header{background:#173a33;color:white;padding:17px max(4vw,24px);display:flex;align-items:center;gap:22px}header b{font:700 27px system-ui;color:#b4e7b3}main{max-width:1180px;margin:28px auto;padding:0 20px}button{font:inherit;cursor:pointer;color:#285743;background:white;border:1px solid #c7d8c8;border-radius:6px;padding:7px 15px}.active{background:#1c634f;color:white}nav{display:flex;gap:9px;flex-wrap:wrap}h1{font-family:"Noto Serif CJK SC",serif;margin:13px 0 7px}p{margin:5px 0 12px}video{width:100%;background:#16342c;border-radius:9px;display:block}.grid{display:grid;grid-template-columns:1.45fr 1fr;gap:15px;align-items:start}.panel{border:1px solid #cbd9ce;background:#fff;border-radius:9px;padding:17px;min-width:0}h2{font-size:15px;margin:0 0 10px}ul{list-style:none;padding:0;margin:0;max-height:290px;overflow:auto}li button{width:100%;border:0;border-radius:5px;text-align:left;font-size:13px;padding:6px 10px}li span{color:#749381;margin-right:7px}.picked{background:#e4f2e3}.caption{background:#193c32;border-radius:6px;color:#f4f7ec;padding:11px 15px;margin:12px 0;white-space:pre-line}pre{background:#f3f6f0;overflow:auto;max-height:260px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.55 monospace;padding:10px}small,a{color:#517664}.proof{padding-top:14px}a{margin-right:15px}.flag{font-size:12px;background:#dcefdc;padding:4px 10px;border-radius:12px}strong{font-weight:650}@media(max-width:820px){.grid{grid-template-columns:1fr}}
"""
js="""
const data=JSON.parse(document.querySelector('#data').textContent), titles={compound:'复利终值',drawdown:'最大回撤',audit:'摘要用途审计'};
const $=id=>document.getElementById(id);let current;
function show(r){
 current=r;document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.key===r.scenario));
 $('title').textContent=titles[r.scenario];$('task').textContent=r.prompt;$('video').src='videos/'+r.video;
 $('video').poster='videos/'+r.video.replace('.mp4','.png');$('video').load();
 $('result').textContent=r.answer;$('stats').textContent=r.model_generations+' 次生成 · '+r.tool_calls+' 次工具调用 · '+(r.duration_ms/1000).toFixed(2)+' 秒';
 $('receipt').href='receipts/'+r.id+'.json';$('date').textContent=new Date(r.at).toLocaleString('zh-CN')+' · '+r.id.slice(0,8);
 $('list').replaceChildren();r.events.forEach((e,i)=>{const li=document.createElement('li'),b=document.createElement('button');
 b.textContent=e.n+'　'+ e.title+'　　+'+(e.ms/1000).toFixed(2)+' s';b.onclick=()=>detail(i);li.append(b);$('list').append(li)});detail(r.events.length-1);
}
function detail(i){const e=current.events[i];$('text').textContent=e.narration;$('raw').textContent=JSON.stringify(e.detail,null,2);
 [...$('list').querySelectorAll('button')].forEach((b,j)=>b.classList.toggle('picked',i===j));}
for(const r of data){const b=document.createElement('button');b.textContent=titles[r.scenario];b.dataset.key=r.scenario;b.onclick=()=>show(r);$('nav').append(b)}show(data[0]);
"""
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ff=os.environ.get('FFMPEG','ffmpeg')
    docs=[]; proofs=[];files=[]
    baseline=json.loads((ROOT/'outputs/finsec_v2_20261127/pi_mas_v2_upgraded/pi_mas_summary.json').read_text())['model_identity']
    for f in sorted((OUT/'videos').glob('0*.json')):
        m=json.loads(f.read_text());p=f.parent/m['video'];receipt=f.parent/m['receipt'];r=json.loads(receipt.read_text())
        assert r['id']==m['id'] and r['identity']==baseline and r['gpu'] and r['outcome']=='verified' and all(c['pass'] for c in r['checks'])
        streams=subprocess.run([ff,'-i',str(p)],stderr=subprocess.PIPE,text=True).stderr
        assert all(x in streams for x in ['Video: h264','1440x900','Audio: aac'])
        subprocess.run([ff,'-v','error','-i',str(p),'-f','null','-'],check=True)
        checks=r['checks']
        docs.append({**{k:r[k] for k in ['id','at','prompt','scenario','events','tool_calls','model_generations','duration_ms','answer']},'video':p.name})
        proofs.append({'scenario':r['scenario'],'run_id':r['id'],'model_identity_matches_frozen_benchmark':True,'gpu_observed':True,'generations':r['model_generations'],'tool_internal_forwards':r['tool_model_forwards'],'tool_calls':r['tool_calls'],'checks':checks,'video_seconds':m['seconds'],'video_sha256':digest(p),'receipt_sha256':digest(receipt),'video_decoded':True,'narration':'普通话合成旁白与中文字幕'})
        files.extend([p,p.with_suffix('.srt'),p.with_suffix('.png'),f,receipt.resolve()])
    assert len(docs)==3
    safe=json.dumps(docs,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FinSec 实机演示回放</title><style>'''+style+'''</style><header><b>FinSec</b>实机演示回放</header><main><nav id="nav"></nav><h1 id="title"></h1><p id="task"></p><div class="grid"><div><video id="video" controls playsinline preload="metadata"></video><section class="panel proof"><span class="flag">独立核验通过</span><p><strong id="result"></strong></p><small id="stats"></small><br><small id="date"></small><p><a id="receipt">本轮原始回执 ↗</a></p></section></div><section class="panel"><h2>本轮事件 · 点选核对</h2><ul id="list"></ul><p class="caption" id="text"></p><details><summary>原始事件字段</summary><pre id="raw"></pre></details></section></div></main><script type="application/json" id="data">'''+safe+'''</script><script>'''+js+'''</script></html>'''
    viewer=OUT/'演示回放.html';viewer.write_text(html)
    proof=OUT/'实机核验.json';proof.write_text(json.dumps(proofs,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(OUT.parent/'FinSec实机演示.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in [viewer,proof,OUT/'使用说明.md',*files]:z.write(p,p.relative_to(OUT))
        for p in HERE.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,Path('pi_crypto_agent/demo_console')/p.relative_to(HERE))
    print([(p['scenario'],p['video_seconds']) for p in proofs])
if __name__=='__main__':main()
