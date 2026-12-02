const $=id=>document.getElementById(id);
const scenes={
 compound:['复利终值','金融计算','计算一笔本金在给定年利率和期限下的到期本利和，保留两位小数。'],
 drawdown:['最大回撤','序列分析','给定净值序列 100、112、98、125，计算从阶段最高点到后续低点的最大跌幅。'],
 audit:['摘要用途审计','源码复核','依次审计两个本地样例，核对口令存储与旧备份校验中的 MD5 用途。']
};
const tags={input:'输入',ready:'就绪',model:'推理',generated:'生成',tool:'调用',receipt:'回执',file:'样例',validation:'校验',final:'交付',error:'错误'};
let scenario='compound',events=[],record=null,busy=false,selected=-1,follow=true;
function el(tag,cls,txt){const n=document.createElement(tag);if(cls)n.className=cls;if(txt!==undefined)n.textContent=txt;return n}
function kv(label,v){const n=el('div','kv');n.append(el('span','',label),el('b','',v));return n}
function empty(title,desc){const n=el('div','empty');n.append(el('b','',title),el('span','',desc));return n}
function status(t,state='idle'){$('status').textContent=t;$('status').dataset.state=state}
function reset(k){
 scenario=k;events=[];record=null;selected=-1;follow=true;
 const [title,category,prompt]=scenes[k];$('title').textContent=title;$('category').textContent=category;$('prompt').textContent=prompt;
 $('params').hidden=k!=='compound';$('raw').hidden=true;$('history').value='';
 $('evcount').textContent='0 个事件';$('eventid').textContent='—';$('session').textContent='会话尚未开始';$('elapsed').textContent='';
 $('events').replaceChildren(empty('等待行动','运行后按发生顺序显示。'));
 $('inspector').replaceChildren(empty('等待回执','点选行动可核对对应证据。'));
 $('caplabel').textContent='现场解说';$('caption').textContent='选择任务并运行，查看智能体的实际行动。';
 status('就绪');for(const b of $('scenes').children)b.classList.toggle('active',b.dataset.scene===k);
}
function inspect(i,scroll=false){
 if(!events[i])return;selected=i;
 const ev=events[i],d=ev.detail||{},box=$('inspector');box.replaceChildren(el('div','small','事件 '+String(ev.n).padStart(2,'0')+'  /  '+(tags[ev.stage]||ev.stage)),el('h3','inspect-title',ev.title));
 $('eventid').textContent='+'+(ev.ms/1000).toFixed(2)+' s';
 const code=v=>el('pre','code',typeof v==='string'?v:JSON.stringify(v,null,2));
 if(ev.stage==='final'){
  box.append(el('div','summary',ev.narration));
  for(const c of d.checks||[])box.append(el('div',c.pass?'check':'fail',(c.pass?'✓  ':'×  ')+c.label));
 }else if(ev.stage==='input'){box.append(el('p','',ev.narration))}
 else if(ev.stage==='ready'){box.append(kv('模型','FinSec · Qwen3.5-9B'),kv('本地精度',d.precision),kv('权重指纹',d.adapter?.slice(0,16)),kv('设备进程',d.compute_processes?.map(x=>x.worker_pid).join(', ')||'未取样'))}
 else if(ev.stage==='model'){box.append(kv('本轮生成',d.generation),kv('工具选择',d.required_tool||'审计角色按提示选择'))}
 else if(ev.stage==='generated'){box.append(kv('输入词元',d.prompt_tokens),kv('生成词元',d.completion_tokens))}
 else if(ev.stage==='file'){box.append(kv('样例文件',d.filename),code(d.source))}
 else if(ev.stage==='tool'){box.append(kv('工具',d.name),code(d.arguments))}
 else if(ev.stage==='receipt'){
  const r=d.result;box.append(kv('工具',d.name));
  if(Number.isFinite(r.result))box.append(el('div','summary',String(r.result)));
  if(r.candidates)box.append(kv('匹配候选',r.candidates.length));
  if(r.source_sha256)box.append(kv('源码指纹',r.source_sha256.slice(0,18)));
  if(r.findings){box.append(kv('最终发现',r.findings.length));for(const f of r.findings)box.append(code(f.rule_id+' · '+f.file+':'+f.line+'\n'+f.evidence))}
  if(r.model_forwards!==undefined)box.append(kv('工具内模型前向',r.model_forwards));
  if(r.error)box.append(el('p','fail',r.error));
 }else if(ev.stage==='validation'){box.append(kv('运行状态',d.status),kv('首次格式校验',d.first_pass?'通过':'未通过'),kv('模型前向',d.model_forwards),kv('工具调用',d.tool_calls))}
 else box.append(el('p','',ev.narration));
 const more=el('details');more.append(el('summary','','原始事件数据'),code(d));box.append(more);
 $('caption').textContent=ev.stage==='final'?(record?.outcome==='mismatch'?'实际结果与参考值有差异。请核对事件证据。':ev.narration):ev.narration;
 for(const n of $('events').children)n.classList.toggle('current',Number(n.dataset.i)===i);
 if(scroll)$('events').querySelector('.current')?.scrollIntoView({block:'nearest'});
}
function append(ev){if(!events.length)$('events').replaceChildren();events.push(ev);
 const i=events.length-1,row=el('button','ev');row.dataset.i=i;row.dataset.stage=ev.stage;row.dataset.title=ev.title;
 row.append(el('span','tag '+ev.stage,tags[ev.stage]),el('span','',ev.title),el('span','ts','+'+(ev.ms/1000).toFixed(1)+'s'));
 row.onclick=()=>{follow=false;if(record)$('caplabel').textContent='本轮回执 · 分步解说';inspect(i,true)};$('events').append(row);$('evcount').textContent=events.length+' 个事件';
 if(follow)inspect(i,true);
}
function finish(r,replay=false){
 record=r;document.body.dataset.finished=r.id;document.body.dataset.outcome=r.outcome;
 status((replay?'历史 · ':'')+({verified:'核验通过',mismatch:'核验有差异',failed:'运行失败'}[r.outcome]),r.outcome==='verified'?'ok':'error');
 $('elapsed').textContent='实测 '+(r.duration_ms/1000).toFixed(2)+' s  ·  '+r.model_generations+' 次生成  ·  '+r.tool_calls+' 次工具';
 $('raw').href='/runs/'+r.id+'.json';$('raw').hidden=false;$('caplabel').textContent=replay?'已存会话 · 动作解说':'本轮实测 · 动作解说';if(follow)inspect(events.length-1,true);
}
function lock(flag){busy=flag;$('run').disabled=flag;$('history').disabled=flag;for(const b of $('scenes').children)b.disabled=flag;for(const x of $('params').querySelectorAll('input'))x.disabled=flag}
async function history(){const res=await fetch('/runs');const files=await res.json();$('history').replaceChildren(new Option('选择已保存的会话',''));
 const rows=await Promise.all(files.map(async f=>{const r=await (await fetch('/runs/'+f)).json();return {f,r}}));
 for(const {f,r} of rows.sort((a,b)=>b.r.at.localeCompare(a.r.at)))$('history').append(new Option(scenes[r.scenario][0]+' · '+new Date(r.at).toLocaleTimeString('zh-CN',{hour12:false}),f));
}
$('history').onchange=async e=>{if(busy||!e.target.value)return;const f=e.target.value;const r=await(await fetch('/runs/'+f)).json();reset(r.scenario);if(r.inputs)for(const [k,v] of Object.entries(r.inputs))if($(k))$(k).value=v;$('history').value=f;$('session').textContent='记录 '+r.id.slice(0,8)+'  ·  '+new Date(r.at).toLocaleString('zh-CN');r.events.forEach(append);finish(r,true)};
for(const [i,[k,[title,cat]]] of Object.entries(scenes).entries()){
 const b=el('button');b.dataset.scene=k;const t=el('div');t.append(el('strong','',title),el('small','',cat));b.append(el('span','index','0'+(i+1)),t);b.onclick=()=>{if(!busy){reset(k);delete document.body.dataset.finished}};$('scenes').append(b);
}
$('run').onclick=async()=>{
 if(busy)return;const options=Object.fromEntries(['principal','rate','years'].map(k=>[k,Number($(k).value)]));
 reset(scenario);lock(true);delete document.body.dataset.finished;delete document.body.dataset.outcome;status('实机运行中','busy');
 try{
  const res=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scenario,...options})});
  if(!res.ok)throw Error((await res.json()).error);
  const reader=res.body.pipeThrough(new TextDecoderStream()).getReader();let pending='';
  while(true){const {value,done}=await reader.read();if(done)break;pending+=value;let j;
   while((j=pending.indexOf('\n'))>=0){const m=JSON.parse(pending.slice(0,j));pending=pending.slice(j+1);
    if(m.type==='event'){$('session').textContent='本轮 '+m.id.slice(0,8)+'  ·  '+new Date(m.at).toLocaleString('zh-CN');append(m.event)}else finish(m.record);
   }
  }
  if(!record)throw Error('连接提前结束，未收到最终回执');await history();
 }catch(e){status('运行未完成','error');$('caption').textContent=e.message}finally{lock(false)}
};
reset('compound');history().catch(()=>{});
