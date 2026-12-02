import {sourceLines} from './source_lines.mjs';
const $=id=>document.getElementById(id);
const make=(tag,cls,text)=>{const x=document.createElement(tag);if(cls)x.className=cls;if(text!==undefined)x.textContent=text;return x;};
let file,uploaded,busy=false,start=0,events=[],record=null,scoreCount=0;
let selectedFiles=[],activeSource;
const generations=new Map(),tools=new Map();
const delegations=new Map();
const roleLabels={coordinator:'协调者',crypto_auditor:'密码学审计专家',security_verifier:'安全验证专家',finance_analyst:'金融分析专家',code_engineer:'代码工程专家'};
window.liveCaptionLog=[];
function caption(text,event){$('subtitle').textContent=text;window.liveCaptionLog.push({at:performance.now(),text,event:event?.n});if(event)$('event-time').textContent='事件 '+event.n+' · +'+(event.ms/1000).toFixed(2)+' s';}
function state(text,cls=''){$('state').textContent=text;$('state').className='state '+cls;}
function scroll(node){node.scrollTop=node.scrollHeight;}
function lock(value){busy=value;$('file').disabled=value;$('upload').disabled=value||!file;$('run').disabled=value||!uploaded;$('task').disabled=value;$('multi-agent').disabled=value;}
function totalTokens(){return [...generations.values()].reduce((n,g)=>n+g.count,0);}
function reset(){events=[];record=null;scoreCount=0;generations.clear();tools.clear();delegations.clear();$('delegations').replaceChildren();$('delegation-count').textContent='0 次真实委派';$('stream').replaceChildren();$('tools').replaceChildren();$('result-panel').hidden=true;$('tokens').textContent='0 tokens';$('tools-count').textContent='0 次工具调用';$('score-count').textContent='0 次内部评分';delete document.body.dataset.finished;delete document.body.dataset.error;}
$('multi-agent').onchange=()=>{$('collaboration-panel').hidden=!$('multi-agent').checked;document.body.classList.toggle('multi-agent',$('multi-agent').checked);};
function source(code){const rows=sourceLines(code);$('source').replaceChildren();rows.forEach((line,i)=>{const row=make('div','line');row.dataset.line=i+1;row.append(make('span','line-number',i+1),make('code','',line));$('source').append(row);});$('line-count').textContent=rows.length+' 行 · '+rows.filter(x=>x.trim()).length+' 非空行';}
function selectSource(filename,line){
 const entry=selectedFiles.find(x=>x.filename===filename);if(!entry)return;
 if(activeSource!==filename){activeSource=filename;$('source-select').value=filename;$('source-name').textContent=filename;source(entry.content);const info=uploaded?.files?.find(x=>x.filename===filename);$('fingerprint').textContent=info?'SHA-256 '+info.sha256:'本地预览 · '+entry.bytes+' bytes';}
 if(line){const row=$('source').querySelector('[data-line="'+line+'"]');if(row){$('source').querySelectorAll('.focus').forEach(x=>x.classList.remove('focus'));row.classList.add('focus');$('source').scrollTop=Math.max(0,row.offsetTop-$('source').offsetTop-70);}}
}
$('source-select').onchange=()=>selectSource($('source-select').value);
function report(findings,valid,error){
 $('result-panel').hidden=false;$('findings').replaceChildren();$('result-check').textContent=valid?'格式与源码位置校验通过':error||'尚未核验';
 if(valid&&!findings.length)$('findings').append(make('div','no-findings','模型本轮未确认密码学问题，最终 findings 为空。'));
 for(const f of findings){const row=make('div','finding'),text=make('div'),link=make('button','source-link',f.file+' · 第 '+f.line+' 行');link.onclick=()=>selectSource(f.file,f.line);text.append(link,make('p','',f.reason),make('p','','修复建议：'+f.fix));row.append(make('strong','',f.rule_id),text);$('findings').append(row);if(f.file===activeSource)$('source').querySelector('[data-line="'+f.line+'"]')?.classList.add('hit');}
}
function event(e){
 events.push(e);document.body.dataset.lastEvent=e.type;
 if(['generation_start','generation_end','delegation_start','delegation_end','delivery_feedback','model_final','validation','error'].includes(e.type))window.dispatchEvent(new CustomEvent('finsec-runtime',{detail:{type:e.type,role:e.role,child_role:e.child_role,generation:e.generation,ms:e.ms,arguments:e.arguments,status:e.result?.status,tool_calls:e.result?.tool_calls,error:e.error||e.result?.error,completion_tokens:e.completion_tokens,text_head:e.type==='generation_end'?e.text.slice(0,60):undefined}}));
 if(e.caption)caption(e.caption,e);
 if(e.type==='generation_start'){
  const role=roleLabels[e.role]||'Agent';$('active-role').textContent=role+'正在执行';
  const item=make('section','generation generating');item.dataset.generation=e.generation;
  const head=make('div','genhead'),label=make('span','',role+' · 第 '+e.generation+' 轮'),count=make('span','','0 tokens');head.append(label,count);
  const pre=make('pre');item.append(head,pre);$('stream').append(item);generations.set(e.generation,{item,pre,label,countNode:count,count:0});$('generation-count').textContent='第 '+e.generation+' 轮';scroll($('stream'));
 }else if(e.type==='token'){
  const g=generations.get(e.generation);if(!g)throw Error('缺少生成开始事件');
  // Direct backend snapshots, never replayed or animated by a frontend timer.
  g.pre.textContent=e.text;g.count=e.token_index;g.countNode.textContent=g.count+' tokens';$('tokens').textContent=totalTokens()+' tokens';scroll($('stream'));
 }else if(e.type==='stream_end'){
  const g=generations.get(e.generation);g.pre.textContent=e.text;g.item.classList.remove('generating');scroll($('stream'));
 }else if(e.type==='generation_end'){
  const g=generations.get(e.generation);g.label.textContent=g.label.textContent.replace(' · 生成完成','')+' · 生成完成';g.countNode.textContent=e.completion_tokens+' tokens';
 }else if(e.type==='delegation_start'){
  const row=make('div','delegation');row.dataset.delegationId=e.delegation_id;
  const head=make('div'),status=make('span','delegate-state','执行中');head.append(make('strong','',roleLabels[e.child_role]||e.child_role),status);
  row.append(head,make('p','',e.arguments.task));$('delegations').append(row);delegations.set(e.delegation_id,{row,status});$('delegation-count').textContent=delegations.size+' 次真实委派';
  if(e.evidence_handoff?.length)row.append(make('div','handoff','已交接 '+e.evidence_handoff.map(x=>x.file+' · '+x.findings.length+' 条静态发现').join('；')));
 }else if(e.type==='delegation_end'){
  const entry=delegations.get(e.delegation_id);if(entry){entry.status.textContent=e.result.error?'子任务失败':'回执已返回';entry.row.classList.add(e.result.error?'failed':'returned');const details=make('details');details.append(make('summary','',e.result.model_calls+' 轮生成 · '+e.result.tool_calls+' 次工具 · 查看子任务报告'),make('pre','',e.result.final_answer));entry.row.append(details);}
  $('active-role').textContent='协调者恢复执行';
 }else if(e.type==='tool_start'){
  if(e.arguments.path){selectSource(e.arguments.path,e.arguments.line||e.arguments.start_line);$('source-action').textContent='Agent 正在 '+e.name+' · '+e.arguments.path+(e.arguments.line?' : '+e.arguments.line:'');}
  const card=make('article','tool');card.dataset.toolIndex=e.index;
  const head=make('div','toolhead'),status=make('em','','执行中');head.append(make('strong','',e.name),status);
  const origin=make('div','origin',(roleLabels[e.role]||'Agent')+' · '+(e.origin==='review_preflight'?'复核工具的前置步骤':'本轮实际请求'));
  card.append(head,origin,make('pre','',JSON.stringify(e.arguments,null,2)));$('tools').append(card);tools.set(e.index,{card,status,args:e.arguments});$('tools-count').textContent=tools.size+' 次工具调用';scroll($('tools'));
 }else if(e.type==='score_start'){
  const tool=tools.get(e.tool_index);const note=make('div','score','本地模型内部评分 '+e.score_index+' · 计算中');note.dataset.score=e.score_index;tool?.card.append(note);scroll($('tools'));
 }else if(e.type==='score_end'){
  scoreCount++;$('score-count').textContent=scoreCount+' 次内部评分';
  const item=tools.get(e.tool_index)?.card.querySelector('[data-score="'+e.score_index+'"]');
  if(item)item.textContent='评分 '+e.score_index+' 返回 · A '+e.scores.A.toFixed(3)+' / B '+e.scores.B.toFixed(3);scroll($('tools'));
 }else if(e.type==='tool_end'){
  const t=tools.get(e.tool_index);t.status.textContent=e.result.error?'返回错误':'已返回';const details=make('details');details.open=true;details.append(make('summary','','本次实际返回'),make('pre','',JSON.stringify(e.result,null,2)));t.card.append(details);scroll($('tools'));
  if(e.name==='read_file')$('source-action').textContent='已读取 '+e.result.path+' · 后端核对 '+e.result.total_lines+' 行';
  if(e.name==='verify_crypto_poc')t.status.textContent=({behavior_observed:'已观察到实际行为',timing_observed:'已记录耗时',inconclusive:'未取得确定观察',not_applicable:'此项不适用'})[e.result.poc_status]||e.result.poc_status;
 }else if(e.type==='tool_error'){
  const t=tools.get(e.tool_index);t.status.textContent='失败';t.card.append(make('pre','',e.error));
 }else if(e.type==='validation')report(e.findings||[],e.valid,e.error);
 else if(e.type==='error'){state('执行中断','error');}
}
$('file').addEventListener('change',async()=>{
 if(busy)return;const list=[...$('file').files];file=list[0];uploaded=null;activeSource=null;$('upload').disabled=!file;$('run').disabled=true;
 if(!file)return;selectedFiles=await Promise.all(list.map(async f=>({filename:f.name,content:await f.text(),bytes:f.size})));
 $('source-select').replaceChildren(...selectedFiles.map(x=>new Option(x.filename,x.filename)));$('source-select').hidden=list.length<2;
 $('filename').textContent=list.length===1?file.name:list.length+' 个项目文件';selectSource(file.name);$('upload-state').textContent=list.length+' 文件 · '+selectedFiles.reduce((n,x)=>n+sourceLines(x.content).length,0)+' 行';state('待上传');caption('已选择完整源码，点击上传后交给本地 Agent 自主审计。');
});
$('upload').onclick=async()=>{
 if(!file||busy)return;lock(true);state('上传中','busy');
 try{const res=selectedFiles.length>1?await fetch('/upload-project',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({files:selectedFiles})}):await fetch('/upload',{method:'POST',headers:{'Content-Type':'application/octet-stream','X-Filename':encodeURIComponent(file.name)},body:await file.arrayBuffer()});const data=await res.json();if(!res.ok)throw Error(data.error);uploaded=data;const current=activeSource;activeSource=null;selectSource(current);$('upload-state').textContent='已上传 '+data.files.length+' 文件 · '+data.total_lines+' 行';$('session').textContent='上传记录 '+data.id;state('上传完成','ok');caption('源码已真实上传。Agent 将自行取得文件、上下文及工具证据。');document.body.dataset.uploaded=data.id;}
 catch(error){state('上传失败','error');caption(error.message);}finally{lock(false);}
};
$('run').onclick=async()=>{
 if(!uploaded||busy)return;reset();start=performance.now();lock(true);state('审计执行中','busy');
 try{
  const res=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({upload_id:uploaded.id,instruction:$('task').value,multi_agent:$('multi-agent').checked})});
  if(!res.ok)throw Error((await res.json()).error);
  const reader=res.body.pipeThrough(new TextDecoderStream()).getReader();let buffer='';
  while(true){const {value,done}=await reader.read();if(done)break;buffer+=value;let index;
   while((index=buffer.indexOf('\n'))>=0){const msg=JSON.parse(buffer.slice(0,index));buffer=buffer.slice(index+1);
    if(msg.type==='event'){$('session').textContent='本轮 '+msg.id+' · '+new Date(msg.at).toLocaleTimeString('zh-CN',{hour12:false});event(msg.event);}
    else if(msg.type==='done'){record=msg.record;window.lastLiveRecord=record;document.body.dataset.finished=record.id;document.body.dataset.outcome=record.status;$('receipt').href='/receipts/'+record.id+'.json';state(record.status==='completed'?'审计结束':'运行未通过',record.status==='completed'?'ok':'error');caption(record.status==='completed'?'本轮自主审计已结束，结果与完整 Token、工具回执均已保存。':'本次运行未完成，保留所有真实输出及错误。');}
    else if(msg.type==='fatal')throw Error(msg.error);
   }
  }
  if(!record)throw Error('连接结束但未收到完整回执');
 }catch(error){state('执行未完成','error');caption(error.message);document.body.dataset.error=error.message;}
 finally{lock(false);}
};
setInterval(()=>{if(!busy||!start)return;const elapsed=(performance.now()-start)/1000;$('elapsed').textContent=String(Math.floor(elapsed/60)).padStart(2,'0')+':'+(elapsed%60).toFixed(1).padStart(4,'0');},100);
async function status(){try{const s=await(await fetch('/status')).json();$('connection').textContent=s.ready?'本地模型已就绪':s.warming?'本地模型加载中':'本地推理服务';$('connection-dot').className=s.ready?'ready':'';if(!busy)$('run').disabled=!uploaded||s.warming||s.busy;}catch{$('connection').textContent='服务尚未连接';}}
status();setInterval(status,5000);
