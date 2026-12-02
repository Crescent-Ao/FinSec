/** A real upload -> autonomous Pi-Agent -> token stream -> tool receipt session. */
import http from 'node:http';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {readFile,writeFile,mkdir,rename} from 'node:fs/promises';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {createWorkerClient} from '../cli_finsec_pi.mjs';
import {runGeneralTask} from '../finsec_pi_agent.mjs';
import {sourceLines} from './public/source_lines.mjs';

const HERE=path.dirname(fileURLToPath(import.meta.url));
const ROOT=path.resolve(HERE,'../..');process.chdir(ROOT);
const OUT=process.env.DEMO_OUTPUT_DIR ? path.resolve(process.env.DEMO_OUTPUT_DIR) : path.join(ROOT,'deliverables/FinSec金融密码学Agent真机演示');
const PORT=Number(process.env.PORT||8742),HOST='127.0.0.1';
const BASE=process.env.FINSEC_BASE||'models/Qwen3.5-9B';
const ADAPTER=process.env.FINSEC_ADAPTER||'models/FinSec';
const PYTHON=process.env.FINSEC_PYTHON||'.venv-eval/bin/python';
for(const dir of ['uploads','receipts'])await mkdir(path.join(OUT,dir),{recursive:true});
const digest=value=>crypto.createHash('sha256').update(value).digest('hex');
let worker=null,identity=null,busy=false,warming=false,releaseTimer;

function release(){clearTimeout(releaseTimer);worker?.close();worker=null;identity=null;}
function keepWarm(){clearTimeout(releaseTimer);releaseTimer=setTimeout(()=>{if(!busy)release()},15*60*1000);releaseTimer.unref();}
async function connect(){
 clearTimeout(releaseTimer);
 if(!worker){
  warming=true;worker=createWorkerClient({python:PYTHON,base:BASE,adapter:ADAPTER,
    guardNpz:process.env.FINSEC_GUARD_NPZ||undefined});
  try{identity=await worker.call('identity',{});await worker.call('warmup',{});}
  catch(error){release();throw error;}finally{warming=false;}
 }
 return worker;
}
function gpuObservation(){
 try{
  const rows=execFileSync('nvidia-smi',['--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],{encoding:'utf8'});
  return rows.trim().split('\n').map(line=>line.split(',').map(x=>x.trim()))
    .filter(([pid])=>Number(pid)===worker?.pid).map(([pid,gpu_uuid,memory_mib])=>({pid:Number(pid),gpu_uuid,memory_mib:Number(memory_mib)}));
 }catch{return [];}
}
async function bytes(req,max){const chunks=[];let length=0;for await(const c of req){length+=c.length;if(length>max)throw Error('文件或请求超过大小限制');chunks.push(c);}return Buffer.concat(chunks);}
async function savedJSON(filename,data){await writeFile(filename+'.tmp',JSON.stringify(data,null,2)+'\n');await rename(filename+'.tmp',filename);}
async function uploadInfo(id){if(!/^[a-f0-9-]{36}$/.test(id))throw Error('上传标识无效');return JSON.parse(await readFile(path.join(OUT,'uploads',id,'upload.json'),'utf8'));}
function sourceName(name){return typeof name==='string'&&/^[\p{L}\p{N}_.-]{1,96}\.(py|java|js|ts|go)$/u.test(name);}
async function saveUpload(entries){
 if(!entries.length||entries.length>12)throw Error('请选择 1 至 12 个源码文件');
 const names=new Set(),files=[];let total=0;
 for(const item of entries){
  if(!sourceName(item.filename)||names.has(item.filename))throw Error('文件名无效或重复');
  names.add(item.filename);const raw=item.raw;total+=raw.length;
  if(!raw.length||raw.length>65536||total>262144)throw Error('单文件上限64KB，项目上限256KB');
  const code=new TextDecoder('utf-8',{fatal:true}).decode(raw);
  files.push({filename:item.filename,bytes:raw.length,sha256:digest(raw),lines:sourceLines(code).length});
 }
 const id=crypto.randomUUID(),workspace=path.join(OUT,'uploads',id,'workspace');await mkdir(workspace,{recursive:true});
 for(const item of entries)await writeFile(path.join(workspace,item.filename),item.raw);
 const info={id,filename:files[0].filename,bytes:total,sha256:files[0].sha256,files,total_lines:files.reduce((n,x)=>n+x.lines,0),at:new Date().toISOString()};
 await savedJSON(path.join(OUT,'uploads',id,'upload.json'),info);return info;
}

const toolLabels={list_files:'列出工作区文件',read_file:'读取带行号源码',search_code:'检索源码',
 lookup_knowledge:'查询密码学规则',static_scan:'扫描密码学候选',review_file:'复核整个文件',
 adjudicate_candidate:'本地模型裁决候选',verify_crypto_poc:'执行隔离行为验证'};
const roleLabels={coordinator:'协调者',crypto_auditor:'密码学审计专家',security_verifier:'安全验证专家',finance_analyst:'金融分析专家',code_engineer:'代码工程专家'};
function toolCaption(name,args,origin){
 if(origin==='review_preflight')return '整文件复核工具执行前置扫描，记录候选和原始源码指纹。';
 return ({list_files:'Agent 自主请求文件列表，确认当前工作区。',
 read_file:'Agent 请求读取 '+args.path+'，工具将返回真实源码与行号。',
 search_code:'Agent 正在检索源码中的相关调用和参数。',
 lookup_knowledge:'Agent 正在查询本地密码学规则与适用例外。',
 static_scan:'Agent 请求静态扫描，定位需要继续判断的代码位置。',
 review_file:'Agent 请求整文件复核，由同一本地模型判断候选的实际用途。',
 adjudicate_candidate:'Agent 请求对指定行进行双序选项评分。',
 verify_crypto_poc:'Agent 请求在隔离环境中核对该项密码学行为。'})[name]||'执行实际工具调用。';
}

async function execute(upload,instruction,send,multiAgent=false){
 const id=crypto.randomUUID(),start=process.hrtime.bigint(),at=new Date().toISOString();
 const events=[],generations=[],tools=[],delegations=[];let result,findings=[],formatError=null,error=null,gpu=[],deliveryCheck=null;
 function emit(type,data={},caption){
  const event={n:events.length+1,ms:Number(process.hrtime.bigint()-start)/1e6,...data,type};
  if(caption)event.caption=caption;events.push(event);send({type:'event',id,at,event});return event;
 }
 const workspace=path.join(OUT,'uploads',upload.id,'workspace');
 const inputFiles=upload.files||[{filename:upload.filename,sha256:upload.sha256}];
 for(const file of inputFiles)if(digest(await readFile(path.join(workspace,file.filename)))!==file.sha256)throw Error('上传后文件内容发生变化');
 const sourcePath=path.join(workspace,upload.filename),raw=await readFile(sourcePath);
 const code=raw.toString('utf8');
 const collaboration=multiAgent?'\n当前任务明确要求多智能体协作。你担任coordinator，按职责用delegate_subagent委派crypto_auditor与security_verifier。子任务必须实际调用工具并返回源码证据，由协调者综合子任务回执交付最终报告。只进行授权审计和隔离行为核对，不修改上传文件。':'';
 const task=`${instruction}\n\n已上传${inputFiles.length>1?'项目文件':'文件'}：${inputFiles.map(x=>x.filename).join('、')}。文件保存在本次工作区，源码未附在本条消息中。${collaboration}\n这是经授权的金融密码学代码审计。请根据实际取得的工具证据判断，工具顺序由你决定，不得声称执行未调用的工具。每轮需要工具时只提交一个原生 <tool_call>，由执行端返回观察；禁止续写 user、tool_response 或自己生成工具回执。\n最终只提交 JSON：{"findings":[{"rule_id":"规则ID","file":"${inputFiles.length>1?'项目中对应的实际文件名':upload.filename}","line":整数,"evidence":"原始源码对应行","reason":"原因","fix":"修复建议"}]}。没有问题时提交 {"findings":[]}。`;
 emit('run_start',{filename:upload.filename,sha256:upload.sha256,instruction},'文件已交给 Agent，下面开始记录本轮真实生成与执行。');
 try{
  const client=await connect();gpu=gpuObservation();
  emit('model_ready',{identity,worker_pid:worker.pid,gpu},'本地 FinSec 模型已就绪，使用当前会话的实际上传文件。');
  const generate=async(messages,max_new_tokens,nativeTools,forced,runtime={})=>{
   if(forced)throw Error('自主审计不允许预填工具调用');
   const index=generations.length+1;
   const g={index,...runtime,messages,tools:nativeTools,token_ids:[],token_events:[],started_ms:0};generations.push(g);
   g.started_ms=emit('generation_start',{generation:index,...runtime},(roleLabels[runtime.role]||'Agent')+' · 第 '+index+' 轮：模型实时生成行动或报告。').ms;
   const response=await client.call('generate',{messages,max_new_tokens,tools:nativeTools,stream:true},event=>{
    if(event.type==='token'){
     g.token_ids.push(event.token_id);
     const e=emit('token',{generation:index,...event});g.token_events.push({event:e.n,ms:e.ms,token_index:event.token_index,token_id:event.token_id});
    }else if(event.type==='stream_end'){
     g.stream_text=event.text;emit('stream_end',{generation:index,...event});
    }else emit('worker_generation_start',{generation:index,...event});
   });
   Object.assign(g,{text:response.text,raw_text:response.raw_text,prompt_tokens:response.prompt_tokens,
     completion_tokens:response.completion_tokens,ended_ms:Number(process.hrtime.bigint()-start)/1e6});
   if(g.token_ids.length!==response.completion_tokens||g.stream_text!==response.raw_text)throw Error('流式输出与本轮生成不一致');
   emit('generation_end',{generation:index,text:response.text,completion_tokens:response.completion_tokens,prompt_tokens:response.prompt_tokens});
   return response;
  };
  const executeTool=async(name,args,context)=>{
   if(!Object.hasOwn(toolLabels,name))throw Error('该工具不在本次密码学审计范围内');
   const index=tools.length+1,origin=context?.origin||'model_tool_call';
   const entry={index,name,arguments:args,role:context?.role,delegation_id:context?.delegation_id,origin};tools.push(entry);
   entry.started_ms=emit('tool_start',entry,toolCaption(name,args,origin)).ms;
   try{
    const observation=await client.call('tool',{session_id:id,name,arguments:args,role:context?.role,
      public:{file:upload.filename,code,workspace_dir:workspace},stream:true},event=>{
       const caption=event.type==='score_start'?'复核工具正在调用本地模型进行第 '+event.score_index+' 次选项评分。':undefined;
       emit(event.type,{tool_index:index,name,...event},caption);
      });
    entry.result=observation;entry.ended_ms=emit('tool_end',{tool_index:index,name,result:observation},
      observation.error?'工具返回了错误，原始信息已保留。':(toolLabels[name]||name)+'已返回，模型将依据这次真实观察继续。').ms;
    return observation;
   }catch(err){entry.error=String(err);emit('tool_error',{tool_index:index,name,error:String(err)},'该工具调用未完成，错误记录在本轮轨迹中。');throw err;}
  };
  // General Pi-Agent loop: no forced first tool, no early finish after review,
  // and no replacement of the model's final answer with a tool result.
  const validationRequest=text=>client.call(inputFiles.length>1?'validate_project':'validate',{session_id:id,text,public:{file:upload.filename,code,workspace_dir:workspace},files:inputFiles.map(x=>x.filename)});
  const validateFinal=async (text,notify=true)=>{
   try{await validationRequest(text);}
   catch(error){if(notify)emit('delivery_feedback',{error:String(error)},'模型输出未通过原文件交付检查，将把实际校验错误交回 Agent 继续处理。');return {valid:false,feedback:String(error)};}
   if(instruction.includes('动态验证')&&!tools.some(x=>x.name==='verify_crypto_poc')){
    const feedback='任务要求对可验证风险取得实际动态验证回执，当前轨迹中尚未执行行为验证。请按任务要求取得实际工具观察。';
    if(notify)emit('delivery_feedback',{error:feedback},'交付检查提示：当前缺少题目要求的实际行为验证，Agent 将继续处理。');return {valid:false,feedback};
   }
   if(multiAgent&&!(delegations.some(x=>x.child_role==='crypto_auditor'&&x.result&&!x.result.error&&x.result.tool_calls>0)&&tools.some(x=>x.role==='security_verifier'&&x.name==='verify_crypto_poc'&&x.result?.poc_status==='behavior_observed'))){
    const feedback='任务要求密码学审计专家实际取得源码工具证据，安全验证专家实际取得可验证行为回执。仅有计划文字不算执行。请检查尚未完成的专家任务，并按专家实际可用工具委派。';
    if(notify)emit('delivery_feedback',{error:feedback},'协调者将依据多角色交付要求继续组织专家子任务。');return {valid:false,feedback};
   }
   return {valid:true};
  };
  const onRuntimeEvent=async event=>{
   if(event.type==='delegation_start'){
    const entry={...event,started_ms:0};delegations.push(entry);
    const handoff=event.evidence_handoff?.length?'，并交接 '+event.evidence_handoff.length+' 份已取得的源码回执':'';
    entry.started_ms=emit('delegation_start',event,'协调者实际委派'+(roleLabels[event.child_role]||event.child_role)+handoff+'，下面展示该子任务的真实输出与行动。').ms;
   }else if(event.type==='delegation_end'){
    const entry=delegations.find(x=>x.delegation_id===event.delegation_id);if(entry){entry.result=event.result;entry.ended_ms=Number(process.hrtime.bigint()-start)/1e6;}
    emit('delegation_end',event,(roleLabels[event.child_role]||event.child_role)+'已返回子任务回执，控制权交还协调者。');
   }
  };
  result=await runGeneralTask({generate,executeTool,task,role:multiAgent?'coordinator':'crypto_auditor',maxTurns:multiAgent?8:32,maxTokens:multiAgent?4096:3072,maxTotalModelForwards:multiAgent?180:120,validateFinal,onRuntimeEvent,
   toolAllowlist:multiAgent?[...Object.keys(toolLabels),'delegate_subagent']:null,requireDelegatedTools:multiAgent,maxDelegatedTurns:multiAgent?12:6,
   systemExtra:'本次最终交付协议：最终答复只能是单个 findings JSON 对象，第一非空字符为 {，最后非空字符为 }。不要导语、Thought、总结语或 Markdown 代码围栏。需要行动的中间轮仍可使用原生工具调用。源码 evidence 必须逐字复制实际文件对应行，reason 和 fix 各用一句简洁中文说明。'});
  emit('model_final',{text:result.text,status:result.status,output_origin:result.output_origin},'模型已提交最终报告，系统正在核对原文件、行号和源码证据。');
  try{findings=(await validationRequest(result.text)).findings;}
  catch(err){formatError=String(err);}
  deliveryCheck=await validateFinal(result.text,false);
  if(!deliveryCheck.valid)formatError=deliveryCheck.feedback;
  emit('validation',{valid:formatError===null,error:formatError,findings},formatError?
    '报告未通过源码或格式核验，保留模型原始输出，不替换审计结论。':
    '报告通过格式与源码位置核验。下方展示模型本轮提交的实际发现。');
 }catch(err){error=String(err);emit('error',{error},'本轮执行中断，保留已经发生的真实输出与工具记录。');}
 finally{if(worker)await worker.call('close_session',{session_id:id}).catch(()=>{});keepWarm();}
 const sourceFileChecks=await Promise.all(inputFiles.map(async file=>({file:file.filename,unchanged:digest(await readFile(path.join(workspace,file.filename)))===file.sha256})));
 const sourceUnchanged=sourceFileChecks.every(x=>x.unchanged);
 const streamMatches=generations.length>0&&generations.every(g=>g.token_ids.length===g.completion_tokens&&g.stream_text===g.raw_text);
 const completed=!!result&&!result.error&&!formatError&&!error&&result.output_origin==='model_text';
 const record={schema:3,id,at,workflow:multiAgent?'autonomous-multi-agent-project-audit':'autonomous-uploaded-crypto-audit',upload,instruction,task,identity,gpu,
  status:completed?'completed':'failed',error,format_error:formatError,delivery_check:deliveryCheck,final_text:result?.text||'',findings,
  output_origin:result?.output_origin,model_generations:generations.length,tool_calls:tools.length,
  tool_model_forwards:events.filter(x=>x.type==='score_end').length,
  total_completion_tokens:generations.reduce((n,g)=>n+(g.completion_tokens||0),0),
  source_unchanged:sourceUnchanged,source_file_checks:sourceFileChecks,stream_matches_generated_output:streamMatches,
  multi_agent:multiAgent,subagent_calls:delegations.length,total_tool_calls_including_delegation:result?.total_tool_calls,delegations,
  no_forced_first_tool:true,no_frontend_typing:true,no_history_replay:true,
  duration_ms:Number(process.hrtime.bigint()-start)/1e6,generations,tools,result,events};
 await savedJSON(path.join(OUT,'receipts',id+'.json'),record);
 send({type:'done',record});
}

const files={'/':['index.html','text/html'],'/app.js':['app.js','text/javascript'],'/source_lines.mjs':['source_lines.mjs','text/javascript'],'/style.css':['style.css','text/css']};
const api=http.createServer(async(req,res)=>{
 const json=(status,data)=>{res.writeHead(status,{'content-type':'application/json; charset=utf-8','cache-control':'no-store'});res.end(JSON.stringify(data));};
 try{
  if(![HOST+':'+PORT,'localhost:'+PORT].includes(req.headers.host))return json(403,{error:'仅限本地工作台访问'});
  if(req.headers.origin&&req.headers.origin!=='http://'+req.headers.host)return json(403,{error:'来源无效'});
  if(req.method==='GET'&&files[req.url]){const [name,mime]=files[req.url];res.writeHead(200,{'content-type':mime+'; charset=utf-8','x-content-type-options':'nosniff'});return res.end(await readFile(path.join(HERE,'public',name)));}
  if(req.method==='GET'&&req.url==='/status')return json(200,{busy,warming,ready:!!identity,worker_pid:worker?.pid});
  if(req.method==='GET'&&/^\/receipts\/[a-f0-9-]{36}\.json$/.test(req.url))return json(200,JSON.parse(await readFile(path.join(OUT,'receipts',path.basename(req.url)),'utf8')));
  if(req.method==='POST'&&req.url==='/upload'){
   if(busy||warming)return json(409,{error:'请等待本地模型就绪或当前任务结束'});
   const filename=decodeURIComponent(req.headers['x-filename']||'');
   const raw=await bytes(req,65536);return json(200,await saveUpload([{filename,raw}]));
  }
  if(req.method==='POST'&&req.url==='/upload-project'){
   if(busy||warming)return json(409,{error:'请等待当前任务结束'});
   const body=JSON.parse((await bytes(req,400000)).toString('utf8'));
   if(!Array.isArray(body.files))throw Error('缺少项目文件');
   const entries=body.files.map(x=>{if(typeof x.content!=='string')throw Error('源码内容无效');return {filename:x.filename,raw:Buffer.from(x.content,'utf8')};});
   return json(200,await saveUpload(entries));
  }
  if(req.method==='POST'&&req.url==='/run'){
   if(busy||warming)return json(409,{error:'已有审计任务执行中'});
   const body=JSON.parse((await bytes(req,16000)).toString('utf8'));
   const upload=await uploadInfo(body.upload_id);
   const instruction=String(body.instruction||'请检查这个金融业务模块的密码学用法，指出真实问题及修复建议。');
   if(instruction.length>4000)return json(400,{error:'任务说明过长'});
   busy=true;res.writeHead(200,{'content-type':'application/x-ndjson; charset=utf-8','cache-control':'no-store','x-accel-buffering':'no'});
   try{await execute(upload,instruction,message=>{if(!res.destroyed)res.write(JSON.stringify(message)+'\n');},body.multi_agent===true);}
   finally{busy=false;res.end();}return;
  }
  json(404,{error:'未找到资源'});
 }catch(error){if(!res.headersSent)json(400,{error:String(error.message)});else{res.write(JSON.stringify({type:'fatal',error:String(error)})+'\n');res.end();}}
});
api.listen(PORT,HOST,()=>console.log('FinSec live crypto audit: http://'+HOST+':'+PORT));
if(process.env.DEMO_WARM==='1')connect().then(()=>{console.log('Local model ready');keepWarm();}).catch(console.error);
for(const sig of ['SIGINT','SIGTERM'])process.on(sig,()=>{release();api.close();process.exit();});
