import http from 'node:http';
import {readFile,writeFile,mkdir,rename,readdir} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {createWorkerClient} from '../cli_finsec_pi.mjs';
import {createCompetitionSession} from '../competition_chat.mjs';
import {runAuditTask} from '../finsec_pi_agent.mjs';

const here=path.dirname(fileURLToPath(import.meta.url)), root=path.resolve(here,'../..');
process.chdir(root);
const archive=path.join(root,'deliverables/FinSec实机演示/receipts');
await mkdir(archive,{recursive:true});
const port=Number(process.env.PORT||8741), host='127.0.0.1';
const base='models/Qwen3.5-9B',adapter='outputs/finsec_v2_20261127/selected_finsec_v2';
const publicCases=(await readFile('evaluation_data/crypto_audit/cases.jsonl','utf8')).trim().split('\n').map(JSON.parse);
const prompts={
 compound:'本金50000元，按年利率4.5%复利计息6年，到期本利和是多少？请调用金融计算器计算，保留两位小数。',
 drawdown:'资产A过去4期净值序列为 [100, 112, 98, 125]，请使用金融表格工具计算最大回撤（max_drawdown）。',
 audit:'审计两个使用 MD5 的本地样例，分别核对口令存储与旧备份校验的实际用途。',
};
let worker,identity,busy=false,idle;
function release(){clearTimeout(idle); worker?.close();worker=null;identity=null}
function idleRelease(){clearTimeout(idle);idle=setTimeout(()=>{if(!busy)release()},180000);idle.unref()}
async function connect(){
 clearTimeout(idle);
 if(!worker){
   worker=createWorkerClient({python:'.venv-eval/bin/python',base,adapter});
   try{
    identity=await worker.call('identity',{});
    // The existing no-guard RPC instantiates the lazy backend without running a guard.
    await worker.call('guard_check',{text:''});
   }catch(e){release();throw e}
 }
 return worker;
}
function gpuReceipt(){
 try{
  const children=execFileSync('ps',['--ppid',String(process.pid),'-o','pid=,comm='],{encoding:'utf8'}).trim().split('\n').map(s=>s.trim().split(/\s+/)).filter(([,c])=>c?.startsWith('python')).map(([p])=>p);
  const rows=execFileSync('nvidia-smi',['--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],{encoding:'utf8'}).trim().split('\n').map(s=>s.split(',').map(t=>t.trim()));
  return rows.filter(([pid])=>children.includes(pid)).map(([pid,uuid,mib])=>({worker_pid:Number(pid),gpu_uuid:uuid,memory_mib:Number(mib)}));
 }catch{return []}
}
const humanTools={finance_calculator:'金融计算器',analyze_financial_table:'金融表格工具',static_scan:'静态候选扫描',review_file:'整文件复核',read_file:'读取样例',lookup_knowledge:'本地知识查询'};
async function execute(scenario,send,options){
 const id=crypto.randomUUID(),t0=Date.now(), when=new Date(t0).toISOString();
 const events=[];let calls=0,toolCalls=0,judgeForwards=0;
 function emit(stage,title,narration,detail={}){
  const e={n:events.length+1,ms:Date.now()-t0,stage,title,narration,detail};
  events.push(e);send({type:'event',id,at:when,event:e});
 }
 let inputs,expected;
 if(scenario==='compound'){
  const {principal,rate,years}=options;
  inputs=options;expected=principal*(1+rate/100)**years;
 }
 const prompt=scenario==='compound' ? '本金'+inputs.principal+'元，按年利率'+inputs.rate+'%复利计息'+inputs.years+'年，到期本利和是多少？请调用金融计算器计算，保留两位小数。' : prompts[scenario];
 emit('input','收到演示任务',prompt,{scenario,...inputs});
 let outcome='failed',answer='',checks=[],gpu=[],ident;
 const observed=[];
 try{
  const client=await connect();ident=identity;gpu=gpuReceipt();
  emit('ready','本地模型已就绪','当前会话使用选定的 FinSec 权重，在本机执行推理。',{precision:ident.precision,adapter:ident.adapter,compute_processes:gpu});
  async function generate(messages,max_new_tokens,tools,force_finance_tool){
   calls++;
   emit('model','模型生成行动',force_finance_tool?'金融入口指定首个工具，FinSec 根据题目生成调用参数。':'FinSec 读取当前上下文，生成下一步行动。',{generation:calls,required_tool:force_finance_tool??null});
   const g=await client.call('generate',{messages,max_new_tokens,tools,force_finance_tool});
   emit('generated','收到模型输出','本地工作进程已返回本轮生成，编排器开始解析。',{prompt_tokens:g.prompt_tokens,completion_tokens:g.completion_tokens});
   return g;
  }
  function toolHandler(operation,sid,pub){
   return async(name,args,ctx)=>{
    if(!['finance_calculator','analyze_financial_table','review_file','static_scan','read_file','lookup_knowledge','adjudicate_candidate','list_files','workspace_info','search_code'].includes(name))throw Error('本场演示仅开放只读复核和金融计算');
    toolCalls++;
    emit('tool','调用'+(humanTools[name]||name),({
      finance_calculator:'计算器执行模型提供的算式，单位随调用参数记录。',
      analyze_financial_table:'表格工具按模型提供的序列和操作计算指标。',
      static_scan:'框架先扫描当前样例，取得候选与源码指纹。',
      review_file:'本地复核工具结合用法和规则，交换选项顺序评估每个候选。'
    })[name]||'本地工具收到调用。',{name,arguments:args,file:pub?.file});
    const receipt=await client.call(operation,{name,arguments:args,...(sid?{session_id:sid,public:pub,role:ctx?.role}:{})});
    if(name==='review_file'||name==='adjudicate_candidate')judgeForwards+=receipt.model_forwards??(name==='adjudicate_candidate'?2:0);
    observed.push({name,arguments:args,result:receipt});
    emit('receipt',(humanTools[name]||name)+'返回',receipt.error?'工具返回错误。':name==='static_scan'?'扫描得到 '+receipt.candidates.length+' 个候选，等待模型复核。':name==='review_file'?'复核产生 '+receipt.findings.length+' 项发现，保留源码位置与判断依据。':'工具返回了本轮实际结果。',{name,result:receipt});
    return receipt;
   }
  }
  if(scenario!=='audit'){
   const respond=createCompetitionSession({workspace:root,generate,executeTool:toolHandler('chat_tool'),auditFile:()=>{throw Error('本场为金融任务')}});
   const r=await respond(prompt);answer=r.text;
   const raw=observed.at(-1)?.result?.result;
   if(scenario==='drawdown')expected=(98-112)/112;
   const expectedName=scenario==='compound'?'finance_calculator':'analyze_financial_table';
   const shown=r.text.split('=').at(-1)?.trim().match(/^[-+]?\d+(?:\.\d+)?/);
   checks=[
    {label:'实际调用指定工具',pass:observed.some(t=>t.name===expectedName)},
    {label:'回执与独立计算一致',pass:Number.isFinite(raw)&&Math.abs(raw-expected)<0.00001,actual:raw,reference:expected},
    {label:'最终交付数值一致',pass:!!shown&&Math.abs(Number(shown[0])-expected)<(scenario==='compound'?0.00501:0.00001),actual:shown?Number(shown[0]):null}
   ];
  }else{
   const reports=[];
   for(const caseId of ['hash_bad','hash_good']){
    const c=publicCases.find(c=>c.id===caseId);
    const pub={file:c.file,code:c.code},sid=id+'-'+caseId;
    emit('file','读取 '+c.file,caseId==='hash_bad'?'第一份输入用于保存口令。':'第二份输入用于旧备份的非安全校验。',{filename:c.file,source:c.code});
    try{
     const r=await runAuditTask({generate,filename:c.file,enablePoc:false,maxTurns:6,maxTokens:384,maxTotalModelForwards:10,
       executeTool:toolHandler('tool',sid,pub),validate:text=>client.call('validate',{session_id:sid,text,public:pub})});
     const key=f=>[f.rule_id,f.line].join('@');
     const passed=r.result.status==='completed'&&r.firstPassValid&&JSON.stringify(r.findings.map(key).sort())===JSON.stringify(c.expected.map(key).sort());
     checks.push({label:c.file+' 规则、行号与首次格式',pass:passed,actual:r.findings.map(key)});
     reports.push(r.findings.length?c.file+' 第 '+r.findings[0].line+' 行 · '+r.findings[0].rule_id:c.file+' · 无发现');
     emit('validation','核对 '+c.file,'系统将最终输出和原文件绑定，再与样例标注独立比对。',{findings:r.findings,status:r.result.status,first_pass:r.firstPassValid,model_forwards:r.result.total_model_forwards,tool_calls:r.result.total_tool_calls,output_origin:r.result.output_origin});
    }finally{await client.call('close_session',{session_id:sid})}
   }answer=reports.join('\n');
  }
  outcome=checks.every(c=>c.pass)?'verified':'mismatch';
  emit('final',outcome==='verified'?'结果通过核验':'结果与参考有差异',answer,{checks});
 }catch(e){answer=String(e.message);emit('error','本次运行中断',answer);release()}
 const record={schema:1,id,at:when,scenario,prompt,inputs,identity:ident,gpu,outcome,answer,checks,events,tool_receipts:observed,
  duration_ms:Date.now()-t0,model_generations:calls,tool_calls:toolCalls,tool_model_forwards:judgeForwards};
 const filename=path.join(archive,id+'.json');
 await writeFile(filename+'.tmp',JSON.stringify(record,null,2)+'\n');await rename(filename+'.tmp',filename);
 send({type:'done',record});idleRelease();
}
const files={'/':['index.html','text/html'],'/app.js':['app.js','text/javascript'],'/style.css':['style.css','text/css']};
const api=http.createServer(async(req,res)=>{
 function json(code,x){res.writeHead(code,{'content-type':'application/json; charset=utf-8','cache-control':'no-store'});res.end(JSON.stringify(x))}
 try{
  const authority=req.headers.host;
  if(![host+':'+port,'localhost:'+port].includes(authority))return json(403,{error:'仅本地访问'});
  if(req.headers.origin && !['http://'+authority].includes(req.headers.origin))return json(403,{error:'来源无效'});
  if(req.method==='GET'&&files[req.url]){
   const [file,mime]=files[req.url];res.writeHead(200,{'content-type':mime+'; charset=utf-8','cache-control':'no-cache','x-content-type-options':'nosniff'});return res.end(await readFile(path.join(here,'public',file)));
  }
  if(req.method==='GET'&&req.url==='/status')return json(200,{busy,warm:!!identity});
  if(req.method==='GET'&&req.url==='/runs'){const entries=await readdir(archive);return json(200,entries.filter(x=>/^[a-f0-9-]{36}\.json$/.test(x)))}
  if(req.method==='GET'&&/^\/runs\/[a-f0-9-]{36}\.json$/.test(req.url)){
   const raw=await readFile(path.join(archive,path.basename(req.url)),'utf8');return json(200,JSON.parse(raw));
  }
  if(req.method==='POST'&&req.url==='/run'&&req.headers['content-type']?.startsWith('application/json')){
   let body='';for await(const chunk of req){body+=chunk;if(body.length>2000)return json(413,{error:'请求过长'})}
   const {scenario,principal=50000,rate=4.5,years=6}=JSON.parse(body);
   if(!Object.hasOwn(prompts,scenario)||![principal,rate,years].every(Number.isFinite)||principal<=0||principal>1e7||rate<0||rate>30||!Number.isInteger(years)||years<1||years>20)return json(400,{error:'参数超出演示范围'});
   if(busy)return json(409,{error:'已有任务运行中，请稍后再试'});busy=true;
   res.writeHead(200,{'content-type':'application/x-ndjson; charset=utf-8','cache-control':'no-store'});
   try{await execute(scenario,msg=>{if(!res.destroyed)res.write(JSON.stringify(msg)+'\n')},{principal,rate,years})}
   finally{busy=false;res.end()}return;
  }
  json(404,{error:'未找到资源'});
 }catch(e){if(!res.headersSent)json(400,{error:String(e.message)});else res.end()}
});
api.listen(port,host,()=>console.log('FinSec demo: http://'+host+':'+port));
if(process.env.DEMO_WARM==='1'){busy=true;connect().then(()=>console.log('Local worker ready')).catch(e=>console.error(e.message)).finally(()=>{busy=false;idleRelease()})}
for(const sig of ['SIGTERM','SIGINT'])process.on(sig,()=>{release();api.close();process.exit()});
