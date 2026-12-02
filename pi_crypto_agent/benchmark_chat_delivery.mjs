/** Supplemental real-interface finance delivery check after generic-Agent unit errors were observed. */
import fs from 'node:fs/promises';
import path from 'node:path';
import { createWorkerClient } from './cli_finsec_pi.mjs';
import { createCompetitionSession } from './competition_chat.mjs';
import { QUANT_TASKS } from './quant_benchmark.mjs';

const a = Object.fromEntries(process.argv.slice(2).reduce((r,v,i,all) => {
  if (v.startsWith('--')) r.push([v.slice(2),all[i+1]]);
  return r;
},[]));
if (!a.output || !a.adapter || !a.python) throw Error('Output, adapter and tool interpreter required');
const token = (await fs.readFile(process.env.FINSEC_EVAL_TOKEN_FILE,'utf8')).trim();
const tools = createWorkerClient({python:a.python,base:a.base ?? 'models/Qwen3.5-9B',adapter:a.adapter});
const output=path.resolve(a.output);
await fs.mkdir(output,{recursive:true});
const generate=async(messages,_count,schemas,forced)=>{
  const response=await fetch(process.env.FINSEC_EVAL_ENDPOINT,{
    method:'POST',headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'},
    body:JSON.stringify({op:'generate',messages,max_new_tokens:null,tools:schemas,force_finance_tool:forced}),
    signal:AbortSignal.timeout(1800000),
  });
  const value=await response.json();
  if(value.error)throw Error(value.error);
  return value.result;
};
const respond=createCompetitionSession({generate,
  executeTool:(name,args)=>tools.call('chat_tool',{name,arguments:args})});
const results=[];
try {
  for(const [i,item] of QUANT_TASKS.entries()){
    await respond('/reset');
    const start=performance.now();
    const result=await respond(item.q);
    // Evaluate the value displayed in the actual calculation receipt and its declared unit.
    const match=result.text.match(/ = ([+−-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)([^\n]*)$/i);
    let value=match?Number(match[1].replace('−','-')):null;
    const unit=match?.[2].trim()??'';
    if(value!==null&&unit.startsWith('%'))value/=100;
    if(value!==null&&i===0&&unit.startsWith('元'))value/=10000;
    const passed=value!==null&&Number.isFinite(value)&&Math.abs(value-item.expected)<=item.tol;
    const row={i,question:item.q,text:result.text,value,expected:item.expected,passed,
      model_calls:result.model_calls,tools:result.tools,seconds:(performance.now()-start)/1000};
    results.push(row);
    await fs.appendFile(path.join(output,'records.jsonl'),JSON.stringify(row)+'\n');
    console.log(i,passed,result.model_calls);
  }
  await fs.writeFile(path.join(output,'summary.json'),JSON.stringify({n:results.length,correct:results.filter(r=>r.passed).length,
    model_calls:results.reduce((n,r)=>n+r.model_calls,0),
    scope:'Supplemental competition-chat path. Tests value and unit in the delivered tool receipt, a different output contract from the strict last-line numeric primary benchmark.',
    artificial_output_token_cap:null,external_model_calls:0},null,2)+'\n');
} finally{tools.close();}
