import test from 'node:test';
import assert from 'node:assert/strict';
import {runGeneralTask} from '../finsec_pi_agent.mjs';

test('invalid final output is returned as real feedback before a new model tool call',async()=>{
 const outputs=['我将继续读取文件。',
  '<tool_call>\n<function=read_file>\n<parameter=path>module.py</parameter>\n</function>\n</tool_call>',
  '{"findings":[]}'];
 const inputs=[],executed=[];
 const result=await runGeneralTask({role:'crypto_auditor',task:'审计模块',maxTurns:6,maxTotalModelForwards:6,
  generate:async(messages)=>{inputs.push(structuredClone(messages));return {text:outputs.shift(),prompt_tokens:10,completion_tokens:5};},
  executeTool:async(name,args)=>{executed.push([name,args]);return {path:'module.py',content_with_lines:'1: pass',total_lines:1};},
  validateFinal:async(text)=>{try{JSON.parse(text);return {valid:true};}catch{return {valid:false,feedback:'最终输出必须为 findings JSON'};}}
 });
 assert.equal(result.text,'{"findings":[]}');assert.equal(result.model_calls,3);
 assert.deepEqual(executed,[['read_file',{path:'module.py'}]]);
 assert.ok(inputs[1].some(x=>typeof x.content==='string'&&x.content.includes('最终输出必须为 findings JSON')));
 assert.ok(result.trace.some(x=>x.kind==='validation_feedback'));
});
