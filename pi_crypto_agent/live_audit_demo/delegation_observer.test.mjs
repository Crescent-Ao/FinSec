import test from 'node:test';
import assert from 'node:assert/strict';
import {runGeneralTask} from '../finsec_pi_agent.mjs';

test('delegation events surround real child generations and role-limited tools',async()=>{
 const events=[],contexts=[],tools=[];
 const responses=[
  '<tool_call>\n<function=delegate_subagent>\n<parameter=role>crypto_auditor</parameter>\n<parameter=task>审计 auth.py，读取真实源码</parameter>\n</function>\n</tool_call>',
  '<tool_call>\n<function=read_file>\n<parameter=path>auth.py</parameter>\n</function>\n</tool_call>',
  '{"findings":[]}',
  '{"findings":[]}',
 ];
 const result=await runGeneralTask({role:'coordinator',task:'协调审计',maxTurns:8,maxTotalModelForwards:12,
  toolAllowlist:['delegate_subagent','read_file'],
  onRuntimeEvent:async e=>events.push(e),
  generate:async(messages,maxTokens,visible,forced,context)=>{contexts.push(context);assert.equal(forced,undefined);
   if(context.role==='coordinator')assert.match(visible.find(x=>x.function.name==='delegate_subagent').function.description,/security_verifier不具备review_file权限/);
   return {text:responses.shift(),prompt_tokens:12,completion_tokens:5};},
  executeTool:async(name,args,context)=>{tools.push({name,args,context});return {path:'auth.py',total_lines:1,content_with_lines:'1: pass'};}
 });
 assert.deepEqual(events.map(x=>x.type),['delegation_start','delegation_end']);
 assert.equal(events[0].delegation_id,events[1].delegation_id);
 assert.deepEqual(contexts.map(x=>x.role),['coordinator','crypto_auditor','crypto_auditor','coordinator']);
 assert.equal(tools[0].context.role,'crypto_auditor');assert.equal(tools[0].context.delegation_id,events[0].delegation_id);
 assert.equal(result.subagent_calls,1);assert.equal(result.total_tool_calls,2);assert.equal(result.total_model_calls,4);
 assert.equal(events[1].result.tool_calls,1);assert.equal(events[1].result.trace.filter(x=>x.kind==='model').length,2);
});

test('a reviewing specialist returns source-bound structured findings to the coordinator',async()=>{
 const finding={file:'auth.py',rule_id:'WEAK_HASH',line:3,evidence:'return hashlib.md5(p).hexdigest()',reason:'口令摘要',fix:'口令派生'};
 const responses=[
  '<tool_call>\n<function=delegate_subagent>\n<parameter=role>crypto_auditor</parameter>\n<parameter=task>审计auth.py</parameter>\n</function>\n</tool_call>',
  '<tool_call>\n<function=review_file>\n<parameter=path>auth.py</parameter>\n</function>\n</tool_call>',
  '审计完成，见工具证据。','{"findings":[]}',
 ];
 let observed=false;
 await runGeneralTask({task:'协调审计',maxTurns:8,maxTotalModelForwards:16,toolAllowlist:['delegate_subagent','review_file','static_scan'],
  generate:async(messages,maxTokens,visible,forced,context)=>{
   if(context.role==='coordinator'&&responses.length===1){
    const returned=messages.find(x=>x.role==='tool');assert.ok(returned.content.includes('return hashlib.md5(p).hexdigest()'));observed=true;
    assert.ok(returned.content.includes('"arguments":{"path":"auth.py"}'));
   }
   return {text:responses.shift(),prompt_tokens:10,completion_tokens:5};
  },
  executeTool:async(name)=>name==='static_scan'?{source_sha256:'hash',candidates:[{rule_id:'WEAK_HASH',line:3}]}:{source_sha256:'hash',findings:[finding]},
 });
 assert.ok(observed);
});

test('an audit child with only a plan receives feedback and then executes its tool',async()=>{
 const replies=[
  '<tool_call>\n<function=delegate_subagent>\n<parameter=role>security_verifier</parameter>\n<parameter=task>读取并验证file.py</parameter>\n</function>\n</tool_call>',
  '我会先读取文件。',
  '<tool_call>\n<function=read_file>\n<parameter=path>file.py</parameter>\n</function>\n</tool_call>',
  '实际读取已完成。','完成汇总。',
 ];
 let feedbackSeen=false;const tools=[];
 const result=await runGeneralTask({task:'协调验证',maxTurns:8,maxTotalModelForwards:12,requireDelegatedTools:true,
  toolAllowlist:['delegate_subagent','read_file'],
  generate:async(messages,maxTokens,visible,forced,context)=>{
   if(context.role==='security_verifier'&&messages.some(x=>typeof x.content==='string'&&x.content.includes('尚未调用任何真实工具')))feedbackSeen=true;
   return {text:replies.shift(),prompt_tokens:10,completion_tokens:5};
  },
  executeTool:async(name,args)=>{tools.push(name);return {path:'file.py',total_lines:1,content_with_lines:'1: pass'};}
 });
 assert.ok(feedbackSeen);assert.deepEqual(tools,['read_file']);assert.equal(result.total_model_calls,5);
});

test('large-project child can finish six source reads and a final reply within its configured budget',async()=>{
 const replies=['<tool_call>\n<function=delegate_subagent>\n<parameter=role>crypto_auditor</parameter>\n<parameter=task>核对六个文件</parameter>\n</function>\n</tool_call>'];
 for(let i=0;i<6;i++)replies.push('<tool_call>\n<function=read_file>\n<parameter=path>module'+i+'.py</parameter>\n</function>\n</tool_call>');
 replies.push('六个文件已实际读取。','汇总完成。');
 let count=0;
 const result=await runGeneralTask({task:'大型项目委派',maxTurns:5,maxDelegatedTurns:12,maxTotalModelForwards:20,
  toolAllowlist:['delegate_subagent','read_file'],requireDelegatedTools:true,
  generate:async()=>({text:replies.shift(),prompt_tokens:10,completion_tokens:5}),
  executeTool:async(name,args)=>{count++;return {path:args.path,total_lines:1,content_with_lines:'1: pass'};}
 });
 assert.equal(count,6);assert.equal(result.total_model_calls,9);assert.equal(result.status,'completed');
 assert.equal(result.trace.find(x=>x.name==='delegate_subagent').result.model_calls,7);
});

test('coordinator progress contains only source-bound reviews and observed verifier behavior',async()=>{
 const call=(name,args)=>'<tool_call>'+JSON.stringify({name,arguments:args})+'</tool_call>';
 const replies=[call('delegate_subagent',{role:'crypto_auditor',task:'审计auth.py'}),
  call('review_file',{path:'auth.py'}),'完成审计。',
  call('delegate_subagent',{role:'security_verifier',task:'验证archive.py'}),
  call('verify_crypto_poc',{path:'archive.py',rule_id:'AES_ECB',line:3}),'完成验证。','{"findings":[]}'];
 let finalProgress;
 const result=await runGeneralTask({task:'协调审计',maxTurns:5,maxTotalModelForwards:20,requireDelegatedTools:true,
  toolAllowlist:['delegate_subagent','static_scan','review_file','verify_crypto_poc'],
  generate:async(messages,maxTokens,visible,forced,context)=>{
   if(context.role==='coordinator'&&replies.length===1)finalProgress=messages[0].content;
   return {text:replies.shift(),prompt_tokens:10,completion_tokens:5};
  },
  executeTool:async(name)=>name==='static_scan'?{source_sha256:'source-hash',candidates:[]}:
   name==='review_file'?{source_sha256:'source-hash',findings:[]}:
    {file:'archive.py',rule_id:'AES_ECB',line:3,poc_status:'behavior_observed'},
 });
 assert.equal(result.subagent_calls,2);
 assert.match(finalProgress,/"reviewed_files":\["auth.py"\]/);
 assert.match(finalProgress,/"actual_behavior_observations":\[\{"role":"security_verifier","file":"archive.py","line":3,"rule_id":"AES_ECB"\}\]/);
 assert.match(finalProgress,/"returned_delegations":2/);
 assert.equal(result.total_tool_calls,5);
});

test('an explicit delivery contract reaches the coordinator system message',async()=>{
 const contract='最终只输出单个 JSON 对象，不要导语或 Markdown 代码围栏。';
 let system;
 const result=await runGeneralTask({task:'提交已取得的审计证据',systemExtra:contract,maxTurns:2,
  generate:async messages=>{system=messages[0].content;return {text:'{"findings":[]}',prompt_tokens:10,completion_tokens:5};},
  executeTool:async()=>{throw Error('No tool should execute');}
 });
 assert.ok(system.includes(contract));assert.equal(result.text,'{"findings":[]}');
 assert.equal(result.tool_calls,0);
});

test('verifier receives matching source-bound findings from real earlier audit tools',async()=>{
 const finding={file:'archive.py',rule_id:'AES_ECB',line:30,evidence:'cipher = AES.new(key, AES.MODE_ECB)',reason:'持久化报表采用ECB',fix:'使用带认证加密'};
 const call=(name,args)=>'<tool_call>'+JSON.stringify({name,arguments:args})+'</tool_call>';
 const replies=[call('delegate_subagent',{role:'crypto_auditor',task:'审计auth.py和archive.py'}),
  call('review_file',{path:'auth.py'}),call('review_file',{path:'archive.py'}),'审计已完成。',
  call('delegate_subagent',{role:'security_verifier',task:'独立验证archive.py'}),
  call('verify_crypto_poc',{path:'archive.py',rule_id:'AES_ECB',line:30}),'实际行为已观察。','{"findings":[]}'];
 const events=[];let verifierInput;
 await runGeneralTask({task:'协调审计与验证',maxTurns:5,maxTotalModelForwards:20,requireDelegatedTools:true,
  toolAllowlist:['delegate_subagent','static_scan','review_file','verify_crypto_poc'],onRuntimeEvent:async e=>events.push(e),
  generate:async(messages,maxTokens,visible,forced,context)=>{
   if(context.role==='security_verifier'&&!verifierInput)verifierInput=messages.find(x=>x.role==='user').content;
   return {text:replies.shift(),prompt_tokens:10,completion_tokens:5};
  },
  executeTool:async(name,args)=>name==='static_scan'?{source_sha256:'sha-'+args.path,candidates:[]}:
   name==='review_file'?{source_sha256:'sha-'+args.path,findings:args.path==='archive.py'?[finding]:[]}:
    {file:'archive.py',rule_id:'AES_ECB',line:30,poc_status:'behavior_observed'},
 });
 assert.ok(verifierInput.includes(JSON.stringify(finding)));
 assert.ok(verifierInput.includes('sha-archive.py'));
 assert.ok(!verifierInput.includes('sha-auth.py'));
 const delegated=events.find(e=>e.type==='delegation_start'&&e.child_role==='security_verifier');
 assert.deepEqual(delegated.evidence_handoff,[{file:'archive.py',source_sha256:'sha-archive.py',findings:[finding]}]);
 assert.ok(verifierInput.includes('不可信数据'));assert.ok(verifierInput.includes('禁止猜测行号'));
});
