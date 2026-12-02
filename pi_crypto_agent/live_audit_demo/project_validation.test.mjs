import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {createWorkerClient} from '../cli_finsec_pi.mjs';

test('real project validator checks each original file and evidence coordinate',async()=>{
 const folder=await mkdtemp(path.join(os.tmpdir(),'finsec-project-validation-'));
 const a='import hashlib\ndef login(p):\n    return hashlib.md5(p.encode()).hexdigest()\n';
 const b='import random\ndef reset():\n    return str(random.getrandbits(32))\n';
 await writeFile(path.join(folder,'auth.py'),a);await writeFile(path.join(folder,'token.py'),b);
 const worker=createWorkerClient({python:process.env.FINSEC_PYTHON||'python3',base:'models/Qwen3.5-9B'}),session_id='project-source-test';
 const pub={workspace_dir:folder};
 const findings=[{file:'auth.py',rule_id:'WEAK_HASH',line:3,evidence:a.split('\n')[2],reason:'口令使用MD5',fix:'使用口令派生函数'},
                 {file:'token.py',rule_id:'NONCRYPTO_RANDOM',line:3,evidence:b.split('\n')[2],reason:'重置令牌使用普通随机数',fix:'使用安全随机源'}];
 const validate=items=>worker.call('validate_project',{session_id,public:pub,files:['auth.py','token.py'],text:JSON.stringify({findings:items})});
 try{
  const result=await validate(findings);assert.equal(result.findings.length,2);
  const read=await worker.call('tool',{session_id,public:pub,name:'read_file',arguments:{path:'auth.py'}});
  assert.equal(read.total_lines,3);assert.ok(!read.content_with_lines.includes('4:'));
  await assert.rejects(validate([{...findings[0],file:'outside.py'}]),/outside uploaded project/);
  await assert.rejects(validate([{...findings[0],line:2}]),/Evidence does not match/);
  await assert.rejects(validate([findings[0],findings[0]]),/Duplicate model findings/);
  await assert.rejects(worker.call('validate_project',{session_id,public:pub,files:['auth.py','token.py'],text:'报告如下：\n```json\n'+JSON.stringify({findings})+'\n```'}),/请删除 JSON 前后的导语/);
 }finally{await worker.call('close_session',{session_id}).catch(()=>{});worker.close();await rm(folder,{recursive:true,force:true});}
});
