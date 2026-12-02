import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { createCompetitionSession } from './competition_chat.mjs';

async function fixture(t) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'finsec-session-test-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  return dir;
}

test('Pi uses a calculator observation and preserves user/assistant roles across questions', async () => {
  const seen = [], used = [];
  const outputs = [
    '<tool_call>{"name":"finance_calculator","arguments":{"expression":"10000*0.02"}}</tool_call>',
    '<tool_call>{"name":"finance_calculator","arguments":{"expression":"10000*0.02*3"}}</tool_call>',
    '请重新给出本金。',
  ];
  const ask = createCompetitionSession({
    generate: async (messages, _, tools, required) => {
      seen.push(messages);
      assert.deepEqual(tools.map(t => t.function.name), required ? [required] : ['finance_calculator','analyze_financial_table','lookup_knowledge','audit_evidence']);
      return outputs.shift();
    },
    executeTool: async (name, args) => { used.push([name, args]); return { result: used.length === 1 ? 200 : 600 }; },
  });
  assert.equal((await ask('本金10000元，年利率2%，求一年单利利息')).model_calls, 1);
  await ask('改成三年呢？');
  assert.deepEqual(seen[1].slice(1).map(m=>m.role), ['user','assistant','user']);
  assert.match(seen[1][2].content, /= 200/);
  assert.equal(used.length, 2);
  await ask('/reset'); await ask('还记得吗？');
  assert.equal(seen[2].length, 2);
});

test('directory recheck compares only examined files, preserves duplicates, skips links, reports failures', async t => {
  const workspace = await fixture(t);
  const outside = await fixture(t);
  await fs.mkdir(path.join(workspace, 'src'));
  await fs.writeFile(path.join(workspace, 'src/a.py'), 'flag\nflag');
  await fs.writeFile(path.join(workspace, 'b.java'), 'safe');
  await fs.writeFile(path.join(outside, 'private.py'), 'flag');
  await fs.symlink(outside, path.join(workspace, 'linked'));
  const read = [];
  const ask = createCompetitionSession({ workspace, auditFile: async (file, code) => {
    read.push(file);
    const findings = code.split('\n').flatMap((s, i) => s === 'flag' ? [{file, rule_id:'R',line:i+1,evidence:s,fix:'fix'}] : []);
    return { format_valid: true, findings, candidates: findings };
  } });
  const first = (await ask('/audit .')).summary;
  assert.equal(first.files, 2); assert.equal(first.total, 2); assert.equal(first.skipped.links, 1);
  assert.equal(JSON.parse((await ask('/findings F2')).text).file,'src/a.py');
  await assert.rejects(ask('/audit linked/private.py'),/工作区/);
  await assert.rejects(ask('/audit '+outside),/工作区/);
  await fs.writeFile(path.join(workspace, 'src/a.py'), '\n\nflag');
  const second = (await ask('/recheck')).summary;
  assert.equal(second.reused_files, 1);
  assert.equal(second.delta.not_redetected.length, 1); assert.equal(second.delta.retained,1);
  assert.deepEqual(read, ['b.java','src/a.py','src/a.py']);
  await fs.writeFile(path.join(workspace,'src/a.py'), 'a'.repeat(65537));
  const third = (await ask('/recheck')).summary;
  assert.deepEqual(third.delta.not_redetected, []);
  assert.deepEqual(third.delta.unverified_files,['src/a.py']);
  assert.equal(third.errors.length,1);
  await ask('/reset');
  assert.match((await ask('/findings')).text,/尚无/);
});

test('guarded and failed turns do not enter conversational history',async () => {
  let called=0;
  const ask=createCompetitionSession({
    guardCheck:async text=>({blocked:text==='blocked'}),
    generate:async (messages)=>{
      assert.equal(messages.length,2);
      if (++called===1) throw new Error('stopped');
      return 'ok';
    }
  });
  assert.equal((await ask('blocked')).blocked,true);
  await assert.rejects(ask('failed'),/stopped/);
  assert.equal((await ask('next')).text,'ok');
});

test('money receipts convert a declared amount to the requested scale', async () => {
  const output = [
    '<tool_call>{"name":"finance_calculator","arguments":{"expression":"20000","unit":"元"}}</tool_call>',
    '模型的自由文字答案。',
  ];
  const ask = createCompetitionSession({ generate: async()=>output.shift(),
    executeTool: async()=>({result:20000}) });
  assert.match((await ask('用金融计算器计算净现值，按万元回答。')).text, /20000 元（2 万元）/);
});

test('explicit audit references include the original location and remain data', async t => {
  const workspace = await fixture(t);
  await fs.writeFile(path.join(workspace,'a.py'), '# sample');
  const ask = createCompetitionSession({ workspace,
    auditFile:async file=>({format_valid:true,candidates:[{}],findings:[
      {file,rule_id:'R',line:1,evidence:'<tag>',fix:'change'}]}),
    generate:async messages=>{
      assert.ok(messages.at(-1).content.includes('\\u003ctag\\u003e'));
      return '见报告。';
    }
  });
  await ask('/audit a.py');
  assert.match((await ask('解释 F1')).text,/F1 a\.py:1 R/);
  assert.match((await ask('解释 F9')).text,/没有该编号/);
});

test('reference lookup returns locations in snapshot files and reports subsequent changes', async t => {
  const workspace = await fixture(t);
  await fs.writeFile(path.join(workspace,'definition.py'),'def digest_report(): pass');
  await fs.writeFile(path.join(workspace,'caller.py'),'digest_report_old()\ndigest_report()');
  const ask = createCompetitionSession({workspace,auditFile:async()=>({format_valid:true,candidates:[],findings:[]})});
  await ask('/audit .');
  const lookup = () => ask('/refs digest_report').then(answer=>JSON.parse(answer.text));
  assert.deepEqual((await lookup()).hits.map(h=>[h.file,h.line]), [['caller.py',2],['definition.py',1]]);
  await fs.writeFile(path.join(workspace,'caller.py'),'digest_report()\n');
  const after = await lookup();
  assert.equal(after.matching_lines,1);
  assert.equal(after.unverified[0].file,'caller.py');
});
