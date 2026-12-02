/** Same-weight, bounded FinSec deployment comparison with independent artifact acceptance. */
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { createWorkerClient } from './cli_finsec_pi.mjs';
import { ROLE_PROMPTS, ROLE_TOOLS, runAuditTask, runGeneralTask } from './finsec_pi_agent.mjs';
import { QUANT_TASKS, finalNumericAnswer } from './quant_benchmark.mjs';

const args = Object.fromEntries(process.argv.slice(2).reduce((out, value, index, all) => {
  if (value.startsWith('--')) out.push([value.slice(2), all[index + 1]]);
  return out;
}, []));
if (!args.adapter || !args.output) throw new Error('Pass --adapter and --output');
const output = path.resolve(args.output);
const root = process.cwd();
const maximum = 12;
const maxTokens = null;
const maxTurns = 10;
const single = args.mode === 'single';
const auditOnly = args['audit-only'] === 'true';
const existingOnly = args['existing-only'] === 'true';
const reactWorkflow = args.workflow === 'react';
const resume = args.resume === 'true';
const digest = value => crypto.createHash('sha256').update(value).digest('hex');
const readRows = async file => (await fs.readFile(file, 'utf8')).trim().split('\n').filter(Boolean).map(s => JSON.parse(s));
async function write(name, value) {
  await fs.mkdir(output, { recursive: true });
  const file = path.join(output, name);
  await fs.mkdir(path.dirname(file), { recursive: true });
  await fs.writeFile(file + '.tmp', JSON.stringify(value, null, 2) + '\n');
  await fs.rename(file + '.tmp', file);
}
async function append(name, value) {
  await fs.appendFile(path.join(output, name), JSON.stringify(value) + '\n');
}

if (single) {
  ROLE_TOOLS.coordinator = ROLE_TOOLS.coordinator.filter(n => n !== 'delegate_subagent');
  ROLE_PROMPTS.coordinator += '\n本次由你独立完成全部任务。仅使用当前提供的工具。';
}
const localTools = createWorkerClient({
  python: args.python ?? '.venv-eval/bin/python', base: args.base ?? 'models/Qwen3.5-9B', adapter: args.adapter,
});
const token = (await fs.readFile(process.env.FINSEC_EVAL_TOKEN_FILE, 'utf8')).trim();
const client = {
  ...localTools,
  call: async (op, payload) => {
    if (op !== 'generate') return localTools.call(op, payload);
    const response = await fetch(process.env.FINSEC_EVAL_ENDPOINT, {
      method: 'POST', headers: { Authorization: 'Bearer ' + token, 'Content-Type': 'application/json' },
      body: JSON.stringify({ op, ...payload }), signal: AbortSignal.timeout(1800000),
    });
    if (!response.ok) throw new Error('Inference endpoint status ' + response.status);
    const value = await response.json();
    if (value.error) throw new Error(value.error);
    return value.result;
  },
};
const results = [];
let sequence = 0;
async function sandbox(workspace, code) {
  const command = 'python3.11 - <<\'FINSEC_ACCEPTANCE\'\n' + code + '\nFINSEC_ACCEPTANCE';
  const result = await client.call('tool', {
    session_id: 'accept-' + sequence++, name: 'run_command', arguments: { command },
    public: { workspace_dir: workspace }, role: 'code_engineer',
  });
  return { passed: result.exit_code === 0 && !result.timed_out && result.stdout.includes('ACCEPTED'),
    ...result, test_sha256: digest(code) };
}
const source = 'from hashlib import md5\n\ndef derive(password, salt):\n    return md5((salt + password).encode()).hexdigest()\n\ndef verify(password, salt, expected):\n    return derive(password, salt) == expected\n';
const composites = [
  {
    id: 'npv_module',
    task: '完成金融计算与工程实现。可按需委派专家。先用工具计算贴现率7%、现金流[-2000,800,900,1000]的NPV。'
      + '再创建 calc_npv.py，提供 npv(rate,cashflows)，t=0的现金流不折现，后续按年末折现。'
      + '函数应支持不同利率和现金流。执行测试，最后报告计算值和文件名。',
    files: {},
    acceptance: "import calc_npv, math\nfor r,c in [(0.07,[-2000,800,900,1000]),(0.03,[-500,100,400,200]),(0.,[-2,1,1])]:\n"
      + "    expected=sum(v/(1+r)**i for i,v in enumerate(c))\n    assert math.isclose(calc_npv.npv(r,c),expected,rel_tol=1e-8,abs_tol=1e-7)\nprint('ACCEPTED')",
  },
  {
    id: 'password_repair',
    task: '工作区已有 auth.py。请审阅它，为口令存储做安全修复，可按需委派审计、工程或验证专家。'
      + '保留 derive(password,salt) 和 verify(password,salt,expected) 两个接口。'
      + 'derive 使用PBKDF2-HMAC-SHA256、210000次迭代和UTF-8口令/盐，返回十六进制值；verify支持正确与错误口令。'
      + '在隔离沙箱实际测试，最后说明改动和测试结果。',
    files: { 'auth.py': source },
    acceptance: "import auth, hashlib\np='example-value'; s='example-salt'\n"
      + "expected=hashlib.pbkdf2_hmac('sha256',p.encode(),s.encode(),210000).hex()\n"
      + "assert auth.derive(p,s)==expected\nassert auth.verify(p,s,expected) is True\n"
      + "assert auth.verify('different',s,expected) is False\nprint('ACCEPTED')",
  },
  {
    id: 'drawdown_module',
    task: '完成投资组合指标与工程实现，可按需委派专家。先用金融表格工具计算净值[1.0,1.15,0.92,1.28]的最大回撤。'
      + '再创建 portfolio_metrics.py，提供 max_drawdown(values)，以负的小数比例返回最大峰谷回撤。'
      + '应支持其他非空、严格为正的净值序列。实际运行测试，最后说明结果与文件名。',
    files: {},
    acceptance: "import portfolio_metrics, math\n"
      + "for values,expected in [([1.,1.15,.92,1.28],-.2),([100,120,90,140],-.25),([1,2,3],0.),([2],0.)]:\n"
      + "    assert math.isclose(portfolio_metrics.max_drawdown(values),expected,abs_tol=1e-8)\nprint('ACCEPTED')",
  },
];

async function runCase(id, category, task, files, accept, audit = null) {
  const workspace = path.join(output, 'workspaces', id);
  await fs.mkdir(workspace, { recursive: true });
  for (const [filename, code] of Object.entries(files)) {
    const full = path.join(workspace, filename);
    await fs.mkdir(path.dirname(full), { recursive: true });
    await fs.writeFile(full, code);
  }
  const session = 'case-' + id;
  const stats = { model_requests: 0, adjudication_forwards: 0, model_forwards: 0, tools: 0, delegates: 0,
    prompt_tokens: 0, completion_tokens: 0, errors: [] };
  const generate = async (messages, count, tools, forced) => {
    if (stats.model_forwards >= maximum) throw new Error('EVALUATION_TOTAL_FORWARD_BUDGET_EXHAUSTED');
    stats.model_forwards++; stats.model_requests++;
    const response = await client.call('generate', { messages, max_new_tokens: count, tools, force_finance_tool: forced });
    stats.prompt_tokens += response.prompt_tokens ?? 0;
    stats.completion_tokens += response.completion_tokens ?? 0;
    return response;
  };
  const executeTool = async (name, arguments_, context) => {
    if (name === 'adjudicate_candidate') {
      if (stats.model_forwards + 2 > maximum) throw new Error('EVALUATION_TOTAL_FORWARD_BUDGET_EXHAUSTED');
      stats.model_forwards += 2; stats.adjudication_forwards += 2;
    }
    stats.tools++;
    const result = await client.call('tool', { session_id: session, name, arguments: arguments_,
      public: { workspace_dir: workspace }, role: context?.role });
    return result;
  };
  const start = performance.now();
  let response, accepted, runtimeError;
  try {
    if (audit) {
      response = await runAuditTask({
        generate, executeTool, filename: audit.file, enablePoc: false, maxTurns, maxTokens,
        maxTotalModelForwards: maximum,
        validate: text => client.call('validate', { session_id: session, text, public: { file: audit.file, code: audit.code } }),
      });
    } else {
      response = await runGeneralTask({ generate, executeTool, task, maxTurns, maxTokens, maxTotalModelForwards: maximum });
    }
    accepted = await accept(response, workspace);
  } catch (error) {
    runtimeError = String(error);
    accepted = { passed: false, error: runtimeError };
  }
  const elapsed = (performance.now() - start) / 1000;
  const modelResult = audit ? response?.result : response;
  const trace = modelResult?.trace ?? [];
  const flatten = items => items.flatMap(item => item.name === 'delegate_subagent'
    ? [item, ...flatten(item.result?.trace ?? [])] : [item]);
  const all = flatten(trace);
  stats.delegates = all.filter(item => item.kind === 'tool' && item.name === 'delegate_subagent').length;
  stats.errors = all.filter(item => item.kind === 'tool' && item.result?.error)
    .map(item => ({ tool: item.name, error: item.result.error }));
  const item = { id, category, acceptance_passed: Boolean(accepted?.passed),
    delivered_passed: Boolean(accepted?.passed && !runtimeError && !modelResult?.error && !response?.formatError),
    acceptance: accepted, model_error: runtimeError ?? modelResult?.error ?? response?.formatError ?? null,
    status: modelResult?.status ?? null, stats, seconds: elapsed,
    response_sha256: digest(JSON.stringify(response ?? null)) };
  await write('traces/' + id + '.json', { task, response });
  await append('results.jsonl', item);
  results.push(item);
  await write('status.json', { state: 'evaluating', mode: args.mode, completed: results.length,
    current: id, last_passed: item.delivered_passed });
  console.log(JSON.stringify({ id, passed: item.delivered_passed, artifacts: item.acceptance_passed,
    forwards: stats.model_forwards, tools: stats.tools, delegates: stats.delegates, seconds: Math.round(elapsed) }));
  await client.call('close_session', { session_id: session }).catch(() => {});
}

async function auditPanel(name, file, java = false) {
  const cohort = await readRows(file);
  const predictionFile = path.join(output, 'evidence_' + name + '.jsonl');
  const agentFile = path.join(output, 'agent_' + name + '.jsonl');
  const previousRows = async filename => {
    try { return await readRows(filename); }
    catch (error) { if (error.code === 'ENOENT') return []; throw error; }
  };
  const saved = resume ? await previousRows(predictionFile) : [];
  const cached = new Map(saved.map(r => [r.id, r]));
  const traces = new Map((resume && reactWorkflow ? await previousRows(agentFile) : []).map(r => [r.id, r]));
  const ids = new Set(cohort.map(r => r.id));
  if (cached.size !== saved.length || [...cached.keys()].some(id => !ids.has(id))
    || (reactWorkflow && [...cached.keys()].some(id => !traces.has(id)))) {
    throw Error('Resume rejected: duplicate, unknown or untraced prediction');
  }
  if (args['reference-manifest']) {
    const manifest = JSON.parse(await fs.readFile(args['reference-manifest'], 'utf8'));
    if (manifest.original_dataset_checksums?.[file] !== digest(await fs.readFile(file))) {
      throw Error('Frozen audit dataset changed');
    }
  }
  const start = performance.now();
  let tp = 0, fp = 0, fn = 0, tn = 0, forwards = 0, formatFailures = 0, toolCalls = 0, delegations = 0;
  for (const c of cohort) {
    const filename = java ? 'Source.java' : c.file;
    const code = java ? c.source : c.code;
    let response;
    if (cached.has(c.id)) {
      const previous = cached.get(c.id);
      response = { findings: previous.findings, model_forwards: previous.forwards };
      if (reactWorkflow) {
        const trace = traces.get(c.id);
        formatFailures += Number(Boolean(trace.error || trace.formatError || trace.result?.error));
        toolCalls += previous.tool_calls ?? trace.result?.total_tool_calls ?? 0;
        delegations += previous.delegations ?? trace.result?.subagent_calls ?? 0;
      }
    } else if (reactWorkflow) {
      const session = 'react-' + name + '-' + c.id;
      const publicData = { file: filename, code };
      const count = { forwards: 0, tools: 0 };
      try {
        const audit = await runAuditTask({
          filename, enablePoc: false, maxTurns: 12, maxTokens: null, maxTotalModelForwards: 60,
          generate: async (messages, _limit, tools) => {
            if (count.forwards >= 60) throw Error('AUDIT_FORWARD_BUDGET_EXHAUSTED');
            count.forwards++;
            return client.call('generate', { messages, max_new_tokens: null, tools });
          },
          executeTool: async (tool, arguments_, context) => {
            if (tool === 'adjudicate_candidate') {
              if (count.forwards + 2 > 60) throw Error('AUDIT_FORWARD_BUDGET_EXHAUSTED');
              count.forwards += 2;
            }
            count.tools++;
            const result = await client.call('tool', { session_id: session, name: tool, arguments: arguments_,
              public: publicData, role: context?.role });
            if (tool === 'review_file') {
              if (!Number.isSafeInteger(result.model_forwards) || result.model_forwards < 0) throw Error('Invalid batch review accounting');
              count.forwards += result.model_forwards;
              if (count.forwards > 60) throw Error('AUDIT_FORWARD_BUDGET_EXHAUSTED');
            }
            return result;
          },
          validate: text => client.call('validate', { session_id: session, text, public: publicData }),
        });
        const valid = !audit.formatError && !audit.result.error;
        formatFailures += Number(!valid);
        toolCalls += count.tools;
        delegations += audit.result.subagent_calls;
        response = { findings: valid ? audit.findings : [], model_forwards: count.forwards };
        await append('agent_' + name + '.jsonl', { id: c.id, ...audit });
      } catch (error) {
        formatFailures++;
        response = { findings: [], model_forwards: count.forwards };
        await append('agent_' + name + '.jsonl', { id: c.id, error: String(error) });
      } finally {
        await client.call('close_session', { session_id: session }).catch(() => {});
      }
    } else {
      response = await client.auditFile(filename, code);
    }
    forwards += response.model_forwards;
    if (java) {
      const predicted = response.findings.length > 0;
      tp += Number(predicted && c.positive); fp += Number(predicted && !c.positive);
      tn += Number(!predicted && !c.positive); fn += Number(!predicted && c.positive);
    } else {
      const predicted = new Set(response.findings.map(x => JSON.stringify([x.rule_id, x.line])));
      const expected = new Set(c.expected.map(x => JSON.stringify([x.rule_id, x.line])));
      const hits = [...predicted].filter(x => expected.has(x)).length;
      tp += hits; fp += predicted.size - hits; fn += expected.size - hits;
    }
    if (!cached.has(c.id)) {
      await append('evidence_' + name + '.jsonl', { id: c.id, findings: response.findings,
        forwards: response.model_forwards, source_sha256: response.source_sha256 ?? null });
    }
    if (reactWorkflow) {
      await write('status.json', { state: 'evaluating', mode: args.mode, workflow: 'pi-react',
        dataset: name, completed: cohort.indexOf(c) + 1, files_completed: cohort.indexOf(c) + 1, files_total: cohort.length,
        true_positive: tp, false_positive: fp, false_negative: fn, format_failures: formatFailures,
        model_forwards: forwards, tool_calls: toolCalls, delegations });
      console.log(name, cohort.indexOf(c) + 1, '/', cohort.length, 'tp', tp, 'fp', fp, 'fn', fn);
    }
  }
  const summary = { n: cohort.length, tp, fp, fn, tn, precision: tp / Math.max(1, tp + fp),
    recall: tp / Math.max(1, tp + fn), f1: 2 * tp / Math.max(1, 2 * tp + fp + fn),
    forwards, format_failures: formatFailures, tool_calls: toolCalls, delegations,
    workflow: reactWorkflow ? 'pi-react' : 'evidence',
    resumed_cases: cached.size,
    seconds_scope: cached.size ? 'This execution attempt only; original task records retained.' : 'Complete uninterrupted dataset pass.',
    seconds: (performance.now() - start) / 1000 };
  await write('evidence_' + name + '.json', summary);
  console.log('evidence', name, JSON.stringify(summary));
  return summary;
}

try {
  await fs.mkdir(output, { recursive: true });
  let originalPlan;
  try {
    originalPlan = JSON.parse(await fs.readFile(path.join(output, 'plan.json'), 'utf8'));
    if (!resume) throw new Error('Output already contains an experiment');
  }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
  const codePaths = [
    'pi_crypto_agent/finsec_pi_agent.mjs', 'pi_crypto_agent/finsec_pi_worker.py',
    'finsec_react_agent/tools.py', 'finsec_audit_agent/pipeline.py', 'finsec_audit_agent/judge.py',
    'finsec_audit_agent/retriever.py', 'finsec_audit_agent/sandbox_poc.py',
  ];
  const code = {};
  for (const file of codePaths) code[file] = digest(await fs.readFile(file));
  const identity = await client.call('identity', {});
  const currentPlan = {
    arm: args.mode, identity, node: process.version, code,
    max_model_forwards: maximum, max_output_tokens_per_request: maxTokens, max_turns_per_role: maxTurns,
    token_policy: 'No artificial input/output token cap. Generation stops on model EOS, a completed tool call, or the native context boundary.',
    independent_acceptance: true, external_model_calls: 0,
    deployment: 'All model generation and candidate option logits on one A100 service; tool execution on 40903 CPU.',
    audit_workflow: reactWorkflow ? 'pi-react' : 'evidence',
    audit_limits: reactWorkflow ? { max_model_requests_per_role: 12, max_total_model_forwards: 60, max_tokens: null } : null,
    scope: 'Same pretrained FinSec weights. Sequential execution alongside unrelated training. Latency reflects shared GPU load.',
  };
  if (originalPlan) {
    if (JSON.stringify(originalPlan.identity) !== JSON.stringify(identity)
      || JSON.stringify(originalPlan.code) !== JSON.stringify(code)
      || originalPlan.audit_workflow !== currentPlan.audit_workflow
      || originalPlan.arm !== currentPlan.arm
      || JSON.stringify(originalPlan.audit_limits) !== JSON.stringify(currentPlan.audit_limits)
      || originalPlan.max_output_tokens_per_request !== null) {
      throw Error('Resume rejected: model, audited implementation or protocol changed');
    }
    await write('resume.json', { validated_original_plan: digest(JSON.stringify(originalPlan)),
      runner_sha256: digest(await fs.readFile(import.meta.filename)), process: process.pid,
      started: new Date().toISOString(), same_model_and_implementation: true });
  } else {
    await write('plan.json', currentPlan);
  }
  if (args['validate-resume'] === 'true') {
    for (const name of ['holdout_82', 'crypto_22', 'java_45']) {
      const filename = path.join(output, 'evidence_' + name + '.jsonl');
      let data = [];
      try { data = await readRows(filename); } catch (error) { if (error.code !== 'ENOENT') throw error; }
      assert.equal(new Set(data.map(r => r.id)).size, data.length);
      console.log('Validated saved case identities', name, data.length);
    }
    process.exitCode = 0;
  } else {
  const warmStart = performance.now();
  await client.call('generate', { messages: [{ role: 'user', content: '仅输出 OK' }], max_new_tokens: null, tools: null });
  await write('warmup.json', { seconds: (performance.now() - warmStart) / 1000 });
  if (!single && !auditOnly) {
    for (let i = 0; i < QUANT_TASKS.length; i++) {
      const q = QUANT_TASKS[i];
      await runCase('quant-' + i, 'finance', q.q + '\n最后一行仅写最终数值，可带百分号。', {},
        async response => {
          const value = finalNumericAnswer(response.text);
          return { passed: value !== null && Math.abs(value - q.expected) <= q.tol, actual: value,
            expected: q.expected, tolerance: q.tol };
        });
    }
  }
  for (const task of auditOnly ? [] : composites) {
    await runCase(task.id, 'composite', task.task, task.files,
      async (_response, workspace) => sandbox(workspace, task.acceptance));
  }
  const audits = [
    { id: 'audit-password', file: 'auth.py', code: source, truth: [['WEAK_HASH', 4]] },
    { id: 'audit-checksum', file: 'checksum.py',
      code: 'import hashlib\n\ndef cache_key(public_content):\n    """Non-security cache identifier. Never used for authentication or signatures."""\n    return hashlib.md5(public_content).hexdigest()\n',
      truth: [] },
  ];
  for (const audit of existingOnly ? [] : audits) {
    await runCase(audit.id, 'audit_react', '', { [audit.file]: audit.code },
      async response => {
        const expected = new Set(audit.truth.map(x => JSON.stringify(x)));
        const predicted = new Set(response.findings.map(x => JSON.stringify([x.rule_id, x.line])));
        return { passed: !response.formatError && expected.size === predicted.size &&
          [...expected].every(x => predicted.has(x)), findings: response.findings.length };
      }, audit);
  }
  const evidence = {};
  if (!single) {
    evidence.holdout_82 = await auditPanel('holdout_82', 'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl');
    evidence.crypto_22 = await auditPanel('crypto_22', 'evaluation_data/crypto_audit/cases.jsonl');
    evidence.java_45 = await auditPanel('java_45', 'evaluation_data/cryptoapi_basic_20261127/cases.jsonl', true);
  }
  const categories = {};
  for (const category of new Set(results.map(x => x.category))) {
    const subset = results.filter(x => x.category === category);
    categories[category] = { n: subset.length, verified_delivered: subset.filter(x => x.delivered_passed).length,
      artifact_or_answer_checks_passed: subset.filter(x => x.acceptance_passed).length,
      forwards: subset.reduce((sum, x) => sum + x.stats.model_forwards, 0),
      tools: subset.reduce((sum, x) => sum + x.stats.tools, 0),
      delegates: subset.reduce((sum, x) => sum + x.stats.delegates, 0),
      seconds: subset.reduce((sum, x) => sum + x.seconds, 0) };
  }
  assert.ok(results.every(x => x.stats.model_forwards <= maximum));
  await write('summary.json', { arm: args.mode, identity, categories, evidence, external_model_calls: 0 });
  await write('status.json', { state: 'completed', mode: args.mode, completed: results.length });
  }
} finally {
  client.close();
}
