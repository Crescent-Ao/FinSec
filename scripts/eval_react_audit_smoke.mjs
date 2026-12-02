/** ReAct Agentic workflow verification on crypto_audit_22 + multi-file repo. */
import fs from 'node:fs';
import path from 'node:path';
import { createWorkerClient } from '../pi_crypto_agent/cli_finsec_pi.mjs';
import { runAuditTask, runGeneralTask } from '../pi_crypto_agent/finsec_pi_agent.mjs';

const adapter = process.argv[2] || 'outputs/finsec_v2_20261127/selected_finsec_v2';
const outDir = path.resolve(process.argv[3] || 'outputs/finsec_v2_20261127/pi_mas_v2_react');
fs.mkdirSync(outDir, { recursive: true });

const client = createWorkerClient({
  python: '.venv-eval/bin/python',
  base: 'models/Qwen3.5-9B',
  adapter,
});
const generate = (messages, max_new_tokens, tools) => client.call('generate', { messages, max_new_tokens, tools });

const rows = p => fs.readFileSync(p, 'utf8').trim().split('\n').filter(Boolean).map(s => JSON.parse(s));

try {
  const identity = await client.call('identity', {});
  const cases = rows('evaluation_data/crypto_audit/cases.jsonl');
  let tp = 0, fp = 0, fn = 0, exact = 0, formatOk = 0, firstPass = 0, benign = 0, benignFp = 0;
  let totalTools = 0, totalForwards = 0, subagents = 0, pocVerified = 0;
  const preds = [];

  for (let i = 0; i < cases.length; i++) {
    const c = cases[i];
    const sid = `react-c22-${i}`;
    const pub = { file: c.file, code: c.code };
    const audit = await runAuditTask({
      generate,
      filename: c.file,
      enablePoc: true,
      maxTurns: 12,
      executeTool: (name, args, ctx) => client.call('tool', { session_id: sid, name, arguments: args, public: pub, role: ctx?.role }),
      validate: text => client.call('validate', { session_id: sid, text, public: pub }),
    });
    await client.call('close_session', { session_id: sid }).catch(() => {});

    const truth = new Set(c.expected.map(e => `${e.rule_id}:${e.line}`));
    const pred = new Set(audit.findings.map(f => `${f.rule_id}:${f.line}`));
    const hits = [...pred].filter(x => truth.has(x)).length;
    tp += hits;
    fp += pred.size - hits;
    fn += truth.size - hits;
    const ok = audit.formatError === null && !audit.result.error;
    formatOk += Number(ok);
    firstPass += Number(audit.firstPassValid);
    exact += Number(ok && hits === truth.size && pred.size === hits);
    if (truth.size === 0) {
      benign++;
      if (pred.size > 0) benignFp++;
    }
    totalTools += audit.result.total_tool_calls;
    totalForwards += audit.result.total_model_forwards;
    subagents += audit.result.subagent_calls;
    pocVerified += audit.result.trace.filter(
      s => s.kind === 'tool' && s.name === 'verify_crypto_poc' && ['verified_exploit', 'behavior_observed', 'timing_observed'].includes(s.result?.poc_status)
    ).length;

    preds.push({
      id: c.id,
      file: c.file,
      findings: audit.findings,
      valid: ok,
      first_pass: audit.firstPassValid,
      tool_calls: audit.result.total_tool_calls,
      model_forwards: audit.result.total_model_forwards,
      tools_used: audit.result.trace.filter(s => s.kind === 'tool').map(s => s.name),
    });
    if ((i + 1) % 11 === 0 || i + 1 === cases.length) {
      console.log(`[react crypto_audit_22] ${i + 1}/${cases.length} tp=${tp} fp=${fp} fn=${fn} tools=${totalTools}`);
    }
  }

  // Multi-file ReAct verification on py_payment_gateway workspace
  const repoDir = path.resolve('evaluation_data/finsec_agent_extended_20261128/multifile_repos/py_payment_gateway');
  const repoPublic = { workspace_dir: repoDir, file: 'gateway.py', code: fs.readFileSync(path.join(repoDir, 'gateway.py'), 'utf8') };
  const sidRepo = 'react-multifile-gateway';
  const repoRes = await runGeneralTask({
    generate,
    executeTool: (name, args, ctx) => client.call('tool', { session_id: sidRepo, name, arguments: args, public: repoPublic, role: ctx?.role }),
    task: '请协同密码学审计员对当前工作区开展跨文件安全审计：1) 使用 list_files 与 static_scan 全面检索所有文件中的跨文件常量与密码误用；2) 使用 verify_crypto_poc 验证 Python ECB/IV/KDF 动态行为；3) 汇总各文件发现的漏洞与修复建议。',
    maxTurns: 12,
  });
  await client.call('close_session', { session_id: sidRepo }).catch(() => {});

  const prec = tp / Math.max(1, tp + fp);
  const rec = tp / Math.max(1, tp + fn);
  const f1 = (prec + rec) > 0 ? 2 * prec * rec / (prec + rec) : 0;

  const summary = {
    audit_workflow: 'react',
    model_identity: identity,
    external_model_calls: 0,
    crypto_audit_22_react: {
      cases: cases.length,
      tp, fp, fn,
      precision: prec,
      recall: rec,
      f1,
      case_exact_match: exact / cases.length,
      benign_cases: benign,
      benign_fp: benignFp,
      first_pass_format_valid_rate: firstPass / cases.length,
      format_valid_rate: formatOk / cases.length,
      total_tool_calls: totalTools,
      total_model_forwards: totalForwards,
      subagent_calls: subagents,
      poc_verified: pocVerified,
    },
    multifile_gateway_react_smoke: {
      workspace: 'evaluation_data/finsec_agent_extended_20261128/multifile_repos/py_payment_gateway',
      status: repoRes.status,
      completed: !repoRes.error && repoRes.total_tool_calls >= 2 && repoRes.text.length > 40,
      turns: repoRes.total_model_calls,
      total_tool_calls: repoRes.total_tool_calls,
      model_forwards: repoRes.total_model_forwards,
      subagent_calls: repoRes.subagent_calls,
      tools_invoked: repoRes.trace.filter(s => s.kind === 'tool').map(s => ({ role: s.role, name: s.name })),
      final_answer_preview: repoRes.text.slice(0, 500),
    },
  };
  fs.writeFileSync(path.join(outDir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  fs.writeFileSync(path.join(outDir, 'predictions.jsonl'), preds.map(x => JSON.stringify(x)).join('\n') + '\n');
  console.log(JSON.stringify(summary, null, 2));
} finally {
  client.close();
}
