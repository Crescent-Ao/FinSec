/** CLI for FinSec-MAS Pi-Agent Multi-Agent ReAct Cluster. */
import { spawn } from 'node:child_process';
import readline from 'node:readline';
import { runCompetitionChat } from './competition_chat.mjs';
import { runGeneralTask } from './finsec_pi_agent.mjs';

function parseArgs(argv) {
  const out = { role: 'coordinator', base: 'models/Qwen3.5-9B', python: '.venv-eval/bin/python' };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--chat') out.chat = true;
    else if (k.startsWith('--')) out[k.slice(2)] = argv[++i];
  }
  return out;
}

export function createWorkerClient({ python = process.env.FINSEC_PYTHON || '.venv-eval/bin/python', base, adapter, guardNpz }) {
  const args = ['pi_crypto_agent/finsec_pi_worker.py', '--base', base];
  if (adapter && String(adapter).trim().toLowerCase() !== 'none') args.push('--adapter', adapter);
  if (guardNpz) args.push('--guard-npz', guardNpz);
  const proc = spawn(python, args, { stdio: ['pipe', 'pipe', 'inherit'] });
  const rl = readline.createInterface({ input: proc.stdout });
  let nextId = 1;
  const pending = new Map();
  let terminalError;
  function fail(error) {
    terminalError ??= error;
    for (const entry of pending.values()) entry.reject(terminalError);
    pending.clear();
  }
  proc.on('error', fail);
  proc.stdin.on('error', fail);
  proc.on('close', (code, signal) => fail(new Error(`FinSec worker exited (${signal ?? code})`)));
  rl.on('line', line => {
    if (!line.trim()) return;
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      fail(new Error('Invalid JSON from FinSec worker'));
      proc.kill();
      return;
    }
    const entry = pending.get(msg.id);
    if (!entry) return;
    if (msg.event) {
      try { entry.onEvent?.(msg.event); }
      catch (error) { pending.delete(msg.id); entry.reject(error); }
      return;
    }
    pending.delete(msg.id);
    if (msg.error) entry.reject(new Error(msg.error));
    else entry.resolve(msg.result);
  });
  const call = (op, payload, onEvent) => new Promise((resolve, reject) => {
    if (terminalError) return reject(terminalError);
    const id = nextId++;
    pending.set(id, { resolve, reject, onEvent });
    proc.stdin.write(JSON.stringify({ id, op, ...payload }) + '\n');
  });
  return {
    call,
    pid: proc.pid,
    auditFile: (filename, code, enablePoc = false) => call('audit_source', { filename, code, enable_poc: Boolean(enablePoc) }),
    auditProject: (workspaceDir, enablePoc = true) => call('audit_project', { workspace_dir: workspaceDir, enable_poc: Boolean(enablePoc) }),
    close: () => { proc.stdin.end(); proc.kill(); },
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const opts = parseArgs(process.argv);
  if (!opts.adapter) throw new Error('--adapter is required');
  if (opts.chat && (opts.task || opts['audit-file'])) throw new Error('Choose --chat, --task or --audit-file');
  const fs = await import('node:fs');
  const path = await import('node:path');
  const client = createWorkerClient({ python: opts.python, base: opts.base, adapter: opts.adapter, guardNpz: opts['guard-npz'] });
  const sessionId = `cli-${Date.now()}`;
  const publicCtx = opts.workspace ? { workspace_dir: opts.workspace } : {};
  const generate = (messages, max_new_tokens, tools, force_finance_tool) => client.call('generate', { messages, max_new_tokens, tools, force_finance_tool });
  const executeTool = (name, args, context) => client.call('tool', {
    session_id: sessionId, name, arguments: args, public: publicCtx, role: context?.role });
  const guardCheck = opts['guard-npz'] ? text => client.call('guard_check', { text }) : null;

  try {
    if (opts.chat) {
      await runCompetitionChat({ workspace: opts.workspace ?? process.cwd(), auditFile: client.auditFile,
        generate, guardCheck, executeTool: (name, args) => client.call('chat_tool', { name, arguments: args }) });
    } else if (opts['audit-file']) {
      const code = fs.readFileSync(opts['audit-file'], 'utf8');
      const filename = path.basename(opts['audit-file']);
      const out = await client.auditFile(filename, code);
      // Keep the CLI result envelope while exposing the evidence route's actual decisions.
      const result = { text: JSON.stringify({ findings: out.findings }), error: null, trace: [],
        model_calls: out.model_forwards, tool_calls: 0, subagent_calls: 0, external_model_calls: 0, token_usage: null };
      console.log(JSON.stringify({ ...out, workflow: 'evidence', result, formatError: null,
        firstPassValid: null, repairs: 0 }, null, 2));
    } else if (opts.task) {
      const out = await runGeneralTask({ generate, executeTool, guardCheck, task: opts.task, role: opts.role,
        maxTotalModelForwards: Number(opts['max-model-forwards'] ?? 10) });
      console.log(JSON.stringify(out, null, 2));
    } else {
      throw new Error('Provide --chat, --task or --audit-file');
    }
  } finally {
    await client.call('close_session', { session_id: sessionId }).catch(() => {});
    client.close();
  }
}
