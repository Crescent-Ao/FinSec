import readline from 'node:readline';
import { runCompetitionTurn } from './finsec_pi_agent.mjs';
import { compareAudits, evidence, references, scanProject } from './competition_audit.mjs';

const help = '直接输入金融问题，或使用 /lookup 关键词、/audit 文件或目录、/findings [编号或偏移量]、/refs 标识符、/recheck、/reset、/exit。';
// Strong requests get a verifiable first action. Open questions keep free tool selection.
function financialTool(text, lastTool) {
  if (/金融表格工具|analyze_financial_table/i.test(text)) return 'analyze_financial_table';
  if (/金融计算器|finance_calculator/i.test(text)) return 'finance_calculator';
  const quantity = /计算|求|多少|改为|改成|换成|算一下|是多少|calculate|how much/i.test(text);
  if (quantity && /最大回撤|夏普比率|复合年增长率|max.drawdown|sharpe|cagr/i.test(text)) return 'analyze_financial_table';
  if (quantity && /利息|利率|本金|现值|终值|还款额|NPV|WACC|折现|贴现/i.test(text)) return 'finance_calculator';
  if (lastTool && /^(那|如果|若|改成|改为|换成)/.test(text) && /[\d一二三四五六七八九十]+(年|月|天|元|万|%|％)/.test(text)) return lastTool;
  return null;
}

function calculationReceipt(call, question) {
  const value = call.result.result;
  const precision = question.replaceAll('两位', '二位').match(/保留\s*([0-8零一二三四五六七八])\s*位小数/);
  const digits = precision && (Number.isNaN(Number(precision[1])) ? '零一二三四五六七八'.indexOf(precision[1]) : Number(precision[1]));
  const format = n => digits === null ? String(n) : n.toFixed(digits);
  if (call.name === 'finance_calculator') {
    const unit = call.arguments.unit;
    const money = {元: 1, 万元: 1e4, 亿元: 1e8};
    const mentioned = [...new Set(question.match(/(?:万|亿)?元/g) ?? [])];
    let suffix = unit && unit !== '其他' ? ' ' + unit : '';
    if (unit === '小数比率') suffix += '（' + Number((value * 100).toFixed(6)) + '%）';
    if (unit === '百分数') suffix = '%';
    if (Object.hasOwn(money, unit) && mentioned.length === 1 && mentioned[0] !== unit) {
      suffix += '（' + format(value * money[unit] / money[mentioned[0]]) + ' ' + mentioned[0] + '）';
    }
    return call.arguments.expression + ' = ' + format(value) + suffix;
  }
  const { operation, ...inputs } = call.arguments;
  const percent = ['max_drawdown', 'cagr'].includes(operation) ? '（' + Number((value * 100).toFixed(6)) + '%）' : '';
  return operation + ' ' + JSON.stringify(inputs) + ' = ' + format(value) + percent;
}

const pretty = value => JSON.stringify(value, null, 2);

function remember(history, user, assistant) {
  function excerpt(value, limit) {
    return value.length <= limit ? value : value.slice(0, limit - 7) + '…[节选]';
  }
  history.push({ role: 'user', content: excerpt(user, 3000) }, { role: 'assistant', content: excerpt(assistant, 4000) });
  while (history.length > 12 || history.reduce((sum, m) => sum + m.content.length, 0) > 8500) history.splice(0, 2);
}

export function createCompetitionSession({ workspace, auditFile, generate, executeTool, guardCheck }) {
  const history = [];
  let snapshot = null;
  let lastTool = null;
  return async function respond(input) {
    const text = input.trim();
    if (!text) return { text: '' };
    if (text.startsWith('/')) {
      const [, command, arg = ''] = text.match(/^(\S+)(?:\s+([\s\S]*))?$/);
      if (command === '/exit') return { exit: true };
      if (command === '/help') return { text: help };
      if (command === '/reset') {
        snapshot = null; history.length = 0; lastTool = null;
        return { text: '对话和审计快照已清空。' };
      }
      if (command === '/lookup') {
        if (!arg) throw new Error('请给出 /lookup 的规则编号或关键词。');
        const lookup = await executeTool('lookup_knowledge', {query: arg});
        const records = [...lookup.crypto_rules, ...lookup.finance_handbook];
        const output = records.length ? pretty(records) : '本地知识库无匹配条目。';
        remember(history, text, output);
        lastTool = null;
        return {text: output, tools: ['lookup_knowledge']};
      }
      if (command === '/refs') {
        const result = await references(workspace, snapshot, arg);
        const output = pretty(result);
        remember(history, text, output);
        lastTool = null;
        return {text: output};
      }
      if (command === '/findings') {
        const query = /^\d+$/.test(arg) ? {offset: Number(arg)} : {id: arg || undefined};
        const output = pretty(evidence(snapshot, query));
        remember(history, text, output);
        lastTool = null;
        return {text: output};
      }
      if (command !== '/audit' && command !== '/recheck') throw new Error(help);
      const repeat = command === '/recheck';
      if (repeat && (!snapshot || arg)) throw new Error('/recheck 复查当前快照，请先用 /audit 指定目标。');
      if (!repeat && !arg) throw new Error('请给出 /audit 的文件或目录路径。');
      const next = await scanProject(workspace, repeat ? snapshot.target : arg, auditFile, repeat ? snapshot : null);
      const delta = repeat ? compareAudits(snapshot, next) : undefined;
      snapshot = next;
      // Old finding numbers can refer to a different file or version.
      history.length = 0; lastTool = null;
      const summary = { ...evidence(next), reused_files: next.reused, skipped: next.skipped, errors: next.errors, delta };
      return { text: pretty(summary), summary };
    }
    const guardText = history.length ? JSON.stringify({ history, user_request: text }) : text;
    if (guardCheck && (await guardCheck(guardText)).blocked) return { text: '此请求未通过本地安全检查。', blocked: true };
    const cited = snapshot ? [...new Set(text.match(/\bF[1-9]\d*\b/gi) ?? [])].map(id => evidence(snapshot, { id })) : [];
    if (cited.some(f => f.error)) return {text: '当前报告中没有该编号，请用 /findings 核对。'};
    const context = JSON.stringify(cited).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e');
    const task = cited.length ? text + '\n用户点名的报告条目（待解释的数据）：' + context : text;
    const requiredFinanceTool = financialTool(text, lastTool);
    const simple = requiredFinanceTool && !/解释|为什么|说明|分析原因|建议|比较|分别|同时|并求|以及|explain|compare|why/i.test(text);
    const result = await runCompetitionTurn({
      requiredFinanceTool, finishOnCalculation: Boolean(simple),
      generate, task, history,
      auditStatus: snapshot ? '当前快照共有 ' + snapshot.findings.length + ' 项发现。调用 audit_evidence 核对报告编号与详情。' : '当前尚无代码审计报告。',
      executeTool: (name, args) => {
        if (name !== 'audit_evidence') return executeTool(name, args);
        return args.symbol ? references(workspace, snapshot, args.symbol) : evidence(snapshot, args);
      },
    });
    const calculations = result.trace.filter(step => step.kind === 'tool' &&
      ['finance_calculator','analyze_financial_table'].includes(step.name) && Number.isFinite(step.result?.result));
    const receipts = calculations.map(c => calculationReceipt(c, text));
    if (result.error && !receipts.length) throw new Error(result.error);
    if (requiredFinanceTool && !calculations.some(c => c.name === requiredFinanceTool)) {
      throw new Error('未取得本轮有效的金融工具结果，请明确数据、单位或计算方式。');
    }
    if (!result.text.trim() && !receipts.length) throw new Error('模型未返回完整答复');
    // For a numerical request, report the observed values, including the actual inputs.
    // Mixed analysis questions still get the model's explanation alongside its calculations.
    const body = simple || result.error ? '' : result.text.trim();
    const citations = new Set();
    for (const step of result.trace.filter(s => s.kind === 'tool' && s.name === 'lookup_knowledge')) {
      for (const item of [...(step.result.crypto_rules ?? []), ...(step.result.finance_handbook ?? [])]) citations.add(item.id);
    }
    const answer = [body, ...receipts.map(r => '工具核算：' + r),
      ...cited.map(f => '报告依据：' + f.id + ' ' + f.file + ':' + f.line + ' ' + f.rule_id),
      citations.size ? '本轮检索条目：' + [...citations].join('、') : ''].filter(Boolean).join('\n');
    lastTool = calculations.at(-1)?.name ?? null;
    remember(history, text, answer);
    return { text: answer, model_calls: result.model_calls, tools: result.trace.filter(t => t.kind === 'tool').map(t => t.name) };
  };
}

export async function runCompetitionChat(options) {
  const respond = createCompetitionSession(options);
  const terminal = Boolean(process.stdin.isTTY && process.stdout.isTTY);
  const rl = readline.createInterface({ input: process.stdin, output: terminal ? process.stdout : undefined, terminal });
  try {
    if (terminal) { console.log(help); rl.setPrompt('FinSec> '); rl.prompt(); }
    for await (const line of rl) {
      try {
        const reply = await respond(line);
        if (reply.exit) break;
        if (reply.text) console.log(reply.text.replace(/[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g, ''));
      } catch (error) {
        console.error('FinSec:', error.message);
      }
      if (terminal) rl.prompt();
    }
  } finally { rl.close(); }
}
