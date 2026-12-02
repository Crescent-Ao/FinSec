import { constants } from 'node:fs';
import { lstat, open, realpath, readdir } from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';

const extensions = new Set(['.py', '.java', '.js', '.ts', '.go', '.c', '.cpp', '.cs']);
const excludedDirs = new Set(['.git', 'node_modules', '__pycache__']);
const limit = 65536; // Matches the single-file retriever's byte limit.

function within(root, filename) {
  const rel = path.relative(root, filename);
  return rel !== '..' && !rel.startsWith('..' + path.sep) && !path.isAbsolute(rel);
}

async function readSource(filename) {
  const handle = await open(filename, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const stat = await handle.stat();
    if (!stat.isFile() || stat.size > limit) throw new Error('仅支持 64 KiB 以内的常规文件');
    const buffer = Buffer.alloc(limit + 1);
    let size = 0;
    while (size < buffer.length) {
      const { bytesRead } = await handle.read(buffer, size, buffer.length - size, null);
      if (!bytesRead) break;
      size += bytesRead;
    }
    if (size > limit) throw new Error('源码超过 64 KiB');
    const bytes = buffer.subarray(0, size);
    return { code: new TextDecoder('utf-8', { fatal: true }).decode(bytes),
      hash: createHash('sha256').update(bytes).digest('hex') };
  } finally {
    await handle.close();
  }
}

export async function scanProject(workspace, target, auditFile, previous = null) {
  const root = await realpath(workspace);
  const start = path.resolve(root, target);
  if (!within(root, start) || await realpath(start) !== start) throw new Error('请选择工作区内的真实路径');
  const startStat = await lstat(start);
  if (!(startStat.isDirectory() || startStat.isFile() && extensions.has(path.extname(start).toLowerCase()))) {
    throw new Error('请选择受支持的源码文件或目录');
  }
  const files = new Map();
  const errors = [];
  const skipped = { links: 0, dependency_dirs: 0, other_files: 0 };
  let reused = 0;
  async function visit(filename) {
    const rel = path.relative(root, filename) || '.';
    try {
      const stat = await lstat(filename);
      if (stat.isSymbolicLink()) { skipped.links++; return; }
      if (await realpath(filename) !== filename) throw new Error('路径在审计时发生变化');
      if (stat.isDirectory()) {
        const entries = await readdir(filename, {withFileTypes: true});
        entries.sort((a, b) => a.name < b.name ? -1 : Number(a.name > b.name));
        for (const entry of entries) {
          if (entry.isDirectory() && (excludedDirs.has(entry.name) || /^\.venv(?:$|-)/.test(entry.name))) {
            skipped.dependency_dirs++;
            continue;
          }
          await visit(path.join(filename, entry.name));
        }
        return;
      }
      if (!stat.isFile() || !extensions.has(path.extname(filename).toLowerCase())) { skipped.other_files++; return; }
      const { code, hash } = await readSource(filename);
      const cached = previous?.files.get(rel);
      if (cached?.hash === hash) { files.set(rel, cached); reused++; return; }
      const result = await auditFile(rel, code);
      if (!result.format_valid || !Array.isArray(result.findings)) throw new Error('审计器未返回有效报告');
      files.set(rel, { hash, findings: result.findings, candidates: result.candidates.length });
    } catch (error) {
      errors.push({ path: rel, error: error.message });
    }
  }
  await visit(start);
  const findings = [];
  for (const [file, entry] of files) {
    for (const finding of entry.findings) findings.push({ ...finding, file, id: 'F' + (findings.length + 1) });
  }
  return { target: path.relative(root, start) || '.', files, findings, errors, skipped, reused };
}

// Match repeated findings as a multiset. A moved line with identical evidence still matches.
export function compareAudits(previous, current) {
  const delta = { added: [], not_redetected: [], retained: 0, new_files: [], unverified_files: [] };
  for (const file of new Set([...previous.files.keys(), ...current.files.keys(), ...previous.errors.map(e => e.path)])) {
    const before = previous.files.get(file);
    const after = current.files.get(file);
    // Only compare findings when both scans actually examined this file.
    if (!after || (!before && previous.errors.some(e => e.path === '.' || file === e.path || file.startsWith(e.path + path.sep)))) {
      delta.unverified_files.push(file); continue;
    }
    if (!before) {
      delta.new_files.push(file);
      for (const item of after.findings) delta.added.push({ ...item, file });
      continue;
    }
    const pending = new Map();
    const key = f => JSON.stringify([f.rule_id, f.evidence.trim()]);
    for (const item of before.findings) {
      const k = key(item);
      if (!pending.has(k)) pending.set(k, []);
      pending.get(k).push(item);
    }
    for (const item of after.findings) {
      const matches = pending.get(key(item));
      if (matches?.length) { matches.pop(); delta.retained++; } else delta.added.push({ ...item, file });
    }
    for (const rest of pending.values()) for (const item of rest) delta.not_redetected.push({ ...item, file });
  }
  for (const {path: file} of current.errors) {
    if (!delta.unverified_files.includes(file)) delta.unverified_files.push(file);
  }
  return delta;
}

export function evidence(snapshot, { id, offset = 0 } = {}) {
  if (!snapshot) return { status: '尚无审计快照，请先使用 /audit 路径。' };
  if (id) {
    const finding = snapshot.findings.find(f => f.id === id.toUpperCase());
    return finding ?? { error: '当前快照中没有该编号' };
  }
  const entries = snapshot.findings.slice(offset, offset + 15).map(({id, file, line, rule_id}) => ({id, file, line, rule_id}));
  return { target: snapshot.target, files: snapshot.files.size, failed: snapshot.errors.length,
    total: snapshot.findings.length, entries, next_offset: offset + entries.length < snapshot.findings.length ? offset + entries.length : null };
}

// Find literal identifier occurrences within the exact files and bytes previously reviewed.
export async function references(workspace, snapshot, symbol) {
  if (!snapshot) return { status: '请先用 /audit 指定范围。' };
  if (!/^[A-Za-z_][A-Za-z_0-9]{0,127}$/.test(symbol)) throw new Error('请输入单个代码标识符。');
  const root = await realpath(workspace);
  const pattern = new RegExp('\\b' + symbol + '\\b');
  const hits = [], unverified = [];
  let count = 0;
  for (const [file, {hash}] of snapshot.files) {
    try {
      const absolute = path.join(root, file);
      if (!within(root, absolute) || await realpath(absolute) !== absolute) throw new Error('路径变化');
      const source = await readSource(absolute);
      if (source.hash !== hash) throw new Error('内容已变更，请复查');
      const lines = source.code.split(/\r\n|\r|\n/);
      for (let n = 0; n < lines.length; n++) {
        const match = pattern.exec(lines[n]);
        if (!match) continue;
        count++;
        if (hits.length < 25) {
          const start = Math.max(0, match.index - 120);
          hits.push({file, line:n+1, excerpt:lines[n].slice(start, match.index+symbol.length+120)});
        }
      }
    } catch (error) {
      unverified.push({file, error:error.message});
    }
  }
  return {symbol, matching_lines:count, hits, unverified, audit_errors:snapshot.errors.length,
    scope:'当前快照中精确同名的源码行，可含定义、引用和注释。'};
}
