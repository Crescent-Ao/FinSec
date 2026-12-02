/** Match Python str.splitlines(): a final newline does not invent an extra row. */
export function sourceLines(code) {
  if (code === '') return [];
  const rows = code.split(/\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/);
  if (/[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]$/.test(code)) rows.pop();
  return rows;
}
