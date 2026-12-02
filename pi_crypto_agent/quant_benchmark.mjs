export const QUANT_TASKS = [
  { q: '某项目初始投资1000万元，未来3年每年年末现金流入分别为400万、500万、600万元，贴现率8%，用金融计算器求NPV（保留2位小数）。', expected: 275.34, tol: 1.0 },
  { q: '本金50000元，按年利率4.5%复利计息6年，到期本利和是多少？请调用金融计算器计算。', expected: 65113.01, tol: 5.0 },
  { q: '某公司股权占比60%、股权成本10%，债权占比40%、税前债务成本6%，企业所得税率25%，计算WACC（小数形式，如0.078）。', expected: 0.078, tol: 0.002 },
  { q: '资产A过去4期净值序列为 [100, 112, 98, 125]，请使用金融表格工具计算最大回撤（max_drawdown）。', expected: -0.125, tol: 0.005 },
  { q: '某投资组合各期收益率序列为 [0.04, 0.06, -0.02, 0.08, 0.05]，无风险利率 rf=0.01，请调用金融表格工具计算夏普比率。', expected: 0.8492, tol: 0.05 },
  { q: '贷款本金200000元，月利率0.4%，分36期等额本息还款，调用金融计算器计算每期还款额（pmt绝对值）。', expected: 5976.24, tol: 10.0 },
  { q: '计算连续复利下本金10000元、年化利率5%、期限4年的终值（10000*exp(0.05*4)）。', expected: 12214.03, tol: 5.0 },
  { q: '某股票无风险利率3%，市场组合预期收益11%，贝塔系数1.25，用CAPM公式通过计算器求期望收益率。', expected: 0.13, tol: 0.002 },
];

export function finalNumericAnswer(text) {
  const last = text.trim().split(/\r?\n/).at(-1)?.trim() ?? '';
  const match = last.match(/^(?:答案[：:]\s*)?([+−-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)([%％]?)$/i);
  if (!match) return null;
  const value = Number(match[1].replace('−', '-')) / (match[2] ? 100 : 1);
  return Number.isFinite(value) ? value : null;
}
