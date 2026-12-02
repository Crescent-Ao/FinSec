"""Local numerical and knowledge tools for competition conversations."""
import ast
import math

from .knowledge_base import query_knowledge


def _npv(rate, cashflows):
    return sum(cf / ((1.0 + rate) ** t) for t, cf in enumerate(cashflows))


def _pv(rate, nper, pmt, fv=0.0):
    if abs(rate) < 1e-12:
        return -(pmt * nper + fv)
    factor = (1.0 + rate) ** nper
    return -(pmt * (1.0 - 1.0 / factor) / rate + fv / factor)


def _fv(rate, nper, pmt, pv=0.0):
    if abs(rate) < 1e-12:
        return -(pv + pmt * nper)
    factor = (1.0 + rate) ** nper
    return -(pv * factor + pmt * (factor - 1.0) / rate)


def _pmt(rate, nper, pv):
    if abs(rate) < 1e-12:
        return -pv / nper
    factor = (1.0 + rate) ** nper
    return -pv * rate * factor / (factor - 1.0)


_SAFE_FUNCS = {
    'sqrt': math.sqrt,
    'exp': math.exp,
    'log': math.log,
    'ln': math.log,
    'log10': math.log10,
    'abs': abs,
    'round': round,
    'min': min,
    'max': max,
    'sum': sum,
    'pow': pow,
    'npv': _npv,
    'pv': _pv,
    'fv': _fv,
    'pmt': _pmt,
}


def safe_finance_eval(expression):
    """AST-restricted evaluator for arithmetic & financial time-value formulas."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 512:
        raise ValueError('Invalid expression length')
    expr = expression.strip().replace('^', '**').replace('×', '*').replace('÷', '/')
    tree = ast.parse(expr, mode='eval')
    if len(list(ast.walk(tree))) > 160:
        raise ValueError('Expression too complex')

    def _ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_ev(e) for e in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = _ev(node.left), _ev(node.right)
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                raise ValueError('Arithmetic operands must be numbers')
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow):
                if abs(b) > 500:
                    raise ValueError('Exponent too large')
                return a ** b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None or node.keywords:
                raise ValueError(f'Unsupported function: {node.func.id}')
            args = [_ev(a) for a in node.args]
            return fn(*args)
        raise ValueError(f'Unsupported syntax: {type(node).__name__}')

    res = _ev(tree.body)
    if not isinstance(res, (int, float)) or not math.isfinite(res):
        raise ValueError('Non-finite calculation result')
    return {'expression': expression, 'result': round(float(res), 8)}


def analyze_table(operation, values, weights=None, rf=0.0, periods=None):
    vals = [float(v) for v in values]
    if not vals or not all(math.isfinite(x) for x in vals):
        raise ValueError('A nonempty series of finite values is required')
    n = len(vals)
    mean_v = sum(vals) / n
    if operation == 'mean':
        out = mean_v
    elif operation == 'sum':
        out = sum(vals)
    elif operation == 'min':
        out = min(vals)
    elif operation == 'max':
        out = max(vals)
    elif operation == 'std':
        var = sum((x - mean_v) ** 2 for x in vals) / max(1, n - 1)
        out = math.sqrt(var)
    elif operation == 'weighted_sum':
        if not weights or len(weights) != n:
            raise ValueError('weights must match values length')
        out = sum(v * float(w) for v, w in zip(vals, weights))
    elif operation == 'cagr':
        p = float(periods) if periods is not None else max(1.0, float(n - 1))
        if vals[0] <= 0 or vals[-1] <= 0 or p <= 0:
            raise ValueError('CAGR requires positive start/end values and periods')
        out = (vals[-1] / vals[0]) ** (1.0 / p) - 1.0
    elif operation == 'sharpe':
        var = sum((x - mean_v) ** 2 for x in vals) / max(1, n - 1)
        sd = math.sqrt(var)
        if sd <= 1e-12:
            raise ValueError('Zero volatility for Sharpe calculation')
        out = (mean_v - float(rf)) / sd
    elif operation == 'max_drawdown':
        peak = vals[0]
        mdd = 0.0
        for x in vals:
            peak = max(peak, x)
            if peak > 0:
                mdd = min(mdd, (x - peak) / peak)
        out = mdd
    else:
        raise ValueError(f'Unknown operation: {operation}')
    return {'operation': operation, 'count': n, 'result': round(float(out), 8)}


def chat_tool(name, args, knowledge_path=None):
    if name == 'finance_calculator':
        return safe_finance_eval(args['expression'])
    if name == 'analyze_financial_table':
        return analyze_table(args['operation'], args['values'], weights=args.get('weights'),
                             rf=args.get('rf', 0.0), periods=args.get('periods'))
    if name == 'lookup_knowledge':
        return query_knowledge(args.get('query', ''), rule_ids=args.get('rule_ids'), knowledge_path=knowledge_path)
    raise ValueError('Unknown competition conversation tool')
