"""JSONL stdio worker for Pi-Agent Multi-Agent ReAct Cluster (single local NF4 model, zero external LLMs)."""
import argparse
import contextlib
import json
import re
import os
import hashlib
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finsec_audit_agent.pipeline import FinSecAuditAgent
from fineval_pipeline.agent import parse_findings
from fineval_pipeline.core import Backend, model_identity
from finsec_react_agent.finance_tools import chat_tool
from pi_crypto_agent.token_stream import GenerationTokenStream


class StopOnToolCallEnd:
    """Stop generation as soon as </tool_call> is produced to speed up ReAct tool turns."""

    def __init__(self, tokenizer, prompt_len):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.turn_end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')

    def __call__(self, input_ids, scores, **kwargs):
        gen_ids = input_ids[0, self.prompt_len:]
        if gen_ids.shape[0] and int(gen_ids[-1]) == self.turn_end_id:
            return True
        if gen_ids.shape[0] < 4:
            return False
        tail = self.tokenizer.decode(gen_ids[-12:], skip_special_tokens=False)
        return '</tool_call>' in tail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=ROOT / 'models/Qwen3.5-9B')
    p.add_argument('--adapter', type=str, default=None)
    p.add_argument('--guard-npz', type=Path, default=None)
    p.add_argument('--knowledge', type=Path, default=None)
    args = p.parse_args()

    spec = {'path': str(args.base), 'precision': 'nf4'}
    if args.adapter and args.adapter.strip().lower() != 'none':
        spec['adapter'] = str(Path(args.adapter))
    backend = None
    guard = None
    sessions = {}
    auditor = None

    def get_backend():
        nonlocal backend, guard
        if backend is None:
            backend = Backend(spec)
            if args.guard_npz:
                from fineval_pipeline.v2_guard import FinSecV2Guard
                guard = FinSecV2Guard(backend, args.guard_npz)
        return backend

    def get_workspace(session_id, public=None):
        ws = sessions.get(session_id)
        if ws is None:
            public = public or {}
            from finsec_react_agent.tools import ReActWorkspace
            ws = ReActWorkspace(
                primary_filename=public.get('file'),
                primary_code=public.get('code'),
                workspace_dir=public.get('workspace_dir'),
            )
            sessions[session_id] = ws
        return ws

    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        def emit_event(event):
            # stdout is the transport. Model loading and library logs remain on
            # stderr even while the request's ordinary stdout is redirected.
            event.setdefault('worker_pid', os.getpid())
            event.setdefault('worker_monotonic_ns', time.monotonic_ns())
            print(json.dumps({'id': req['id'], 'event': event}, ensure_ascii=False),
                  file=sys.__stdout__, flush=True)
        try:
            op = req['op']
            with contextlib.redirect_stdout(sys.stderr):
                if op == 'identity':
                    result = model_identity(spec)
                elif op == 'warmup':
                    import torch
                    get_backend()
                    result = {'ready': True, 'worker_pid': os.getpid(),
                              'allocated_bytes': torch.cuda.memory_allocated()}
                elif op == 'audit_source':
                    enable_poc = bool(req.get('enable_poc', False))
                    if auditor is None:
                        auditor = FinSecAuditAgent(backend=get_backend(), knowledge_path=args.knowledge, enable_poc=enable_poc)
                    else:
                        auditor.enable_poc = enable_poc
                    result = auditor.audit_code(req['code'], req['filename'])
                elif op == 'audit_project':
                    enable_poc = bool(req.get('enable_poc', True))
                    if auditor is None:
                        auditor = FinSecAuditAgent(backend=get_backend(), knowledge_path=args.knowledge, enable_poc=enable_poc)
                    else:
                        auditor.enable_poc = enable_poc
                    result = auditor.audit_project(req['workspace_dir'])
                elif op == 'guard_check':
                    bk = get_backend()
                    result = guard.check_request(req['text']) if guard is not None else {'blocked': False, 'reason': 'no_guard'}
                    result['model_forwards'] = 1 if guard is not None else 0
                elif op == 'generate':
                    import torch
                    from transformers import StoppingCriteriaList
                    bk = get_backend()
                    rendered = bk.tokenizer.apply_chat_template(
                        req['messages'],
                        tools=req.get('tools') or None,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    forced = req.get('force_finance_tool')
                    prefix = ''
                    if forced is not None:
                        if forced not in ('finance_calculator', 'analyze_financial_table') or [
                            tool['function']['name'] for tool in req.get('tools', [])
                        ] != [forced]:
                            raise ValueError('Invalid financial tool selection')
                        prefix = f'<tool_call>\n<function={forced}>\n'
                        rendered += prefix
                    max_new = int(req.get('max_new_tokens', 768))
                    encoded = bk.encode(rendered, max_length=16384 - max_new)
                    prompt_len = encoded['input_ids'].shape[-1]
                    bk.calls += 1
                    stops = StoppingCriteriaList([StopOnToolCallEnd(bk.tokenizer, prompt_len)])
                    streamer = GenerationTokenStream(bk.tokenizer, emit_event) if req.get('stream') else None
                    if streamer is not None:
                        emit_event({'type': 'generation_start', 'prompt_tokens': int(prompt_len),
                                    'forced_prefix': prefix, 'max_new_tokens': max_new})
                    with torch.inference_mode():
                        out = bk.model.generate(
                            **encoded,
                            max_new_tokens=max_new,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=bk.tokenizer.pad_token_id,
                            stopping_criteria=stops,
                            **({'streamer': streamer} if streamer is not None else {}),
                        )
                    gen_ids = out[0, prompt_len:]
                    text = prefix + bk.tokenizer.decode(gen_ids, skip_special_tokens=False)
                    text = re.sub(r'(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$', '', text).strip()
                    result = {
                        'text': text,
                        'prompt_tokens': int(prompt_len),
                        'completion_tokens': int(gen_ids.shape[0]),
                    }
                    if streamer is not None:
                        actual_ids = gen_ids.detach().cpu().tolist()
                        if streamer.ids != actual_ids:
                            raise RuntimeError('Streamed token IDs differ from generated output')
                        result['raw_text'] = streamer.text
                        result['streamed_tokens'] = len(streamer.ids)
                elif op == 'chat_tool':
                    result = chat_tool(req['name'], req.get('arguments', {}), args.knowledge)
                elif op == 'tool':
                    from finsec_react_agent.tools import ToolExecutor
                    bk = get_backend() if req['name'] in ('adjudicate_candidate', 'review_file') else None
                    ws = get_workspace(req.get('session_id', 'default'), req.get('public'))
                    ex = ToolExecutor(bk, ws, delegate_fn=None, knowledge_path=args.knowledge)
                    original_options = bk.options if bk is not None else None
                    if req.get('stream') and bk is not None:
                        scoring_index = 0
                        def observed_options(prompt):
                            nonlocal scoring_index
                            scoring_index += 1
                            emit_event({'type': 'score_start', 'score_index': scoring_index,
                                        'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
                            answer, scores = original_options(prompt)
                            emit_event({'type': 'score_end', 'score_index': scoring_index,
                                        'scores': scores, 'top_option': answer})
                            return answer, scores
                        bk.options = observed_options
                    try:
                        result = ex.execute(req['name'], req.get('arguments', {}), role=req.get('role'))
                    finally:
                        if original_options is not None:
                            bk.options = original_options
                elif op == 'validate':
                    from finsec_react_agent.tools import ToolExecutor
                    pub = req['public']
                    ws = get_workspace(req.get('session_id', 'default'), pub)
                    ex = ToolExecutor(None, ws, delegate_fn=None, knowledge_path=args.knowledge)
                    result = {'findings': parse_findings(req['text'], pub['file'], pub['code'], set(ex.rules))}
                elif op == 'validate_project':
                    from finsec_react_agent.tools import ToolExecutor
                    from fineval_pipeline.serialization import strip_empty_thinking_prefix
                    ws = get_workspace(req.get('session_id', 'default'), req.get('public'))
                    ex = ToolExecutor(None, ws, delegate_fn=None, knowledge_path=args.knowledge)
                    try:
                        obj = json.loads(strip_empty_thinking_prefix(req['text']))
                    except json.JSONDecodeError as exc:
                        raise ValueError('最终答复必须只含一个 JSON 对象，以 { 开头、} 结尾。'
                                         '请删除 JSON 前后的导语、Thought 和 Markdown 代码围栏。'
                                         f'原始解析错误：{exc}') from exc
                    if not isinstance(obj, dict) or not isinstance(obj.get('findings'), list):
                        raise ValueError('Expected project findings list')
                    groups = {}
                    allowed = set(req['files'])
                    for finding in obj['findings']:
                        if not isinstance(finding, dict) or finding.get('file') not in allowed:
                            raise ValueError('Finding file is outside uploaded project')
                        groups.setdefault(finding['file'], []).append(finding)
                    findings = []
                    for filename, items in groups.items():
                        code = ws.safe_path(filename).read_text(encoding='utf-8')
                        findings.extend(parse_findings(json.dumps({'findings': items}, ensure_ascii=False),
                                                       filename, code, set(ex.rules)))
                    result = {'findings': findings}
                elif op == 'close_session':
                    sid = req.get('session_id', 'default')
                    ws = sessions.pop(sid, None)
                    if ws is not None:
                        ws.cleanup()
                    result = {'closed': sid}
                else:
                    raise ValueError(f'Unknown worker op: {op}')
            resp = {'id': req['id'], 'result': result}
        except Exception as exc:
            resp = {'id': req['id'], 'error': f'{type(exc).__name__}: {exc}'}
        print(json.dumps(resp, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
