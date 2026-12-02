"""CPU-only inventory of released scored candidate pools; never training data."""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = Path('data/resources/huggingface')
SCORES = ('is_fin_score', 'is_selfcont_score', 'is_verif_score')


def main():
    manifest = json.loads((ROOT/'reports/finance_resource_downloads.json').read_text())
    results = {}
    for name in ('fin-glaive', 'fin-cfa-graphgen'):
        path = DEST/f'dataset--whoisjiji--{name}'/(name+'.jsonl')
        stats = {'rows': 0, 'empty_prompt_or_answer': 0, 'missing_reasoning': 0,
                 'score_invalid': 0, 'score_histograms_tenths': {k: [0]*10 for k in SCORES},
                 'financial_gt_099_and_selfcontained_gt_09': 0,
                 'financial_gt_099_selfcontained_gt_09_verifiable_gt_09': 0,
                 'exact_duplicate_prompts': 0, 'characters_histogram': dict.fromkeys(('lt2k', '2k_to_8k', '8k_to_16k', 'ge16k'), 0)}
        prompts = set()
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                stats['rows'] += 1
                user, answer, reasoning = (r.get(k, '') or '' for k in ('user', 'assistant', 'reasoning'))
                if not user.strip() or not answer.strip(): stats['empty_prompt_or_answer'] += 1
                if not reasoning.strip(): stats['missing_reasoning'] += 1
                prompt = hashlib.sha256(' '.join(user.lower().split()).encode()).digest()
                if prompt in prompts: stats['exact_duplicate_prompts'] += 1
                prompts.add(prompt)
                length = len(user)+len(answer)+len(reasoning)
                key = 'lt2k' if length < 2000 else '2k_to_8k' if length < 8000 else '8k_to_16k' if length < 16000 else 'ge16k'
                stats['characters_histogram'][key] += 1
                scores = [r.get(k) for k in SCORES]
                if any(not isinstance(s, (int, float)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
                    stats['score_invalid'] += 1
                    continue
                for k, score in zip(SCORES, scores): stats['score_histograms_tenths'][k][min(9, int(score*10))] += 1
                if scores[0] > .99 and scores[1] > .9:
                    stats['financial_gt_099_and_selfcontained_gt_09'] += 1
                    if scores[2] > .9: stats['financial_gt_099_selfcontained_gt_09_verifiable_gt_09'] += 1
                if stats['rows'] % 100000 == 0: print(name, stats['rows'], flush=True)
        stats['revision'] = manifest['repositories']['whoisjiji/'+name]['revision']
        stats['caution'] = 'Candidate inventory only. Scores do not verify answer correctness. No semantic deduplication, language identification, tokenizer-length or FinEval contamination checks performed here.'
        results[name] = stats
        print(name, json.dumps(stats), flush=True)
    (ROOT/'reports/finance_candidate_profiles.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
