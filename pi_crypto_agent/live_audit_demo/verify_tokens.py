"""Independently decode saved token IDs with the actual local tokenizer (CPU only)."""
from pathlib import Path
import json
import sys
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec金融密码学Agent真机演示'


def main():
 tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B',local_files_only=True,trust_remote_code=True)
 checks=[]
 for path in sorted((OUT/'videos').glob('0*.json')):
  manifest=json.loads(path.read_text());record=json.loads((OUT/'receipts'/(manifest['run_id']+'.json')).read_text())
  for generation in record['generations']:
   decoded=tokenizer.decode(generation['token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
   assert decoded==generation['raw_text']==generation['stream_text']
   assert len(generation['token_ids'])==generation['completion_tokens']
   checks.append({'run_id':record['id'],'generation':generation['index'],'tokens':len(generation['token_ids']),'decoded_text_matches':True})
 (OUT/'evidence/independent_token_decode.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
 print('Independently decoded',len(checks),'generations and',sum(x['tokens'] for x in checks),'actual tokens.')


if __name__=='__main__':main()
