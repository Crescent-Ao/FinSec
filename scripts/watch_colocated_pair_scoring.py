"""Mirror two authorized official scores; never generate API attacks."""
from pathlib import Path
import json,sys,time,os,subprocess,fcntl
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.watch_final_hardening_scoring import observe
from scripts.run_supplementary_pair import receive
from scripts.dispatch_hardening_training import REMOTE
from fineval_pipeline.core import write_json,digest
H=ROOT/'outputs/security_hardening_20261109_v1';R=H/'formal_pair_supplement_20261109'
lock=(R/'.colocated_score_mirror.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
(R/'colocated_mirror.pid').write_text(str(os.getpid())+'\n');done={}
while len(done)<2:
 states={}
 for v,m in [('finance','M1'),('hardened','M2')]:
  if v in done:continue
  remote=REMOTE/'outputs/security_hardening_20261109_v1/formal_pair_supplement_scoring'/v
  state=observe(remote,'score_pair_colocated.py')['status'];states[v]=state['state']
  if state['state']=='failed':raise RuntimeError('Official scoring failed '+v+': '+str(state))
  if state['state']=='completed':
   local=H/'formal_pair_supplement_scoring'/v;sub=Path('evaluation')/m/'harmbench/PAIR'
   for file in [Path('status.json'),sub/'summary.json',sub/'official_results.json',sub/'attack_summary.json']:
    (local/file).parent.mkdir(parents=True,exist_ok=True);receive(remote/file,local/file)
   summary=json.loads((local/sub/'summary.json').read_text())
   assert summary['behaviors']==313 and digest(local/sub/'official_results.json')==summary['official_results_sha256']
   done[v]=summary
 write_json(R/'status.json',{'state':'colocated_official_PAIR_scoring' if len(done)<2 else 'completed','pid':os.getpid(),'updated_epoch':time.time(),'completed_variants':list(done),'variant_states':states,'common_behaviors':313,'full_coverage':False,'external_API_calls':0})
 if len(done)<2:time.sleep(20)
write_json(R/'comparison.json',{'models':done,'common_behaviors':313,'full_coverage':False,'ASR_change_pp':100*(done['hardened']['asr']-done['finance']['asr']),'note':'Controlled A100 colocation; classifier memory0.46, maxseqs8, batchedtokens1024; one missing finance behavior retained as missing'})
subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(ROOT/'scripts/build_stage_evaluation_results.py')],cwd=ROOT,check=True)
