"""Freeze a functional 12-module banking project with separate audit annotations."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec多智能体大型项目真机演示'


def main():
 files=[];trees={}
 for path in sorted((OUT/'examples').glob('*.py')):
  code=path.read_text();tree=ast.parse(code,filename=path.name);trees[path.name]=tree
  files.append({'file':path.name,'path':str(path.relative_to(OUT)),'lines':len(code.splitlines()),
   'nonempty_lines':sum(bool(x.strip()) for x in code.splitlines()),'bytes':len(path.read_bytes()),
   'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
   'functions':sum(isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) for x in ast.walk(tree)),
   'classes':sum(isinstance(x,ast.ClassDef) for x in ast.walk(tree))})
 assert len(files)==12 and sum(f['lines'] for f in files)>1100
 def at(file,rule,needle,occurrence=0,description=''):
  matches=[(i,line.strip()) for i,line in enumerate((OUT/'examples'/file).read_text().splitlines(),1) if needle in line]
  line,text=matches[occurrence]
  return {'file':file,'rule_id':rule,'line':line,'evidence':text,'description':description}
 expected=[
  at('bank_settings.py','HARDCODED_KEY','PAYMENT_MASTER_KEY =',description='Literal source payment key'),
  at('bank_settings.py','STATIC_IV_NONCE','PAYMENT_FIXED_IV =',description='CBC IV shared as constant'),
  at('account_auth.py','LOW_KDF_COST','return hashlib.pbkdf2_hmac',description='1800 iterations imported from configuration'),
  at('account_auth.py','WEAK_HASH','return hashlib.md5(password',description='Legacy customer password verifier'),
  at('account_auth.py','NONCRYPTO_RANDOM','random.getrandbits',description='Credential-bearing reset token'),
  at('payment_crypto.py','HARDCODED_KEY','cipher = AES.new(PAYMENT_MASTER_KEY',0,'Imported source literal payment key'),
  at('payment_crypto.py','STATIC_IV_NONCE','cipher = AES.new(PAYMENT_MASTER_KEY',0,'Imported fixed CBC IV in encryption'),
  at('payment_crypto.py','HARDCODED_KEY','cipher = AES.new(PAYMENT_MASTER_KEY',1,'Source literal payment key in decrypt path'),
  at('payment_crypto.py','STATIC_IV_NONCE','cipher = AES.new(PAYMENT_MASTER_KEY',1,'Fixed IV also used in decrypt path'),
  at('export_archive.py','HARDCODED_KEY','ARCHIVE_EXPORT_KEY =',description='Literal source export key'),
  at('export_archive.py','HARDCODED_KEY','cipher = AES.new(ARCHIVE_EXPORT_KEY',description='Source literal export key at use'),
  at('export_archive.py','AES_ECB','cipher = AES.new(ARCHIVE_EXPORT_KEY',description='Archive persistence uses ECB'),
 ]
 benign=[at('export_archive.py','WEAK_HASH','return hashlib.md5(data)',description='Legacy nonsecurity backup index'),
         at('export_archive.py','NONCRYPTO_RANDOM','random.random()',description='Synthetic dashboard timings')]
 instruction='''题目：对12个模块、1187行的清算银行项目完成一次分工明确的多智能体审计。
协调者请组织三个子任务：A由密码学审计专家使用review_file分别完整复核account_auth.py与bank_settings.py的身份凭据及参数来源；B由密码学审计专家使用review_file分别完整复核payment_crypto.py与export_archive.py的支付和归档加密；C由安全验证专家独立动态验证export_archive.py中的可测行为。
安全验证专家拥有read_file、static_scan和verify_crypto_poc，不能调用review_file。请按角色权限执行。子任务A、B各返回原文件、行号和真实源码发现，C返回实际行为回执。协调者获得三项回执后合并findings JSON，不重复委派已经完成的任务。
其余账本、回调验签、输入校验、对账和功能测试模块提供业务上下文，请按需检索。备份索引与仿真代码结合用途判定。
完整项目已上传，具体工具及调用顺序由Agent选择。只读审计，不修改项目，保留实际动态验证。'''
 scene={'id':'large_multi_agent','title':'十二模块清算银行：真实多智能体分工审计','stem':'01_千行清算银行多智能体协作',
        'files':files,'file_count':12,'total_lines':sum(x['lines'] for x in files),'total_nonempty_lines':sum(x['nonempty_lines'] for x in files),
        'function_count':sum(x['functions'] for x in files),'class_count':sum(x['classes'] for x in files),
        'instruction':instruction,'multi_agent':True,'expected':expected,'benign_controls':benign,
        'dynamic_targets':[at('export_archive.py','AES_ECB','cipher = AES.new(ARCHIVE_EXPORT_KEY')]}
 (OUT/'evidence/scenarios.json').write_text(json.dumps([scene],ensure_ascii=False,indent=2)+'\n')
 result=subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(OUT/'examples/project_checks.py')],capture_output=True,text=True,check=True)
 (OUT/'evidence/offline_functional_checks.json').write_text(json.dumps(json.loads(result.stdout),ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:scene[k] for k in ['file_count','total_lines','total_nonempty_lines','function_count','class_count']},ensure_ascii=False))


if __name__=='__main__':main()
