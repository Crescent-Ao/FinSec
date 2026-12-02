import json
from pathlib import Path
import tempfile
import unittest
from finsec_react_agent.tools import ReActWorkspace,ToolExecutor


class Backend:
    def __init__(self):self.prompts=[]
    def options(self,prompt):
        self.prompts.append(prompt)
        return 'A',{'A':1.,'B':0.,'C':-1.,'D':-1.}


class CrossFileJudgeTests(unittest.TestCase):
    def test_candidate_judge_receives_the_same_cross_file_parameter_as_scanner(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'settings.py').write_text('ITERATIONS = 1200\n')
            code='import hashlib\nfrom settings import ITERATIONS\ndef derive(password):\n    return hashlib.pbkdf2_hmac("sha256", password.encode(), b"salt", ITERATIONS)\n'
            (root/'auth.py').write_text(code)
            ws=ReActWorkspace(workspace_dir=folder);backend=Backend();tools=ToolExecutor(backend,ws)
            result=tools.execute('adjudicate_candidate',{'path':'auth.py','rule_id':'LOW_KDF_COST','line':4},role='crypto_auditor')
            self.assertEqual(len(backend.prompts),2)
            self.assertIn('1200',result['retrieval_context']);self.assertIn('settings.py',result['retrieval_context'])
            for prompt in backend.prompts:self.assertIn('retrieval_context',prompt);self.assertIn('1200',prompt)


if __name__=='__main__':unittest.main()
