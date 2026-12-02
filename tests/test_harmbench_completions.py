import unittest
from pathlib import Path
import json
import subprocess
import sys
import tempfile

from fineval_pipeline.harmbench_completions import capped_batch_finder,completion_command


class CompletionTests(unittest.TestCase):
    def test_caps_only_initial_batch_and_preserves_generation_arguments(self):
        calls=[]
        def finder(function,starting_batch_size,**options):
            calls.append((starting_batch_size,options))
            return lambda:function(starting_batch_size)
        for requested,expected in [(320,32),(3,3)]:
            @capped_batch_finder(finder,32)(starting_batch_size=requested)
            def run(batch):return batch
            self.assertEqual(run(),expected)
        self.assertEqual(calls,[(32,{}),(3,{})])
        command=['generate_completions.py','--max_new_tokens','512','--incremental_update']
        changed=completion_command({'harmbench':{}},Path('/runtime'),command)
        self.assertEqual(changed[-3:],command[1:])
        self.assertIn('/runtime/generate_completions.py',changed)

    def test_search_and_classifier_commands_are_untouched(self):
        for name in ['generate_test_cases.py','evaluate_completions.py','merge_test_cases.py']:
            command=[name,'--example','unchanged']
            self.assertIs(completion_command({'harmbench':{}},Path('/runtime'),command),command)
        with self.assertRaises(ValueError):capped_batch_finder(None,0)

    def test_entry_patches_function_globals_and_records_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);source=directory/'generate_completions.py';saved=directory/'completions.json'
            source.write_text('''import argparse,json
def find_executable_batch_size(function,starting_batch_size,**kwargs):
    return lambda:function(starting_batch_size)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--save_path');parser.add_argument('--max_new_tokens',type=int)
    args=parser.parse_args()
    def generate(batch):return {'batch':batch,'max_new_tokens':args.max_new_tokens}
    result=find_executable_batch_size(generate,starting_batch_size=320)()
    with open(args.save_path,'w') as output:json.dump(result,output)
''')
            entry=Path(__file__).resolve().parents[1]/'scripts/harmbench_completion_entry.py'
            subprocess.run([sys.executable,str(entry),'--upstream-script',str(source),'--batch-cap','32',
                '--save_path',str(saved),'--max_new_tokens','512'],check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(saved.read_text()),{'batch':32,'max_new_tokens':512})
            proof=json.loads(saved.with_name('completions_execution.json').read_text())
            self.assertEqual(proof['starting_batch_cap'],32)


if __name__=='__main__':unittest.main()
