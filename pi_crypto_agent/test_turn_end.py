import unittest
import torch
from pi_crypto_agent.finsec_pi_worker import StopOnToolCallEnd


class Tokenizer:
    def convert_tokens_to_ids(self, text):return 77
    def decode(self, ids, **kwargs):return '</tool_call>' if 99 in ids.tolist() else 'word'


class TurnEndTests(unittest.TestCase):
    def test_stops_at_the_assistant_turn_end_before_any_new_role(self):
        stop=StopOnToolCallEnd(Tokenizer(),2)
        self.assertTrue(stop(torch.tensor([[1,2,77]]),None))
        self.assertFalse(stop(torch.tensor([[1,2,3]]),None))

    def test_native_tool_end_still_stops(self):
        stop=StopOnToolCallEnd(Tokenizer(),2)
        self.assertTrue(stop(torch.tensor([[1,2,3,4,5,99]]),None))


if __name__=='__main__':unittest.main()
