"""Check byte-level Unicode snapshots and actual-token accounting on CPU."""
import unittest
import torch
from pi_crypto_agent.token_stream import GenerationTokenStream


class ByteTokenizer:
    def decode(self, ids, **kwargs):
        mapping={1:b'\xe9',2:b'\x87',3:b'\x91',4:b'A'}
        return b''.join(mapping[i] for i in ids).decode('utf-8',errors='replace')


class TokenStreamTests(unittest.TestCase):
    def test_prompt_is_not_emitted_and_partial_unicode_keeps_real_ids(self):
        events=[];stream=GenerationTokenStream(ByteTokenizer(),events.append)
        stream.put(torch.tensor([[900,901]]))
        for value in [1,2,3,4]:stream.put(torch.tensor([value]))
        stream.end()
        self.assertEqual([x['token_id'] for x in events[:-1]],[1,2,3,4])
        self.assertEqual([x['text'] for x in events[:-1]],['','','金','金A'])
        self.assertEqual(events[-1]['text'],'金A')
        self.assertEqual(events[-1]['token_count'],4)

    def test_each_new_generation_starts_with_its_own_prompt(self):
        for _ in range(2):
            events=[];stream=GenerationTokenStream(ByteTokenizer(),events.append)
            stream.put(torch.tensor([[901]]));stream.put(torch.tensor([4]));stream.end()
            self.assertEqual(stream.ids,[4]);self.assertEqual(events[0]['token_index'],1)


if __name__=='__main__':unittest.main()
