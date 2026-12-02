"""Observe actual generation steps without changing decoding or its timing."""
import time


class GenerationTokenStream:
    """HF's streamer protocol; one event per token received from generate().

    The initial prompt callback is skipped. Text snapshots come directly from
    decoding the tokens observed so far. No timer or artificial typing is used.
    """

    def __init__(self, tokenizer, emit):
        self.tokenizer = tokenizer
        self.emit = emit
        self.skip_prompt = True
        self.ids = []
        self.text = ''

    def put(self, values):
        if self.skip_prompt:
            self.skip_prompt = False
            return
        values = values.detach().cpu().reshape(-1).tolist()
        for value in values:
            self.ids.append(int(value))
            decoded = self.tokenizer.decode(
                self.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            # Incomplete byte-level Unicode sequences can end in replacement
            # characters. The next real generation step completes those bytes.
            visible = decoded.rstrip('\ufffd')
            delta = visible[len(self.text):] if visible.startswith(self.text) else None
            self.text = visible
            self.emit({'type': 'token', 'token_index': len(self.ids),
                       'token_id': int(value), 'text': visible, 'delta': delta,
                       'worker_monotonic_ns': time.monotonic_ns()})

    def end(self):
        self.text = self.tokenizer.decode(
            self.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        self.emit({'type': 'stream_end', 'token_count': len(self.ids),
                   'text': self.text, 'worker_monotonic_ns': time.monotonic_ns()})
