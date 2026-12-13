"""CPU-only test of the per-request `think_temperature` (phase temperature): python -m pytest serve/test_think_temperature.py.

The thinking is sampled at `think_temperature`, the answer at the request's `temperature`; without the field (or without
thinking) the engine gets exactly the sampling it got before."""
import threading
import unittest

from serve.server import Service, ByteTokenizer, MockEngine, HIGH_EFFORT
from serve.server_parts.http_api import check_request_sampling


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls, self.sampling_calls, self.sampling_objects = [], [], []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        self.sampling_objects.append(sampling)
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


THOUGHT = 'Check the edge case first.\n</think>\n\n'


class ThinkTemperature(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>system\n' + HIGH_EFFORT + '<|im_end|>\n<|im_start|>user\nSolve it'
                                   '<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)

    def run_case(self, request, thinking=True, scripts=None, max_new=4000):
        engine = RecordingEngine(self.tok, scripts or [THOUGHT + 'NOT SENT', 'The answer is 42.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False
        events = list(service.run(self.ids, thinking, [], max_new, request, threading.Event()))
        text = {k: ''.join(x.text or '' for kind, x in events if kind == 'event' and x.kind == k)
                for k in ('reasoning', 'content')}
        return engine, events, text

    def test_absent_field_leaves_sampling_untouched(self):
        request = {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'seed': 3}
        engine, events, text = self.run_case(request, scripts=[THOUGHT + 'The answer is 42.'])
        self.assertEqual(len(engine.calls), 1)                   # one pass, as before
        self.assertIs(engine.sampling_objects[0], request)      # the caller's own object, unchanged
        self.assertEqual(text['content'].strip(), 'The answer is 42.')

    def test_thinking_and_answer_get_their_own_temperature(self):
        request = {'temperature': 0.6, 'think_temperature': 0.93, 'top_p': 0.95, 'top_k': 20, 'seed': 3}
        engine, events, text = self.run_case(request)
        self.assertEqual(len(engine.calls), 2)
        first, second = engine.sampling_calls
        self.assertEqual(first['temperature'], 0.93)
        self.assertEqual(second['temperature'], 0.6)
        for s in (first, second):
            self.assertNotIn('think_temperature', s)
            self.assertEqual((s['top_p'], s['top_k'], s['seed']), (0.95, 20, 3))
        # the answer pass continues from the prompt plus the thinking up to and including </think>
        thought_ids = self.tok.encode('Check the edge case first.\n</think>', parse_special=True)
        self.assertEqual(engine.calls[1][0], self.ids + thought_ids)
        self.assertEqual(engine.calls[1][1], 4000 - len(thought_ids))   # the budget left for the answer
        self.assertEqual(text['reasoning'].strip(), 'Check the edge case first.')
        self.assertEqual(text['content'].strip(), 'The answer is 42.')
        self.assertNotIn('NOT SENT', text['content'])
        done = events[-1][1]
        self.assertEqual(done['finish'], 'stop')
        # the thinking, the answer and the end-of-turn token: no token counted twice across the two passes
        self.assertEqual(done['completion_tokens'], len(thought_ids) + len(self.tok.encode('The answer is 42.')) + 1)
        self.assertEqual(request['temperature'], 0.6)            # the client's dict is not changed
        self.assertEqual(request['think_temperature'], 0.93)

    def test_no_thinking_means_one_pass_at_the_request_temperature(self):
        request = {'temperature': 0.6, 'think_temperature': 0.93}
        engine, events, text = self.run_case(request, thinking=False, scripts=['Just the answer.'])
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.sampling_calls[0]['temperature'], 0.6)

    def test_thinking_cut_at_max_tokens_stays_one_pass(self):
        engine, events, text = self.run_case({'temperature': 0.6, 'think_temperature': 0.93},
                                             scripts=['x' * 200], max_new=50)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.sampling_calls[0]['temperature'], 0.93)
        self.assertEqual(events[-1][1]['finish'], 'length')

    def test_budget_wrap_up_switches_to_the_answer_temperature(self):
        request = {'temperature': 0.6, 'think_temperature': 0.93, 'reasoning_budget_tokens': 20}
        engine, events, text = self.run_case(request, scripts=['y ' * 300, 'The answer is 42.'])
        self.assertGreaterEqual(len(engine.calls), 2)
        self.assertEqual(engine.sampling_calls[0]['temperature'], 0.93)
        self.assertEqual(engine.sampling_calls[-1]['temperature'], 0.6)
        self.assertEqual(text['content'].strip(), 'The answer is 42.')

    def test_type_is_checked(self):
        check_request_sampling({'think_temperature': 0.93})
        with self.assertRaises(ValueError):
            check_request_sampling({'think_temperature': 'hot'})
        with self.assertRaises(ValueError):
            check_request_sampling({'think_temperature': True})


if __name__ == '__main__':
    unittest.main()
