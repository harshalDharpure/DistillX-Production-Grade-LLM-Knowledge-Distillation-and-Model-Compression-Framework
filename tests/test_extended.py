import unittest
from distillx.evaluation import score,paired_bootstrap
from distillx.models import tokenizer_fingerprint,ensure_alignment
class FakeTokenizer:
    chat_template="chat"
    special_tokens_map={"eos_token":"<e>"}
    def __init__(self,vocab): self.vocab=vocab
    def get_vocab(self): return self.vocab
class ExtendedTests(unittest.TestCase):
    def test_alignment(self):
        a=FakeTokenizer({"a":0,"b":1}); b=FakeTokenizer({"a":1,"b":0})
        self.assertEqual(tokenizer_fingerprint(a),tokenizer_fingerprint(a));
        with self.assertRaises(ValueError): ensure_alignment(a,b)
    def test_score_and_pair(self):
        self.assertEqual(score([{"answer":"yes","response":" YES "},{"answer":"no","response":"yes"}])["accuracy"],.5)
        result=paired_bootstrap([1,1,1],[0,0,0]); self.assertEqual(result["ci_95"],[1,1])
        with self.assertRaises(ValueError): paired_bootstrap([1],[])
