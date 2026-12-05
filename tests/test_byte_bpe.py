import unittest
from llm_lab.tokenizer import ByteBPE


class TokenizerTest(unittest.TestCase):
    def test_byte_round_trip(self):
        t = ByteBPE.train(["banana", "banana"], 2)
        self.assertEqual(t.merges, ((97, 110), (98, 256)))
        self.assertEqual(t.encode("banana"), [257, 256, 97])
        for s in ("", "ação ☕", "a\u0301", "def dobro(x):\n    return 2*x"):
            self.assertEqual(t.decode(t.encode(s)), s)
        print("banana: 6 bytes →", t.encode("banana"), "| vocabulário:", t.vocab_size)

    def test_neither_cross_docs_nor_fit_holdout(self):
        self.assertEqual(ByteBPE.train(["b", "a"] * 5).merges, ())
        train, holdout = ["banana", "banana"], "§§§§"
        t = ByteBPE.train(train, 12)
        self.assertEqual(t.encode(holdout), list(holdout.encode("utf-8")))
        self.assertNotEqual(t.encode(holdout), ByteBPE.train(train+[holdout], 12).encode(holdout))
