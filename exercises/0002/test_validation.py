import math
import unittest
from validation import Contagem, TREINO, UNK, avaliar, pares

class Validacao(unittest.TestCase):
    def setUp(self):
        self.m = Contagem(TREINO)

    def test_documentos_separados(self):
        self.assertEqual(list(pares(["ab", "cd"])), [("a", "b"), ("c", "d")])

    def test_novo_nao_muda_vocab(self):
        antes = self.m.vocab.copy()
        self.assertEqual(self.m.prob("a", "z", 2, 1), 1/7)
        self.assertEqual(antes, self.m.vocab)
        self.assertNotIn("z", antes)
        self.assertIn(UNK, antes)

    def test_zero_e_suavizacao(self):
        self.assertTrue(math.isinf(avaliar(self.m, ["az"], 2, 0)[0]))
        self.assertAlmostEqual(sum(self.m.prob("a", y, 2, 1) for y in self.m.vocab), 1)

    def test_media_por_alvo(self):
        a = avaliar(self.m, ["abaca"], 2, 1)[0]
        b = avaliar(self.m, ["az"], 2, 1)[0]
        nll, ppl = avaliar(self.m, ["abaca", "az"], 2, 1)
        self.assertAlmostEqual(nll, (4*a+b)/5)
        self.assertAlmostEqual(ppl, math.exp(nll))

    def test_unigrama_mesmos_alvos(self):
        self.assertEqual(self.m.prob("a", "b", 1, 1), 3/10)
        self.assertEqual(self.m.prob("z", "b", 1, 1), 3/10)

