import math
import unittest
from decoding import gerar, probabilidades

class Decodificacao(unittest.TestCase):
    def test_contexto_atualizado(self):
        troca = {"a": (-1, 1), "b": (1, -1)}
        self.assertEqual(gerar("a", 4, "guloso", logits=troca), "ababa")

    def test_esfriar_sem_trocar_ordem(self):
        logits = (math.log(3), 0)
        self.assertAlmostEqual(probabilidades(logits, 1)[0], .75)
        self.assertAlmostEqual(probabilidades(logits, .5)[0], .9)
        self.assertEqual(probabilidades((10000,10000), 1), [.5,.5])

    def test_seed_e_limite(self):
        self.assertEqual(gerar("ab", 8, "amostra", 17), gerar("ab", 8, "amostra", 17))
        self.assertEqual(len(gerar("ab", 8, "amostra")), 10)
        self.assertEqual(gerar("ab", 0, "amostra"), "ab")

    def test_temperatura_invalida(self):
        with self.assertRaises(ValueError):
            probabilidades((1,2), 0)

