import math
import unittest
from neural import (TREINO, VALIDACAO, exemplos, gradiente, log_probs, perda,
                    perda_contagem, treinar)

class BigramasNeurais(unittest.TestCase):
    def setUp(self):
        self.t = exemplos(TREINO)

    def test_gradiente_local(self):
        self.assertEqual(gradiente([[0.,0.],[0.,0.]], [(0,1)]), [[.5,-.5],[0.,0.]])

    def test_gradiente_no_lote(self):
        w = [[.3,-.2],[.1,.8]]
        g = gradiente(w,self.t)
        h = 1e-5
        for i in range(2):
            for j in range(2):
                inicial = w[i][j]
                w[i][j] = inicial+h
                a = perda(w,self.t)
                w[i][j] = inicial-h
                b = perda(w,self.t)
                w[i][j] = inicial
                self.assertAlmostEqual(g[i][j], (a-b)/(2*h), places=7)

    def test_mesmos_alvos_e_contagem(self):
        w = treinar(self.t,2)
        for pares in (self.t, exemplos(VALIDACAO)):
            self.assertAlmostEqual(perda(w,pares), perda_contagem(self.t,pares), places=6)
        self.assertLess(perda(w,self.t), math.log(2))
        self.assertGreater(perda(w,exemplos(VALIDACAO)), math.log(2))

    def test_logits_transladados(self):
        self.assertEqual(log_probs([0,1]), log_probs([9999,10000]))

