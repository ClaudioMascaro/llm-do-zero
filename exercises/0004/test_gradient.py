import math
import unittest
from gradient import derivada, numerica, passo, perda

class Gradiente(unittest.TestCase):
    def test_central_contra_derivada(self):
        for w in [-2, 0, 1.3]:
            for y in [0, 1]:
                with self.subTest(w=w, y=y):
                    self.assertAlmostEqual(derivada(w,y), numerica(w,y), places=7)

    def test_sinal_do_passo(self):
        self.assertEqual(passo(0,1,.4), .2)
        self.assertEqual(passo(0,0,.4), -.2)
        self.assertLess(perda(.2,1), perda(0,1))
        self.assertGreater(perda(-.2,1), perda(0,1))

    def test_perda_extrema_e_neutra(self):
        self.assertAlmostEqual(perda(0,1), math.log(2))
        self.assertEqual(perda(1000,0), 1000)
        self.assertEqual(perda(-1000,1), 1000)

