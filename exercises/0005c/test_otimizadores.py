import unittest
from otimizadores import AdamW, Momento, RECEITAS, SGD, cronograma, gradiente, otimizar, perda


class Otimizadores(unittest.TestCase):
    def test_gradiente_confere_com_passinho(self):
        w, h = [.3, -.7], 1e-6
        for i in range(2):
            mais, menos = list(w), list(w)
            mais[i] += h
            menos[i] -= h
            self.assertAlmostEqual(gradiente(w)[i], (perda(mais) - perda(menos)) / (2 * h), places=5)

    def test_sgd_um_passo(self):
        self.assertEqual(SGD().passo([1., 1.], gradiente([1., 1.]), .01), [.99, 0.])

    def test_teto_da_taxa_no_sgd(self):
        ok = otimizar(SGD(), 100, .019)[1][-1]
        empata = otimizar(SGD(), 100, .02)[1][-1]
        explode = otimizar(SGD(), 100, .021)[1][-1]
        self.assertAlmostEqual(ok, .0108, places=4)
        self.assertAlmostEqual(empata, 50 + .5 * .98 ** 200, places=6)
        self.assertGreater(explode, 1e6)

    def test_teto_do_momento(self):
        self.assertLess(otimizar(Momento(), 100, .037)[1][-1], .1)
        self.assertGreater(otimizar(Momento(), 100, .039)[1][-1], 1e6)

    def test_momento_acumula(self):
        m = Momento()
        w = m.passo([1., 1.], [1., 0.], .1)
        w = m.passo(w, [1., 0.], .1)
        self.assertAlmostEqual(w[0], 1 - .1 - .19)

    def test_adam_primeiro_passo_igual_nas_duas_direcoes(self):
        w = AdamW().passo([1., 1.], gradiente([1., 1.]), .1)
        self.assertAlmostEqual(w[0], .9, places=6)
        self.assertAlmostEqual(w[1], .9, places=6)

    def test_decaimento_encolhe_sem_gradiente(self):
        w = AdamW(decaimento=.1).passo([2., -4.], [0., 0.], .5)
        self.assertEqual(w, [1.9, -3.8])

    def test_cronograma(self):
        taxas = [cronograma(t, 10, 1., 3) for t in range(10)]
        self.assertEqual([round(x, 2) for x in taxas], [.33, .67, 1., 1., .93, .75, .5, .25, .07, 0.])
        self.assertTrue(all(a >= b for a, b in zip(taxas[3:], taxas[4:])))

    def test_placar(self):
        fim = {nome: otimizar(c(), 100, t, aquecimento=a)[1][-1] for nome, c, t, a in RECEITAS}
        self.assertLess(fim["momento, taxa 0,005"], fim["SGD, taxa 0,019"] / 20)
        self.assertLess(fim["AdamW sem decaimento, pico 0,1, aquecimento 10 e cosseno"],
                        fim["AdamW sem decaimento, taxa 0,1"] / 500)


if __name__ == "__main__":
    unittest.main()
