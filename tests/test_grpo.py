import unittest

import torch

from llm_lab.grpo import amostrar, logprob_amostra, texto, vantagens
from llm_lab.transformer import TinyGPT


class GRPOTest(unittest.TestCase):
    def test_vantagens_conta_a_mao(self):
        # grupo de 4 com uma certa: média 0,25, desvio 0,433
        a = vantagens([1., 0., 0., 0.])
        self.assertAlmostEqual(float(a[0]), 0.75 / 0.4330127, places=4)
        self.assertAlmostEqual(float(a[1]), -0.25 / 0.4330127, places=4)
        self.assertAlmostEqual(float(a.sum()), 0., places=5)

    def test_grupo_todo_igual_nao_ensina_nada(self):
        self.assertFalse(vantagens([0.] * 8).any())
        self.assertFalse(vantagens([1.] * 8).any())

    def test_amostra_reproduzivel_e_para_na_quebra(self):
        torch.manual_seed(2)
        model = TinyGPT(256, 64).eval()
        a = amostrar(model, "Oi?", .5, torch.Generator().manual_seed(7))
        b = amostrar(model, "Oi?", .5, torch.Generator().manual_seed(7))
        self.assertEqual(a, b)
        self.assertLessEqual(len(a), 16)
        self.assertNotIn(10, a[:-1])
        self.assertNotIn("\n", texto(a))

    def test_logprob_soma_so_os_bytes_sorteados(self):
        torch.manual_seed(2)
        model = TinyGPT(256, 64).eval()
        saida = list("Ola.".encode()) + [10]
        with torch.no_grad():
            ids = list("P: Oi?\nR: ".encode()) + saida
            lp = torch.log_softmax(model(torch.tensor([ids[:-1]]))[0] / .5, -1)
            esperado = sum(float(lp[i - 1, ids[i]]) for i in range(len(ids) - len(saida), len(ids)))
            self.assertAlmostEqual(float(logprob_amostra(model, "Oi?", saida, .5)), esperado, places=4)


if __name__ == "__main__":
    unittest.main()
