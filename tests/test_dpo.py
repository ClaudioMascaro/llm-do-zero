import math
import unittest

import torch

from llm_lab.dpo import logprob_resposta, perda_dpo, recompensa_implicita
from llm_lab.transformer import TinyGPT


class DPOTest(unittest.TestCase):
    def test_margem_zero_da_ln2(self):
        perda, margem = perda_dpo(torch.tensor(-5.), torch.tensor(-3.), torch.tensor(-5.), torch.tensor(-3.), .5)
        self.assertAlmostEqual(float(margem), 0.)
        self.assertAlmostEqual(float(perda), math.log(2), places=6)

    def test_conta_a_mao(self):
        # preferida subiu 2, rejeitada desceu 2, beta 0,5: margem 0,5·2 − 0,5·(−2) = 2
        perda, margem = perda_dpo(torch.tensor(-8.), torch.tensor(-6.), torch.tensor(-10.), torch.tensor(-4.), .5)
        self.assertAlmostEqual(float(margem), 2.)
        self.assertAlmostEqual(float(perda), math.log(1 + math.exp(-2)), places=6)

    def test_recompensa_so_depende_da_mudanca(self):
        self.assertAlmostEqual(float(recompensa_implicita(torch.tensor(-30.), torch.tensor(-33.), .1)), .3, places=6)

    def test_logprob_conta_so_a_resposta(self):
        torch.manual_seed(3)
        model = TinyGPT(256, 64).eval()
        with torch.no_grad():
            ids = list("P: Oi?\nR: Ola.\n".encode())
            lp = torch.log_softmax(model(torch.tensor([ids[:-1]]))[0], -1)
            esperado = sum(float(lp[i - 1, ids[i]]) for i in range(len("P: Oi?\nR: "), len(ids)))
            self.assertAlmostEqual(float(logprob_resposta(model, "Oi?", "Ola.")), esperado, places=4)

    def test_gradiente_some_quando_a_margem_cresce(self):
        lp_w = torch.tensor(-5., requires_grad=True)
        perda_dpo(lp_w, torch.tensor(-3.), torch.tensor(-5.), torch.tensor(-3.), .5)[0].backward()
        perto = abs(float(lp_w.grad))
        lp_w2 = torch.tensor(15., requires_grad=True)
        perda_dpo(lp_w2, torch.tensor(-3.), torch.tensor(-5.), torch.tensor(-3.), .5)[0].backward()
        self.assertGreater(perto, 100 * abs(float(lp_w2.grad)))


if __name__ == "__main__":
    unittest.main()
