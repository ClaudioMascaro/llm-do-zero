import unittest

import torch
import torch.nn.functional as F

from llm_lab.multi_token import DoisAFrente, multa_dois_a_frente
from llm_lab.transformer import TinyGPT

ARCH = dict(vocab_size=256, context_len=64, width=32, heads=4, layers=2)


class DoisAFrenteTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.model = DoisAFrente(**ARCH).eval()
        self.x = torch.randint(0, 256, (2, 10))
        self.y = torch.randint(0, 256, (2, 10))

    def test_cabeca_de_sempre_e_o_mini_gpt(self):
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.model(self.x)[0], self.model.gpt(self.x), atol=1e-6))

    def test_mesmo_comeco_que_o_mini_gpt(self):
        torch.manual_seed(1)
        a = TinyGPT(**ARCH)
        torch.manual_seed(1)
        b = DoisAFrente(**ARCH).gpt
        for (n, p), q in zip(a.named_parameters(), b.parameters()):
            self.assertTrue(torch.equal(p, q), n)

    def test_peso_zero_e_a_multa_de_sempre(self):
        total, proximo, seguinte = multa_dois_a_frente(self.model, self.x, self.y, 0.)
        self.assertIsNone(seguinte)
        self.assertTrue(torch.equal(total, proximo))

    def test_alvo_seguinte_e_deslocado_de_um(self):
        total, proximo, seguinte = multa_dois_a_frente(self.model, self.x, self.y, .5)
        l2 = self.model(self.x)[1]
        esperado = F.cross_entropy(l2[:, :-1].flatten(0, 1), self.y[:, 1:].flatten())
        self.assertTrue(torch.allclose(seguinte, esperado))
        self.assertTrue(torch.allclose(total, proximo + .5 * seguinte))


if __name__ == "__main__":
    unittest.main()
