import unittest

import torch

from llm_lab.prefixo import PromptSuave
from llm_lab.transformer import TinyGPT


class PromptSuaveTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.base = TinyGPT(256, 64)
        self.ids = torch.randint(0, 256, (2, 10))

    def test_saida_tem_o_tamanho_do_texto(self):
        self.assertEqual(PromptSuave(self.base, 4)(self.ids).shape, (2, 10, 256))

    def test_so_o_prefixo_treina_e_os_pesos_nao_mudam(self):
        model = PromptSuave(self.base, 4)
        antes = {n: p.clone() for n, p in self.base.named_parameters()}
        self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad], ["prefixo"])
        opt = torch.optim.AdamW([model.prefixo], lr=.1)
        model(self.ids).sum().backward()
        opt.step()
        for n, p in self.base.named_parameters():
            self.assertTrue(torch.equal(p, antes[n]), n)

    def test_prefixo_muda_a_saida(self):
        model = PromptSuave(self.base, 4)
        with torch.no_grad():
            a = model(self.ids)
            model.prefixo.add_(1.)
            self.assertFalse(torch.allclose(a, model(self.ids)))

    def test_contexto_cheio_e_recusado(self):
        with self.assertRaises(ValueError):
            PromptSuave(self.base, 60)(self.ids)


if __name__ == "__main__":
    unittest.main()
