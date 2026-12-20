import sys
import unittest
from pathlib import Path

import torch

from llm_lab.lora import LoRALinear, aplicar_lora, treinaveis
from llm_lab.transformer import TinyGPT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "0012-sft-lora"))
from run import exemplo  # noqa: E402


class LoRATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.model = TinyGPT(256, 64).eval()
        self.x = torch.randint(0, 256, (2, 12))

    def test_comeca_igual_ao_modelo_base(self):
        antes = self.model(self.x)
        aplicar_lora(self.model, 4)
        torch.testing.assert_close(self.model(self.x), antes, rtol=0, atol=0)

    def test_so_a_e_b_treinam(self):
        aplicar_lora(self.model, 8)
        self.assertEqual(treinaveis(self.model), 8 * 2 * (128 + 64 + 160 + 160))
        nomes = [n for n, p in self.model.named_parameters() if p.requires_grad]
        self.assertTrue(all(n.endswith((".A", ".B")) for n in nomes))

    def test_pesos_base_nao_mudam(self):
        aplicar_lora(self.model, 2)
        w = self.model.blocks[0].attn.qkv.base.weight.clone()
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=.1)
        self.model(self.x).sum().backward()
        opt.step()
        torch.testing.assert_close(self.model.blocks[0].attn.qkv.base.weight, w, rtol=0, atol=0)
        self.assertGreater(self.model.blocks[0].attn.qkv.B.abs().sum().item(), 0)

    def test_fundir_da_a_mesma_saida(self):
        camada = LoRALinear(torch.nn.Linear(6, 4), 2)
        with torch.no_grad():
            camada.B.normal_()
        v = torch.randn(3, 6)
        torch.testing.assert_close(camada.fundir()(v), camada(v))

    def test_mascara_so_na_resposta(self):
        ids, mascara = exemplo("Quem?", "Lia.")
        self.assertEqual(len(mascara), len(ids) - 1)
        alvos = bytes(i for i, m in zip(ids[1:], mascara) if m)
        self.assertEqual(alvos, "Lia.\n".encode())


if __name__ == "__main__":
    unittest.main()
