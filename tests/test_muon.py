import unittest
import torch
from llm_lab.muon import Muon, dividir_parametros, ortogonalizar
from llm_lab.transformer import TinyGPT


class MuonTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_valores_singulares_perto_de_um(self):
        g = torch.logspace(0, 3, 32)[:, None] * torch.randn(32, 128)  # linhas de escalas bem diferentes
        antes, depois = torch.linalg.svdvals(g), torch.linalg.svdvals(ortogonalizar(g))
        self.assertGreater(antes.max() / antes.min(), 1000)
        self.assertLess(depois.max() / depois.min(), 6)
        self.assertLess(depois.max().item(), 1.25)

    def test_matriz_alta_e_larga(self):
        g = torch.randn(96, 32)
        self.assertEqual(ortogonalizar(g).shape, (96, 32))
        torch.testing.assert_close(ortogonalizar(g), ortogonalizar(g.T).T)

    def test_passo_nao_depende_do_tamanho_do_gradiente(self):
        passos = []
        for escala in (1., 1000.):
            p = torch.nn.Parameter(torch.zeros(4, 4))
            opt = Muon([p], lr=.1)
            p.grad = escala * torch.arange(16.).reshape(4, 4)
            opt.step()
            passos.append(p.detach().clone())
        torch.testing.assert_close(passos[0], passos[1])

    def test_so_matrizes_dos_blocos_vao_para_o_muon(self):
        model = TinyGPT(256, 64)
        muon, adam = dividir_parametros(model)
        nomes = {id(p): n for n, p in model.named_parameters()}
        self.assertEqual(sorted(nomes[id(p)].split(".", 2)[2] for p in muon),
                         sorted(["attn.qkv.weight", "attn.proj.weight", "mlp.0.weight", "mlp.2.weight"] * 2))
        self.assertTrue(all(p.ndim == 1 or not nomes[id(p)].startswith("blocks.") for p in adam))
        self.assertEqual(len(muon) + len(adam), len(list(model.parameters())))

    def test_rejeita_vetor(self):
        with self.assertRaises(ValueError):
            ortogonalizar(torch.ones(4))


if __name__ == "__main__":
    unittest.main()
