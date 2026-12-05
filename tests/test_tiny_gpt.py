import unittest
import torch
import torch.nn.functional as F
from llm_lab.transformer import Block, TinyGPT


class TinyGPTTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def test_residual_identity(self):
        block = Block(8,2).eval()
        with torch.no_grad():
            for branch in (block.attn,block.mlp):
                for p in branch.parameters():
                    p.zero_()
            x = torch.randn(2,5,8)
            torch.testing.assert_close(block(x),x)

    def test_full_model_causality(self):
        m = TinyGPT(9,4,width=16,heads=2,layers=2).eval()
        with torch.no_grad():
            a,b = m(torch.tensor([[1,2,3,4]])), m(torch.tensor([[1,2,8,7]]))
            self.assertEqual(tuple(a.shape),(1,4,9))
            torch.testing.assert_close(a[:,:2],b[:,:2])
            self.assertFalse(torch.allclose(a[:,2:],b[:,2:]))
        with self.assertRaises(ValueError):
            m(torch.ones(1,5,dtype=torch.long))

    def test_overfit_one_batch_not_generalization(self):
        model = TinyGPT(5,4,width=16,heads=2,layers=1)
        x,y = torch.tensor([[0,1,2,3]]), torch.tensor([[1,2,3,4]])
        loss = lambda: F.cross_entropy(model(x).flatten(0,1),y.flatten())
        opt = torch.optim.AdamW(model.parameters(),lr=.02)
        start = loss().item()
        for _ in range(60):
            opt.zero_grad(); err = loss(); err.backward(); opt.step()
        final = loss().item()
        self.assertLess(final, start / 10)
        self.assertTrue(torch.equal(model(x).argmax(-1),y))
        print(f"Memorização de 4 alvos: loss {start:.4f} → {final:.4f}, acerto 4/4")
