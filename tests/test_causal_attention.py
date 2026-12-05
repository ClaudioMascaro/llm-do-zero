import unittest
import torch
from llm_lab.attention import CausalSelfAttention


class AttentionTest(unittest.TestCase):
    def test_suffix_invariance_with_negative_control(self):
        attn = CausalSelfAttention(4,2).eval()
        with torch.no_grad():
            # Q=K=0 deixa os pesos uniformes entre as posições permitidas.
            attn.qkv.weight.zero_()
            attn.qkv.weight[8:].copy_(torch.eye(4))
            attn.proj.weight.copy_(torch.eye(4))
            before = torch.zeros(1,4,4)
            after = before.clone()
            after[:,2:,:] = 8
            masked = (attn(before)-attn(after))[:,:2].abs().max().item()
            open_ = (attn(before,causal=False)-attn(after,causal=False))[:,:2].abs().max().item()
            self.assertEqual(masked, 0.)
            self.assertEqual(open_, 4.)
            self.assertGreater(attn(after)[:,2:].abs().max().item(),0.)
            print(f"Δ máximo no prefixo: máscara={masked:g}; sem máscara={open_:g}")
