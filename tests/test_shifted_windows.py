import unittest
from llm_lab.tokenizer import ByteBPE
from llm_lab.windows import shifted_windows, split_documents


class WindowTest(unittest.TestCase):
    def test_shift_and_boundary(self):
        self.assertEqual(list(shifted_windows([[4,7,9,2], [90,91]], 2)),
                         [([4,7],[7,9]), ([7,9],[9,2])])
        self.assertEqual(list(shifted_windows([[1,2]], 2)), [])
        self.assertEqual(list(shifted_windows([[1,2,3,4,5]], 2, stride=2)),
                         [([1,2],[2,3]), ([3,4],[4,5])])
        print("x=[4,7] → y=[7,9]; x=[7,9] → y=[9,2]; nenhuma janela entre documentos")

    def test_reserved_sentinel(self):
        tr, va = split_documents(["mar azul","mar calmo","§§§§"], 1)
        tok = ByteBPE.train(tr)
        train_pairs = list(shifted_windows([tok.encode(d) for d in tr], 2))
        val_pairs = list(shifted_windows([tok.encode(d) for d in va], 2))
        seen = lambda pairs: {z for x,y in pairs for z in x+y}
        sentinel_bytes = set("§".encode())
        self.assertTrue(train_pairs and val_pairs)
        self.assertTrue(sentinel_bytes.isdisjoint(seen(train_pairs)))
        self.assertTrue(sentinel_bytes <= seen(val_pairs))
        self.assertEqual(tok.encode(va[0]), list(va[0].encode()))
