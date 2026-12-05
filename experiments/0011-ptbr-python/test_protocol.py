"""No PyTorch, network, model execution or untrusted candidate execution."""
import unittest

from corpus import HELD, manifest, tasks, train_docs
from run import ARM, schedule, static_check


class ProtocolTests(unittest.TestCase):
    def test_holdout(self):
        m = manifest()
        self.assertEqual((m["n_tarefas_validacao"], m["n_tarefas_teste"]), (12,30))
        for task in tasks("test"):
            oracle = HELD[task.family][1](task.k)
            self.assertGreaterEqual(len(oracle), 3)
            for style in m["formatos"]:
                self.assertIn(task.request, task.prompt(style))
                self.assertLessEqual(len(task.prompt(style).encode()), 64)

    def test_exposure_and_alignment(self):
        runs = {arm: list(schedule(arm, 41, 12)) for arm in ARM}
        for batches in runs.values():
            self.assertEqual(sum(len(y) for batch in batches for _, y in batch), 3072)
        for c, d in zip(runs["C"], runs["D"]):
            self.assertEqual(c[::2], d[::2])
            x, y = c[1]
            first = bytes([x[0]]+y).split(b"\n\n")[0].decode()
            self.assertIn(first, [doc.split("\n\n")[0] for doc in train_docs()["par"]])
        for doc in train_docs()["código"]:
            self.assertLessEqual(len(doc.split("\n\n")[0].removeprefix("def f(x):\n    ").encode()), 96)

    def test_parser_separate_from_correctness(self):
        self.assertEqual(static_check(b"return 2"), "forma_com_return")
        self.assertEqual(static_check(b"return 1/0"), "forma_com_return")  # not evaluated
        self.assertEqual(static_check(b"pass"), "sem_return_direto")
        self.assertEqual(static_check(b"return ("), "inválido")
        self.assertEqual(static_check(bytes([255])), "inválido")
        self.assertEqual(static_check(b"return 2\nprint('extra')"), "fora_do_formato")


if __name__ == "__main__":
    unittest.main()
