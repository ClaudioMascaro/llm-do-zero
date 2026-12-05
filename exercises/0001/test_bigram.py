import unittest

from bigram import count_bigrams, next_distribution


class BigramTests(unittest.TestCase):
    def test_count_repeats(self):
        self.assertEqual(count_bigrams(["aba", "aca", "aba"]),
                         {("a", "b"): 2, ("b", "a"): 2,
                          ("a", "c"): 1, ("c", "a"): 1})

    def test_no_cross_line_pairs(self):
        self.assertEqual(count_bigrams(iter(["ab", "", "c", "dé"])),
                         {("a", "b"): 1, ("d", "é"): 1})

    def test_spaces_are_tokens(self):
        self.assertEqual(count_bigrams(["a b"]), {("a", " "): 1, (" ", "b"): 1})

    def test_distribution_uses_last_token_and_its_total(self):
        counts = {("a", "b"): 2, ("a", "c"): 1, ("b", "c"): 40}
        result = next_distribution(counts, "casa")
        self.assertEqual(set(result), {"b", "c"})
        self.assertAlmostEqual(result["b"], 2 / 3)
        self.assertAlmostEqual(result["c"], 1 / 3)
        self.assertAlmostEqual(sum(result.values()), 1.0)
        self.assertEqual(next_distribution(counts, "janela"), result)

    def test_empty_or_unseen_context(self):
        counts = {("a", "b"): 1}
        self.assertEqual(next_distribution(counts, ""), {})
        self.assertEqual(next_distribution(counts, "ab"), {})


if __name__ == "__main__":
    unittest.main()
