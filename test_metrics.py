import unittest
from math import log2
from evaluate import aggregate, score


class RankingTests(unittest.TestCase):
    def test_one_late_hit(self):
        s = score(["A","B"], ["C","B"], 2)
        self.assertEqual(s["rr"], .5)
        self.assertEqual(s["recall"], .5)
        self.assertAlmostEqual(s["ndcg"], (1 / log2(3)) / (1 + 1 / log2(3)))

    def test_duplicate_spends_rank(self):
        self.assertEqual(score(["a","b"], ["a","a","b"], 2)["context_precision"], .5)

    def test_empty_result(self):
        self.assertFalse(any(score(["a"], []).values()))

    def test_abstention_is_separate(self):
        r = aggregate([{"id":1,"gold":[],"ranked":["x"]},
                       {"id":2,"gold":["x"],"ranked":["x"]}])
        self.assertEqual(r["metrics"]["abstained"]["value"], 0)
        self.assertEqual(r["metrics"]["mrr"], {"value":1,"n":1})

    def test_invalid_input(self):
        for a in [([], [], 0), ("a", [], 1), (["a"],[""], 1)]:
            with self.assertRaises(ValueError):
                score(*a)
        with self.assertRaises(ValueError):
            aggregate([{"id":1,"gold":[],"ranked":[]}]*2)

    def test_routes(self):
        row = dict(id=1, gold=[], ranked=[], expected_route="review", route="send")
        self.assertEqual(aggregate([row])["metrics"]["route_match"]["value"],0)
