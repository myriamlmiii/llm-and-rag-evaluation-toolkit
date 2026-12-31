import itertools
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from compare import compare, markdown
from evaluate import score

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples" / "calculus"


def case(key, ranked, **extra):
    return {"id": key, "gold": ["a"], "ranked": ranked, **extra}


def read_run(mode):
    return json.loads((EXAMPLES / f"{mode}.json").read_text(encoding="utf-8"))


class PairedTests(unittest.TestCase):
    def test_equal_means_can_hide_a_regression(self):
        old = [case("first", ["a"]), case("second", [])]
        new = [case("second", ["a"]), case("first", [])]
        report = compare(old, new)
        recall = report["metrics"]["recall"]
        self.assertEqual((recall["delta"], recall["wins"], recall["losses"]), (0, 1, 1))
        self.assertEqual(report["regressed_queries"], 1)
        self.assertIn("recall", report["changes"][0]["losses"])

    def test_one_case_can_win_and_lose(self):
        old = [case(1, ["a"], gold=["a", "b"])]
        new = [case(1, ["x", "a", "b"], gold=["b", "a", "a"])]
        result = compare(old, new, k=3)
        self.assertEqual(result["regressed_queries"], 1)
        self.assertIn("recall", result["changes"][0]["wins"])
        self.assertIn("mrr", result["changes"][0]["losses"])
        self.assertIn("context_precision", result["changes"][0]["losses"])

    def test_only_applicable_cases_contribute(self):
        old = [case(1, [], gold=[], expected_route="review", route="review"),
               case("1", ["a"])]
        new = [{**old[0], "ranked": ["a"], "route": "draft"}, old[1]]
        report = compare(old, new)
        metrics = report["metrics"]
        self.assertTrue(all(m["n"] == 1 for m in metrics.values()))
        self.assertEqual(metrics["abstained"]["delta"], -1)
        self.assertEqual(metrics["route_match"]["delta"], -1)
        self.assertEqual(metrics["recall"]["ties"], 1)
        self.assertEqual(report["regressed_queries"], 1)

    def test_route_loss_without_retrieval_change(self):
        row = case("q", ["a"], expected_route="draft", route="draft")
        result = compare([row], [{**row, "route": "review"}])
        self.assertEqual(result["changes"], [{"id": "q", "wins": [], "losses": ["route_match"]}])

    def test_rejects_task_drift(self):
        row = case("q", ["a"], expected_route="review", route="draft")
        for change in ({"id": "other"}, {"gold": []}, {"expected_route": "draft"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare([row], [{**row, **change}])
        with self.assertRaisesRegex(ValueError, "1 missing, 0 extra"):
            compare([row, case("r", [])], [row])
        with self.assertRaisesRegex(ValueError, "0 missing, 1 extra"):
            compare([row], [row, case("r", [])])

    def test_invalid_data_does_not_silently_pass(self):
        row = case("a", ["a"])
        for bad in ([], {}, [None], [{}], [row, row], [case(True, [])],
                    [case(" ", [])], [case("a", "a")], [case("a", [None])],
                    [case("a", [" "])], [case("a", [], gold=None)],
                    [case("a", [], route="review")], [case("a", [], expected_route="review")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare([row], bad)
        for opts in ({"k": 0}, {"k": True}, {"bootstrap": -1}, {"bootstrap": 2.5}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                compare([row], [row], **opts)

    def test_seeded_results_independent_of_order(self):
        old, new = read_run("bm25"), read_run("fusion")
        first = compare(old, new, 2, bootstrap=500, seed=19)
        second = compare(old[::-1], new[4:] + new[:4], 2, bootstrap=500, seed=19)
        self.assertEqual(first, second)
        self.assertEqual(first["metrics"]["abstained"]["delta_ci95"], [0.0, 0.0])

    def test_paired_interval_uses_deltas(self):
        # Both runs vary across queries, but every paired recall gain is 0.5.
        old = [case(1, [], gold=["a", "b"]), case(2, ["a"], gold=["a", "b"])]
        new = [{**old[0], "ranked": ["a"]}, {**old[1], "ranked": ["a", "b"]}]
        metric = compare(old, new, bootstrap=100)["metrics"]["recall"]
        self.assertEqual(metric["delta_ci95"], [0.5, 0.5])

    def test_markdown_omits_case_ids_and_source_text(self):
        row = case("سؤال", [], query="private question")
        report = compare([row], [{**row, "ranked": ["a"]}])
        self.assertNotIn("سؤال", markdown(report))
        self.assertNotIn("private question", json.dumps(report))
        self.assertNotIn("delta_ci95", report["metrics"]["mrr"])

    def test_calculus_replay(self):
        report = compare(read_run("bm25"), read_run("fusion"), 2, bootstrap=2000, seed=7)
        self.assertEqual([c["id"] for c in report["changes"]], ["q8", "q9"])
        self.assertEqual(report["regressed_queries"], 0)
        self.assertEqual(report["metrics"]["recall"]["n"], 10)
        self.assertEqual(report["metrics"]["abstained"]["n"], 2)
        self.assertEqual(markdown(report) + "\n", (EXAMPLES / "comparison.md").read_text())


class RankingChecks(unittest.TestCase):
    def test_first_occurrences_across_short_rankings(self):
        # Compute first ranks per *target* independently of the scorer's scan.
        for size in range(5):
            for ranking in itertools.product(("a", "b", "miss"), repeat=size):
                for gold in (["a"], ["a", "b"], ["b", "a", "b"]):
                    for k in (1, 2, 3, 4):
                        ranked = list(ranking)
                        targets = set(gold)
                        ranks = sorted(ranked.index(doc) + 1 for doc in targets if doc in ranked[:k])
                        observed = score(gold, ranked, k)
                        self.assertEqual(observed["recall"], len(ranks) / len(targets))
                        self.assertEqual(observed["rr"], 1 / ranks[0] if ranks else 0)
                        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(targets))))
                        gain = sum(1 / math.log2(r + 1) for r in ranks)
                        self.assertAlmostEqual(observed["ndcg"], gain / ideal)
                        self.assertEqual(observed["context_precision"], len(ranks) / max(1, min(k, size)))


class CommandTests(unittest.TestCase):
    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            old, new = (Path(directory) / f for f in ("old.json", "new.json"))
            old.write_text(json.dumps([case("a", ["a"]), case("b", [])]))
            new.write_text(json.dumps([case("b", ["a"]), case("a", [])]))

            def run(*args):
                return subprocess.run(
                    [sys.executable, str(ROOT / "compare.py"), old, new, *args],
                    capture_output=True, text=True, timeout=10,
                )

            self.assertEqual(run().returncode, 0)
            flagged = run("--fail-on-regression")
            self.assertEqual(flagged.returncode, 1)
            self.assertEqual(json.loads(flagged.stdout)["regressed_queries"], 1)
            new.write_text(old.read_text())
            self.assertEqual(run("--fail-on-regression").returncode, 0)
            for invalid in ("[", "[]", "null"):
                new.write_text(invalid)
                result = run("--fail-on-regression")
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
