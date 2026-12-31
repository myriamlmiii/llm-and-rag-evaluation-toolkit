"""Evaluate ranked context IDs. Python 3.10+, no external dependencies."""
from math import log2
from statistics import mean
import argparse
import json
from pathlib import Path


def score(gold, ranked, k=5):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not all(isinstance(xs, list) and all(isinstance(x, str) and x for x in xs)
               for xs in (gold, ranked)):
        raise ValueError("expected two lists of nonempty string IDs")
    targets = set(gold)
    if not targets:
        return {"abstained": float(not ranked)}
    seen = set()
    hits = []
    for pos, item in enumerate(ranked[:k], start=1):
        if item in targets and item not in seen:
            hits.append(pos)
        seen.add(item)
    dcg = sum(1 / log2(pos + 1) for pos in hits)
    ideal = sum(1 / log2(pos + 1) for pos in range(1, min(k, len(targets)) + 1))
    return {"recall": len(hits) / len(targets),
            "rr": 1 / hits[0] if hits else 0,
            "ndcg": dcg / ideal,
            "context_precision": len(hits) / max(1, len(ranked[:k])),
            "context_recall": len(hits) / len(targets)}


def case_scores(row, k):
    """Use the same public metric names for single and paired reports."""
    metrics = score(row["gold"], row["ranked"], k)
    if "rr" in metrics:
        metrics = {"mrr" if name == "rr" else name: value
                   for name, value in metrics.items()}
    if "expected_route" in row:
        metrics["route_match"] = float(row["expected_route"] == row["route"])
    return metrics


def aggregate(rows, k=5):
    groups = {}
    cases = set()
    for row in rows:
        if row["id"] in cases:
            raise ValueError("duplicate case ID")
        cases.add(row["id"])
        metrics = case_scores(row, k)
        for name, value in metrics.items():
            groups.setdefault(name, []).append(value)
    if not cases:
        raise ValueError("empty evaluation")
    return {"k": k, "queries": len(cases), "metrics": {
        name: {"value": round(mean(vals), 5), "n": len(vals)}
        for name, vals in groups.items()}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("-k", type=int, default=5)
    args = cli.parse_args()
    print(json.dumps(aggregate(json.loads(args.cases.read_text()), args.k), indent=2))
