"""Compare two retrieval runs by case ID and flag per-query regressions."""
import argparse
import json
from collections import defaultdict
from math import ceil, fsum
from pathlib import Path
from random import Random
from statistics import mean

from evaluate import case_scores


def _index(rows: list[dict], name: str) -> dict:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name} must be a nonempty JSON list")
    index = {}
    for number, row in enumerate(rows, 1):
        where = f"{name} row {number}"
        if not isinstance(row, dict) or not {"id", "gold", "ranked"} <= row.keys():
            raise ValueError(f"{where} needs id, gold and ranked")
        key = row["id"]
        if type(key) is not int and not (isinstance(key, str) and key.strip()):
            raise ValueError(f"{where} needs a nonblank string or integer ID")
        if key in index:
            raise ValueError(f"{where} has a duplicate ID")
        for field in ("gold", "ranked"):
            ids = row[field]
            if not isinstance(ids, list) or any(
                not isinstance(item, str) or not item.strip() for item in ids
            ):
                raise ValueError(f"{where} needs a list of nonblank IDs in {field}")
        labels = ("expected_route", "route")
        if any(label in row for label in labels) and not all(
            isinstance(row.get(label), str) and row[label].strip() for label in labels
        ):
            raise ValueError(f"{where} needs both expected_route and route as text")
        index[key] = row
    return index


def _interval(deltas: list[float], samples: int, seed: int) -> list[float]:
    """Nearest-rank percentile interval for a paired mean difference."""
    rng = Random(seed)
    n = len(deltas)
    means = sorted(fsum(rng.choices(deltas, k=n)) / n for _ in range(samples))
    return [round(means[ceil(p * samples) - 1], 6) for p in (0.025, 0.975)]


def _summary(pairs: list[tuple[float, float]], samples: int, seed: int) -> dict:
    before, after = zip(*pairs)
    deltas = [b - a for a, b in pairs]
    result = {
        "n": len(pairs),
        "baseline": round(mean(before), 6),
        "candidate": round(mean(after), 6),
        "delta": round(mean(deltas), 6),
        "wins": sum(d > 0 for d in deltas),
        "ties": sum(d == 0 for d in deltas),
        "losses": sum(d < 0 for d in deltas),
    }
    if samples:
        result["delta_ci95"] = _interval(deltas, samples, seed)
    return result


def compare(baseline: list[dict], candidate: list[dict], k: int = 5, *,
            bootstrap: int = 0, seed: int = 0) -> dict:
    """Pair identical tasks, preserving query ranks and metric denominators."""
    if type(bootstrap) is not int or bootstrap < 0:
        raise ValueError("bootstrap must be a nonnegative integer")
    left = _index(baseline, "baseline")
    right = _index(candidate, "candidate")
    if left.keys() != right.keys():
        missing = len(left.keys() - right.keys())
        extra = len(right.keys() - left.keys())
        raise ValueError(f"candidate ID mismatch ({missing} missing, {extra} extra)")

    pairs = defaultdict(list)
    changes = []
    # Canonical order keeps a seeded replay independent of both input orders.
    for key in sorted(left, key=lambda x: (isinstance(x, str), x)):
        a, b = left[key], right[key]
        if set(a["gold"]) != set(b["gold"]):
            raise ValueError(f"gold IDs changed for case {key!r}")
        if a.get("expected_route") != b.get("expected_route"):
            raise ValueError(f"expected route changed for case {key!r}")
        before, after = case_scores(a, k), case_scores(b, k)
        wins, losses = [], []
        for metric, old in before.items():
            new = after[metric]
            pairs[metric].append((old, new))
            if new != old:
                (wins if new > old else losses).append(metric)
        if wins or losses:
            changes.append({"id": key, "wins": wins, "losses": losses})

    report = {
        "k": k,
        "queries": len(left),
        "regressed_queries": sum(bool(c["losses"]) for c in changes),
        "metrics": {m: _summary(values, bootstrap, seed) for m, values in pairs.items()},
        "changes": changes,
    }
    if bootstrap:
        report["bootstrap"] = {"samples": bootstrap, "seed": seed}
    return report


def markdown(report: dict) -> str:
    """Render only aggregate results so CI summaries omit case identifiers."""
    header = ["Metric", "Pairs", "Baseline", "Candidate", "Delta", "Wins", "Ties", "Losses"]
    if "bootstrap" in report:
        header.append("95% paired interval")

    def table_row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    lines = [
        f"## Retrieval comparison at k = {report['k']}",
        "",
        f"**{report['regressed_queries']} of {report['queries']} queries** "
        "lost ground on at least one metric.",
        "",
        table_row(header),
        table_row(["---"] + ["---:"] * (len(header) - 1)),
    ]
    for name, m in report["metrics"].items():
        row = [name, m["n"], f"{m['baseline']:.4f}", f"{m['candidate']:.4f}",
               f"{m['delta']:+.4f}", m["wins"], m["ties"], m["losses"]]
        if "delta_ci95" in m:
            low, high = m["delta_ci95"]
            row.append(f"[{low:+.4f}, {high:+.4f}]")
        lines.append(table_row(row))
    if "bootstrap" in report:
        config = report["bootstrap"]
        lines.extend(["", f"Paired bootstrap with {config['samples']} resamples "
                      f"and seed {config['seed']}. Intervals refer to the mean delta."])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N",
                        help="resamples for 95%% paired intervals (default off)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fail-on-regression", action="store_true",
                        help="exit 1 if any case loses on any metric")
    args = parser.parse_args()
    try:
        runs = [json.loads(path.read_text(encoding="utf-8"))
                for path in (args.baseline, args.candidate)]
        report = compare(*runs, k=args.k, bootstrap=args.bootstrap, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(markdown(report) if args.format == "markdown"
          else json.dumps(report, indent=2, ensure_ascii=False))
    return int(args.fail_on_regression and report["regressed_queries"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
