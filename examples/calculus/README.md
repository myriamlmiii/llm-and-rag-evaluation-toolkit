# Reproduce the calculus comparison

These JSON files are the outputs of the [public calculus retrieval demo at c361154](https://github.com/myriamlmiii/aui-calculus-rag-assistant/tree/c3611544d2b85a259156133715f243cebbc44bfc). That example uses six invented notes, ten retrieval questions and two requests outside the notes. There is no student data. The two methods share a routing threshold. Fusion uses a second BM25 search with a small alias dictionary, then combines the ranks.

To reproduce the inputs, check out that revision of the demo. Run this snippet from the **demo repository root**. It prints both runs with only the fields used by the scorer.

```python
from demo import DATA, run
import json

for mode in ("bm25", "fusion"):
    rows = []
    for question in DATA["questions"]:
        trace = run(question["query"], mode)
        rows.append({key: value for key, value in (question | trace).items()
                     if key in {"id", "gold", "ranked", "expected_route", "route"}})
    print(mode, json.dumps(rows, indent=2))
```

From the **evaluation toolkit root**, reproduce [the report](comparison.md) and compare it with the saved result.

```sh
python3 compare.py examples/calculus/bm25.json examples/calculus/fusion.json \
  -k 2 --bootstrap 2000 --seed 7 --format markdown --fail-on-regression
python3 -m unittest test_compare.PairedTests.test_calculus_replay
```

Try reversing the two filenames with the regression check enabled. The command exits with code 1. In JSON output, `q8` and `q9` now appear as losses. They count as two regressed queries even though each loses on six metrics.
