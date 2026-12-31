# LLM and RAG evaluation toolkit

**Did a better retriever break a question that used to work?** Compare two runs by query ID. See where rankings improved, which handoffs changed, and whether a query that needed an empty result now returns a document.

Run offline with Python 3.10+ and its standard library. The scorer needs only IDs and optional routing labels. No model, API key or document text is required.

## Compare two runs

```sh
python3 compare.py examples/calculus/bm25.json examples/calculus/fusion.json -k 2
python3 compare.py examples/calculus/bm25.json examples/calculus/fusion.json -k 2 \
  --bootstrap 2000 --seed 7 --format markdown --fail-on-regression
```

The [calculus example](examples/calculus/README.md) replays two retrieval methods on the same 12 synthetic questions. Query expansion and reciprocal rank fusion recovered **q8** and **q9**. Neither method returned documents for the two out-of-scope questions.

| Measure | Eligible questions | BM25 | Fusion | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| Recall@2 | 10 | 0.80 | 1.00 | 2 / 8 / 0 |
| Context precision@2 | 10 | 0.70 | 0.90 | 2 / 8 / 0 |
| Correct route | 12 | 10/12 | 12/12 | 2 / 10 / 0 |
| Correct abstention | 2 | 2/2 | 2/2 | 0 / 2 / 0 |

[Full comparison](examples/calculus/comparison.md) · [Input rankings](examples/calculus/bm25.json) · [Candidate rankings](examples/calculus/fusion.json)

The questions and expansion rules were written together. This is a regression fixture. The paired 95% interval for the recall difference includes zero. These examples cannot establish improvement on unseen questions.

### Use your own data

Supply a JSON list for each run. The order can differ. A minimal list looks like this.

```json
[
  {"id":"q1","gold":["slide-7"],"ranked":["slide-3","slide-7"]},
  {"id":"q2","gold":[],"ranked":[],"expected_route":"review","route":"review"}
]
```

- Use a unique integer or nonblank string for each case ID. Document IDs are nonblank strings. Keep the same cases, relevant ID sets and expected routes in both runs. Include both route fields for a labeled case.
- Each ranking metric uses only cases with gold documents. An empty retrieval on such a case scores zero. With empty gold, the scorer checks whether the full returned list is empty. Routing is scored independently wherever labeled.
- JSON includes changed case IDs with the metrics that improved or declined. A case can do both. Use pseudonymous IDs for shared logs. Markdown emits aggregates only.
- The optional bootstrap samples paired per-query differences with replacement and reports the 2.5th and 97.5th nearest-rank percentiles of the resampled means. Use a fixed seed to replay. This assumes independent queries. Tiny or repeated samples can produce misleadingly narrow intervals.

### Catch regressions in CI

```sh
python3 compare.py baseline.json candidate.json -k 5 --fail-on-regression --format markdown
```

Exit **0** means the comparison completed and passed any requested check. Exit **1** means at least one query lost ground on at least one metric with the flag enabled. Exit **2** means invalid inputs or arguments. The check uses unrounded per-case scores. A newly recovered query cannot cancel a lost query. Leave off the flag when you want to inspect tradeoffs without failing a build.

## Score one run

![LLM and RAG evaluation workflow](workflow.svg)

A duplicate document takes a slot but earns credit once. Cases with no relevant documents are scored separately.


```sh
python3 evaluate.py examples.json -k 2
python3 -m unittest discover -v
```

The [three example cases](examples.json) yield the [reference report](report.json) below. Two queries have relevant documents and one calls for abstention.

| At k = 2 | Result | What it checks |
| --- | ---: | --- |
| Recall | 0.750 | Fraction of relevant document IDs found |
| MRR | 0.750 | Reciprocal rank of the first relevant document, zero for a miss |
| nDCG | 0.693 | Rank quality with binary relevance and logarithmic discounts |
| Context precision | 0.500 | Unique relevant IDs divided by returned slots |
| Context recall | 0.750 | ID-level coverage, equal to recall in this setup |
| Abstention | 1/1 | No results when the gold list is empty |
| Route match | 2/2 | Actual and expected actions agree on labeled cases |

The report gives the denominator for each macro average. ID coverage cannot tell you whether generated text is factually correct. The [test suite](test_compare.py) also checks 1,452 combinations of rankings, gold lists and cutoffs against first-occurrence ranks.

[Calculus retrieval demo](https://github.com/myriamlmiii/aui-calculus-rag-assistant) · [Agent evaluation and handoff](https://github.com/myriamlmiii/aui-customer-center-agents)
