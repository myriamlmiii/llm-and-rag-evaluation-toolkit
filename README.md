# LLM and RAG evaluation toolkit

What happens if the right slide ranks second, a retriever repeats a page or the assistant should decline to answer? This offline scorer tests all three using document IDs and decision labels. No API key, model or private text is required.

## Workflow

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

## Score your own run

Supply a JSON list with one unique `id` per query, a `gold` list of relevant IDs and `ranked` IDs in retrieval order. Include `expected_route` and `route` for action checks. Repeated IDs occupy slots and earn credit once. The report gives the denominator for each macro average. ID coverage does not measure factual correctness of generated text.

[Calculus retrieval demo](https://github.com/myriamlmiii/aui-calculus-rag-assistant) · [Agent evaluation and handoff](https://github.com/myriamlmiii/aui-customer-center-agents)
