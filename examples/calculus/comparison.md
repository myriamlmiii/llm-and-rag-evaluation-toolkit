## Retrieval comparison at k = 2

**0 of 12 queries** lost ground on at least one metric.

| Metric | Pairs | Baseline | Candidate | Delta | Wins | Ties | Losses | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| recall | 10 | 0.8000 | 1.0000 | +0.2000 | 2 | 8 | 0 | [+0.0000, +0.5000] |
| mrr | 10 | 0.8000 | 1.0000 | +0.2000 | 2 | 8 | 0 | [+0.0000, +0.5000] |
| ndcg | 10 | 0.8000 | 1.0000 | +0.2000 | 2 | 8 | 0 | [+0.0000, +0.5000] |
| context_precision | 10 | 0.7000 | 0.9000 | +0.2000 | 2 | 8 | 0 | [+0.0000, +0.5000] |
| context_recall | 10 | 0.8000 | 1.0000 | +0.2000 | 2 | 8 | 0 | [+0.0000, +0.5000] |
| route_match | 12 | 0.8333 | 1.0000 | +0.1667 | 2 | 10 | 0 | [+0.0000, +0.4167] |
| abstained | 2 | 1.0000 | 1.0000 | +0.0000 | 0 | 2 | 0 | [+0.0000, +0.0000] |

Paired bootstrap with 2000 resamples and seed 7. Intervals refer to the mean delta.
