## Retrieval evaluation

31 test queries over 743 chunks from 10 papers.

### All queries (31)

| Method | Hit@1 | Hit@5 | MRR | Paper@5 |
|---|---|---|---|---|
| Keyword (BM25) | 0.65 | 0.77 | 0.70 | 0.90 |
| Semantic (AI) | 0.61 | 0.90 | 0.75 | 0.90 |
| Hybrid (RRF, keyword weight 0.5) | 0.68 | 0.84 | 0.76 | 0.97 |

### Exact-term queries (17): use the paper's own wording

| Method | Hit@1 | Hit@5 | MRR | Paper@5 |
|---|---|---|---|---|
| Keyword (BM25) | 0.88 | 1.00 | 0.93 | 1.00 |
| Semantic (AI) | 0.71 | 0.94 | 0.81 | 0.94 |
| Hybrid (RRF, keyword weight 0.5) | 0.94 | 1.00 | 0.97 | 1.00 |

### Paraphrased queries (14): same meaning, different words

| Method | Hit@1 | Hit@5 | MRR | Paper@5 |
|---|---|---|---|---|
| Keyword (BM25) | 0.36 | 0.50 | 0.42 | 0.79 |
| Semantic (AI) | 0.50 | 0.86 | 0.67 | 0.86 |
| Hybrid (RRF, keyword weight 0.5) | 0.36 | 0.64 | 0.51 | 0.93 |

### Misses (correct page not in top 5)

**Keyword (BM25)**: 7 missed
- #5 "how accurate is the automatic choice of which modification to apply, versus a big chatbot" (expected 2611.34612v1.pdf; top result: Masahiro Kato.pdf p.13)
- #7 "throwing out obviously broken versions right away with a fast sanity check" (expected 2611.34624v1.pdf; top result: 2611.34646v1.pdf p.13)
- #9 "saving snapshots of what the assistant remembered after every chat to find where things broke" (expected 2611.34624v1.pdf; top result: 2611.34624v1.pdf p.16)
- #11 "bot requests more details from a person before tidying up the house" (expected 2611.34635v1.pdf; top result: 2611.34698v1.pdf p.19)
- #18 "groups without lots of cars on the road to gather mistakes from" (expected 2611.34698v1.pdf; top result: 2611.34698v1.pdf p.17)
- #23 "is telling the model the underlying math more useful than giving it sample solutions" (expected 2611.34751v1.pdf; top result: 2611.34612v1.pdf p.16)
- #29 "accept an update to the stored information only if the error drops" (expected Masahiro Kato.pdf; top result: 2611.34624v1.pdf p.5)

**Semantic (AI)**: 3 missed
- #5 "how accurate is the automatic choice of which modification to apply, versus a big chatbot" (expected 2611.34612v1.pdf; top result: Masahiro Kato.pdf p.13)
- #21 "endpoint role asymmetry in online memory models" (expected 2611.34708v1.pdf; top result: 2611.34762v1.pdf p.5)
- #26 "the AI sticks with an old belief from training even though the correct note was given to it" (expected 2611.34762v1.pdf; top result: 2611.34751v1.pdf p.15)

**Hybrid (RRF, keyword weight 0.5)**: 5 missed
- #5 "how accurate is the automatic choice of which modification to apply, versus a big chatbot" (expected 2611.34612v1.pdf; top result: Masahiro Kato.pdf p.13)
- #7 "throwing out obviously broken versions right away with a fast sanity check" (expected 2611.34624v1.pdf; top result: 2611.34646v1.pdf p.13)
- #11 "bot requests more details from a person before tidying up the house" (expected 2611.34635v1.pdf; top result: 2611.34624v1.pdf p.10)
- #18 "groups without lots of cars on the road to gather mistakes from" (expected 2611.34698v1.pdf; top result: 2611.34698v1.pdf p.17)
- #29 "accept an update to the stored information only if the error drops" (expected Masahiro Kato.pdf; top result: 2611.34698v1.pdf p.18)

### Hybrid weight sweep (MRR)

Keyword weight 0.0 = AI search only, 1.0 = keyword search only, 0.5 = equal (standard RRF).

| Keyword weight | All | Exact-term | Paraphrased | Hit@5 (all) |
|---|---|---|---|---|
| 0.0 | 0.75 | 0.81 | 0.67 | 0.90 |
| 0.1 | 0.74 | 0.82 | 0.65 | 0.87 |
| 0.2 | 0.74 | 0.83 | 0.63 | 0.84 |
| 0.3 | 0.76 | 0.87 | 0.62 | 0.90 |
| 0.4 | 0.76 | 0.91 | 0.58 | 0.84 |
| 0.5 | 0.76 | 0.97 | 0.51 | 0.84 |
| 0.6 | 0.72 | 0.96 | 0.43 | 0.84 |
| 0.7 | 0.71 | 0.96 | 0.41 | 0.84 |
| 0.8 | 0.72 | 0.96 | 0.43 | 0.84 |
| 0.9 | 0.70 | 0.93 | 0.43 | 0.77 |
| 1.0 | 0.70 | 0.93 | 0.42 | 0.77 |
