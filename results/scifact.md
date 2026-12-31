## SciFact, 300 claims

| System | ndcg@10 | recall@100 | median ms |
|---|---|---|---|
| BM25 | 0.670 (0.62 to 0.71) | 0.901 (0.87 to 0.93) | 1 |
| dense minilm-l6 | 0.679 (0.63 to 0.72) | 0.943 (0.92 to 0.97) | 15 |
| hybrid minilm-l6 | 0.710 (0.67 to 0.75) | 0.963 (0.94 to 0.98) | 17 |
| hybrid minilm-l6 + cross-encoder | 0.701 (0.66 to 0.74) | 0.963 (0.94 to 0.98) | 969 |
| dense bge-small | 0.718 (0.67 to 0.76) | 0.953 (0.93 to 0.98) | 31 |
| hybrid bge-small | 0.723 (0.68 to 0.76) | 0.967 (0.95 to 0.99) | 34 |
| hybrid bge-small + cross-encoder | 0.709 (0.67 to 0.75) | 0.967 (0.95 to 0.99) | 980 |

| Change from hybrid minilm-l6 | ndcg@10 | recall@100 |
|---|---|---|
| BM25 | -0.040 (-0.06 to -0.02) | -0.062 (-0.09 to -0.04) |
| dense minilm-l6 | -0.031 (-0.06 to -0.00) | -0.020 (-0.04 to +0.00) |
| hybrid minilm-l6 + cross-encoder | -0.009 (-0.04 to +0.02) | +0.000 (+0.00 to +0.00) |
| dense bge-small | +0.008 (-0.02 to +0.04) | -0.009 (-0.03 to +0.01) |
| hybrid bge-small | +0.014 (-0.00 to +0.03) | +0.004 (-0.01 to +0.02) |
| hybrid bge-small + cross-encoder | -0.001 (-0.03 to +0.03) | +0.004 (-0.01 to +0.02) |
