# Benchmark Summary

Configuration: Rafael DSpark overlay via the MiaAI worker-first launch pattern, TP=2 on 2x DGX Spark.

| run | server tok/s | draft acceptance | accepted/draft | first-token acceptance | suffix conditional |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 66.782977 | 0.727273 | 3.636364 | 0.890909 | 0.866244 |
| 2 | 62.355674 | 0.674576 | 3.372881 | 0.949153 | 0.802545 |
| 3 | 58.304898 | 0.615873 | 3.079365 | 0.904762 | 0.781390 |

Aggregate:

- server tok/s mean: `62.481183`
- draft acceptance mean: `0.672574`
- accepted/draft mean: `3.362870`
- cycle time mean: `69.839 ms`
