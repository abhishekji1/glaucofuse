Prediction latency, local (http://127.0.0.1:7861/, 2026-12-21 03:16). Wall time includes upload and queueing; model time is the pipeline's own timer.

| Input | Runs | Wall median (s) | Wall max (s) | Model median (s) |
|---|---|---|---|---|
| clinical | 5 | 0.78 | 0.88 | 0.01 |
| fundus | 5 | 3.62 | 4.09 | 2.13 |
| oct | 2 | 58.19 | 58.65 | 56.56 |

Concurrent burst: 4 fundus requests at once finished in 8.77 s (fastest 5.01 s, slowest 7.35 s; queue concurrency 2), errors 0.
