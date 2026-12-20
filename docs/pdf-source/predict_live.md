Prediction latency, live (https://abhishek-1-gglacc-glaucoma-scan.hf.space/, 2026-12-21 03:18). Wall time includes upload and queueing; model time is the pipeline's own timer.

| Input | Runs | Wall median (s) | Wall max (s) | Model median (s) |
|---|---|---|---|---|
| clinical | 5 | 2.12 | 2.15 | 0.0 |
| fundus | 5 | 6.11 | 6.58 | 1.94 |
| oct | 2 | 45.14 | 45.78 | 39.85 |

Concurrent burst: 4 fundus requests at once finished in 16.05 s (fastest 8.36 s, slowest 12.49 s; queue concurrency 2), errors 0.
