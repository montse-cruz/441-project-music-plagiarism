| Method | Type | AUC [95% CI] | Precision | Recall | F1 | Error rate | Recall@10 |
|---|---|---|---|---|---|---|---|
| Alignment model (ours) | trained, alignment | 0.982 [0.959, 0.998] | 0.976 | 0.909 | 0.941 | 3.5% | 0.932 |
| Chroma DTW, key-invariant | no training | 0.878 [0.805, 0.941] | 0.879 | 0.659 | 0.753 | 13.5% | 0.841 |
| MERT cosine | no training | 0.821 [0.745, 0.887] | 0.558 | 0.545 | 0.552 | 27.7% | 0.523 |
| Pooled MERT, shortcut-free data | trained, pooled | 0.758 [0.672, 0.835] | 0.500 | 0.705 | 0.585 | 31.2% | 0.364 |
| Pooled MERT, 100 frames | trained, pooled | 0.715 [0.617, 0.802] | 0.632 | 0.273 | 0.381 | 27.7% | 0.432 |
| Pooled MERT, original data | trained, pooled | 0.712 [0.611, 0.802] | 0.630 | 0.386 | 0.479 | 26.2% | 0.432 |
| Pooled MERT, hard-pair data | trained, pooled | 0.712 [0.616, 0.799] | 0.462 | 0.682 | 0.550 | 34.8% | 0.409 |
| Pitch DTW | no training | 0.743 [0.655, 0.822] | 0.424 | 0.886 | 0.574 | 41.1% | 0.386 |
| Chroma DTW | no training | 0.687 [0.572, 0.791] | 0.460 | 0.523 | 0.489 | 34.0% | 0.455 |
| CQT DTW | no training | 0.680 [0.583, 0.774] | 0.333 | 0.568 | 0.420 | 48.9% | 0.409 |
| Pitch DTW, key-invariant | no training | 0.634 [0.531, 0.732] | 0.320 | 0.750 | 0.449 | 57.4% | 0.614 |
| MIDI intervals | no training | 0.674 [0.571, 0.767] | 0.394 | 0.636 | 0.487 | 41.8% | 0.750 |
| Always answer "not plagiarism" | trivial | 0.500 | - | 0.000 | 0.000 | 31.2% | - |
| Alignment model, mean +- sd over 4 seeds | trained, alignment | 0.963 +- 0.013 | 0.967 +- 0.013 | 0.841 +- 0.049 | 0.899 +- 0.029 | 5.9 +- 1.6% | 0.909 +- 0.026 |
