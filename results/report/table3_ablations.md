| Run | Test AUC | F1 | Error rate | Recall@10 | Threshold |
|---|---|---|---|---|---|
| Pooled MERT, original data, 3 epochs, val threshold | 0.724 | 0.333 | 31.2% | 0.386 | 0.74 |
| Pooled MERT, original data, 3 epochs, threshold 0.5 | 0.724 | 0.547 | 30.5% | 0.386 | 0.50 |
| Pooled MERT, original data, 5 epochs, val threshold | 0.702 | 0.451 | 27.7% | 0.455 | 0.84 |
| Pooled MERT, original data, 5 epochs, threshold 0.5 | 0.702 | 0.463 | 36.2% | 0.455 | 0.50 |
| Pooled MERT, original data, 10 epochs, val threshold | 0.712 | 0.451 | 27.7% | 0.386 | 0.88 |
| Pooled MERT, original data, 10 epochs, threshold 0.5 | 0.712 | 0.511 | 32.6% | 0.386 | 0.50 |
| Pooled MERT, original data, 30 epochs, val threshold | 0.712 | 0.479 | 26.2% | 0.432 | 0.93 |
| Pooled MERT, original data, 30 epochs, threshold 0.5 | 0.712 | 0.552 | 27.7% | 0.432 | 0.50 |
| Pooled MERT, 100 frames/window, 10 epochs, val threshold | 0.715 | 0.381 | 27.7% | 0.432 | 0.89 |
| Pooled MERT, original + hard pairs, 15 epochs, val threshold | 0.712 | 0.550 | 34.8% | 0.409 | 0.37 |
| Pooled MERT, shortcut-free pairs, 12 epochs, val threshold | 0.758 | 0.585 | 31.2% | 0.364 | 0.43 |
| Alignment model, shortcut-free pairs, 15 epochs, val threshold | 0.982 | 0.941 | 3.5% | 0.932 | 0.43 |
| Alignment model, shortcut-free pairs, 15 epochs, threshold 0.5 | 0.982 | 0.916 | 5.0% | 0.932 | 0.50 |
