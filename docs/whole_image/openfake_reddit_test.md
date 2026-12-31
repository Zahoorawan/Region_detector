## Results: linear probe on frozen CLIP features

Test images: 800. Threshold 0.5.

| Metric | Value |
|---|---:|
| Accuracy | 82.5% |
| Balanced accuracy | 82.5% |
| Real images correct | 76.2% |
| AI images caught | 88.8% |
| ROC AUC | 0.916 |

### Seen vs unseen generators

| Group | Balanced accuracy | AI images caught | AUC |
|---|---:|---:|---:|
| unseen generators | 82.5% | 88.8% | 0.916 |

### Per generator

| Generator / source | Type | Images | Accuracy |
|---|---|---:|---:|
| reddit (fake) | fake, unseen | 400 | 88.8% |
| reddit (real) | real | 400 | 76.2% |
