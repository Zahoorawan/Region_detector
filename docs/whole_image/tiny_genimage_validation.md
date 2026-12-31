## Results: linear probe on frozen CLIP features

Test images: 840. Threshold 0.5.

| Metric | Value |
|---|---:|
| Accuracy | 81.2% |
| Balanced accuracy | 81.2% |
| Real images correct | 89.5% |
| AI images caught | 72.9% |
| ROC AUC | 0.902 |

### Seen vs unseen generators

| Group | Balanced accuracy | AI images caught | AUC |
|---|---:|---:|---:|
| seen generators | 81.6% | 73.7% | 0.908 |
| unseen generators | 80.2% | 70.8% | 0.888 |

### Per generator

| Generator / source | Type | Images | Accuracy |
|---|---|---:|---:|
| ADM | fake, seen | 60 | 51.7% |
| BigGAN | fake, unseen | 60 | 81.7% |
| GLIDE | fake, seen | 60 | 88.3% |
| Midjourney | fake, unseen | 60 | 60.0% |
| SD15 | fake, seen | 60 | 71.7% |
| VQDM | fake, seen | 60 | 76.7% |
| Wukong | fake, seen | 60 | 80.0% |
| Real | real | 420 | 89.5% |
