## Results: linear probe on frozen CLIP features

Test images: 1715. Threshold 0.5.

| Metric | Value |
|---|---:|
| Accuracy | 83.0% |
| Balanced accuracy | 82.9% |
| Real images correct | 83.1% |
| AI images caught | 82.8% |
| ROC AUC | 0.904 |

### Seen vs unseen generators

| Group | Balanced accuracy | AI images caught | AUC |
|---|---:|---:|---:|
| unseen generators | 82.9% | 82.8% | 0.904 |

### Robustness to sharing (JPEG and resizing)

| Condition | Balanced accuracy | AUC |
|---|---:|---:|
| clean | 82.9% | 0.904 |
| jpeg75 | 84.4% | 0.924 |
| jpeg50 | 82.8% | 0.908 |
| half_size | 80.8% | 0.891 |

### Per generator

| Generator / source | Type | Images | Accuracy |
|---|---|---:|---:|
| aurora-20-1-25 | fake, unseen | 37 | 86.5% |
| ernie-image | fake, unseen | 30 | 83.3% |
| ernie-image-turbo | fake, unseen | 40 | 95.0% |
| flux.2-klein-9b | fake, unseen | 40 | 65.0% |
| frames-23-1-25 | fake, unseen | 21 | 66.7% |
| gpt-image-1.5 | fake, unseen | 40 | 87.5% |
| gpt-image-2 | fake, unseen | 40 | 92.5% |
| halfmoon-4-4-25 | fake, unseen | 15 | 66.7% |
| ideogram-2.0 | fake, unseen | 29 | 65.5% |
| illustrious | fake, unseen | 40 | 100.0% |
| lumina-17-2-25 | fake, unseen | 40 | 95.0% |
| midjourney-7 | fake, unseen | 40 | 60.0% |
| nano-banana-pro | fake, unseen | 34 | 97.1% |
| recraft-v2 | fake, unseen | 29 | 75.9% |
| recraft-v3 | fake, unseen | 40 | 40.0% |
| seedream-v5.0 | fake, unseen | 40 | 97.5% |
| sora-2 | fake, unseen | 40 | 87.5% |
| veo-3 | fake, unseen | 40 | 97.5% |
| wan-video-2.5 | fake, unseen | 40 | 95.0% |
| z-image-turbo | fake, unseen | 40 | 80.0% |
| docci | real | 305 | 69.5% |
| imagenet | real | 695 | 89.1% |
