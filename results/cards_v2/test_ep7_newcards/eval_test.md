# Evaluation (test split)

Date (UTC): 2026-12-31T13:12:08+00:00  
Checkpoint: `checkpoints/cards_v2/calibrated/old_ep7.pt`  
Images: 832  Threshold: 0.5

| Test | Pixel F1 | Pixel IoU | Image AUC | Image acc | False alarms (clean) |
|---|---|---|---|---|---|
| none | 0.370 | 0.273 | 0.680 | 0.633 | 0.476 |

## By kind (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| idcard | 832 | 0.370 | 0.633 |

## By edit type (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| ai_face | 39 | 0.822 | 1.000 |
| face_swap | 97 | 0.603 | 0.649 |
| field_patch | 50 | 0.264 | 0.920 |
| field_redraw | 253 | 0.232 | 0.684 |
| none | 393 | - | 0.524 |
