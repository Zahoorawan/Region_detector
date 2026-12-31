# Evaluation (test split)

Date (UTC): 2026-12-31T13:39:03+00:00  
Checkpoint: `checkpoints/cards_v2/calibrated/new_ep3.pt`  
Images: 400  Threshold: 0.5

| Test | Pixel F1 | Pixel IoU | Image AUC | Image acc | False alarms (clean) |
|---|---|---|---|---|---|
| none | 0.385 | 0.318 | 0.721 | 0.662 | 0.107 |

## By kind (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| idcard | 400 | 0.385 | 0.662 |

## By edit type (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| ai_face | 31 | 0.889 | 1.000 |
| face_swap | 50 | 0.616 | 0.340 |
| field_patch | 28 | 0.394 | 0.750 |
| field_redraw | 94 | 0.093 | 0.213 |
| none | 197 | - | 0.893 |
