# Evaluation (test split)

Date (UTC): 2026-12-31T11:38:23+00:00  
Checkpoint: `checkpoints/cards_v2/calibrated/new_ep3.pt`  
Images: 1436  Threshold: 0.5

| Test | Pixel F1 | Pixel IoU | Image AUC | Image acc | False alarms (clean) |
|---|---|---|---|---|---|
| none | 0.634 | 0.542 | 0.909 | 0.839 | 0.061 |

## By kind (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| idcard | 832 | 0.540 | 0.778 |
| photo | 604 | 0.774 | 0.924 |

## By edit type (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| ai_face | 39 | 0.886 | 1.000 |
| ai_inpaint | 104 | 0.871 | 0.942 |
| copy_move | 37 | 0.557 | 0.730 |
| face_swap | 97 | 0.770 | 0.608 |
| field_patch | 50 | 0.437 | 0.660 |
| field_redraw | 253 | 0.420 | 0.621 |
| none | 703 | - | 0.939 |
| object_removal | 56 | 0.670 | 0.750 |
| splice | 61 | 0.835 | 0.918 |
| text_replace | 36 | 0.778 | 0.944 |
