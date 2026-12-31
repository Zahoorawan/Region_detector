# Evaluation (test split)

Date (UTC): 2026-12-31T05:13:07+00:00  
Checkpoint: `checkpoints/zoom_cards/calibrated/current_whole.pt`  
Images: 1004  Threshold: 0.5

| Test | Pixel F1 | Pixel IoU | Image AUC | Image acc | False alarms (clean) |
|---|---|---|---|---|---|
| none | 0.642 | 0.572 | 0.907 | 0.829 | 0.073 |

## By kind (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| idcard | 400 | 0.428 | 0.688 |
| photo | 604 | 0.789 | 0.922 |

## By edit type (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| ai_face | 31 | 0.950 | 1.000 |
| ai_inpaint | 104 | 0.887 | 0.923 |
| copy_move | 37 | 0.576 | 0.703 |
| face_swap | 50 | 0.648 | 0.660 |
| field_patch | 28 | 0.405 | 0.821 |
| field_redraw | 94 | 0.146 | 0.234 |
| none | 507 | - | 0.927 |
| object_removal | 56 | 0.691 | 0.804 |
| splice | 61 | 0.851 | 0.902 |
| text_replace | 36 | 0.773 | 0.861 |
