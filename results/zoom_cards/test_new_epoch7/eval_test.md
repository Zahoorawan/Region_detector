# Evaluation (test split)

Date (UTC): 2026-12-31T04:47:46+00:00  
Checkpoint: `checkpoints/zoom_cards/calibrated/epoch_7.pt`  
Images: 1004  Threshold: 0.5

| Test | Pixel F1 | Pixel IoU | Image AUC | Image acc | False alarms (clean) |
|---|---|---|---|---|---|
| none | 0.663 | 0.585 | 0.910 | 0.841 | 0.047 |

## By kind (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| idcard | 400 | 0.493 | 0.720 |
| photo | 604 | 0.780 | 0.921 |

## By edit type (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| ai_face | 31 | 0.954 | 1.000 |
| ai_inpaint | 104 | 0.874 | 0.923 |
| copy_move | 37 | 0.578 | 0.784 |
| face_swap | 50 | 0.655 | 0.640 |
| field_patch | 28 | 0.547 | 0.857 |
| field_redraw | 94 | 0.239 | 0.223 |
| none | 507 | - | 0.953 |
| object_removal | 56 | 0.670 | 0.750 |
| splice | 61 | 0.845 | 0.902 |
| text_replace | 36 | 0.776 | 0.861 |
