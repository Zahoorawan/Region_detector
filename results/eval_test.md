# Evaluation (test split)

Date (UTC): 2026-12-30T18:26:28+00:00  
Checkpoint: `Z:\region detector\checkpoints\best.pt`  
Images: 1004  Threshold: 0.5

| Test | Pixel F1 | Pixel IoU | Image AUC | Image acc | False alarms (clean) |
|---|---|---|---|---|---|
| none | 0.643 | 0.573 | 0.907 | 0.819 | 0.150 |
| jpeg90 | 0.640 | 0.570 | 0.904 | 0.818 | 0.152 |
| jpeg70 | 0.632 | 0.562 | 0.901 | 0.816 | 0.144 |
| jpeg50 | 0.624 | 0.553 | 0.894 | 0.809 | 0.154 |
| resize0.75 | 0.644 | 0.573 | 0.908 | 0.819 | 0.142 |
| resize0.5 | 0.637 | 0.566 | 0.903 | 0.817 | 0.150 |
| chat_app | 0.623 | 0.550 | 0.896 | 0.817 | 0.142 |

## By kind (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| idcard | 400 | 0.431 | 0.662 |
| photo | 604 | 0.789 | 0.922 |

## By edit type (first test: no extra damage)

| Group | n | Pixel F1 | Image acc |
|---|---|---|---|
| ai_face | 31 | 0.951 | 1.000 |
| ai_inpaint | 104 | 0.887 | 0.923 |
| copy_move | 37 | 0.576 | 0.703 |
| face_swap | 50 | 0.649 | 0.840 |
| field_patch | 28 | 0.403 | 0.857 |
| field_redraw | 94 | 0.152 | 0.436 |
| none | 507 | - | 0.850 |
| object_removal | 56 | 0.691 | 0.804 |
| splice | 61 | 0.851 | 0.902 |
| text_replace | 36 | 0.773 | 0.861 |
