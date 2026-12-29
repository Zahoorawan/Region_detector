"""regiondet: find which part of a photo was edited (AI or classic edits).

Modules
-------
data/      collect licensed photos (Unsplash Lite, Open Images CC BY) and build the edited dataset
edits/     edit generators that always return the exact ground-truth mask
idcards/   invented mock ID cards (SPECIMEN), phone-photo look, fraud-style edits
augment/   real-world damage: JPEG, resize, blur, noise, chat-app compression
model/     hybrid model: DINOv2 backbone + SRM/constrained-conv noise branch + decoder
train/     training loop and losses
eval/      pixel F1/IoU, image AUC/accuracy, robustness tests
infer/     predict one photo and draw the heatmap
api/       FastAPI server
app/       Gradio demo
"""
__version__ = "0.1.0"
