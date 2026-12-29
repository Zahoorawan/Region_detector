# Region detector: find which part of a photo was edited

Give it a photo and it answers two questions: **was any part of it edited** (one score for the
whole photo) and **where** (a heatmap/mask at the photo's own size). It is trained on everyday
photos and on **mock ID cards**, so it can flag a changed name, ID number, date or face.

Status (Dec 29, 2026): code complete and tested end to end on a tiny offline sample. **No model
has been trained yet, so there are no accuracy numbers.** Train on your GPU with the steps below;
the results go to `results/eval_test.md`.

## Quick start on Windows (folder `Z:\region detector`)

```bat
git clone https://github.com/Zahoorawan/Region_detector "Z:\region detector"
cd /d "Z:\region detector"
run.bat --mode smoke
run.bat --mode quick
```

* `run.bat` makes a `.venv` the first time, installs PyTorch with CUDA 12.6
  (`--index-url https://download.pytorch.org/whl/cu126`, the build that worked on your PC before),
  then `requirements.txt` and `requirements-ai.txt`.
* `--mode smoke` takes about a minute and checks the code on synthetic pictures (numbers mean nothing).
* `--mode quick` is a small real run: 500 Unsplash Lite + 500 Open Images photos, 1,000 mock cards,
  3 epochs. Check that it finishes and look at `results/eval_test.md`.
* **If Unsplash refuses the download** (it sometimes refuses non-browser downloads), the run
  prints the steps and carries on with extra Open Images photos instead. To add Unsplash: open
  https://unsplash.com/data/lite/latest in your browser, then move the zip (about 700 MB) to
  `data\raw\unsplash_lite\unsplash-research-dataset-lite-latest.zip` and run again.
* Open Images photos come from Open Images' own copy on Amazon S3 (the old Flickr links mostly no
  longer work), 16 at a time. Photos already downloaded are kept if you stop and run again.
* **Stopped or crashed in the middle of training?** Carry on from the last saved epoch without
  rebuilding the data: `.\run.bat --mode full --steps train,eval --resume checkpoints\last.pt`
* `--mode full` uses `configs/default.yaml`: 3,000 + 3,000 photos, 4,000 cards, 15 epochs.
* `--no-ai` swaps SDXL for OpenCV inpainting: no 7 GB model download and much faster, but the
  dataset then has no real AI edits. The time each step took is printed when it ends.
* Open the demo afterwards: `run.bat --mode quick --steps app` then go to http://127.0.0.1:7860
* **Small GPU (under 6 GB, like a Quadro P2000 with 4 GB):** `run_all.py` turns on
  `configs/lowmem.yaml` by itself and says so: 384 px input, only the last DINOv2 block trained,
  batches of 2 with 4-step gradient accumulation, float16 mixed precision, and OpenCV inpainting,
  because SDXL needs far more than 4 GB. `--lowmem` forces it on, `--no-lowmem` turns it off.
* Still out of GPU memory? add `--set train.batch_size=1 --set train.grad_accum=8`.

Manual setup, if you prefer:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt -r requirements-ai.txt
python -c "import torch; print(torch.cuda.is_available())"
python run_all.py --mode quick
```

The folder name has a space, so keep the quotes around `"Z:\region detector"`.

## How it works

```
photo ──┬─► DINOv2 backbone (what is in the picture) ─────────────┐
        │                                                         ├─► decoder ─► heatmap (full size)
        └─► noise branch: SRM + Bayar filters + small CNN ────────┘        └──► "edited" score
            (pixel traces that editing breaks)
```

* **Backbone**: `facebook/dinov2-base` (Apache 2.0). Frozen except the last 2 blocks.
* **Noise branch**: our own code. Fixed SRM high-pass filters and learned Bayar constrained filters
  keep the noise, not the picture, then a CNN makes features at 1/4, 1/8 and 1/16 size.
* **Decoder**: SegFormer-style. All features are brought to 1/4 size, joined, and turned into a
  mask; a small head gives the photo-level score.
* **Labels**: every edit saves the exact mask of the pixels it changed. Tests check that no pixel
  outside the mask ever changes.

## Modules

| Folder | What it does | Run on its own |
|---|---|---|
| `regiondet/data/` | Downloads licensed photos (Unsplash Lite, Open Images CC BY 2.0 only), keeps licence + attribution per photo, makes the edited dataset, PyTorch dataset | `python -m regiondet.data.build_dataset` |
| `regiondet/edits/` | Edit generators: copy-move, splice, text replace, object removal (OpenCV), AI inpainting (pluggable) | used by the builders |
| `regiondet/idcards/` | Invented card templates, fake details (English + Urdu), placeholder portraits, SPECIMEN marks, phone-photo look, fraud edits | `python -m regiondet.idcards.build_cards` |
| `regiondet/augment/` | JPEG, resize, blur, noise, chat-app compression | used in training and tests |
| `regiondet/model/` | Backbone, noise branch, decoder, hybrid model, checkpoints | |
| `regiondet/train/` | Losses (BCE + Dice + image score), training loop with mixed precision | `python -m regiondet.train.train` |
| `regiondet/eval/` | Pixel F1/IoU, image AUC/accuracy, false alarms, robustness tests, report | `python -m regiondet.eval.evaluate` |
| `regiondet/infer/` | Predict one photo, draw the heatmap | `python -m regiondet.infer.predict photo.jpg` |
| `regiondet/api/` | FastAPI server, photos processed in memory only | `uvicorn regiondet.api.server:app` |
| `regiondet/app/` | Gradio demo | `python -m regiondet.app.gradio_app` |
| `configs/` | `default.yaml` (full), `quick.yaml`, `smoke.yaml`, `lowmem.yaml` (small GPUs) | `--set key=value` overrides any value |
| `tests/` | 24 tests, offline, CPU | `python -m pytest -q tests` |
| `docs/PIPELINE_NOTES.md` | Every pipeline step and why | |

## Datasets made

`data/dataset/manifest.jsonl` and `data/idcards/manifest.jsonl` have one row per image: split,
image path, mask path (empty for clean images), label, edit type and settings, source, licence and
attribution. About half of all images stay clean, so the model learns what "no edit" looks like.

* Splits are made per source photo, so a photo never appears in two splits.
* `dataset.holdout_edits` (default: `object_removal`) is used only in the test split, to measure
  how the model copes with an editing tool it never trained on.
* Damage (JPEG, resize, blur, noise) is added during training to clean and edited images alike.

## Mock ID cards (the cards feature)

* 4 **invented** templates (Aurora resident card, Meridian member card, Sundial student card,
  Harbor access permit). None copies the Pakistan CNIC or any real government, university or company
  card. ID numbers use the made-up format `SPC-XXXX-0000-X`, never the CNIC 5-7-1 digit pattern.
* Every card has a large **SPECIMEN** mark and the line "SPECIMEN - NOT A REAL DOCUMENT - FOR AI
  TRAINING ONLY". The renderer always draws it; there is no option to turn it off.
* Details: English names, dates and addresses from Faker; Urdu names from our own lists (Faker has
  no Urdu locale).
* Portraits: **placeholder silhouettes** drawn by our code, because I found no face dataset whose
  licence clearly allows commercial use for this (FFHQ, for example, is non-commercial). You can set
  `idcards.faces_dir` to portraits you have written permission to use. Never use real people's ID cards.
* Fraud edits, each with its mask: a field cleanly re-written on matching background (name, ID
  number, birth date, expiry, address, Urdu name), a cruder colour-box patch, a face swap, and an
  AI-regenerated face when an AI backend is on. About half the cards stay clean.
* Phone-photo look: card placed on a surface, tilted, glare, shadow, blur, noise, JPEG.
* Urdu text needs shaping. Pillow on Windows usually lacks raqm, so the code uses arabic-reshaper.
  For the best Urdu font run `python scripts/get_fonts.py` (Noto Naskh Arabic, SIL Open Font
  License); otherwise Arial is used.

## Licences (checked Dec 29, 2026; not legal advice)

| Part | Licence | What it means for you |
|---|---|---|
| Our code in this repo | yours | |
| DINOv2 (`facebook/dinov2-base`) | Apache 2.0 | fine to use in a product |
| Unsplash Lite photos | Unsplash Lite terms | commercial use allowed, **no redistributing the images**: never upload `data/` (it is in `.gitignore`) |
| Open Images photos | CC BY 2.0 (only those rows are kept) | keep the attribution in the manifest; no per-image warranty from the maintainers |
| SDXL Inpainting 0.1 (default AI backend) | CreativeML Open RAIL++-M | model card says **research purposes only** |
| FLUX.1 Fill dev (optional backend) | FLUX.1 [dev] Non-Commercial License | **non-commercial** |
| OpenCV, transformers, diffusers, gradio | Apache 2.0 | |
| Faker, FastAPI, arabic-reshaper | MIT | |
| Pillow (HPND), scikit-learn (BSD-3), PyTorch (BSD-3) | permissive | |
| Noto fonts (optional download) | SIL Open Font License | |

**Before you sell anything**, pick an AI editor whose terms you have checked allow commercial use
and training on its outputs, add it as a backend in `regiondet/edits/ai_inpaint.py`, retrain, and
have a lawyer check the final list. `ai_inpaint.commercial_use_cleared` stays `false` until then.

## Metrics

`results/eval_test.md` reports, for the test split and for each damage test
(`none, jpeg90, jpeg70, jpeg50, resize0.75, resize0.5, chat_app`):

* **Pixel F1 / IoU**: how well the heatmap matches the true edited area (edited images only).
* **Image AUC / accuracy**: how well the score separates edited from clean photos.
* **False alarms**: share of clean photos flagged as edited.
* Split by photos vs ID cards and by edit type, so you can see the unseen-tool result.

## What is not done yet

* No trained model or results yet: training needs your GPU.
* Regions to edit are random shapes; picking objects/faces/text with SAM 2 (Apache 2.0) is the next upgrade.
* A commercially licensed AI editor, a real-world test set from pilot customers, and per-customer
  threshold calibration, as in the plan.
