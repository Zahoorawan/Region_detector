# Pipeline notes: every step and why

Written while building, so the full method is on record (Dec 29, 2026).

1. **Licensed photos only** (`data/sources.py`). Unsplash Lite (commercial use allowed, no
   redistribution) and Open Images rows whose licence is exactly CC BY 2.0. Why: the datasets used
   by the earlier whole-image detector (OpenFake, Tiny-GenImage) are non-commercial. Every photo keeps
   its licence, author and URL, because CC BY requires attribution. Rotated Open Images rows are
   skipped so the photo and its mask are never misaligned.
2. **Split by photo** (`build_dataset.split_of`), using a hash of the photo id. Why: if the clean
   and edited versions of one photo were in train and test, the test would be too easy.
3. **About half stay clean.** Why: the model must learn what an untouched photo looks like, or it
   raises false alarms, which banks care about most.
4. **Edits that save their own mask** (`edits/`). Copy-move, splice, text replace, object removal
   and AI inpainting. Why several kinds: a model trained on one tool learns that tool's style, not
   "edited". The mask is computed from the pixels that really changed, limited to the chosen region.
5. **AI output is composited back** through the mask. Why: diffusion pipelines re-encode the whole
   picture, so pixels outside the region would change slightly and the label would be wrong.
6. **One edit type held out** of training (`holdout_edits`). Why: new editing tools appear all the
   time; the test on an unseen tool shows how the model copes.
7. **Mock ID cards** (`idcards/`). Invented templates, SPECIMEN always drawn after the edit, made-up
   ID format, placeholder portraits. Why: real ID cards of real people can't be used, and the output
   must never work as a real document.
8. **Card edits re-draw the field on matching background** (`fraud.field_edit`). Why: a careful
   forger leaves no flat box, so the model has to learn the subtle traces. A cruder patch is mixed in
   too. The label is the whole box the forger touched, because the repainted background between the
   letters is part of the edit.
9. **Phone-photo look** (`idcards/phone.py`). The mask goes through the same perspective warp. Why:
   customers send phone photos of cards, not clean scans.
10. **Damage during training** (`augment/degrade.py`) on clean and edited images alike. Why: if only
    edited images were damaged, the model would learn "JPEG = edited".
11. **Hybrid model** (`model/`). DINOv2 sees what is in the picture; the SRM/Bayar noise branch sees
    pixel traces at full resolution; the decoder joins both. Why: the backbone alone gives blurry
    blocks at 1/14 resolution and misses small edits like a changed date.
12. **Losses** (`train/losses.py`). Pixel BCE (edited pixels weighted 3x, since they are rare) +
    Dice on edited images + BCE on the photo score. Padding pixels are ignored.
13. **Training** (`train/train.py`). AdamW, small learning rate for the DINOv2 blocks, warm-up and
    cosine decay, mixed precision on the GPU, best checkpoint chosen by the mean of pixel F1 and AUC.
14. **Evaluation** (`eval/`). Per-image pixel F1/IoU, image AUC/accuracy, false alarms on clean
    photos, then again after JPEG 90/70/50, resizing and chat-app compression. Every report is saved
    with the date and model settings.
15. **Small-GPU settings** (`configs/lowmem.yaml`, Dec 29). Zahan's laptop has a 4 GB Quadro
    P2000. Measured here on CPU in float32 (a rough guide only): one training step at 512 px,
    batch 8, 2 trained blocks peaked at about 4.0 GB; at 384 px, batch 2, 1 trained block about
    1.6 GB. So small GPUs get the second setting, with gradient accumulation to keep an effective
    batch of 8, and a fully frozen backbone runs without storing activations. Pascal GPUs have no
    native bfloat16, so they use float16 with loss scaling.
16. **Download fallback** (Dec 29). unsplash.com refused the automatic download on Zahan's PC
    (HTTP 403). The code does not pretend to be a browser to get round that; it prints steps to
    download the zip in a browser, and meanwhile takes the same number of extra Open Images photos
    so the run still has enough data.
17. **Open Images from its own S3 copy** (Dec 29). On Zahan's PC only 141 of about 4,400 tries
    worked in 80 minutes, because most Flickr links in the Open Images list no longer work. Photos
    now come first from Open Images' own copy at
    `https://open-images-dataset.s3.amazonaws.com/<subset>/<ImageID>.jpg`, then the Flickr
    thumbnail, then the Flickr original. The licence filter (CC BY 2.0 only) and the author/URL
    attribution still come from the same list. Downloads run 16 at a time, the progress bar counts
    saved photos rather than tries, photos already saved are reused, and a photo is written to a
    temp file first so stopping with Ctrl+C never leaves a broken one (broken ones are fetched again).
18. **NaN guard and resume** (Dec 29). Zahan's full run on the 4 GB Quadro P2000 (float16 mixed
    precision) was healthy for 2 epochs (epoch 2 validation: pixel F1 0.541, AUC 0.882), then the
    loss turned NaN in epoch 3 and validation crashed. Changes:
    * Pascal GPUs (compute capability 6.x) now train in float32: they have no fast float16 maths,
      and float16 can overflow. Volta/Turing keep float16, Ampere and newer use bfloat16.
    * A batch whose loss is not finite is skipped, and the BatchNorm statistics its forward pass
      touched are put back (a forward pass changes them even when the step is skipped).
    * Every 100 steps the weights are checked; if they went NaN/inf, the last good copy (kept in
      RAM) is reloaded and the learning rate halved.
    * The Bayar filter divides by the sum of its weights; that sum is now kept at least 0.5 away
      from zero, because a sum near zero makes the filter explode, a likely cause of the NaN.
    * Checkpoints with NaN weights are never written, so best.pt and last.pt always stay usable.
      Checkpoints now include the optimizer, scaler and learning-rate state.
    * `--resume checkpoints/last.pt` carries on from the next epoch without rebuilding the data.
      Older checkpoints (weights only) resume too, with a fresh optimizer state.
    * Validation and metrics treat a NaN prediction as "unsure" instead of crashing.
19. **Serving** (`api/`, `app/`). The API reads the upload in memory and never saves it, because
    ID photos are sensitive.

20. **Whole-image AI check added** (Dec 31, `whole_image/`, `infer/combined.py`). Step 1 kept the
    non-commercial datasets out of this project; that still holds for the region model, but the v2 weights were
    trained on them, so the two are separate and the v2 check can be switched off. The scores are not
    averaged, because they answer different questions. "Possibly" starts at 50% and "likely" at 70%: on 250
    untouched test photos those lines gave 9.6% and 4.4% false alarms. It runs on the CPU by default, about
    3 seconds a photo, so a 4 GB GPU keeps room for the region model.

## Checks run here (CPU, Dec 29, 2026)

* 24 tests pass: every edit changes pixels only inside its mask; card fraud masks cover every
  changed pixel; ID numbers never match the CNIC pattern; SPECIMEN is on every card; source parsers
  keep only CC BY 2.0 rows; model shapes; metric values; build -> train -> eval -> predict -> API -> demo.
* The real `facebook/dinov2-base` loads and trains one step at 512 px (88.3M parameters, 15.9M trained).
* The diffusers code path ran with a tiny test SDXL pipeline; no pixel changed outside the mask.
* A small fit test (24 images, tiny model) went from pixel F1 0.09 to 0.95, which only shows the
  code can learn, not how good the real model will be.
