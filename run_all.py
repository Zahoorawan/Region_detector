"""One command for the whole pipeline.

  python run_all.py --mode smoke     tiny offline run on CPU (checks the code; numbers mean nothing)
  python run_all.py --mode quick     small real run on your GPU (configs/quick.yaml)
  python run_all.py --mode full      the full run (configs/default.yaml)

Options:
  --steps check,fonts,photos,cards,train,eval,app   run only some steps (default: all but app)
  --no-ai          use OpenCV inpainting instead of SDXL (no diffusers download, much faster)
  --lowmem         small-GPU settings (configs/lowmem.yaml); turned on by itself for GPUs under 6 GB
  --no-lowmem      never turn the small-GPU settings on by itself
  --resume PATH    continue training from a checkpoint, e.g.
                   python run_all.py --mode full --steps train,eval --resume checkpoints/last.pt
  --set key=value  any config override, e.g. --set train.batch_size=4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CONFIGS = {"smoke": "configs/smoke.yaml", "quick": "configs/quick.yaml", "full": "configs/default.yaml"}
ALL_STEPS = ["check", "fonts", "photos", "cards", "train", "eval"]


def banner(i, n, text):
    print("\n" + "=" * 70 + f"\n  Step {i}/{n}: {text}\n" + "=" * 70, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=list(CONFIGS), default="quick")
    ap.add_argument("--steps", default=",".join(ALL_STEPS))
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--lowmem", action="store_true")
    ap.add_argument("--no-lowmem", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()

    from regiondet.utils.config import _merge, gpu_memory_gb, load_config, resolve, set_by_dots

    cfg = load_config(ROOT / CONFIGS[a.mode])
    gb = gpu_memory_gb()
    if a.mode != "smoke" and (a.lowmem or (gb is not None and gb < 6 and not a.no_lowmem)):
        import yaml
        with open(ROOT / "configs" / "lowmem.yaml", encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f))
        print(f"Small-GPU settings on (configs/lowmem.yaml){f': GPU has {gb:.1f} GB' if gb else ''}. "
              "Use --no-lowmem to turn them off.")
    if a.no_ai and cfg["ai_inpaint"]["backend"] not in ("none", "opencv"):
        cfg["ai_inpaint"]["backend"] = "opencv"
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_by_dots(cfg, k, v)
    if a.resume:
        cfg["train"]["resume"] = a.resume
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    t_start = time.time()
    for i, step in enumerate(steps, 1):
        t0 = time.time()
        if step == "check":
            banner(i, len(steps), "check Python, PyTorch and the GPU")
            import torch
            print("python", sys.version.split()[0], "| torch", torch.__version__)
            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB")
            else:
                print("No CUDA GPU found - training will run on the CPU (very slow except in smoke mode).")
                if a.mode != "smoke":
                    print("If you have an NVIDIA GPU, install the CUDA build of PyTorch (see README).")
            from regiondet.utils.fonts import has_raqm, urdu_supported
            print("Urdu text:", "ok" if urdu_supported() else "missing (run step fonts)", "| raqm:", has_raqm())
            print("AI inpainting backend:", cfg["ai_inpaint"]["backend"],
                  "| commercial use cleared:", cfg["ai_inpaint"].get("commercial_use_cleared", False))
        elif step == "fonts":
            banner(i, len(steps), "download open fonts (Noto Sans, Noto Naskh Arabic)")
            subprocess.run([sys.executable, str(ROOT / "scripts" / "get_fonts.py")], check=False)
        elif step == "photos":
            banner(i, len(steps), "collect licensed photos and make edited copies with masks")
            from regiondet.data.build_dataset import build
            build(cfg)
        elif step == "cards":
            banner(i, len(steps), "make mock SPECIMEN ID cards with fraud-style edits")
            from regiondet.idcards.build_cards import build
            build(cfg)
        elif step == "train":
            banner(i, len(steps), "train the hybrid model")
            from regiondet.train.train import run
            run(cfg)
        elif step == "eval":
            banner(i, len(steps), "test on the held-out split, with JPEG/resize damage")
            from regiondet.eval.evaluate import evaluate
            evaluate(cfg, resolve(cfg["paths"]["checkpoints"]) / "best.pt", "test")
            print("Report:", resolve(cfg["paths"]["results"]) / "eval_test.md")
        elif step == "app":
            banner(i, len(steps), "start the demo at http://127.0.0.1:7860")
            from regiondet.app.web import main as app_main
            from regiondet.utils.config import default_checkpoint
            app_main(["--checkpoint", str(default_checkpoint(cfg["paths"]["checkpoints"]))])
        else:
            raise SystemExit(f"unknown step {step}; choose from {ALL_STEPS + ['app']}")
        print(f"[{step}] done in {time.time() - t0:.0f}s", flush=True)
    print(f"\nAll steps finished in {(time.time() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
