"""The web interface: both checks, the heatmap and a plain-language verdict.

Run: python -m regiondet.app.web   then open http://127.0.0.1:7860
     --checkpoint FILE   use another region model      --no-whole-image   region check only
"""
from __future__ import annotations

import argparse


def main(argv=None):
    import uvicorn

    from ..api import server
    from ..infer.combined import WholeImageCheck
    from ..infer.predict import Predictor
    from ..utils.config import default_checkpoint

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(default_checkpoint()))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-whole-image", action="store_true")
    a = ap.parse_args(argv)
    whole = None if a.no_whole_image else WholeImageCheck()
    if whole:
        print("Loading the whole-image AI check (the first run downloads CLIP, about 1.7 GB) ...", flush=True)
        try:
            whole.load()
        except Exception as e:
            print(f"Whole-image check not available yet ({e}). The region check still works.", flush=True)
    server.set_predictor(Predictor(a.checkpoint), whole)
    print(f"Open http://{a.host}:{a.port}", flush=True)
    uvicorn.run(server.app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
