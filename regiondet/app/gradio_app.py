"""Gradio demo: upload a photo, see the edited score and the heatmap.

Run: python -m regiondet.app.gradio_app   (add --checkpoint FILE to use another model)
"""
from __future__ import annotations

import argparse


def build_demo(predictor):
    import os
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr
    from ..infer.predict import overlay

    def run(img, kind="Photo"):
        if img is None:
            return None, "Upload a photo."
        r = predictor(img, "idcard" if kind == "ID card" else "photo")
        verdict = "EDITED" if r["edited"] else "No edit found"
        text = (f"{verdict}\nEdited probability: {r['edited_probability']:.1%}\n"
                f"Flagged area: {r['edited_area_fraction']:.1%} of the photo")
        return overlay(img, r["heatmap"]), text

    with gr.Blocks(title="AI-edited region detector") as demo:
        gr.Markdown("# AI-edited region detector\nShows which part of a photo was edited. "
                    "Red/yellow = likely edited. Research demo - results can be wrong.")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Photo")
            out = gr.Image(type="numpy", label="Heatmap")
        kind = gr.Radio(["Photo", "ID card"], value="Photo", label="What is it?")
        txt = gr.Textbox(label="Result", lines=3)
        gr.Button("Check").click(run, [inp, kind], [out, txt])
    return demo


def main(argv=None):
    from ..infer.predict import Predictor
    from ..utils.config import default_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(default_checkpoint()))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args(argv)
    build_demo(Predictor(a.checkpoint)).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
