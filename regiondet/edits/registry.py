"""Choose edits by weight from the config."""
from __future__ import annotations

import random

from .ai_inpaint import AIInpaint
from .classic import CopyMove, ObjectRemoval, Splice, TextReplace

CLASSIC = {"copy_move": CopyMove, "splice": Splice, "text_replace": TextReplace,
           "object_removal": ObjectRemoval}


class EditPicker:
    def __init__(self, weights: dict[str, float], ai_cfg: dict):
        self.edits = {}
        for name, wgt in weights.items():
            if wgt <= 0:
                continue
            if name == "ai_inpaint":
                if ai_cfg.get("backend", "none") in (None, "none"):
                    continue
                self.edits[name] = (AIInpaint(ai_cfg), wgt)
            else:
                self.edits[name] = (CLASSIC[name](), wgt)
        if not self.edits:
            raise ValueError("no edits enabled")

    def pick(self, rng: random.Random, exclude: set[str] = frozenset()):
        names = [n for n in self.edits if n not in exclude]
        weights = [self.edits[n][1] for n in names]
        return self.edits[rng.choices(names, weights)[0]][0]
