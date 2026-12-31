"""Find usable TrueType fonts on Windows, Linux or macOS.

Urdu needs a font with Arabic-script glyphs and text shaping. Pillow shapes text when it
was built with libraqm (check: python -c "from PIL import features; print(features.check('raqm'))").
If raqm is missing (common with Windows Pillow wheels) we use arabic-reshaper (MIT) to join the
letters and reverse the string for display, which is correct for pure right-to-left text.
scripts/get_fonts.py downloads Noto Sans and Noto Naskh Arabic (SIL Open Font License) into fonts/.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont, features

from .config import PROJECT_ROOT

LATIN_CANDIDATES = [
    PROJECT_ROOT / "fonts" / "NotoSans-Regular.ttf",
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
    Path("/Library/Fonts/Arial.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
]
BOLD_CANDIDATES = [
    PROJECT_ROOT / "fonts" / "NotoSans-Bold.ttf",
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/segoeuib.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
]
URDU_CANDIDATES = [
    PROJECT_ROOT / "fonts" / "NotoNaskhArabic-Regular.ttf",
    Path("C:/Windows/Fonts/arial.ttf"),  # Arial has Arabic-script glyphs
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]


def _first(cands):
    for c in cands:
        if c.exists():
            return c
    return None


@lru_cache(maxsize=256)
def get_font(size: int, kind: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = {"regular": LATIN_CANDIDATES, "bold": BOLD_CANDIDATES + LATIN_CANDIDATES,
             "urdu": URDU_CANDIDATES}[kind]
    path = _first(cands)
    if path is None:
        try:
            return ImageFont.load_default(size=size)  # Pillow >= 10.1
        except TypeError:  # pragma: no cover
            return ImageFont.load_default()
    return ImageFont.truetype(str(path), size)


# Bold and regular faces a card printer might use; only the ones installed here are used.
CARD_FONT_FILES = ["arialbd", "calibrib", "tahomabd", "verdanab", "segoeuib", "timesbd", "courbd", "consolab",
                   "georgiab", "trebucbd", "cambriab", "corbelb", "framd", "gadugib", "ebrimabd", "arial",
                   "calibri", "tahoma", "verdana", "segoeui", "lucon"]


@lru_cache(maxsize=1)
def card_fonts() -> tuple[str, ...]:
    """Paths of the fonts available for card text (at least one; more give more varied cards)."""
    found = [p for n in CARD_FONT_FILES if (p := Path("C:/Windows/Fonts") / f"{n}.ttf").exists()]
    found += [c for c in BOLD_CANDIDATES + LATIN_CANDIDATES if c.exists() and c not in found]
    return tuple(str(p) for p in found)


@lru_cache(maxsize=1024)
def font_from(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def has_raqm() -> bool:
    return bool(features.check("raqm"))


def urdu_supported() -> bool:
    """True when we can draw connected Urdu text with some font."""
    if _first(URDU_CANDIDATES) is None:
        return False
    if has_raqm():
        return True
    try:
        import arabic_reshaper  # noqa: F401
        return True
    except ImportError:
        return False


def prepare_rtl(text: str) -> tuple[str, dict]:
    """Return (text, draw kwargs) ready for ImageDraw.text for right-to-left Urdu."""
    if has_raqm():
        return text, {"direction": "rtl", "language": "ur"}
    import arabic_reshaper

    return arabic_reshaper.reshape(text)[::-1], {}
