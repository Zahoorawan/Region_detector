"""Download open fonts (SIL Open Font License) into fonts/ for card text:
Noto Sans (Latin) and Noto Naskh Arabic (Urdu script). Optional: on Windows, Arial is used
if these are missing.   python scripts/get_fonts.py"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/google/fonts/raw/main/ofl/"
FILES = {
    "NotoSans-Regular.ttf": "notosans/NotoSans%5Bwdth,wght%5D.ttf",
    "NotoNaskhArabic-Regular.ttf": "notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf",
    "OFL-NotoSans.txt": "notosans/OFL.txt",
    "OFL-NotoNaskhArabic.txt": "notonaskharabic/OFL.txt",
}

out = Path(__file__).resolve().parents[1] / "fonts"
out.mkdir(exist_ok=True)
for name, path in FILES.items():
    dest = out / name
    if dest.exists():
        print("have", dest.name); continue
    try:
        urllib.request.urlretrieve(BASE + path, dest)
        print("downloaded", dest.name)
    except Exception as e:
        print("could not download", name, "-", e, file=sys.stderr)
