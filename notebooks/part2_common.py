"""Shared helpers for the Part 2 scripts: paths, dev/final image sets, contact sheets, policy file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "student"))
sys.path.insert(0, str(REPO / "notebooks"))

STYLES = REPO / "materials" / "styles"
DEV_DIR = REPO / "materials" / "content" / "dev"        # development photos
FINAL_DIR = REPO / "materials" / "content" / "final"    # the 20 evaluation photos
CKPT = REPO / "student" / "checkpoints"
OUT = REPO / "outputs" / "part2"
POLICY = CKPT / "style_policy.json"
MANIFEST = json.loads((STYLES / "manifest.json").read_text(encoding="utf-8"))
ARTIST_OF = {m["file"]: m["artist"] for m in MANIFEST}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}

# Six visually different paintings for development (different artists and subjects).
DEV_STYLES = ["vangogh-self-portrait-1887.jpg", "seurat-grande-jatte.jpg", "cezanne-bay-of-marseille.jpg",
              "gauguin-mahana-no-atua.jpg", "lautrec-at-the-moulin-rouge.jpg", "signac-les-andelys.jpg"]

OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMG_EXT) if folder.exists() else []


def dev_pairs() -> list[tuple[Path, Path]]:
    """Each development photo paired with one development painting, in a fixed order."""
    photos = images_in(DEV_DIR)
    if not photos:
        raise SystemExit(f"Put 6-8 development photos (NOT the final 20) in {DEV_DIR}")
    return [(p, STYLES / DEV_STYLES[i % len(DEV_STYLES)]) for i, p in enumerate(photos)]


def open_rgb(p: Path, max_side: int = 1600) -> Image.Image:
    im = Image.open(p).convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def contact_sheet(rows: list[list[Image.Image]], row_labels: list[str], col_labels: list[str],
                  path: Path, cell: int = 260, title: str = "") -> None:
    """Grid of images with labels. rows[r][c] may be None."""
    pad, top, left = 6, 56 if title else 34, 150
    W = left + len(col_labels) * (cell + pad)
    H = top + len(rows) * (cell + pad)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    f, fb = _font(14), _font(18)
    if title:
        d.text((8, 6), title, fill="black", font=fb)
    for c, lab in enumerate(col_labels):
        d.text((left + c * (cell + pad) + 4, top - 22), lab, fill="black", font=f)
    for r, row in enumerate(rows):
        y = top + r * (cell + pad)
        d.multiline_text((6, y + 4), row_labels[r], fill="black", font=f, spacing=2)
        for c, im in enumerate(row):
            if im is None:
                continue
            s = min(cell / im.width, cell / im.height)
            t = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.LANCZOS)
            sheet.paste(t, (left + c * (cell + pad), y))
    sheet.save(path, quality=92)
    print(f"wrote {path}")


def read_policy() -> dict:
    return json.loads(POLICY.read_text()) if POLICY.exists() else {}


def write_policy(policy: dict) -> None:
    POLICY.write_text(json.dumps(policy, indent=2))
    print(f"wrote {POLICY}")
