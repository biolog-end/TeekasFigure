"""Render the built-in "Happy Wheels letters" brush set from the game's text box fonts.

Usage: python scripts/happy_wheels_letters.py <fonts_dir> <out_dir>

<fonts_dir> holds the five OTF files the browser game loads from
totaljerkface.com/happy-wheels-js/assets-8qgo2bduymx7vvb85/fonts/.
<out_dir> receives raw_shapes/, input_shapes/ and happy_wheels.json.

Brushes are printable ASCII plus every other glyph a font has, unless it would
grow the brush square, the game would clip it, or it looks like an earlier one.
Every brush is a square of the same size in em units, so one brush scale maps to
one font size. `center_em` places the square's center relative to the text box
origin (its top-left corner) in units of the font size.
"""
import json
import os
import sys
import unicodedata

from PIL import Image, ImageDraw, ImageFont

# Text box font number -> file, as the game's font table lists them.
FONTS = {
    1: "HelveticaNeueLTStd-Roman.otf",
    2: "HelveticaNeueLTStd-Md.otf",
    3: "HelveticaNeueLTStd-Bd.otf",
    4: "ClarendonLTStd.otf",
    5: "ClarendonLTStd-Bold.otf",
}
ASCII = [chr(c) for c in range(33, 127)]
EXTRA_RANGES = [range(0xA1, 0x3000), range(0xFB00, 0xFB07)]
# The game measures its line ascent from the ink of this string.
ASCENT_PROBE = "|ÉqÅ"
EM = 400
RAW = 512
INPUT = 128
MARGIN = 1.04
# Ink may leave the line box measured from ASCENT_PROBE, or the advance, by this
# much before the game's text canvas visibly clips it.
CLIP_TOLERANCE = 0.03


def ink(font, text):
    """Ink box of `text` drawn with its left baseline at the origin."""
    return font.getbbox(text, anchor="ls")


def extent(font, text):
    x0, y0, x1, y1 = ink(font, text)
    return max(x1 - x0, y1 - y0)


def extra_chars(font, limit):
    """Non-ASCII glyphs the font draws itself that fit `limit` and the game's text box."""
    missing = font.getmask("￿")
    missing = (missing.size, bytes(missing))
    _, top, _, bottom = ink(font, ASCENT_PROBE)
    seen = {(m.size, bytes(m)) for m in map(font.getmask, ASCII)}
    chars = []
    for code in (c for r in EXTRA_RANGES for c in r):
        c = chr(code)
        if unicodedata.category(c)[0] not in "LNPS":
            continue
        mask = font.getmask(c)
        key = (mask.size, bytes(mask))
        if not mask.getbbox() or key == missing or key in seen:
            continue
        x0, y0, x1, y1 = ink(font, c)
        tolerance = CLIP_TOLERANCE * EM
        clipped = y0 < top - tolerance or y1 > bottom + tolerance             or x0 < -tolerance or x1 > font.getlength(c) + tolerance
        if clipped or extent(font, c) > limit:
            continue
        seen.add(key)
        chars.append(c)
    return chars


def main(fonts_dir, out_dir):
    fonts = {n: ImageFont.truetype(os.path.join(fonts_dir, f), EM) for n, f in FONTS.items()}
    largest = max(extent(f, c) for f in fonts.values() for c in ASCII)
    chars = {n: ASCII + extra_chars(f, largest) for n, f in fonts.items()}
    side = MARGIN * largest / EM
    raw_dir = os.path.join(out_dir, "raw_shapes")
    input_dir = os.path.join(out_dir, "input_shapes")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(input_dir, exist_ok=True)
    glyphs = []
    size = round(RAW / side)
    for n, font in fonts.items():
        ascent = -ink(font, ASCENT_PROBE)[1] / EM
        big = ImageFont.truetype(os.path.join(fonts_dir, FONTS[n]), size)
        for c in chars[n]:
            x0, y0, x1, y1 = ink(big, c)
            # Ink center relative to the pen on the baseline, in em.
            cx, cy = (x0 + x1) / 2 / size, (y0 + y1) / 2 / size
            image = Image.new("RGBA", (RAW, RAW), (255, 255, 255, 0))
            pen = (round(RAW / 2 - cx * size), round(RAW / 2 - cy * size))
            ImageDraw.Draw(image).text(pen, c, font=big, fill=(255, 255, 255, 255), anchor="ls")
            # Square center relative to the rounded pen position, in em.
            cx, cy = (RAW / 2 - pen[0]) / size, (RAW / 2 - pen[1]) / size
            name = f"f{n}_{ord(c):03d}.png"
            image.save(os.path.join(raw_dir, name))
            image.resize((INPUT, INPUT), Image.BILINEAR).save(os.path.join(input_dir, name + ".png"))
            glyphs.append({"source_name": name, "font": n, "text": c,
                           "center_em": [round(cx, 5), round(cy + ascent, 5)]})
    mapping = {"schema_version": 1, "kind": "text", "side_em": round(RAW / size, 5), "glyphs": glyphs}
    with open(os.path.join(out_dir, "happy_wheels.json"), "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=1)
    print(f"{len(glyphs)} glyphs, side {RAW / size:.4f} em -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
