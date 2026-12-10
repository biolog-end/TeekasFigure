"""Cut the smaller built-in Happy Wheels letter sets out of the full one.

Usage: python scripts/happy_wheels_subsets.py <builtin_shapes_dir>

Reads <dir>/happy_wheels_letters (made by happy_wheels_letters.py) and writes
<dir>/happy_wheels_letters_small, <dir>/happy_wheels_letters_210 and
<dir>/happy_wheels_letters_duo with the
same brush files and metrics, so every set maps brush scale to font size alike.
"""
import json
import os
import random
import shutil
import sys

FULL = "happy_wheels_letters"
# Bold shapes that read well at any size: dot, two dashes, rhombus, plus, square, O, I, M.
SMALL = ["f3_8226", "f3_8211", "f5_8212", "f3_9674", "f3_043", "f3_729", "f3_079", "f3_073", "f5_077"]
# The two shapes the search picks most on black-and-white video: Clarendon Bold M and em dash.
DUO = ["f5_077", "f5_8212"]
MEDIUM_SIZE = 210
# Printable ASCII in Helvetica Bold.
MEDIUM_BASE = [f"f3_{c:03d}" for c in range(33, 127)]
SEED = 210


def write_set(root, name, glyphs, sources):
    out = os.path.join(root, name)
    if os.path.isdir(out):
        shutil.rmtree(out)
    for sub in ("raw_shapes", "input_shapes"):
        os.makedirs(os.path.join(out, sub))
    for source in sources:
        shutil.copy2(os.path.join(root, FULL, "raw_shapes", source), os.path.join(out, "raw_shapes", source))
        prepared = source + ".png"
        shutil.copy2(os.path.join(root, FULL, "input_shapes", prepared), os.path.join(out, "input_shapes", prepared))
    mapping = dict(glyphs)
    picked = set(sources)
    mapping["glyphs"] = [g for g in glyphs["glyphs"] if g["source_name"] in picked]
    with open(os.path.join(out, "happy_wheels.json"), "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=1)
    print(name, len(mapping["glyphs"]))


def main():
    root = sys.argv[1]
    with open(os.path.join(root, FULL, "happy_wheels.json"), encoding="utf-8") as f:
        glyphs = json.load(f)
    available = [g["source_name"] for g in glyphs["glyphs"]]
    small = [s + ".png" for s in SMALL]
    medium = list(dict.fromkeys(small + [s + ".png" for s in MEDIUM_BASE]))
    missing = [s for s in medium if s not in available]
    if missing:
        sys.exit(f"missing in {FULL}: {missing}")
    rest = [s for s in available if s not in medium]
    medium += random.Random(SEED).sample(rest, MEDIUM_SIZE - len(medium))
    write_set(root, "happy_wheels_letters_small", glyphs, small)
    write_set(root, "happy_wheels_letters_210", glyphs, medium)
    write_set(root, "happy_wheels_letters_duo", glyphs, [s + ".png" for s in DUO])


if __name__ == "__main__":
    main()
