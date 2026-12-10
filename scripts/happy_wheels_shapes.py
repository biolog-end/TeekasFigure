"""Draw the built-in Happy Wheels shapes set: the game's own rectangle, circle,
rings and triangle as white brushes that fill their square.

Usage: python scripts/happy_wheels_shapes.py <out_dir>

<out_dir> receives raw_shapes/, input_shapes/ and happy_wheels.json. The brush
square is the shape's bounding box, so a brush of side s becomes a game shape
of width and height s.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

RAW = 512
INPUT = 128
SUPERSAMPLE = 4
# Hole of a ring in percent of its radius.
CUTOUTS = range(10, 100, 10)


def coverage(inside):
    """Anti-aliased alpha of a shape given by inside(x, y) over [0, 1]²."""
    n = RAW * SUPERSAMPLE
    c = (np.arange(n) + 0.5) / n
    x, y = np.meshgrid(c, c)
    mask = inside(x, y).astype(np.float32)
    return mask.reshape(RAW, SUPERSAMPLE, RAW, SUPERSAMPLE).mean(axis=(1, 3))


def disk(cutout):
    def inside(x, y):
        r = np.hypot(x - 0.5, y - 0.5)
        return (r <= 0.5) & (r >= 0.5 * cutout / 100)
    return inside


def triangle(x, y):
    # Apex at the top center, base along the bottom edge.
    return np.abs(x - 0.5) <= 0.5 * y


def rect(x, y):
    return np.ones_like(x, dtype=bool)


def save(out_dir, name, inside):
    alpha = (coverage(inside) * 255).round().astype(np.uint8)
    rgba = np.dstack([np.full_like(alpha, 255)] * 3 + [alpha])
    image = Image.fromarray(rgba, "RGBA")
    image.save(os.path.join(out_dir, "raw_shapes", name))
    image.resize((INPUT, INPUT), Image.BOX).save(os.path.join(out_dir, "input_shapes", name + ".png"))


def main():
    out_dir = sys.argv[1]
    for sub in ("raw_shapes", "input_shapes"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    shapes = [("rect.png", "rect", 0, rect), ("circle.png", "circle", 0, disk(0))]
    shapes += [(f"ring_{c}.png", "circle", c, disk(c)) for c in CUTOUTS]
    shapes.append(("triangle.png", "triangle", 0, triangle))
    mapping = {"schema_version": 1, "kind": "shapes", "shapes": []}
    for name, kind, cutout, inside in shapes:
        save(out_dir, name, inside)
        entry = {"source_name": name, "shape": kind}
        if cutout:
            entry["cutout"] = cutout
        mapping["shapes"].append(entry)
    with open(os.path.join(out_dir, "happy_wheels.json"), "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=1)
    print(f"{len(shapes)} shapes -> {out_dir}")


if __name__ == "__main__":
    main()
