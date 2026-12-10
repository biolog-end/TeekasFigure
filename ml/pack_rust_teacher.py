"""Stage 2 teacher shards from the app's own search (`teacher_collect` in `src/teacher.rs`).

  list   image paths of a dataset split, one per line, for TEACHER_LIST
  plan   teacher jobs for several brush sets: one folder per chunk of images, with
         `images.txt`, `job.json` and, for a random subset of a set, its brushes;
         `exclude` drops brush groups (`group_key`) from a set
  check  re-score the Rust labels with the Python compositor
  pack   `{split}_shard_NNNN.pt` files in the format of `collect_teacher_data.py`

A teacher output with `job.json` names its brush folder and color mode; one without
is the `--mob-dir` set in original colors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mobpainter.brushes import SUPPORTED_IMAGE_EXTENSIONS, group_key, load_brush_set
from mobpainter.compositor import eval_delta_error


def read_rgb(path: Path) -> torch.Tensor:
    """`[3, H, W]` uint8."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def records(teacher_out: Path, metric: str) -> List[Dict]:
    out = []
    for path in sorted((teacher_out / metric).glob("*/labels.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["dir"] = path.parent
        out.append(rec)
    return out


JOB_FLAGS = ("tinted", "stretch", "opacity")


def job_of(teacher_out: Path, mob_dir: Path) -> Dict:
    """`{"brush_set", "brush_dir", "metrics", "tinted", "stretch", "opacity"}` of a teacher output."""
    path = teacher_out / "job.json"
    job = {"brush_set": "mobs", "brush_dir": str(mob_dir), "metrics": "bt709,oklab"}
    if path.is_file():
        job = json.loads(path.read_text(encoding="utf-8"))
    return {**{flag: False for flag in JOB_FLAGS}, **job}


def check_brushes(teacher_out: Path, job: Dict):
    brush_set = load_brush_set(job["brush_dir"], preserve_color=not job["tinted"])
    rust = json.loads((teacher_out / "brushes.json").read_text(encoding="utf-8"))
    python = [m.stem for m in brush_set.meta]
    if rust != python:
        diff = next(i for i, (a, b) in enumerate(zip(rust + [None], python + [None])) if a != b)
        raise SystemExit(f"brush order differs at {diff}: rust {rust[diff:diff + 1]} python {python[diff:diff + 1]}")
    return brush_set


def cmd_list(args: argparse.Namespace) -> None:
    manifest = json.loads((args.dataset / "split.json").read_text(encoding="utf-8"))
    recs = manifest.get(args.split, [])
    if args.max > 0:
        recs = recs[: args.max]
    lines = [str((args.dataset / r["path"]).resolve()) for r in recs]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} {args.split} images -> {args.out}")


def split_images(dataset: Path, split: str) -> List[str]:
    manifest = json.loads((dataset / "split.json").read_text(encoding="utf-8"))
    return [str((dataset / r["path"]).resolve()) for r in manifest.get(split, [])]


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copyfile(src, dst)


def cmd_plan(args: argparse.Namespace) -> None:
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    chunk_images = int(spec.get("chunk_images", 50))
    images = split_images(args.dataset, args.split)
    root = args.out / args.split
    root.mkdir(parents=True, exist_ok=True)
    total = 0
    for entry in spec["sets"]:
        tinted = bool(entry["tinted"])
        tag = f"{entry['name']}_{'tinted' if tinted else 'original'}"
        count = entry.get(args.split, "all")
        rng = random.Random(f"{tag}/{args.split}")
        chosen = list(images) if count == "all" else rng.sample(images, min(int(count), len(images)))
        source = Path(entry["source"])
        source_raw = source / "raw_shapes" if (source / "raw_shapes").is_dir() else source
        excluded = set(entry.get("exclude", []))
        if excluded and not tinted:
            raise SystemExit(f"{tag}: exclude needs tinted brushes, two-tone layers are not linked")
        pool = sorted(
            p
            for p in source_raw.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS and group_key(p.stem) not in excluded
        )
        shared = args.out / "brushes" / tag
        if excluded and "subset" not in entry and not (shared / "raw_shapes").is_dir():
            (shared / "raw_shapes").mkdir(parents=True)
            for p in pool:
                link_or_copy(p, shared / "raw_shapes" / p.name)
        for c, start in enumerate(range(0, len(chosen), chunk_images)):
            chunk = root / f"{tag}_{c:03d}"
            chunk.mkdir(exist_ok=True)
            (chunk / "images.txt").write_text("\n".join(chosen[start : start + chunk_images]) + "\n", encoding="utf-8")
            brush_dir = shared if excluded else source
            if "subset" in entry:
                lo, hi = entry["subset"]
                brush_dir = chunk / "shapes"
                raw = brush_dir / "raw_shapes"
                if not raw.is_dir():
                    raw.mkdir(parents=True)
                    pick = random.Random(f"{tag}/{args.split}/{c}")
                    for p in pick.sample(pool, min(pick.randint(lo, hi), len(pool))):
                        link_or_copy(p, raw / p.name)
            job = {
                "brush_set": entry["name"],
                "brush_dir": str(brush_dir),
                "metrics": ",".join(entry.get("metrics", ["bt709", "oklab"])),
                **{flag: bool(entry.get(flag, False)) for flag in JOB_FLAGS},
            }
            (chunk / "job.json").write_text(json.dumps(job), encoding="utf-8")
            total += 1
        print(f"{args.split} {tag}: {len(chosen)} images in {math.ceil(len(chosen) / chunk_images)} chunks")
    print(f"{total} chunks -> {root}")


def cmd_check(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for teacher_out in args.teacher_out:
        check_one(args, teacher_out, device)


def check_one(args: argparse.Namespace, teacher_out: Path, device: torch.device) -> None:
    job = job_of(teacher_out, args.mob_dir)
    brush_set = check_brushes(teacher_out, job).to(device)
    rng = random.Random(0)
    for metric in (m for m in args.metrics.split(",") if m in job["metrics"].split(",")):
        snaps = [(rec, s) for rec in records(teacher_out, metric) for s in rec["snapshots"]]
        rng.shuffle(snaps)
        rows = []
        for rec, snap in snaps[: args.n]:
            target = read_rgb(rec["dir"] / "target.png").float().div(255).unsqueeze(0).to(device)
            canvas = read_rgb(rec["dir"] / snap["canvas"]).float().div(255).unsqueeze(0).to(device)
            for lab in snap["labels"]:
                p = lab["pattern"]
                pattern = torch.tensor([[(p >> 16 & 255) / 255, (p >> 8 & 255) / 255, (p & 255) / 255]], device=device)
                one = lambda v: torch.tensor([float(v)], device=device)
                python = -eval_delta_error(
                    canvas,
                    target,
                    brush_set.textures[lab["shape_index"]].unsqueeze(0),
                    one(lab["x"]),
                    one(lab["y"]),
                    one(lab["scale"]),
                    one(lab["rotation"]),
                    scale_y=one(lab.get("scale_y", lab["scale"])),
                    alpha=one(lab.get("alpha", 1.0)),
                    use_original_color=one(lab["mode"]),
                    color_rgb=torch.tensor([lab["body"]], device=device),
                    pattern_rgb=pattern,
                    luma_weight=args.luma_weight,
                    use_oklab=metric == "oklab",
                    sampling=args.sampling,
                ).item()
                rows.append((lab["gain"], python, lab["mode"] > 1.5))
        if not rows:
            print(f"{teacher_out.name} {metric}: no labels")
            continue
        rel = sorted(abs(p - g) / max(abs(g), 1.0) for g, p, _ in rows)
        fish = [abs(p - g) / max(abs(g), 1.0) for g, p, f in rows if f]
        print(
            f"{teacher_out.name} {metric}: {len(rows)} labels | relative gap median {rel[len(rel) // 2]:.4f} "
            f"p95 {rel[int(len(rel) * 0.95)]:.4f} max {rel[-1]:.4f} | "
            f"python worsens {sum(p <= 0 for _, p, _ in rows)} | fish {len(fish)}"
            + (f" max gap {max(fish):.4f}" if fish else "")
        )


def cmd_pack(args: argparse.Namespace) -> None:
    meta_by_path: Dict[str, Dict] = {}
    if args.dataset is not None:
        manifest = json.loads((args.dataset / "split.json").read_text(encoding="utf-8"))
        for r in manifest.get(args.split, []):
            meta_by_path[str((args.dataset / r["path"]).resolve())] = r
    for teacher_out in args.teacher_out:
        pack_one(args, teacher_out, meta_by_path)


def pack_one(args: argparse.Namespace, teacher_out: Path, meta_by_path: Dict[str, Dict]) -> None:
    """Shards of a job output go to `--out/<set>_<mode>/`, named after the job."""
    job = job_of(teacher_out, args.mob_dir)
    has_job = (teacher_out / "job.json").is_file()
    check_brushes(teacher_out, job)
    num_brushes = len(json.loads((teacher_out / "brushes.json").read_text(encoding="utf-8")))
    out = args.out / f"{job['brush_set']}_{'tinted' if job['tinted'] else 'original'}" if has_job else args.out
    prefix = f"{teacher_out.name}_" if has_job else ""
    recs = records(teacher_out, args.metric)
    if not recs:
        return
    out.mkdir(parents=True, exist_ok=True)
    for flag in JOB_FLAGS:
        wrong = [r["index"] for r in recs if r.get(flag, False) != job[flag]]
        if wrong:
            raise SystemExit(f"{teacher_out}: images {wrong[:5]} were painted with {flag} != {job[flag]}")
    m = args.top_m
    n_shards = math.ceil(len(recs) / args.shard_images)
    for shard_idx in range(n_shards):
        chunk = recs[shard_idx * args.shard_images : (shard_idx + 1) * args.shard_images]
        targets_u8, image_meta, samples = [], [], []
        for rec in chunk:
            t_idx = len(targets_u8)
            targets_u8.append(read_rgb(rec["dir"] / "target.png"))
            src = meta_by_path.get(str(Path(rec["source"]).resolve()), {})
            image_meta.append(
                {
                    "path": src.get("path", rec["source"]),
                    "domain": src.get("domain", "unknown"),
                    "source_group": src.get("source_group", rec["source"]),
                    "height": rec["height"],
                    "width": rec["width"],
                }
            )
            for snap in rec["snapshots"]:
                labs = snap["labels"][:m]
                pad = m - len(labs)
                col = lambda key, fill: [float(l[key]) for l in labs] + [fill] * pad
                rot = [math.atan2(math.sin(r), math.cos(r)) for r in col("rotation", 0.0)]
                samples.append(
                    {
                        "target_idx": t_idx,
                        "step": int(snap["step"]),
                        # A third of the raw size; the dataset decodes it on access.
                        "canvas_png": torch.frombuffer(
                            bytearray((rec["dir"] / snap["canvas"]).read_bytes()), dtype=torch.uint8
                        ),
                        "x": torch.tensor(col("x", 0.0), dtype=torch.float32),
                        "y": torch.tensor(col("y", 0.0), dtype=torch.float32),
                        "scale": torch.tensor(col("scale", 1.0), dtype=torch.float32),
                        "scale_y": torch.tensor(
                            [float(l.get("scale_y", l["scale"])) for l in labs] + [1.0] * pad,
                            dtype=torch.float32,
                        ),
                        "rotation": torch.tensor(rot, dtype=torch.float32),
                        "shape_index": torch.tensor([int(l["shape_index"]) for l in labs] + [0] * pad, dtype=torch.long),
                        "gain": torch.tensor(col("gain", 0.0), dtype=torch.float32),
                        "valid": torch.tensor([True] * len(labs) + [False] * pad, dtype=torch.bool),
                    }
                )
        payload = {
            "split": args.split,
            "shard_idx": shard_idx,
            "steps_per_image": max(int(r["placed"]) for r in chunk),
            "luma_weight": args.luma_weight,
            "use_oklab": args.metric == "oklab",
            "num_brushes": num_brushes,
            "brush_set": job["brush_set"],
            "brush_dir": job["brush_dir"],
            "tinted": job["tinted"],
            "stretch": job["stretch"],
            "teacher": "rust",
            "targets_u8": targets_u8,
            "image_meta": image_meta,
            "samples": samples,
        }
        path = out / f"{args.split}_shard_{prefix}{shard_idx:04d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        print(f"{path.name}: {len(targets_u8)} images, {len(samples)} snapshots")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list")
    pl.add_argument("--dataset", type=Path, required=True)
    pl.add_argument("--split", default="train")
    pl.add_argument("--max", type=int, default=0)
    pl.add_argument("--out", type=Path, required=True)

    pj = sub.add_parser("plan")
    pj.add_argument("--spec", type=Path, required=True, help="JSON: chunk_images and the brush sets")
    pj.add_argument("--dataset", type=Path, required=True)
    pj.add_argument("--split", default="train")
    pj.add_argument("--out", type=Path, required=True)

    pc = sub.add_parser("check")
    pc.add_argument("--teacher-out", type=Path, nargs="+", required=True)
    pc.add_argument("--mob-dir", type=Path, required=True)
    pc.add_argument("--metrics", default="bt709,oklab")
    pc.add_argument("--n", type=int, default=40, help="snapshots per metric")
    pc.add_argument("--sampling", default="nearest")
    pc.add_argument("--luma-weight", type=float, default=1.0)

    pp = sub.add_parser("pack")
    pp.add_argument("--teacher-out", type=Path, nargs="+", required=True)
    pp.add_argument("--mob-dir", type=Path, required=True)
    pp.add_argument("--metric", required=True, choices=("bt709", "oklab"))
    pp.add_argument("--split", default="train")
    pp.add_argument("--dataset", type=Path)
    pp.add_argument("--out", type=Path, required=True)
    pp.add_argument("--top-m", type=int, default=10)
    pp.add_argument("--shard-images", type=int, default=32)
    pp.add_argument("--luma-weight", type=float, default=1.0)

    args = p.parse_args()
    {"list": cmd_list, "plan": cmd_plan, "check": cmd_check, "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    main()
