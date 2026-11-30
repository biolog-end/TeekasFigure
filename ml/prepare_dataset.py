"""Download and prepare a multi-domain image dataset (photos + anime + cartoons) for Stages 2 & 3.

Guarantees a strict source-level train/val split (`split.json`) so frames from the same
video or crops from the same source image never leak between train and val.

Usage:
    # Fast balanced dataset on Vast.ai or locally (COCO val2017 photos + HuggingFace anime/cartoons):
    py -3.10 ml/prepare_dataset.py --out ml/data/dataset --photos 600 --anime 600 --cartoons 300

    # Add custom local folders of anime/photos/videos (ffmpeg extracts keyframes grouped by video):
    py -3.10 ml/prepare_dataset.py --out ml/data/dataset --photos 0 --anime 0 --cartoons 0 --local-dir anime=D:/my_anime_folder

    # Offline procedural fallback (for unit/smoke tests without internet):
    py -3.10 ml/prepare_dataset.py --out ml/data/smoke_dataset --synthetic-fallback 12
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


# images.cocodataset.org serves a certificate for another host; the bucket path is HTTPS-clean.
COCO_VAL2017_URL = "https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip"
DAVIS_2017_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def _save_resized_rgb(img: Image.Image, out_path: Path, max_side: int) -> Tuple[int, int]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(out_path, format="JPEG", quality=92)
    return rgb.size


def collect_coco_photos(out_dir: Path, count: int, max_side: int, seed: int) -> List[Dict]:
    if count <= 0:
        return []
    cache_zip = out_dir / "_cache" / "coco_val2017.zip"
    cache_zip.parent.mkdir(parents=True, exist_ok=True)
    if not cache_zip.is_file():
        print(f"Downloading COCO val2017 (~778 MB) from {COCO_VAL2017_URL} ...")
        urllib.request.urlretrieve(COCO_VAL2017_URL, cache_zip)

    records: List[Dict] = []
    rng = random.Random(seed)
    with zipfile.ZipFile(cache_zip, "r") as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".jpg")]
        rng.shuffle(members)
        for member in members:
            if len(records) >= count:
                break
            try:
                with zf.open(member) as f:
                    im = Image.open(io.BytesIO(f.read()))
                    if min(im.size) < 160:
                        continue
                    stem = Path(member).stem
                    rel = Path("images") / "photos" / f"coco_{stem}.jpg"
                    w, h = _save_resized_rgb(im, out_dir / rel, max_side)
                    records.append(
                        {
                            "path": str(rel).replace("\\", "/"),
                            "domain": "photos",
                            "source_group": f"coco_{stem}",
                            "width": w,
                            "height": h,
                        }
                    )
            except Exception:
                continue
    print(f"Collected {len(records)} COCO photos.")
    return records


def collect_davis_video_frames(out_dir: Path, count: int, max_side: int, seed: int) -> List[Dict]:
    """Download DAVIS 2017 (90 real-world videos) and sample evenly spaced frames per video."""
    if count <= 0:
        return []
    cache_zip = out_dir / "_cache" / "davis2017_480p.zip"
    cache_zip.parent.mkdir(parents=True, exist_ok=True)
    if not cache_zip.is_file():
        print(f"Downloading DAVIS 2017 real-video dataset (~794 MB) from {DAVIS_2017_URL} ...")
        urllib.request.urlretrieve(DAVIS_2017_URL, cache_zip)

    records: List[Dict] = []
    with zipfile.ZipFile(cache_zip, "r") as zf:
        by_video: Dict[str, List[str]] = {}
        for m in zf.namelist():
            if "/JPEGImages/480p/" in m and m.lower().endswith(".jpg"):
                parts = m.split("/")
                if len(parts) >= 4:
                    vid = parts[-2]
                    by_video.setdefault(vid, []).append(m)

        videos = sorted(by_video.keys())
        if not videos:
            print("[WARN] No DAVIS frames found in archive.")
            return []
        rng = random.Random(seed)
        rng.shuffle(videos)
        per_video = max(1, (count + len(videos) - 1) // len(videos))

        for vid in videos:
            if len(records) >= count:
                break
            frames = sorted(by_video[vid])
            if len(frames) <= per_video:
                chosen = frames
            else:
                idxs = np.linspace(0, len(frames) - 1, per_video, dtype=int)
                chosen = [frames[int(i)] for i in sorted(set(idxs.tolist()))]
            for member in chosen:
                if len(records) >= count:
                    break
                try:
                    with zf.open(member) as f:
                        im = Image.open(io.BytesIO(f.read()))
                        if min(im.size) < 160:
                            continue
                        stem = Path(member).stem
                        rel = Path("images") / "real_video" / f"davis_{vid}_{stem}.jpg"
                        w, h = _save_resized_rgb(im, out_dir / rel, max_side)
                        records.append(
                            {
                                "path": str(rel).replace("\\", "/"),
                                "domain": "real_video",
                                "source_group": f"davis:{vid}",
                                "width": w,
                                "height": h,
                            }
                        )
                except Exception:
                    continue
    print(f"Collected {len(records)} DAVIS 2017 real-video frames across {len(videos)} videos.")
    return records


def collect_hf_stream(
    out_dir: Path,
    *,
    domain: str,
    dataset_candidates: List[Tuple[str, Optional[str], str, str, Optional[int]]],
    count: int,
    max_side: int,
) -> List[Dict]:
    """Stream images from public HuggingFace datasets without downloading full archives."""
    if count <= 0:
        return []
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            f"[WARN] `datasets` package not installed; skipping HuggingFace {domain}. "
            "Install with: pip install datasets"
        )
        return []

    records: List[Dict] = []
    for ds_name, config_name, split, img_col, ds_cap in dataset_candidates:
        if len(records) >= count:
            break
        remaining = count - len(records)
        target_for_ds = min(remaining, ds_cap) if ds_cap is not None else remaining
        added = 0
        try:
            print(f"Streaming up to {target_for_ds} {domain} from HuggingFace `{ds_name}` (split={split}) ...")
            ds = load_dataset(ds_name, config_name, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if added >= target_for_ds or len(records) >= count:
                    break
                im = row.get(img_col)
                if im is None:
                    continue
                if not isinstance(im, Image.Image):
                    if isinstance(im, dict) and "bytes" in im:
                        im = Image.open(io.BytesIO(im["bytes"]))
                    else:
                        continue
                if min(im.size) < 160:
                    continue
                tag = ds_name.replace("/", "_")
                rel = Path("images") / domain / f"{tag}_{idx:06d}.jpg"
                w, h = _save_resized_rgb(im, out_dir / rel, max_side)
                src_group = str(
                    row.get("source")
                    or row.get("anime")
                    or row.get("series")
                    or row.get("family")
                    or f"{tag}_{idx:06d}"
                )
                records.append(
                    {
                        "path": str(rel).replace("\\", "/"),
                        "domain": domain,
                        "source_group": f"{domain}:{src_group}",
                        "width": w,
                        "height": h,
                    }
                )
                added += 1
        except Exception as e:
            print(f"[WARN] Failed streaming `{ds_name}`: {e}")
    print(f"Collected {len(records)} {domain} images.")
    return records


def collect_local_dir(
    out_dir: Path,
    *,
    domain: str,
    src_dir: Path,
    max_side: int,
    video_fps: float = 0.5,
    max_video_frames: int = 30,
) -> List[Dict]:
    """Import local images and/or ffmpeg video frames, grouped by parent/video for clean splits."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Local source directory not found: {src_dir}")

    records: List[Dict] = []
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    for p in files:
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            try:
                with Image.open(p) as im:
                    if min(im.size) < 128:
                        continue
                    h_id = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:10]
                    rel = Path("images") / domain / f"local_{p.stem}_{h_id}.jpg"
                    w, h = _save_resized_rgb(im, out_dir / rel, max_side)
                    records.append(
                        {
                            "path": str(rel).replace("\\", "/"),
                            "domain": domain,
                            "source_group": f"local:{p.parent.name}/{p.stem}",
                            "width": w,
                            "height": h,
                        }
                    )
            except Exception:
                continue
        elif ext in VIDEO_EXTS:
            # Extract keyframes with ffmpeg, all sharing one source_group = video file!
            with tempfile.TemporaryDirectory() as tmp:
                tmp_pat = str(Path(tmp) / "frame_%04d.jpg")
                cmd = [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(p),
                    "-vf",
                    f"fps={video_fps}",
                    "-vframes",
                    str(max_video_frames),
                    tmp_pat,
                ]
                res = subprocess.run(cmd, check=False)
                if res.returncode != 0:
                    print(f"[WARN] ffmpeg failed on {p}; skipping video.")
                    continue
                v_hash = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:8]
                for fpath in sorted(Path(tmp).glob("frame_*.jpg")):
                    with Image.open(fpath) as im:
                        rel = Path("images") / domain / f"vid_{p.stem}_{v_hash}_{fpath.stem}.jpg"
                        w, h = _save_resized_rgb(im, out_dir / rel, max_side)
                        records.append(
                            {
                                "path": str(rel).replace("\\", "/"),
                                "domain": domain,
                                "source_group": f"video:{p.stem}_{v_hash}",
                                "width": w,
                                "height": h,
                            }
                        )
    print(f"Collected {len(records)} local images/frames for domain '{domain}' from {src_dir}.")
    return records


def generate_synthetic_fallback(out_dir: Path, count: int, seed: int) -> List[Dict]:
    """Generate colorful procedural images offline for smoke-testing Stage 2 & Stage 3."""
    rng = np.random.default_rng(seed)
    records: List[Dict] = []
    shapes = [(256, 256), (256, 384), (320, 256)]
    for i in range(count):
        h, w = shapes[i % len(shapes)]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yy /= max(h - 1, 1)
        xx /= max(w - 1, 1)
        c0 = rng.uniform(0.05, 0.95, size=(1, 1, 3)).astype(np.float32)
        c1 = rng.uniform(0.05, 0.95, size=(1, 1, 3)).astype(np.float32)
        img = c0 * (1.0 - xx[..., None]) + c1 * xx[..., None]

        # Add 6-10 crisp geometric/organic shapes (simulating anime cel blocks + photo regions)
        for _ in range(int(rng.integers(6, 11))):
            cx = float(rng.uniform(0.1, 0.9))
            cy = float(rng.uniform(0.1, 0.9))
            rx = float(rng.uniform(0.06, 0.28))
            ry = float(rng.uniform(0.06, 0.28))
            col = rng.uniform(0.0, 1.0, size=(3,)).astype(np.float32)
            mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
            img[mask] = col

        arr = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
        domain = ["photos", "anime", "cartoons"][i % 3]
        rel = Path("images") / domain / f"proc_{i:04d}.jpg"
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(out_dir / rel, format="JPEG", quality=92)
        records.append(
            {
                "path": str(rel).replace("\\", "/"),
                "domain": domain,
                "source_group": f"proc_{i:04d}",
                "width": w,
                "height": h,
            }
        )
    print(f"Generated {len(records)} offline procedural images in {out_dir}.")
    return records


def build_source_grouped_split(
    records: List[Dict], val_ratio: float = 0.1, seed: int = 42
) -> Dict[str, List[Dict]]:
    """Split records into train/val strictly by `source_group` (zero source leakage)."""
    by_domain_group: Dict[str, Dict[str, List[Dict]]] = {}
    for rec in records:
        by_domain_group.setdefault(rec["domain"], {}).setdefault(rec["source_group"], []).append(rec)

    rng = random.Random(seed)
    train_recs: List[Dict] = []
    val_recs: List[Dict] = []

    for domain, groups_map in sorted(by_domain_group.items()):
        groups = list(groups_map.keys())
        rng.shuffle(groups)
        n_val = max(1, int(round(len(groups) * val_ratio))) if len(groups) > 1 else 0
        val_groups = set(groups[:n_val])
        for g, recs in groups_map.items():
            if g in val_groups:
                val_recs.extend(recs)
            else:
                train_recs.extend(recs)

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    return {"train": train_recs, "val": val_recs}


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare multi-domain dataset for MobPainter Stages 2 & 3.")
    p.add_argument("--out", type=Path, default=Path("ml/data/dataset"))
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--photos", type=int, default=500, help="Number of COCO val2017 real photos")
    p.add_argument("--real-video", type=int, default=400, help="Number of DAVIS 2017 real-world video frames")
    p.add_argument("--anime", type=int, default=600, help="Number of HF anime scenes/wallpapers/illustrations")
    p.add_argument("--cartoons", type=int, default=400, help="Number of HF 2D/3D animation & cartoon frames")
    p.add_argument(
        "--local-dir",
        action="append",
        default=[],
        help="Extra local folder formatted as `domain=path` (repeatable)",
    )
    p.add_argument(
        "--synthetic-fallback",
        type=int,
        default=0,
        help="Generate N offline procedural images (for smoke tests without internet)",
    )
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    all_records: List[Dict] = []

    if args.synthetic_fallback > 0:
        all_records.extend(generate_synthetic_fallback(args.out, args.synthetic_fallback, args.seed))
    else:
        all_records.extend(collect_coco_photos(args.out, args.photos, args.max_side, args.seed))
        all_records.extend(collect_davis_video_frames(args.out, args.real_video, args.max_side, args.seed))
        anime_half = max(1, (args.anime + 1) // 2)
        all_records.extend(
            collect_hf_stream(
                args.out,
                domain="anime",
                dataset_candidates=[
                    ("kurumikz/AnimeOmni", None, "train", "image", anime_half),
                    ("YaYaB/onepiece-blip-captions", None, "train", "image", anime_half),
                    ("puruchinera/anime_wallpapers", None, "train", "image", None),
                ],
                count=args.anime,
                max_side=args.max_side,
            )
        )
        anim_half = max(1, (args.cartoons + 1) // 2)
        all_records.extend(
            collect_hf_stream(
                args.out,
                domain="cartoons",
                dataset_candidates=[
                    ("Norod78/cartoon-blip-captions", None, "train", "image", anim_half),
                    ("Nechintosh/ghibli", None, "train", "image", anim_half),
                    ("reach-vb/pokemon-blip-captions", None, "train", "image", None),
                ],
                count=args.cartoons,
                max_side=args.max_side,
            )
        )

    for spec in args.local_dir:
        if "=" not in spec:
            raise ValueError(f"Expected --local-dir domain=path, got {spec!r}")
        domain, path_str = spec.split("=", 1)
        all_records.extend(
            collect_local_dir(args.out, domain=domain.strip(), src_dir=Path(path_str.strip()), max_side=args.max_side)
        )

    if not all_records:
        raise RuntimeError("No images collected! Pass --photos/--anime/--local-dir or --synthetic-fallback.")

    split = build_source_grouped_split(all_records, val_ratio=args.val_ratio, seed=args.seed)
    manifest = {
        "root": str(args.out.resolve()),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "counts": {"train": len(split["train"]), "val": len(split["val"])},
        "train": split["train"],
        "val": split["val"],
    }
    split_path = args.out / "split.json"
    split_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote source-grouped split to {split_path}: train={len(split['train'])}, val={len(split['val'])}")


if __name__ == "__main__":
    main()
