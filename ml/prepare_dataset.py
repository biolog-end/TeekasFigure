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
# Exclusively Dark: 7363 low-light photos, twilight to near black (BSD-3-Clause).
EXDARK_URL = "https://huggingface.co/datasets/SatwikKambham/ex-dark/resolve/main/ExDark.zip"
# Blender Foundation open movies (CC-BY): 3D animation, the first three mostly dark.
OPEN_FILMS = (
    ("elephants_dream", "https://download.blender.org/ED/elephantsdream-480-h264-st-aac.mov"),
    ("sintel", "https://download.blender.org/durian/movies/Sintel.2010.720p.mkv.zip"),
    ("tears_of_steel", "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov"),
    ("big_buck_bunny", "https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_480p_h264.mov.zip"),
)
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


def collect_exdark(out_dir: Path, count: int, max_side: int, seed: int) -> List[Dict]:
    """Random low-light photos from ExDark, one source group per photo."""
    if count <= 0:
        return []
    cache_zip = out_dir / "_cache" / "exdark.zip"
    cache_zip.parent.mkdir(parents=True, exist_ok=True)
    if not cache_zip.is_file():
        print(f"Downloading ExDark (~1.5 GB) from {EXDARK_URL} ...")
        urllib.request.urlretrieve(EXDARK_URL, cache_zip)

    records: List[Dict] = []
    rng = random.Random(seed)
    with zipfile.ZipFile(cache_zip, "r") as zf:
        members = sorted(m for m in zf.namelist() if Path(m).suffix.lower() in IMAGE_EXTS)
        rng.shuffle(members)
        for member in members:
            if len(records) >= count:
                break
            try:
                with zf.open(member) as f:
                    im = Image.open(io.BytesIO(f.read()))
                    if min(im.size) < 160:
                        continue
                    stem = hashlib.sha1(member.encode("utf-8")).hexdigest()[:12]
                    rel = Path("images") / "dark_photos" / f"exdark_{stem}.jpg"
                    w, h = _save_resized_rgb(im, out_dir / rel, max_side)
                    records.append(
                        {
                            "path": str(rel).replace("\\", "/"),
                            "domain": "dark_photos",
                            "source_group": f"exdark:{stem}",
                            "width": w,
                            "height": h,
                        }
                    )
            except Exception:
                continue
    print(f"Collected {len(records)} ExDark low-light photos.")
    return records


def ffmpeg_exe() -> str:
    """System ffmpeg, else the static build shipped with `imageio-ffmpeg`."""
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def film_frames(
    video: Path, out_dir: Path, name: str, count: int, max_side: int, seed: int, every_s: float = 2.0
) -> List[Dict]:
    """Up to `count` distinct frames of one film, every `every_s` seconds.

    Drops black and flat frames (fades, title cards, credits) and frames that
    barely differ from the last one kept. Frames of one minute share a source
    group, so neighbouring shots never land on both sides of the split.
    """
    kept: List[Tuple[int, np.ndarray, np.ndarray]] = []
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-vf",
            f"fps={1.0 / every_s},scale='min({max_side},iw)':-2",
            str(Path(tmp) / "f_%05d.png"),
        ]
        if subprocess.run(cmd, check=False).returncode != 0:
            print(f"[WARN] ffmpeg failed on {video}; skipping film.")
            return []
        last_thumb: Optional[np.ndarray] = None
        for i, fpath in enumerate(sorted(Path(tmp).glob("f_*.png"))):
            with Image.open(fpath) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            if luma.mean() < 0.02 or luma.std() < 0.03:
                continue
            thumb = np.asarray(Image.fromarray((luma * 255).astype(np.uint8)).resize((16, 16)), dtype=np.float32) / 255.0
            if last_thumb is not None and np.abs(thumb - last_thumb).mean() < 0.03:
                continue
            last_thumb = thumb
            kept.append((i, rgb, luma))

    rng = random.Random(seed)
    if len(kept) > count:
        kept = sorted(rng.sample(kept, count), key=lambda k: k[0])
    records: List[Dict] = []
    for i, rgb, _ in kept:
        rel = Path("images") / "film3d" / f"{name}_{i:05d}.jpg"
        w, h = _save_resized_rgb(Image.fromarray(np.rint(rgb * 255).astype(np.uint8)), out_dir / rel, max_side)
        records.append(
            {
                "path": str(rel).replace("\\", "/"),
                "domain": "film3d",
                "source_group": f"film:{name}:{int(i * every_s) // 60}",
                "width": w,
                "height": h,
            }
        )
    lumas = [float(k[2].mean()) for k in kept]
    dark = sum(l < 0.2 for l in lumas)
    print(f"Collected {len(records)} frames of {name} ({dark} with mean luma below 0.2).")
    return records


def collect_open_films(out_dir: Path, count: int, max_side: int, seed: int) -> List[Dict]:
    """Frames of the Blender open movies, `count` split evenly between films."""
    if count <= 0:
        return []
    cache = out_dir / "_cache" / "films"
    cache.mkdir(parents=True, exist_ok=True)
    records: List[Dict] = []
    per_film = (count + len(OPEN_FILMS) - 1) // len(OPEN_FILMS)
    for name, url in OPEN_FILMS:
        download = cache / Path(url).name
        if not download.is_file():
            print(f"Downloading {name} from {url} ...")
            urllib.request.urlretrieve(url, download)
        video = download
        if download.suffix == ".zip":
            with zipfile.ZipFile(download) as zf:
                member = next(m for m in zf.namelist() if Path(m).suffix.lower() in VIDEO_EXTS)
                video = cache / Path(member).name
                if not video.is_file():
                    with zf.open(member) as src, open(video, "wb") as dst:
                        dst.write(src.read())
        records.extend(film_frames(video, out_dir, name, per_film, max_side, seed))
    return records


def darken(img: Image.Image, rng: random.Random) -> Image.Image:
    """Night-like copy: much less light, sometimes a cool tint, a little less color."""
    srgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    lin = lin * rng.uniform(0.03, 0.25)
    if rng.random() < 0.5:
        lin = lin * np.array([rng.uniform(0.7, 0.95), rng.uniform(0.85, 1.0), 1.0], dtype=np.float32)
    luma = (lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))[..., None]
    lin = luma + (lin - luma) * rng.uniform(0.6, 1.0)
    lin = np.clip(lin, 0.0, 1.0)
    out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return Image.fromarray(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8))


def add_darkened_copies(out_dir: Path, records: List[Dict], share: float, seed: int) -> List[Dict]:
    """Darkened copies of `share` of `records`, in the source group of their original."""
    if share <= 0:
        return []
    rng = random.Random(seed)
    picked = rng.sample(records, int(round(len(records) * share)))
    copies: List[Dict] = []
    for rec in picked:
        src = out_dir / rec["path"]
        rel = Path(rec["path"]).with_name(Path(rec["path"]).stem + "_dark.jpg")
        with Image.open(src) as im:
            darken(im, rng).save(out_dir / rel, format="JPEG", quality=95)
        copies.append({**rec, "path": str(rel).replace("\\", "/"), "darkened": True})
    print(f"Added {len(copies)} darkened copies.")
    return copies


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
    p.add_argument("--dark-photos", type=int, default=0, help="Number of ExDark low-light photos")
    p.add_argument("--films", type=int, default=0, help="Number of frames from the Blender open movies")
    p.add_argument(
        "--darken-share",
        type=float,
        default=0.0,
        help="Share of photos/video/anime/cartoon images that also get a darkened copy",
    )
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
        all_records.extend(add_darkened_copies(args.out, list(all_records), args.darken_share, args.seed))
        all_records.extend(collect_exdark(args.out, args.dark_photos, args.max_side, args.seed))
        all_records.extend(collect_open_films(args.out, args.films, args.max_side, args.seed))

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
