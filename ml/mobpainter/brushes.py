"""Exact Python port of TeekasFigure's shape preprocessing and brush variant grouping.

Mirrors:
- `src/io/shape_preprocessor.rs` (`load_with_sources`)
- `src/algorithm/brush_variants.rs` (`encode_two_tone`, `DYES`, group keys, dyed flags)

 guarantees 1-to-1 brush index alignment with the Rust GPU texture array.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image


DYE_MARK = "__dye_"
PATTERN_MARK = "__pattern_"
VARIANT_MARK = "__variant_"
LAYER_FOLDER = "variant_layers"

SUPPORTED_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".tga",
    ".ico",
    ".qoi",
    ".pnm",
    ".pbm",
    ".pgm",
    ".ppm",
}

# `DyeColor.getEntityColor()` of Minecraft 1.21.1, in `DyeColor` order.
# Identical to `DYES` in `src/algorithm/brush_variants.rs`.
DYES_HEX: Tuple[int, ...] = (
    0xF9FFFE,
    0xF9801D,
    0xC74EBD,
    0x3AB3DA,
    0xFED83D,
    0x80C71F,
    0xF38BAA,
    0x474F52,
    0x9D9D97,
    0x169C9C,
    0x8932B8,
    0x3C44AA,
    0x835432,
    0x5E7C16,
    0xB02E26,
    0x1D1D21,
)

DYES_RGB = np.array(
    [
        [((c >> 16) & 0xFF) / 255.0, ((c >> 8) & 0xFF) / 255.0, (c & 0xFF) / 255.0]
        for c in DYES_HEX
    ],
    dtype=np.float32,
)


def group_key(stem: str) -> str:
    """Brush file stem without dye/pattern/variant marks (matches `brush_variants::group_key`)."""
    key = stem.split(DYE_MARK)[0]
    key = key.split(PATTERN_MARK)[0]
    return key.split(VARIANT_MARK)[0]


def mob_name(key: str) -> str:
    """Mob name without namespace (`minecraft__llama` -> `llama`)."""
    return key.rsplit("__", 1)[-1]


def layer_capture_path(source: Path) -> Optional[Path]:
    """Return path to the black-pattern capture for two-tone brushes, else None."""
    if PATTERN_MARK not in source.stem:
        return None
    return source.parent.parent / LAYER_FOLDER / source.name


def encode_two_tone(white_rgba: np.ndarray, black_rgba: np.ndarray) -> np.ndarray:
    """Port of `brush_variants::encode_two_tone`.

    Inputs: uint8 RGBA arrays of identical shape `(H, W, 4)`.
    Output: uint8 RGBA array where R = body shade, G = pattern shade, B = 0, A = alpha.
    """
    if white_rgba.shape != black_rgba.shape:
        raise ValueError(
            f"Two-tone layer shape mismatch: {white_rgba.shape} vs {black_rgba.shape}"
        )
    shade = white_rgba[..., 1]  # green channel holds full shade under white dye
    alpha = white_rgba[..., 3]
    black_g = black_rgba[..., 1]
    # saturating_sub(shade, black_g) > 8
    diff = np.where(shade >= black_g, shade - black_g, 0)
    is_pattern = diff > 8
    opaque = alpha > 0

    out = np.zeros_like(white_rgba, dtype=np.uint8)
    out[..., 0] = np.where(opaque & (~is_pattern), shade, 0)
    out[..., 1] = np.where(opaque & is_pattern, shade, 0)
    out[..., 3] = np.where(opaque, alpha, 0)
    return out


@dataclass
class BrushMetadata:
    index: int
    path: Path
    stem: str
    group_key: str
    group_id: int
    mob: str
    is_two_tone: bool
    is_dyed: bool
    counted_as_dyed: bool
    is_llama_carpet: bool
    is_shulker_dyed: bool


@dataclass
class BrushSet:
    """Loaded set of brushes aligned 1-to-1 with Rust's GPU shape texture array."""

    textures: torch.Tensor  # [N, 4, S, S] float32 in [0, 1]
    encoder_textures: torch.Tensor  # [N, 4, E, E] float32 in [0, 1]
    meta: List[BrushMetadata]
    group_keys: List[str]
    group_members: List[List[int]]
    group_natural: List[List[int]]
    shape_resolution: int
    encoder_resolution: int

    @property
    def num_brushes(self) -> int:
        return int(self.textures.shape[0])

    @property
    def num_groups(self) -> int:
        return len(self.group_keys)

    def allowed_mask(
        self,
        *,
        allow_dyed: bool = True,
        llama_carpet_colors: bool = True,
        shulker_colors: bool = True,
    ) -> torch.Tensor:
        """Boolean mask `[N]` matching TeekasFigure's runtime variant toggles."""
        mask = []
        for m in self.meta:
            ok = True
            if m.is_llama_carpet and not llama_carpet_colors:
                ok = False
            if m.is_shulker_dyed and not shulker_colors:
                ok = False
            if not allow_dyed and m.is_dyed and m.counted_as_dyed:
                ok = False
            mask.append(ok)
        return torch.tensor(mask, dtype=torch.bool)

    def to(self, device: torch.device | str) -> "BrushSet":
        return BrushSet(
            textures=self.textures.to(device),
            encoder_textures=self.encoder_textures.to(device),
            meta=self.meta,
            group_keys=self.group_keys,
            group_members=self.group_members,
            group_natural=self.group_natural,
            shape_resolution=self.shape_resolution,
            encoder_resolution=self.encoder_resolution,
        )


def _resize_rgba_bilinear(img: Image.Image, resolution: int) -> np.ndarray:
    """Resize PIL RGBA image channel-independently (straight alpha).

    Mirrors Rust `image::DynamicImage::resize_exact(..., FilterType::Triangle)`
    to within 1/255 (PIL's default RGBA resize premultiplies alpha and diverges
    by up to 0.23 on silhouette edges).
    """
    if img.size == (resolution, resolution):
        return np.asarray(img, dtype=np.uint8)
    channels = [
        np.asarray(ch.resize((resolution, resolution), Image.Resampling.BILINEAR), dtype=np.uint8)
        for ch in img.split()
    ]
    return np.stack(channels, axis=-1)


def load_brush_set(
    export_or_raw_dir: Path | str,
    *,
    shape_resolution: int = 128,
    encoder_resolution: int = 64,
    preserve_color: bool = True,
    max_shapes: int = 2048,
) -> BrushSet:
    """Load brushes in the exact alphabetical order of `shape_preprocessor::load_with_sources`.

    Accepts either an export directory containing `raw_shapes/` or the `raw_shapes/` folder itself.
    """
    base = Path(export_or_raw_dir)
    raw_dir = base / "raw_shapes" if (base / "raw_shapes").is_dir() else base
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Brush folder not found: {raw_dir}")

    # Rust sorts PathBuf lexicographically by UTF-8 path string on Windows
    paths = sorted(
        (
            p
            for p in raw_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda p: str(p),
    )[:max_shapes]

    if not paths:
        raise FileNotFoundError(f"No brush images found in {raw_dir}")

    textures_list: List[np.ndarray] = []
    enc_list: List[np.ndarray] = []
    meta: List[BrushMetadata] = []
    group_key_to_id: Dict[str, int] = {}
    group_keys: List[str] = []
    group_members: List[List[int]] = []
    group_natural: List[List[int]] = []

    for path in paths:
        stem = path.stem
        layer_path = layer_capture_path(path) if preserve_color else None
        if layer_path is not None:
            if not layer_path.is_file():
                continue
            with Image.open(path) as w_im, Image.open(layer_path) as b_im:
                white_arr = np.asarray(w_im.convert("RGBA"), dtype=np.uint8)
                black_arr = np.asarray(b_im.convert("RGBA"), dtype=np.uint8)
            encoded = encode_two_tone(white_arr, black_arr)
            pil_img = Image.fromarray(encoded, mode="RGBA")
        else:
            with Image.open(path) as im:
                pil_img = im.convert("RGBA")

        rgba = _resize_rgba_bilinear(pil_img, shape_resolution)
        if not preserve_color:
            # Matches `convert_to_grayscale_alpha` in `shape_preprocessor.rs`
            luma = np.rint(
                0.2126 * rgba[..., 0].astype(np.float64)
                + 0.7152 * rgba[..., 1].astype(np.float64)
                + 0.0722 * rgba[..., 2].astype(np.float64)
            ).astype(np.uint8)
            rgba = np.stack([luma, luma, luma, rgba[..., 3]], axis=-1)

        enc_rgba = _resize_rgba_bilinear(
            Image.fromarray(rgba, mode="RGBA"), encoder_resolution
        )

        idx = len(textures_list)
        textures_list.append(rgba)
        enc_list.append(enc_rgba)

        gkey = group_key(stem)
        if gkey not in group_key_to_id:
            group_key_to_id[gkey] = len(group_keys)
            group_keys.append(gkey)
            group_members.append([])
            group_natural.append([])
        gid = group_key_to_id[gkey]
        mname = mob_name(gkey)
        is_two_tone = PATTERN_MARK in stem
        is_dyed_variant = DYE_MARK in stem
        counted = mname != "llama"

        group_members[gid].append(idx)
        if not is_dyed_variant:
            group_natural[gid].append(idx)

        meta.append(
            BrushMetadata(
                index=idx,
                path=path,
                stem=stem,
                group_key=gkey,
                group_id=gid,
                mob=mname,
                is_two_tone=is_two_tone,
                is_dyed=is_dyed_variant,
                counted_as_dyed=counted,
                is_llama_carpet=(mname == "llama" and is_dyed_variant),
                is_shulker_dyed=(mname == "shulker" and is_dyed_variant),
            )
        )

    # Ensure every group has at least one natural fallback
    for gid in range(len(group_keys)):
        if not group_natural[gid]:
            group_natural[gid].append(group_members[gid][0])

    # [N, H, W, 4] uint8 -> [N, 4, H, W] float32 in [0, 1]
    tex_np = np.stack(textures_list, axis=0).astype(np.float32) / 255.0
    enc_np = np.stack(enc_list, axis=0).astype(np.float32) / 255.0

    textures = torch.from_numpy(tex_np).permute(0, 3, 1, 2).contiguous()
    encoder_textures = torch.from_numpy(enc_np).permute(0, 3, 1, 2).contiguous()

    return BrushSet(
        textures=textures,
        encoder_textures=encoder_textures,
        meta=meta,
        group_keys=group_keys,
        group_members=group_members,
        group_natural=group_natural,
        shape_resolution=shape_resolution,
        encoder_resolution=encoder_resolution,
    )
