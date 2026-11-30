"""Dataset, rotation-only augmentation, and aspect-bucket batching for Stage 2 & Stage 3 shards."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from .synthetic import SyntheticBatch


def wrap_angle_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def rotate_sample_90k(
    target: torch.Tensor,  # [3, H, W]
    canvas: torch.Tensor,  # [3, H, W]
    x: torch.Tensor,  # [M]
    y: torch.Tensor,  # [M]
    rotation: torch.Tensor,  # [M]
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact `k * 90°` CCW rotation (`torch.rot90(..., dims=(1, 2))`) to images & strokes.

    NO horizontal/vertical mirror flips are used because Minecraft mob sprites are asymmetric.
    Matches `composite.wgsl` / `compositor.py` pixel centers `(c + 0.5, r + 0.5)` exactly.
    """
    k = int(k) % 4
    if k == 0:
        return target, canvas, x, y, rotation

    _, H, W = target.shape
    h_f, w_f = float(H), float(W)
    t_rot = torch.rot90(target, k=k, dims=(1, 2)).contiguous()
    c_rot = torch.rot90(canvas, k=k, dims=(1, 2)).contiguous()

    if k == 1:
        # new_row = W - 1 - old_col => new_y = W - old_x; new_col = old_row => new_x = old_y
        nx = y
        ny = w_f - x
        nrot = wrap_angle_pi(rotation - 0.5 * math.pi)
    elif k == 2:
        nx = w_f - x
        ny = h_f - y
        nrot = wrap_angle_pi(rotation + math.pi)
    else:  # k == 3
        nx = h_f - y
        ny = x
        nrot = wrap_angle_pi(rotation + 0.5 * math.pi)

    return t_rot, c_rot, nx, ny, nrot


class TeacherShardDataset(Dataset):
    """Loads `split_shard_*.pt` files produced by `collect_teacher_data.py`.

    Stores uint8 images compactly in host RAM and converts to float32 on access.
    """

    def __init__(
        self,
        shard_dir: Path,
        split: str = "train",
        *,
        augment_rot90: bool = False,
        max_shards: int = 0,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.split = split
        self.augment_rot90 = augment_rot90

        shard_paths = sorted(self.shard_dir.glob(f"{split}_shard_*.pt"))
        if max_shards > 0:
            shard_paths = shard_paths[:max_shards]
        if not shard_paths:
            raise FileNotFoundError(
                f"No `{split}_shard_*.pt` files found in {self.shard_dir}"
            )

        self.targets_u8: List[torch.Tensor] = []
        self.samples: List[Dict[str, object]] = []
        self.shapes: List[Tuple[int, int]] = []

        for sp in shard_paths:
            data = torch.load(sp, map_location="cpu", weights_only=True)
            base_t = len(self.targets_u8)
            shard_targets = data["targets_u8"]
            self.targets_u8.extend(shard_targets)
            for s in data["samples"]:
                t_idx = base_t + int(s["target_idx"])
                h, w = int(self.targets_u8[t_idx].shape[1]), int(self.targets_u8[t_idx].shape[2])
                entry = dict(s)
                entry["target_idx"] = t_idx
                self.samples.append(entry)
                self.shapes.append((h, w))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        target = self.targets_u8[int(s["target_idx"])].float() / 255.0
        canvas = s["canvas_u8"].float() / 255.0
        x = s["x"].clone()
        y = s["y"].clone()
        scale = s["scale"].clone()
        rotation = s["rotation"].clone()
        shape_index = s["shape_index"].clone()
        gain = s["gain"].clone()
        valid = s["valid"].clone()

        if self.augment_rot90:
            # Restrict to 180-deg flip on non-square canvases when batching by (H, W) bucket,
            # or allow all 4 rotations (bucket key uses sorted (min, max) if desired, or collate pads).
            # Here: allow 0 and 2 (180 deg) on non-square images to preserve exact bucket (H, W)
            # without wasting padding, and all 4 rotations {0, 1, 2, 3} on square images!
            _, h, w = target.shape
            k = random.choice((0, 1, 2, 3)) if h == w else random.choice((0, 2))
            target, canvas, x, y, rotation = rotate_sample_90k(
                target, canvas, x, y, rotation, k
            )

        return {
            "target": target,
            "canvas": canvas,
            "x": x,
            "y": y,
            "scale": scale,
            "rotation": rotation,
            "shape_index": shape_index,
            "gain": gain,
            "valid": valid,
        }


class AspectBucketBatchSampler(Sampler[List[int]]):
    """Groups indices by identical `(H, W)` shape so batches need zero padding whenever possible."""

    def __init__(
        self,
        shapes: Sequence[Tuple[int, int]],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.shapes = list(shapes)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        buckets: Dict[Tuple[int, int], List[int]] = {}
        for i, sh in enumerate(self.shapes):
            buckets.setdefault(sh, []).append(i)

        batches: List[List[int]] = []
        leftovers: List[int] = []
        for idxs in buckets.values():
            if self.shuffle:
                rng.shuffle(idxs)
            for start in range(0, len(idxs), self.batch_size):
                chunk = idxs[start : start + self.batch_size]
                if len(chunk) == self.batch_size:
                    batches.append(chunk)
                else:
                    leftovers.extend(chunk)

        if leftovers and not self.drop_last:
            if self.shuffle:
                rng.shuffle(leftovers)
            for start in range(0, len(leftovers), self.batch_size):
                batches.append(leftovers[start : start + self.batch_size])

        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        n = len(self.shapes)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / float(self.batch_size))


def collate_teacher_batch(items: List[Dict[str, torch.Tensor]]) -> SyntheticBatch:
    """Collate variable-aspect samples into a `SyntheticBatch` padded to multiples of 32."""
    max_h = max(int(it["target"].shape[1]) for it in items)
    max_w = max(int(it["target"].shape[2]) for it in items)
    pad_h = int(math.ceil(max_h / 32.0) * 32)
    pad_w = int(math.ceil(max_w / 32.0) * 32)

    targets, canvases = [], []
    for it in items:
        _, h, w = it["target"].shape
        if h == pad_h and w == pad_w:
            targets.append(it["target"])
            canvases.append(it["canvas"])
        else:
            # Zero-pad right & bottom so (x, y) pixel coordinates remain unchanged and residual=0
            pad = (0, pad_w - w, 0, pad_h - h)
            targets.append(F.pad(it["target"], pad, mode="constant", value=0.0))
            canvases.append(F.pad(it["canvas"], pad, mode="constant", value=0.0))

    return SyntheticBatch(
        target=torch.stack(targets, dim=0),
        canvas=torch.stack(canvases, dim=0),
        x=torch.stack([it["x"] for it in items], dim=0),
        y=torch.stack([it["y"] for it in items], dim=0),
        scale=torch.stack([it["scale"] for it in items], dim=0),
        rotation=torch.stack([it["rotation"] for it in items], dim=0),
        shape_index=torch.stack([it["shape_index"] for it in items], dim=0),
        gain=torch.stack([it["gain"] for it in items], dim=0),
        valid=torch.stack([it["valid"] for it in items], dim=0),
    )


def move_batch_to_device(batch: SyntheticBatch, device: torch.device) -> SyntheticBatch:
    return SyntheticBatch(
        target=batch.target.to(device, non_blocking=True),
        canvas=batch.canvas.to(device, non_blocking=True),
        x=batch.x.to(device, non_blocking=True),
        y=batch.y.to(device, non_blocking=True),
        scale=batch.scale.to(device, non_blocking=True),
        rotation=batch.rotation.to(device, non_blocking=True),
        shape_index=batch.shape_index.to(device, non_blocking=True),
        gain=batch.gain.to(device, non_blocking=True),
        valid=batch.valid.to(device, non_blocking=True),
    )
