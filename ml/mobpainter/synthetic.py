"""On-the-fly GPU synthetic canvas + multi-stroke target generator for Stage 1 pretraining.

Generates realistic training tuples `(target, canvas, gt_strokes)` directly on GPU
using the WGSL-verified differentiable compositor (`compositor.py`):
- Diverse procedural backgrounds (solid/dark, linear/radial gradients, smooth color blobs)
- Optional background clutter strokes already baked into both `canvas` and `target`
- `M` well-separated ground-truth target strokes spanning Small/Medium/Large scales,
  sampled group-uniformly across the 82 mob groups (matching `BrushVariants`) with
  vanilla Minecraft dyes for two-tone tropical fish
- Exact per-stroke `gain = max(0, -delta_E)` in the configured perceptual color space
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .brushes import DYES_RGB, BrushSet
from .compositor import composite_shape, pixel_error


@dataclass
class SyntheticBatch:
    """A batch of Stage 1 self-supervised synthetic canvas/target pairs and GT strokes."""

    target: torch.Tensor  # [B, 3, H, W] in [0, 1]
    canvas: torch.Tensor  # [B, 3, H, W] in [0, 1]
    # Per-stroke ground truth, padded to [B, M] with `valid` mask:
    x: torch.Tensor  # [B, M] pixels
    y: torch.Tensor  # [B, M] pixels
    scale: torch.Tensor  # [B, M]
    rotation: torch.Tensor  # [B, M] radians in [-pi, pi]
    shape_index: torch.Tensor  # [B, M] int64
    gain: torch.Tensor  # [B, M] exact positive delta-error reduction
    valid: torch.Tensor  # [B, M] bool
    oklab: bool = False  # the metric of `gain`; one per batch
    # Brush folder and tinted flag `shape_index` points into; None is the default mob set.
    brush_key: Optional[Tuple[str, bool]] = None
    scale_y: Optional[torch.Tensor] = None  # [B, M]; None means uniform scale
    # The strokes could stretch (`evolve_non_uniform_scale`), so their aspect is a label.
    stretch: bool = False


class SyntheticStrokeGenerator:
    """Fast GPU generator for Stage 1 self-supervised pretraining."""

    def __init__(
        self,
        brush_set: BrushSet,
        *,
        device: torch.device | str = "cuda",
        luma_weight: float = 1.0,
        use_oklab: bool = False,
        scale_min: float = 0.12,
        scale_max: float = 3.20,
        min_bg_strokes: int = 0,
        max_bg_strokes: int = 10,
        num_gt_strokes: int = 6,
        noise_std: float = 0.015,
        noise_prob: float = 0.35,
    ) -> None:
        self.device = torch.device(device)
        self.brush_set = brush_set.to(self.device)
        self.textures = self.brush_set.textures  # [N, 4, S, S]
        self.shape_res = float(brush_set.shape_resolution)
        self.luma_weight = luma_weight
        self.use_oklab = use_oklab
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.min_bg_strokes = min_bg_strokes
        self.max_bg_strokes = max_bg_strokes
        self.num_gt_strokes = num_gt_strokes
        self.noise_std = noise_std
        self.noise_prob = noise_prob

        # Precompute group-uniform sampling tables on CPU/GPU for fast sampling
        self.num_groups = brush_set.num_groups
        self.group_members: List[torch.Tensor] = [
            torch.tensor(members, dtype=torch.long, device=self.device)
            for members in brush_set.group_members
        ]
        # Per-brush sampling probability: uniform across groups, uniform inside each group
        probs = torch.zeros(brush_set.num_brushes, dtype=torch.float32, device=self.device)
        for members in brush_set.group_members:
            p = 1.0 / (self.num_groups * len(members))
            for idx in members:
                probs[idx] = p
        self.brush_probs = probs / probs.sum()

        self.is_two_tone = torch.tensor(
            [m.is_two_tone for m in brush_set.meta], dtype=torch.bool, device=self.device
        )
        self.dyes_rgb = torch.from_numpy(DYES_RGB).to(self.device)  # [16, 3]

        # Precompute normalized opaque bounding radius (in units of shape_res) for each brush
        # so overlap rejection uses true silhouette size rather than full square padding.
        alpha = self.textures[:, 3]  # [N, S, S]
        area_frac = (alpha > 0.25).float().mean(dim=(1, 2)).clamp(min=0.04)
        self.brush_eff_radius = torch.sqrt(area_frac / math.pi)  # ~0.2..0.5

    def _sample_brush_indices(self, count: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        return torch.multinomial(
            self.brush_probs, num_samples=count, replacement=True, generator=generator
        )

    def _sample_backgrounds(
        self,
        batch_size: int,
        h: int,
        w: int,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Create diverse synthetic canvas backgrounds `[B, 3, H, W]` in `[0, 1]`."""
        dev = self.device
        bg = torch.zeros(batch_size, 3, h, w, device=dev, dtype=torch.float32)

        yy = torch.linspace(-1.0, 1.0, h, device=dev).view(1, 1, h, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=dev).view(1, 1, 1, w)

        # Pick background type per sample: 0=dark/solid, 1=linear gradient, 2=smooth blobs
        kinds = torch.randint(0, 3, (batch_size,), device=dev, generator=generator)

        # Solid / dark (includes black canvas like step 0)
        solid_c = torch.rand(batch_size, 3, 1, 1, device=dev, generator=generator)
        is_black = torch.rand(batch_size, 1, 1, 1, device=dev, generator=generator) < 0.45
        solid_bg = torch.where(is_black, torch.zeros_like(solid_c), solid_c).expand(-1, -1, h, w)

        # Linear gradient
        c0 = torch.rand(batch_size, 3, 1, 1, device=dev, generator=generator)
        c1 = torch.rand(batch_size, 3, 1, 1, device=dev, generator=generator)
        ang = torch.rand(batch_size, 1, 1, 1, device=dev, generator=generator) * (2.0 * math.pi)
        t = (0.5 + 0.5 * (xx * torch.cos(ang) + yy * torch.sin(ang))).clamp(0.0, 1.0)
        grad_bg = c0 * (1.0 - t) + c1 * t

        # Low-frequency color blobs (upsampled random 8x8 -> HxW)
        low = torch.rand(batch_size, 3, 6, 8, device=dev, generator=generator)
        blob_bg = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)

        bg = torch.where((kinds == 0).view(batch_size, 1, 1, 1), solid_bg, bg)
        bg = torch.where((kinds == 1).view(batch_size, 1, 1, 1), grad_bg, bg)
        bg = torch.where((kinds == 2).view(batch_size, 1, 1, 1), blob_bg, bg)
        return bg.clamp(0.0, 1.0)

    def _prepare_color_args(
        self, shape_idx: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(use_original_color, body_rgb, pattern_rgb)` with vanilla dyes for fish."""
        B = shape_idx.shape[0]
        two_tone = self.is_two_tone[shape_idx]
        mode = torch.where(
            two_tone,
            torch.full((B,), 2.0, device=self.device),
            torch.full((B,), 1.0, device=self.device),
        )
        body_id = torch.randint(0, 16, (B,), device=self.device, generator=generator)
        pat_id = torch.randint(0, 16, (B,), device=self.device, generator=generator)
        body_rgb = self.dyes_rgb[body_id]
        pat_rgb = self.dyes_rgb[pat_id]
        return mode, body_rgb, pat_rgb

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        height: int = 256,
        width: int = 256,
        *,
        num_gt_strokes: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> SyntheticBatch:
        """Generate a full batch of `(target, canvas, gt_strokes)` on GPU."""
        dev = self.device
        M = self.num_gt_strokes if num_gt_strokes is None else num_gt_strokes
        log_s_min = math.log(self.scale_min)
        log_s_max = math.log(self.scale_max)

        canvas = self._sample_backgrounds(batch_size, height, width, generator=generator)

        # 1. Layer random background clutter strokes onto canvas (shared by canvas & target)
        if self.max_bg_strokes > 0:
            n_bg = int(
                torch.randint(
                    self.min_bg_strokes,
                    self.max_bg_strokes + 1,
                    (1,),
                    device=dev,
                    generator=generator,
                ).item()
            )
            for _ in range(n_bg):
                s_idx = self._sample_brush_indices(batch_size, generator=generator)
                bx = torch.rand(batch_size, device=dev, generator=generator) * width
                by = torch.rand(batch_size, device=dev, generator=generator) * height
                bscale = torch.exp(
                    log_s_min
                    + torch.rand(batch_size, device=dev, generator=generator)
                    * (log_s_max - log_s_min)
                )
                brot = (
                    torch.rand(batch_size, device=dev, generator=generator) * 2.0 - 1.0
                ) * math.pi
                mode, body_rgb, pat_rgb = self._prepare_color_args(s_idx, generator=generator)
                canvas = composite_shape(
                    canvas_rgb=canvas,
                    shape_rgba=self.textures[s_idx],
                    x=bx,
                    y=by,
                    scale=bscale,
                    rotation=brot,
                    use_original_color=mode,
                    color_rgb=body_rgb,
                    pattern_rgb=pat_rgb,
                    sampling="bilinear",
                )

        # 2. Paste M well-separated ground-truth target strokes onto target
        target = canvas.clone()
        gt_x = torch.zeros(batch_size, M, device=dev)
        gt_y = torch.zeros(batch_size, M, device=dev)
        gt_scale = torch.ones(batch_size, M, device=dev)
        gt_rot = torch.zeros(batch_size, M, device=dev)
        gt_idx = torch.zeros(batch_size, M, dtype=torch.long, device=dev)
        gt_gain = torch.zeros(batch_size, M, device=dev)
        gt_valid = torch.zeros(batch_size, M, dtype=torch.bool, device=dev)

        placed_radii = torch.zeros(batch_size, M, device=dev)
        cur_err_sum = torch.zeros(batch_size, device=dev)
        margin_x = max(8.0, width * 0.05)
        margin_y = max(8.0, height * 0.05)

        for m in range(M):
            s_idx = self._sample_brush_indices(batch_size, generator=generator)
            # Sample scale log-uniformly; bias earlier slots slightly larger and later smaller
            # so every image has a healthy mix of Large, Medium, and Small anchors.
            u_scale = torch.rand(batch_size, device=dev, generator=generator)
            if M >= 3:
                band = m % 3  # 0=Small, 1=Medium, 2=Large
                u_scale = (band + u_scale) / 3.0
            scale = torch.exp(log_s_min + u_scale * (log_s_max - log_s_min))
            # Keep giant strokes from covering 100% of small 256x256 crops while still exercising Large anchor
            max_crop_scale = min(self.scale_max, (min(height, width) * 1.15) / self.shape_res)
            scale = scale.clamp(self.scale_min, max_crop_scale)

            rot = (torch.rand(batch_size, device=dev, generator=generator) * 2.0 - 1.0) * math.pi
            rad = self.brush_eff_radius[s_idx] * scale * self.shape_res  # [B]

            # Rejection-sample (x, y) up to 8 tries to keep strokes spatially separated
            best_x = margin_x + torch.rand(batch_size, device=dev, generator=generator) * (
                width - 2.0 * margin_x
            )
            best_y = margin_y + torch.rand(batch_size, device=dev, generator=generator) * (
                height - 2.0 * margin_y
            )
            if m > 0:
                best_clearance = torch.full((batch_size,), -1.0e9, device=dev)
                for _ in range(8):
                    cand_x = margin_x + torch.rand(batch_size, device=dev, generator=generator) * (
                        width - 2.0 * margin_x
                    )
                    cand_y = margin_y + torch.rand(batch_size, device=dev, generator=generator) * (
                        height - 2.0 * margin_y
                    )
                    dx = cand_x.unsqueeze(1) - gt_x[:, :m]  # [B, m]
                    dy = cand_y.unsqueeze(1) - gt_y[:, :m]
                    dist = torch.hypot(dx, dy)
                    min_sep = 0.75 * (rad.unsqueeze(1) + placed_radii[:, :m]) + 8.0
                    clearance = (dist - min_sep).amin(dim=1)  # [B]
                    better = clearance > best_clearance
                    best_x = torch.where(better, cand_x, best_x)
                    best_y = torch.where(better, cand_y, best_y)
                    best_clearance = torch.where(better, clearance, best_clearance)
                # Accept stroke if it doesn't sit directly on top of an existing center
                non_overlapping = best_clearance > -0.35 * rad
            else:
                non_overlapping = torch.ones(batch_size, dtype=torch.bool, device=dev)

            mode, body_rgb, pat_rgb = self._prepare_color_args(s_idx, generator=generator)
            next_target = composite_shape(
                canvas_rgb=target,
                shape_rgba=self.textures[s_idx],
                x=best_x,
                y=best_y,
                scale=scale,
                rotation=rot,
                use_original_color=mode,
                color_rgb=body_rgb,
                pattern_rgb=pat_rgb,
                sampling="bilinear",
            )

            # Exact perceptual error gain introduced by this stroke (reusing previous error sum)
            next_err_sum = pixel_error(
                canvas, next_target, luma_weight=self.luma_weight, use_oklab=self.use_oklab
            ).sum(dim=(1, 2, 3))
            # Positive gain = error reduction when painting this stroke onto `canvas`
            stroke_gain = (next_err_sum - cur_err_sum).clamp(min=0.0)
            keep = non_overlapping & (stroke_gain > 0.5)

            target = torch.where(keep.view(batch_size, 1, 1, 1), next_target, target)
            cur_err_sum = torch.where(keep, next_err_sum, cur_err_sum)
            gt_x[:, m] = best_x
            gt_y[:, m] = best_y
            gt_scale[:, m] = scale
            gt_rot[:, m] = rot
            gt_idx[:, m] = s_idx
            gt_gain[:, m] = torch.where(keep, stroke_gain, torch.zeros_like(stroke_gain))
            gt_valid[:, m] = keep
            placed_radii[:, m] = torch.where(keep, rad, torch.zeros_like(rad))

        # Optional mild photographic noise augmentation on target for sim-to-real robustness
        if self.noise_std > 0.0 and self.noise_prob > 0.0:
            apply_noise = (
                torch.rand(batch_size, 1, 1, 1, device=dev, generator=generator) < self.noise_prob
            )
            noise = (
                torch.randn(target.shape, device=dev, dtype=target.dtype, generator=generator)
                * self.noise_std
            )
            target = torch.where(apply_noise, (target + noise).clamp(0.0, 1.0), target)

        return SyntheticBatch(
            target=target,
            canvas=canvas,
            x=gt_x,
            y=gt_y,
            scale=gt_scale,
            rotation=gt_rot,
            shape_index=gt_idx,
            gain=gt_gain,
            valid=gt_valid,
        )
