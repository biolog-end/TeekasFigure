"""Differentiable 2D shape compositor and perceptual error matching WGSL shaders.

With `sampling="nearest"` it matches pixel-for-pixel both `src/gpu/shaders/composite.wgsl`
(`FilterMode::Nearest`) and `src/gpu/shaders/mse_eval.wgsl` (`textureLoad` + `color_error` /
`lab_error`). `sampling="bilinear"` is the differentiable approximation.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def color_error(diff: torch.Tensor, luma_weight: float = 1.0) -> torch.Tensor:
    """Per-pixel squared color error matching `color_error` in `mse_eval.wgsl`.

    Args:
        diff: RGB difference tensor `[B, 3, H, W]` in `[-1, 1]`.
        luma_weight: BT.709 luma weight; `<= 0` uses plain RGB squared error.

    Returns:
        Per-pixel error map `[B, 1, H, W]`.
    """
    if luma_weight <= 0.0:
        return (diff * diff).sum(dim=1, keepdim=True)

    r = diff[:, 0:1]
    g = diff[:, 1:2]
    b = diff[:, 2:3]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    inv_w = 1.0 / (luma_weight + 2.0)
    return 3.0 * ((luma_weight * inv_w) * (y * y) + inv_w * (cb * cb + cr * cr))


def srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    """Exact port of `srgb_to_linear` in `mse_eval.wgsl`."""
    e = rgb.clamp(0.0, 1.0)
    low = e / 12.92
    # Avoid NaN backward gradients when base <= 0 inside unused branch
    high_base = ((e + 0.055) / 1.055).clamp(min=1.0e-12)
    high = torch.pow(high_base, 2.4)
    return torch.where(e > 0.04045, high, low)


def oklab(rgb: torch.Tensor) -> torch.Tensor:
    """Exact port of `oklab` in `mse_eval.wgsl` on `[B, 3, H, W]` sRGB tensors."""
    lin = srgb_to_linear(rgb)
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_root = torch.pow(l.clamp(min=1.0e-12), 1.0 / 3.0)
    m_root = torch.pow(m.clamp(min=1.0e-12), 1.0 / 3.0)
    s_root = torch.pow(s.clamp(min=1.0e-12), 1.0 / 3.0)

    L = 0.2104542553 * l_root + 0.7936177850 * m_root - 0.0040720468 * s_root
    A = 1.9779984951 * l_root - 2.4285922050 * m_root + 0.4505937099 * s_root
    B_ch = 0.0259040371 * l_root + 0.7827717662 * m_root - 0.8086757660 * s_root
    return torch.cat([L, A, B_ch], dim=1)


def lab_error(diff_lab: torch.Tensor, luma_weight: float = 1.0) -> torch.Tensor:
    """Exact port of `lab_error` in `mse_eval.wgsl` on `[B, 3, H, W]` OKLab diffs."""
    inv_w = 1.0 / (luma_weight + 2.0)
    dL, da, db = diff_lab[:, 0:1], diff_lab[:, 1:2], diff_lab[:, 2:3]
    return 6.0 * ((luma_weight * inv_w) * (dL * dL) + inv_w * (da * da + db * db))


def pixel_error(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    luma_weight: float = 1.0,
    use_oklab: bool = False,
) -> torch.Tensor:
    """Per-pixel error between RGB tensors `a` and `b` (`[B, 3, H, W]`)."""
    if use_oklab:
        return lab_error(oklab(a) - oklab(b), luma_weight=luma_weight)
    return color_error(a - b, luma_weight=luma_weight)


def build_proposal_input(
    target: torch.Tensor,
    canvas: torch.Tensor,
    *,
    luma_weight: float = 1.0,
    use_oklab: bool = False,
    metric_plane: bool = False,
    tinted: Optional[bool] = None,
) -> torch.Tensor:
    """Construct the input tensor `[B, 10..12, H, W]` for MobPainter.

    Channels:
        0..2: target RGB `[0, 1]`
        3..5: canvas RGB `[0, 1]`
        6..8: target - canvas `[-1, 1]`
        9:    perceptual_error(canvas, target) from `mse_eval.wgsl`
        10:   with `metric_plane`, 1 when channel 9 is OKLab, 0 when BT.709
        11:   with `tinted` given, 1 for tinted brushes, 0 for original colors
    """
    residual = target - canvas
    err = pixel_error(canvas, target, luma_weight=luma_weight, use_oklab=use_oklab)
    planes = [target, canvas, residual, err]
    if metric_plane:
        planes.append(torch.full_like(err, 1.0 if use_oklab else 0.0))
    if tinted is not None:
        planes.append(torch.full_like(err, 1.0 if tinted else 0.0))
    return torch.cat(planes, dim=1)


def rgb2hsv(c: torch.Tensor) -> torch.Tensor:
    """Branchless IQ-style RGB->HSV matching `composite.wgsl` on `[B, 3, H, W]`."""
    r, g, b = c[:, 0:1], c[:, 1:2], c[:, 2:3]
    step_bg = (g >= b).to(c.dtype)
    p_x = torch.lerp(b, g, step_bg)
    p_y = torch.lerp(g, b, step_bg)
    p_z = torch.lerp(torch.full_like(r, -1.0), torch.zeros_like(r), step_bg)
    p_w = torch.lerp(torch.full_like(r, 2.0 / 3.0), torch.full_like(r, -1.0 / 3.0), step_bg)

    step_pr = (r >= p_x).to(c.dtype)
    q_x = torch.lerp(p_x, r, step_pr)
    q_y = p_y
    q_z = torch.lerp(p_w, p_z, step_pr)
    q_w = torch.lerp(r, p_x, step_pr)

    d = q_x - torch.minimum(q_w, q_y)
    e = 1.0e-10
    h = torch.abs(q_z + (q_w - q_y) / (6.0 * d + e))
    s = d / (q_x + e)
    v = q_x
    return torch.cat([h, s, v], dim=1)


def hsv2rgb(c: torch.Tensor) -> torch.Tensor:
    """Branchless HSV->RGB matching `composite.wgsl` on `[B, 3, H, W]`."""
    h, s, v = c[:, 0:1], c[:, 1:2], c[:, 2:3]
    k = torch.tensor([1.0, 2.0 / 3.0, 1.0 / 3.0], device=c.device, dtype=c.dtype).view(
        1, 3, 1, 1
    )
    p = torch.abs(torch.frac(h + k) * 6.0 - 3.0)
    return v * torch.lerp(torch.ones_like(p), (p - 1.0).clamp(0.0, 1.0), s)


def evolve_original_color(
    rgb: torch.Tensor,
    hue_shift: Optional[torch.Tensor] = None,
    saturation_scale: Optional[torch.Tensor] = None,
    brightness_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply HSV evolution matching `evolve_original_color` in `composite.wgsl`."""
    if hue_shift is None and saturation_scale is None and brightness_scale is None:
        return rgb
    B = rgb.shape[0]
    h_s = (
        torch.zeros(B, device=rgb.device, dtype=rgb.dtype)
        if hue_shift is None
        else hue_shift.to(device=rgb.device, dtype=rgb.dtype)
    )
    s_s = (
        torch.ones(B, device=rgb.device, dtype=rgb.dtype)
        if saturation_scale is None
        else saturation_scale.to(device=rgb.device, dtype=rgb.dtype)
    )
    b_s = (
        torch.ones(B, device=rgb.device, dtype=rgb.dtype)
        if brightness_scale is None
        else brightness_scale.to(device=rgb.device, dtype=rgb.dtype)
    )
    neutral = (h_s == 0.0) & (s_s == 1.0) & (b_s == 1.0)
    if bool(neutral.all()):
        return rgb

    hsv = rgb2hsv(rgb)
    h = torch.frac(hsv[:, 0:1] + h_s.view(B, 1, 1, 1))
    s = (hsv[:, 1:2] * s_s.view(B, 1, 1, 1)).clamp(0.0, 1.0)
    v = (hsv[:, 2:3] * b_s.view(B, 1, 1, 1)).clamp(0.0, 1.0)
    evolved = hsv2rgb(torch.cat([h, s, v], dim=1))
    return torch.where(neutral.view(B, 1, 1, 1), rgb, evolved)


def _as_batch_tensor(
    value: Optional[torch.Tensor | float],
    batch_size: int,
    default: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if value is None:
        return torch.full((batch_size,), default, device=device, dtype=dtype)
    if isinstance(value, (int, float)):
        return torch.full((batch_size,), float(value), device=device, dtype=dtype)
    t = value.to(device=device, dtype=dtype)
    if t.ndim == 0:
        return t.expand(batch_size)
    return t.reshape(batch_size)


_PIXEL_GRID_CACHE: dict[Tuple[int, int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_pixel_grid(
    canvas_h: int, canvas_w: int, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (canvas_h, canvas_w, device, dtype)
    cached = _PIXEL_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    px = torch.arange(canvas_w, device=device, dtype=dtype) + 0.5
    py = torch.arange(canvas_h, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(py, px, indexing="ij")
    if len(_PIXEL_GRID_CACHE) < 32:
        _PIXEL_GRID_CACHE[key] = (grid_y, grid_x)
    return grid_y, grid_x


def render_shape_layer(
    shape_rgba: torch.Tensor,
    canvas_h: int,
    canvas_w: int,
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    *,
    scale_y: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor | float] = 1.0,
    use_original_color: Optional[torch.Tensor | float] = 1.0,
    color_rgb: Optional[torch.Tensor] = None,
    pattern_rgb: Optional[torch.Tensor] = None,
    hue_shift: Optional[torch.Tensor] = None,
    saturation_scale: Optional[torch.Tensor] = None,
    brightness_scale: Optional[torch.Tensor] = None,
    sampling: str = "bilinear",
    shape_resolution: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rasterize a batch of transformed shapes onto a `(canvas_h, canvas_w)` grid.

    Args:
        shape_rgba: `[B, 4, S, S]` shape textures in `[0, 1]`.
        canvas_h, canvas_w: Output canvas dimensions in pixels.
        x, y: `[B]` candidate center in pixel coordinates.
        scale: `[B]` scale factor along local X axis (`shape_size_x = scale * S`).
        rotation: `[B]` rotation angle in radians.
        scale_y: Optional `[B]` local Y scale (defaults to `scale`).
        alpha: `[B]` or float candidate opacity in `[0, 1]`.
        use_original_color: `[B]` or float (`0` tinted, `1` original, `2` two-tone).
        color_rgb: `[B, 3]` RGB for tinted mode or two-tone body dye.
        pattern_rgb: `[B, 3]` RGB for two-tone pattern dye.
        sampling: `"bilinear"` (differentiable) or `"nearest"` (matches the app's
            `composite.wgsl` and `mse_eval.wgsl`).
        shape_resolution: Override `shape_res` (defaults to `shape_rgba.shape[-1]`).

    Returns:
        `(out_color [B, 3, H, W], final_alpha [B, 1, H, W])`.
    """
    B, C, S_h, S_w = shape_rgba.shape
    if C != 4 or S_h != S_w:
        raise ValueError(f"Expected shape_rgba [B, 4, S, S], got {tuple(shape_rgba.shape)}")

    device = shape_rgba.device
    dtype = shape_rgba.dtype
    s_res = float(S_w if shape_resolution is None else shape_resolution)

    x_t = _as_batch_tensor(x, B, 0.0, device, dtype)
    y_t = _as_batch_tensor(y, B, 0.0, device, dtype)
    sx_t = _as_batch_tensor(scale, B, 1.0, device, dtype).clamp(min=1.0e-6)
    sy_t = sx_t if scale_y is None else _as_batch_tensor(scale_y, B, 1.0, device, dtype).clamp(min=1.0e-6)
    rot_t = _as_batch_tensor(rotation, B, 0.0, device, dtype)
    alpha_t = _as_batch_tensor(alpha, B, 1.0, device, dtype)
    mode_t = _as_batch_tensor(use_original_color, B, 1.0, device, dtype)

    # Fragment / pixel centers at (px + 0.5, py + 0.5) matching WGSL @builtin(position).xy
    grid_y, grid_x = _get_pixel_grid(canvas_h, canvas_w, device, dtype)  # [H, W]

    delta_x = grid_x.unsqueeze(0) - x_t.view(B, 1, 1)
    delta_y = grid_y.unsqueeze(0) - y_t.view(B, 1, 1)

    cos_r = torch.cos(-rot_t).view(B, 1, 1)
    sin_r = torch.sin(-rot_t).view(B, 1, 1)
    local_x = delta_x * cos_r - delta_y * sin_r
    local_y = delta_x * sin_r + delta_y * cos_r

    u = local_x / (sx_t.view(B, 1, 1) * s_res) + 0.5
    v = local_y / (sy_t.view(B, 1, 1) * s_res) + 0.5

    in_bounds = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)  # [B, H, W]

    if sampling == "bilinear":
        # With align_corners=False, normalized coord g = 2*u - 1 maps to texel u*S - 0.5,
        # matching WebGPU textureSample(FilterMode::Linear, ClampToEdge) exactly.
        grid = torch.stack([2.0 * u - 1.0, 2.0 * v - 1.0], dim=-1)  # [B, H, W, 2]
        sampled = F.grid_sample(
            shape_rgba,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # [B, 4, H, W]
    elif sampling == "nearest":
        # Exact port of `mse_eval.wgsl` lines 225-231: clamp(i32(u * shape_res), 0, S-1)
        tex_x = torch.clamp(torch.floor(u * s_res).to(torch.long), 0, S_w - 1)
        tex_y = torch.clamp(torch.floor(v * s_res).to(torch.long), 0, S_h - 1)
        batch_idx = torch.arange(B, device=device, dtype=torch.long).view(B, 1, 1)
        # shape_rgba: [B, 4, S, S] -> gather [B, H, W, 4] -> permute [B, 4, H, W]
        sampled = (
            shape_rgba.permute(0, 2, 3, 1)[batch_idx, tex_y, tex_x]
            .permute(0, 3, 1, 2)
            .contiguous()
        )
    else:
        raise ValueError(f"Unknown sampling mode: {sampling!r} (expected 'bilinear' or 'nearest')")

    in_bounds_f = in_bounds.unsqueeze(1).to(dtype)
    final_alpha = sampled[:, 3:4] * alpha_t.view(B, 1, 1, 1) * in_bounds_f

    # Color mode dispatch (matches composite.wgsl lines 144-153 & mse_eval.wgsl lines 244-253)
    body_c = (
        torch.ones((B, 3, 1, 1), device=device, dtype=dtype)
        if color_rgb is None
        else color_rgb.to(device=device, dtype=dtype).view(B, 3, 1, 1)
    )
    pat_c = (
        torch.ones((B, 3, 1, 1), device=device, dtype=dtype)
        if pattern_rgb is None
        else pattern_rgb.to(device=device, dtype=dtype).view(B, 3, 1, 1)
    )

    is_two_tone = (mode_t > 1.5).view(B, 1, 1, 1)
    is_orig = ((mode_t > 0.5) & (mode_t <= 1.5)).view(B, 1, 1, 1)

    two_tone_color = sampled[:, 0:1] * body_c + sampled[:, 1:2] * pat_c
    orig_color = evolve_original_color(
        sampled[:, 0:3],
        hue_shift=hue_shift,
        saturation_scale=saturation_scale,
        brightness_scale=brightness_scale,
    )
    tinted_color = body_c * sampled[:, 0:1]

    out_color = torch.where(
        is_two_tone,
        two_tone_color,
        torch.where(is_orig, orig_color, tinted_color),
    )
    out_color = out_color * in_bounds_f
    return out_color, final_alpha


def composite_shape(
    canvas_rgb: torch.Tensor,
    shape_rgba: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    *,
    scale_y: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor | float] = 1.0,
    use_original_color: Optional[torch.Tensor | float] = 1.0,
    color_rgb: Optional[torch.Tensor] = None,
    pattern_rgb: Optional[torch.Tensor] = None,
    hue_shift: Optional[torch.Tensor] = None,
    saturation_scale: Optional[torch.Tensor] = None,
    brightness_scale: Optional[torch.Tensor] = None,
    sampling: str = "bilinear",
    shape_resolution: Optional[float] = None,
    quantize_u8: bool = False,
) -> torch.Tensor:
    """Alpha-blend a batch of shapes over `canvas_rgb` (`[B, 3, H, W]`).

    Matches `CompositePipeline` (`SrcAlpha`, `OneMinusSrcAlpha`) and `mse_eval.wgsl` line 256.
    """
    _, _, H, W = canvas_rgb.shape
    out_color, final_alpha = render_shape_layer(
        shape_rgba=shape_rgba,
        canvas_h=H,
        canvas_w=W,
        x=x,
        y=y,
        scale=scale,
        rotation=rotation,
        scale_y=scale_y,
        alpha=alpha,
        use_original_color=use_original_color,
        color_rgb=color_rgb,
        pattern_rgb=pattern_rgb,
        hue_shift=hue_shift,
        saturation_scale=saturation_scale,
        brightness_scale=brightness_scale,
        sampling=sampling,
        shape_resolution=shape_resolution,
    )
    composited = out_color * final_alpha + canvas_rgb * (1.0 - final_alpha)
    if quantize_u8:
        composited = torch.round(composited.clamp(0.0, 1.0) * 255.0) / 255.0
    return composited


def solve_tinted_color(
    canvas_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    shape_rgba: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    *,
    scale_y: Optional[torch.Tensor] = None,
    sampling: str = "nearest",
) -> torch.Tensor:
    """`[B, 3]` color of an opaque tinted stroke that minimizes the squared error, clamped
    to `[0, 1]`: the unpinned first round of `solve_paint` in `mse_eval.wgsl`."""
    _, _, H, W = canvas_rgb.shape
    shade, mask = render_shape_layer(
        shape_rgba, H, W, x, y, scale, rotation, scale_y=scale_y, use_original_color=0.0, sampling=sampling
    )
    ml = mask * shade
    num = (ml * (target_rgb - (1.0 - mask) * canvas_rgb)).sum(dim=(2, 3))
    den = (ml * ml).sum(dim=(2, 3)).clamp(min=1.0e-6)
    return (num / den).clamp(0.0, 1.0)


def eval_delta_error(
    canvas_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    shape_rgba: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    *,
    scale_y: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor | float] = 1.0,
    use_original_color: Optional[torch.Tensor | float] = 1.0,
    color_rgb: Optional[torch.Tensor] = None,
    pattern_rgb: Optional[torch.Tensor] = None,
    hue_shift: Optional[torch.Tensor] = None,
    saturation_scale: Optional[torch.Tensor] = None,
    brightness_scale: Optional[torch.Tensor] = None,
    importance: Optional[torch.Tensor] = None,
    luma_weight: float = 1.0,
    use_oklab: bool = False,
    sampling: str = "nearest",
    shape_resolution: Optional[float] = None,
) -> torch.Tensor:
    """Compute exact delta error (negative = improvement) matching `mse_eval.wgsl::eval_mse`.

    Args:
        canvas_rgb: `[B, 3, H, W]` current canvas.
        target_rgb: `[B, 3, H, W]` target image.
        importance: Optional `[B, 1, H, W]` or `[1, 1, H, W]` per-pixel weights (default 1.0).

    Returns:
        `[B]` total delta error per candidate (identical sign and scale to `fitness[]` in WGSL).
    """
    composited = composite_shape(
        canvas_rgb=canvas_rgb,
        shape_rgba=shape_rgba,
        x=x,
        y=y,
        scale=scale,
        rotation=rotation,
        scale_y=scale_y,
        alpha=alpha,
        use_original_color=use_original_color,
        color_rgb=color_rgb,
        pattern_rgb=pattern_rgb,
        hue_shift=hue_shift,
        saturation_scale=saturation_scale,
        brightness_scale=brightness_scale,
        sampling=sampling,
        shape_resolution=shape_resolution,
    )
    cur_err = pixel_error(canvas_rgb, target_rgb, luma_weight=luma_weight, use_oklab=use_oklab)
    new_err = pixel_error(composited, target_rgb, luma_weight=luma_weight, use_oklab=use_oklab)
    delta = new_err - cur_err
    if importance is not None:
        delta = delta * importance
    return delta.sum(dim=(1, 2, 3))
