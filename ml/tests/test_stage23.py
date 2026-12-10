"""Unit tests for Stage 2 & Stage 3 components:
1. Exact 90k rotation augmentation parity against `composite_shape` (no mirror flips).
2. Stage 3 Straight-Through Gumbel-Softmax + differentiable compositor gradient flow
   into BOTH `CanvasProposalNet` and `BrushEncoder`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from mobpainter.brushes import load_brush_set
from mobpainter.compositor import build_proposal_input, composite_shape, pixel_error
from mobpainter.config import DEFAULT_MOB_EXPORT_DIR, MobPainterConfig
from mobpainter.model import MobPainter
from mobpainter.shard_dataset import AspectBucketBatchSampler, rotate_sample_90k
from train_stage3 import TwoToneDyeSolver, select_peak_differentiable


def test_rotate_sample_90k_exact_parity() -> None:
    """Verify `rotate_sample_90k` matches rotating the composited mob canvas pixel-for-pixel."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    brush_set = load_brush_set(DEFAULT_MOB_EXPORT_DIR).to(device)

    # Pick an asymmetric mob (not circular/symmetric) to catch any flip or sign error!
    shape_idx = 10
    shape_rgba = brush_set.textures[shape_idx : shape_idx + 1]  # [1, 4, 128, 128]
    H, W = 160, 224
    canvas = torch.rand(1, 3, H, W, device=device)

    x = torch.tensor([73.25], device=device)
    y = torch.tensor([54.75], device=device)
    scale = torch.tensor([0.85], device=device)
    rot = torch.tensor([0.63], device=device)

    comp = composite_shape(
        canvas_rgb=canvas,
        shape_rgba=shape_rgba,
        x=x,
        y=y,
        scale=scale,
        rotation=rot,
        use_original_color=1.0,
        sampling="bilinear",
        quantize_u8=False,
    )

    for k in (0, 1, 2, 3):
        comp_rot_expected, canvas_rot, nx, ny, nrot = rotate_sample_90k(
            comp.squeeze(0), canvas.squeeze(0), x, y, rot, k
        )
        comp_from_rot_params = composite_shape(
            canvas_rgb=canvas_rot.unsqueeze(0),
            shape_rgba=shape_rgba,
            x=nx,
            y=ny,
            scale=scale,
            rotation=nrot,
            use_original_color=1.0,
            sampling="bilinear",
            quantize_u8=False,
        ).squeeze(0)
        max_diff = float((comp_rot_expected - comp_from_rot_params).abs().max().item())
        assert max_diff < 1.0e-5, f"rot90 k={k} mismatch: max_diff={max_diff:.2e}"
    print("[PASS] test_rotate_sample_90k_exact_parity (k=0,1,2,3 max_diff < 1e-5)")


def test_stage3_gradient_flow() -> None:
    """Verify Stage 3 differentiable rollout produces finite non-zero grads for both encoders."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = MobPainterConfig()
    brush_set = load_brush_set(DEFAULT_MOB_EXPORT_DIR).to(device)
    model = MobPainter(cfg).to(device).train()

    N = brush_set.num_brushes
    S = cfg.shape_resolution
    textures_flat = brush_set.textures.float().reshape(N, 4 * S * S).contiguous()
    dye_solver = TwoToneDyeSolver(brush_set, luma_weight=cfg.luma_weight, device=device)

    B, H, W = 2, 128, 128
    target = torch.rand(B, 3, H, W, device=device)
    canvas = torch.zeros(B, 3, H, W, device=device)

    brush_z = model.encode_brushes(brush_set.encoder_textures).float()
    x_in = build_proposal_input(target, canvas, luma_weight=cfg.luma_weight, use_oklab=cfg.oklab_scoring)
    gain, geom, query = model.canvas_net(x_in)
    sel_gain, x, y, sc, rot, sel_q = select_peak_differentiable(
        model, gain, geom, query, canvas_size=(H, W), explore_top_k=1
    )

    logits = model.match_brushes(sel_q, brush_z)
    y_soft = F.gumbel_softmax(logits, tau=0.8, hard=False, dim=-1)
    idx_hard = y_soft.argmax(dim=-1)
    y_hard = F.one_hot(idx_hard, num_classes=N).to(y_soft.dtype)
    y_st = y_hard - y_soft.detach() + y_soft

    sel_rgba = torch.matmul(y_st, textures_flat).view(B, 4, S, S)
    mode, body_rgb, pat_rgb = dye_solver.solve(target, idx_hard, x, y, sc, rot)
    new_canvas = composite_shape(
        canvas_rgb=canvas,
        shape_rgba=sel_rgba,
        x=x,
        y=y,
        scale=sc,
        rotation=rot,
        use_original_color=mode,
        color_rgb=body_rgb,
        pattern_rgb=pat_rgb,
        sampling="bilinear",
        quantize_u8=False,
    )
    loss = pixel_error(new_canvas, target, luma_weight=cfg.luma_weight).mean() + 0.1 * sel_gain.pow(2).mean()
    loss.backward()

    canvas_grad_norm = sum(
        float(p.grad.norm().item()) for p in model.canvas_net.parameters() if p.grad is not None
    )
    brush_grad_norm = sum(
        float(p.grad.norm().item()) for p in model.brush_encoder.parameters() if p.grad is not None
    )
    assert math.isfinite(canvas_grad_norm) and canvas_grad_norm > 0.0, f"Bad canvas grad: {canvas_grad_norm}"
    assert math.isfinite(brush_grad_norm) and brush_grad_norm > 0.0, f"Bad brush grad: {brush_grad_norm}"
    print(
        f"[PASS] test_stage3_gradient_flow (canvas_grad={canvas_grad_norm:.4f}, "
        f"brush_grad={brush_grad_norm:.4f})"
    )


def test_val_sampler_interleaves_groups_and_aspects() -> None:
    """Deterministic validation must alternate metrics and span aspect ratios without mixing groups."""
    shapes = (
        [(256, 448)] * 4 + [(320, 320)] * 4 + [(448, 256)] * 4
        + [(256, 448)] * 4 + [(320, 320)] * 4 + [(448, 256)] * 4
    )
    groups = [False] * 12 + [True] * 12
    sampler = AspectBucketBatchSampler(shapes, batch_size=2, shuffle=False, groups=groups)
    batches = list(sampler)
    assert len(batches) == 12
    batch_groups = []
    for b in batches:
        gs = {groups[i] for i in b}
        assert len(gs) == 1, f"Batch mixed groups: {b}"
        batch_groups.append(gs.pop())
    # First 6 batches must alternate BT.709 / OKLab and cover all 3 aspect ratios on each metric.
    assert batch_groups[:6] == [False, True, False, True, False, True], f"Bad order: {batch_groups}"
    bt_shapes = {shapes[b[0]] for b, g in zip(batches[:6], batch_groups[:6]) if not g}
    ok_shapes = {shapes[b[0]] for b, g in zip(batches[:6], batch_groups[:6]) if g}
    assert bt_shapes == {(256, 448), (320, 320), (448, 256)}
    assert ok_shapes == {(256, 448), (320, 320), (448, 256)}


if __name__ == "__main__":
    test_rotate_sample_90k_exact_parity()
    test_stage3_gradient_flow()
    test_val_sampler_interleaves_groups_and_aspects()
    print("All Stage 2/3 tests passed!")
