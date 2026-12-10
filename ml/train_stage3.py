"""Stage 3: End-to-End Differentiable Multi-Step Fine-Tuning for MobPainter.

Loads a Stage 2 Teacher-Distilled checkpoint and fine-tunes both `CanvasProposalNet`
and `BrushEncoder` directly through the WGSL-verified differentiable compositor
(`compositor.py`) over `R`-step painting rollouts using Straight-Through Gumbel-Softmax
brush selection (`q · Z^T / tau`), exact perceptual `pixel_error` loss, gain calibration,
anti-giant-fill variety regularization, and a frozen Stage 2 anchor regularizer.

Examples:
    # Local smoke test on RTX 3050 Ti (4 GB VRAM):
    py -3.10 ml/train_stage3.py --data-dir ml/data/smoke_shards --init-ckpt ml/artifacts/stage2_smoke/latest.pt --steps 25 --batch-size 2 --rollout-steps 2 --log-every 5 --val-every 10 --out ml/artifacts/stage3_smoke

    # Full Stage 3 fine-tuning on Vast.ai RTX 4090 (24 GB VRAM):
    python ml/train_stage3.py --data-dir ml/data/teacher_shards --init-ckpt ml/artifacts/stage2_v1/best.pt --steps 6000 --batch-size 12 --rollout-steps 3 --amp bf16 --lr 5e-5 --export-onnx --out ml/artifacts/stage3_v1
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from mobpainter.brushes import DYES_RGB, BrushSet, load_brush_set
from mobpainter.compositor import build_proposal_input, composite_shape, pixel_error
from mobpainter.config import DEFAULT_MOB_EXPORT_DIR, MobPainterConfig
from mobpainter.model import MobPainter
from mobpainter.shard_dataset import (
    AspectBucketBatchSampler,
    TeacherShardDataset,
    collate_teacher_batch,
    move_batch_to_device,
)
from mobpainter.synthetic import SyntheticBatch
from mobpainter.teacher import _perceptual_vec


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class TwoToneDyeSolver:
    """Analytical 16x16 vanilla Minecraft dye selector matching `BrushVariants::recolor`."""

    def __init__(
        self,
        brush_set: BrushSet,
        luma_weight: float,
        device: torch.device,
        use_oklab: bool = False,
    ) -> None:
        self.device = device
        self.luma_weight = luma_weight
        self.use_oklab = use_oklab
        self.shape_res = float(brush_set.shape_resolution)
        self.is_two_tone = torch.tensor(
            [m.is_two_tone for m in brush_set.meta], dtype=torch.bool, device=device
        )
        self.dyes_rgb = torch.from_numpy(DYES_RGB).to(device)  # [16, 3]
        self.dyes_perc = _perceptual_vec(self.dyes_rgb, luma_weight, use_oklab=use_oklab)  # [16, 3]
        self.dyes_sq = (self.dyes_perc * self.dyes_perc).sum(dim=-1)  # [16]

        P = 32
        self.patch_size = P
        self.patch_brushes = F.interpolate(
            brush_set.textures.to(device), size=(P, P), mode="bilinear", align_corners=False
        ).contiguous()
        lin = (torch.arange(P, device=device, dtype=torch.float32) + 0.5) / float(P) - 0.5
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.local_u = gx.view(1, P, P)
        self.local_v = gy.view(1, P, P)

    @torch.no_grad()
    def solve(
        self,
        target_rgb: torch.Tensor,  # [B, 3, H, W]
        shape_idx: torch.Tensor,  # [B]
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        rotation: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(mode [B], body_rgb [B, 3], pat_rgb [B, 3])`."""
        B, _, H, W = target_rgb.shape
        dev = self.device
        two_tone = self.is_two_tone[shape_idx]
        mode = torch.where(
            two_tone, torch.full((B,), 2.0, device=dev), torch.full((B,), 1.0, device=dev)
        )
        body_rgb = torch.ones(B, 3, device=dev)
        pat_rgb = torch.ones(B, 3, device=dev)

        if not bool(two_tone.any()):
            return mode, body_rgb, pat_rgb

        tt_ids = two_tone.nonzero(as_tuple=False).squeeze(-1)
        T = int(tt_ids.shape[0])
        size = (scale[tt_ids].detach() * self.shape_res).view(T, 1, 1)
        cos_r = torch.cos(rotation[tt_ids].detach()).view(T, 1, 1)
        sin_r = torch.sin(rotation[tt_ids].detach()).view(T, 1, 1)

        lx = self.local_u * size
        ly = self.local_v * size
        px = x[tt_ids].detach().view(T, 1, 1) + lx * cos_r - ly * sin_r
        py = y[tt_ids].detach().view(T, 1, 1) + lx * sin_r + ly * cos_r

        in_b = ((px >= 0.0) & (px <= float(W)) & (py >= 0.0) & (py <= float(H))).unsqueeze(1).float()
        grid = torch.stack([(2.0 * px / float(W)) - 1.0, (2.0 * py / float(H)) - 1.0], dim=-1)
        t_patch = F.grid_sample(
            target_rgb[tt_ids], grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        b_tex = self.patch_brushes[shape_idx[tt_ids]]
        mask = (b_tex[:, 3:4] >= 0.5).float() * in_b

        body_shade = b_tex[:, 0:1] * mask
        pat_shade = b_tex[:, 1:2] * mask
        b_sum = (body_shade * t_patch).sum(dim=(2, 3))
        b_sq = (body_shade * body_shade).sum(dim=(1, 2, 3))
        p_sum = (pat_shade * t_patch).sum(dim=(2, 3))
        p_sq = (pat_shade * pat_shade).sum(dim=(1, 2, 3))

        if self.use_oklab:
            b_mean = (b_sum / b_sq.clamp(min=1e-6).unsqueeze(1)).clamp(0.0, 1.0)
            p_mean = (p_sum / p_sq.clamp(min=1e-6).unsqueeze(1)).clamp(0.0, 1.0)
            b_lab = _perceptual_vec(b_mean, self.luma_weight, use_oklab=True)
            p_lab = _perceptual_vec(p_mean, self.luma_weight, use_oklab=True)
            b_cost = (b_lab.unsqueeze(1) - self.dyes_perc.unsqueeze(0)).pow(2).sum(dim=-1)
            p_cost = (p_lab.unsqueeze(1) - self.dyes_perc.unsqueeze(0)).pow(2).sum(dim=-1)
        else:
            b_sum_p = _perceptual_vec(b_sum, self.luma_weight)
            p_sum_p = _perceptual_vec(p_sum, self.luma_weight)
            b_cost = b_sq.unsqueeze(1) * self.dyes_sq.unsqueeze(0) - 2.0 * (b_sum_p @ self.dyes_perc.T)
            p_cost = p_sq.unsqueeze(1) * self.dyes_sq.unsqueeze(0) - 2.0 * (p_sum_p @ self.dyes_perc.T)

        best_b = torch.where(b_sq > 1e-6, b_cost.argmin(dim=1), torch.zeros_like(tt_ids))
        best_p = torch.where(p_sq > 1e-6, p_cost.argmin(dim=1), torch.zeros_like(tt_ids))
        body_rgb[tt_ids] = self.dyes_rgb[best_b]
        pat_rgb[tt_ids] = self.dyes_rgb[best_p]
        return mode, body_rgb, pat_rgb


def select_peak_differentiable(
    model: MobPainter,
    gain: torch.Tensor,  # [B, A, H4, W4]
    geom: torch.Tensor,  # [B, A, 5, H4, W4]
    query: torch.Tensor,  # [B, A, D, H4, W4]
    *,
    canvas_size: Tuple[int, int],
    explore_top_k: int = 1,
    nms_kernel: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select one NMS peak per batch element while keeping `(gain, x, y, scale, rot, query)` differentiable."""
    B, A, H4, W4 = gain.shape
    D = query.shape[2]
    stride = float(model.cfg.stride)
    hw = H4 * W4

    with torch.no_grad():
        if nms_kernel > 1:
            pad = nms_kernel // 2
            pooled = F.max_pool2d(gain, kernel_size=nms_kernel, stride=1, padding=pad)
            is_peak = gain >= (pooled - 1.0e-7)
            scores = torch.where(is_peak, gain, torch.full_like(gain, -1.0e9))
        else:
            scores = gain
        flat_scores = scores.reshape(B, A * hw)
        k = min(max(1, explore_top_k), flat_scores.shape[1])
        top_vals, top_idx = torch.topk(flat_scores, k=k, dim=1)  # [B, k]
        if k > 1:
            # 70% greedy top-1, 30% softmax sample over top-k peaks for multi-peak exploration
            probs = F.softmax(top_vals.float(), dim=-1)
            sampled_col = torch.multinomial(probs, num_samples=1).squeeze(1)
            use_greedy = torch.rand(B, device=gain.device) < 0.70
            pick_col = torch.where(use_greedy, torch.zeros_like(sampled_col), sampled_col)
            flat_idx = top_idx[torch.arange(B, device=gain.device), pick_col]
        else:
            flat_idx = top_idx[:, 0]

        anchor_idx = flat_idx // hw
        rem = flat_idx % hw
        row_idx = rem // W4
        col_idx = rem % W4

    # Differentiable gather at chosen (anchor_idx, row_idx, col_idx)
    b_idx = torch.arange(B, device=gain.device)
    sel_gain = gain[b_idx, anchor_idx, row_idx, col_idx]  # [B]
    sel_geom = geom[b_idx, anchor_idx, :, row_idx, col_idx]  # [B, 5]
    sel_query = query[b_idx, anchor_idx, :, row_idx, col_idx]  # [B, D]

    x = (col_idx.float() + 0.5 + sel_geom[:, 0]) * stride
    y = (row_idx.float() + 0.5 + sel_geom[:, 1]) * stride
    x = x.clamp(0.0, float(canvas_size[1]))
    y = y.clamp(0.0, float(canvas_size[0]))

    base_log_s = model.canvas_net.anchor_log_scales[anchor_idx]
    scale = torch.exp(base_log_s + sel_geom[:, 2]).clamp(model.cfg.scale_min, model.cfg.scale_max)
    # Safe atan2: `sel_geom[:, 3:5]` is L2-normalized in `CanvasProposalNet`
    rotation = torch.atan2(sel_geom[:, 4], sel_geom[:, 3])
    return sel_gain, x, y, scale, rotation, sel_query


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 Differentiable Multi-Step Fine-Tuning for MobPainter.")
    p.add_argument(
        "--data-dir", type=Path, nargs="+", required=True, help="Directories containing Stage 2 train/val shards"
    )
    p.add_argument("--mob-dir", type=Path, default=DEFAULT_MOB_EXPORT_DIR)
    p.add_argument("--init-ckpt", type=Path, required=True, help="Stage 2 checkpoint to initialize & anchor")
    p.add_argument("--resume", type=Path, default=None, help="Stage 3 checkpoint to resume")
    p.add_argument("--out", type=Path, default=ML_DIR / "artifacts" / "stage3")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=3, help="Differentiable strokes per rollout")
    p.add_argument("--val-rollout-steps", type=int, default=4, help="Greedy strokes for validation metric")
    p.add_argument("--explore-top-k", type=int, default=4, help="Top-K NMS peak exploration during train")
    p.add_argument("--gumbel-tau-start", type=float, default=1.0)
    p.add_argument("--gumbel-tau-end", type=float, default=0.35)
    p.add_argument("--lr", type=float, default=5.0e-5)
    p.add_argument("--min-lr", type=float, default=5.0e-6)
    p.add_argument("--brush-lr-mult", type=float, default=0.35)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=1.5)
    p.add_argument("--amp", choices=["fp16", "bf16", "none"], default="fp16")
    p.add_argument("--paint-weight", type=float, default=20.0, help="Direct perceptual error loss weight")
    p.add_argument("--gain-cal-weight", type=float, default=0.5, help="Gain head self-calibration weight")
    p.add_argument("--anchor-weight", type=float, default=0.25, help="Frozen Stage 2 dense anchor weight")
    p.add_argument("--variety-weight", type=float, default=0.20, help="Anti-giant-fill & brush diversity weight")
    p.add_argument("--scale-soft-cap", type=float, default=2.0, help="Soft penalty threshold for large strokes")
    p.add_argument("--detach-rollout", action="store_true", help="Detach canvas between rollout steps (lower VRAM)")
    p.add_argument("--num-workers", type=int, default=0, help="Training loader workers (decode PNG canvases)")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--max-val-batches", type=int, default=12)
    p.add_argument("--oklab", action="store_true", help="Fine-tune with exact OKLab perceptual error")
    p.add_argument(
        "--metric-input",
        action="store_true",
        help="One model for both metrics: each shard's metric scores its batches and feeds a flag plane",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-onnx", action="store_true")
    return p.parse_args()


def _infinite_loader(loader: DataLoader) -> Iterator[SyntheticBatch]:
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def evaluate_stage3_rollout(
    model: MobPainter,
    brush_set: BrushSet,
    dye_solvers: Dict[bool, TwoToneDyeSolver],
    val_loader: DataLoader,
    *,
    rollout_steps: int,
    max_batches: int,
    luma_weight: float,
    use_oklab: bool,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate greedy multi-step painting quality with exact u8 quantization (`composite.wgsl`).

    A model with a metric input scores each batch in that batch's metric, others in `use_oklab`."""
    was_training = model.training
    model.eval()

    textures = brush_set.textures.to(device)
    brush_z = model.encode_brushes(brush_set.encoder_textures.to(device))

    init_e_by_metric: Dict[bool, float] = {}
    final_e_by_metric: Dict[bool, float] = {}
    step1_de_sum = 0.0
    improved_cnt = 0
    total_strokes = 0
    scale_sum = 0.0
    unique_brushes: set[int] = set()
    n_samples = 0

    for bi, vb_cpu in enumerate(val_loader):
        if bi >= max_batches:
            break
        vb = move_batch_to_device(vb_cpu, device)
        target = vb.target.float()
        canvas = vb.canvas.float()
        B, _, H, W = target.shape
        n_samples += B
        oklab = vb.oklab if model.cfg.metric_input else use_oklab

        init_e = pixel_error(canvas, target, luma_weight=luma_weight, use_oklab=oklab).sum(dim=(1, 2, 3))
        init_e_by_metric[oklab] = init_e_by_metric.get(oklab, 0.0) + float(init_e.sum().item())
        cur_e = init_e

        for r in range(rollout_steps):
            x_in = build_proposal_input(
                target, canvas, luma_weight=luma_weight, use_oklab=oklab, metric_plane=model.cfg.metric_input
            )
            gain, geom, query = model.canvas_net(x_in)
            _, x, y, sc, rot, sel_q = select_peak_differentiable(
                model, gain, geom, query, canvas_size=(H, W), explore_top_k=1, nms_kernel=3
            )
            logits = model.match_brushes(sel_q, brush_z)
            shape_idx = logits.argmax(dim=-1)
            mode, body_rgb, pat_rgb = dye_solvers[oklab].solve(target, shape_idx, x, y, sc, rot)

            new_canvas = composite_shape(
                canvas_rgb=canvas,
                shape_rgba=textures[shape_idx],
                x=x,
                y=y,
                scale=sc,
                rotation=rot,
                use_original_color=mode,
                color_rgb=body_rgb,
                pattern_rgb=pat_rgb,
                sampling="bilinear",
                quantize_u8=True,
            )
            new_e = pixel_error(new_canvas, target, luma_weight=luma_weight, use_oklab=oklab).sum(dim=(1, 2, 3))
            de = new_e - cur_e
            if r == 0:
                step1_de_sum += float((-de).sum().item())
            improved_cnt += int((de < 0.0).sum().item())
            total_strokes += B
            scale_sum += float(sc.sum().item())
            unique_brushes.update(int(i) for i in shape_idx.cpu().tolist())

            canvas = new_canvas
            cur_e = new_e

        final_e_by_metric[oklab] = final_e_by_metric.get(oklab, 0.0) + float(cur_e.sum().item())

    if was_training:
        model.train()

    per_metric_red = {
        m: (init_e_by_metric[m] - final_e_by_metric[m]) / max(init_e_by_metric[m], 1.0e-6)
        for m in init_e_by_metric
    }
    reduction_pct = (
        sum(per_metric_red.values()) / float(len(per_metric_red)) if per_metric_red else 0.0
    )
    out = {
        "val_rollout_dE_pct": float(reduction_pct),
        "val_step1_gain": float(step1_de_sum / max(1, n_samples)),
        "val_improved_frac": float(improved_cnt / max(1, total_strokes)),
        "val_mean_scale": float(scale_sum / max(1, total_strokes)),
        "val_unique_brushes": float(len(unique_brushes)),
    }
    if False in per_metric_red:
        out["val_bt709_dE_pct"] = float(per_metric_red[False])
    if True in per_metric_red:
        out["val_oklab_dE_pct"] = float(per_metric_red[True])
    return out


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = MobPainterConfig(
        mob_export_dir=args.mob_dir, oklab_scoring=args.oklab, in_channels=11 if args.metric_input else 10
    )
    # Without a metric input every batch is scored in the one metric of the run.
    metric_of = (lambda b: b.oklab) if cfg.metric_input else (lambda b: cfg.oklab_scoring)
    brush_set = load_brush_set(
        args.mob_dir,
        shape_resolution=cfg.shape_resolution,
        encoder_resolution=cfg.brush_encoder_size,
        preserve_color=True,
    ).to(device)
    N = brush_set.num_brushes
    S = cfg.shape_resolution
    textures_flat = brush_set.textures.float().reshape(N, 4 * S * S).contiguous()
    dye_solvers = {
        oklab: TwoToneDyeSolver(brush_set, luma_weight=cfg.luma_weight, device=device, use_oklab=oklab)
        for oklab in ((False, True) if cfg.metric_input else (cfg.oklab_scoring,))
    }

    train_ds = TeacherShardDataset(args.data_dir, split="train", augment_rot90=True)
    val_ds = TeacherShardDataset(args.data_dir, split="val", augment_rot90=False)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=AspectBucketBatchSampler(
            train_ds.shapes, batch_size=args.batch_size, shuffle=True, seed=args.seed, groups=train_ds.metrics
        ),
        collate_fn=collate_teacher_batch,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=AspectBucketBatchSampler(
            val_ds.shapes, batch_size=args.batch_size, shuffle=False, seed=args.seed, groups=val_ds.metrics
        ),
        collate_fn=collate_teacher_batch,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = MobPainter(cfg).to(device)
    init_ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
    model.load_weights(init_ckpt["model"])
    print(f"Loaded Stage 2 base checkpoint from {args.init_ckpt} (step={init_ckpt.get('step', '?')})")

    # Frozen Stage 2 reference copy for dense trust-region anchor regularization
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        ref_brush_z = ref_model.encode_brushes(brush_set.encoder_textures).float()

    canvas_params = list(model.canvas_net.parameters()) + [model.logit_scale]
    brush_params = list(model.brush_encoder.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": canvas_params, "lr": args.lr, "lr_mult": 1.0},
            {"params": brush_params, "lr": args.lr * args.brush_lr_mult, "lr_mult": args.brush_lr_mult},
        ],
        weight_decay=args.weight_decay,
    )

    use_amp = device.type == "cuda" and args.amp != "none"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    start_step = 0
    best_rollout_pct = -1e9
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        best_rollout_pct = float(ckpt.get("best_rollout_pct", -1e9))
        print(f"Resumed Stage 3 from {args.resume} at step {start_step}")

    metrics_path = args.out / "metrics.jsonl"
    train_iter = _infinite_loader(train_loader)
    print(
        f"Stage 3 Differentiable Rollout | device={device} | amp={args.amp} | "
        f"rollout={args.rollout_steps} | batch={args.batch_size} | steps={args.steps} | out={args.out}"
    )

    t_start = time.perf_counter()
    t_window = t_start
    window_steps = 0
    running: Dict[str, float] = {}

    for step in range(start_step, args.steps):
        frac = float(step) / float(max(1, args.steps - 1))
        lr = cosine_lr(
            step,
            args.steps,
            base_lr=args.lr,
            warmup_steps=min(args.warmup_steps, max(1, args.steps // 10)),
            min_lr=args.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

        # Anneal Gumbel-Softmax temperature smoothly from soft exploration to crisp brush picks
        gumbel_tau = args.gumbel_tau_start * ((args.gumbel_tau_end / args.gumbel_tau_start) ** frac)

        batch = move_batch_to_device(next(train_iter), device)
        target = batch.target.float()
        canvas = batch.canvas.float()
        B, _, H, W = target.shape

        model.train()
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            brush_z = model.encode_brushes(brush_set.encoder_textures)
        brush_z_f32 = brush_z.float()

        loss_paint_acc = torch.zeros((), device=device)
        loss_gain_cal_acc = torch.zeros((), device=device)
        loss_variety_acc = torch.zeros((), device=device)
        loss_anchor_acc = torch.zeros((), device=device)

        oklab = metric_of(batch)
        init_err_total = pixel_error(
            canvas, target, luma_weight=cfg.luma_weight, use_oklab=oklab
        ).sum(dim=(1, 2, 3))
        cur_err_total = init_err_total
        improved_step_frac = 0.0
        mean_scale_acc = 0.0

        for r in range(args.rollout_steps):
            x_in = build_proposal_input(
                target, canvas, luma_weight=cfg.luma_weight, use_oklab=oklab, metric_plane=cfg.metric_input
            )
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                gain, geom, query = model.canvas_net(x_in)

            # Cast dense outputs to fp32 for numerically stable Gumbel-Softmax + grid_sample + OKLab/YCbCr
            gain_f = gain.float()
            geom_f = geom.float()
            query_f = query.float()

            # Dense anchor against frozen Stage 2 model on step 0 to preserve full heatmap quality
            if r == 0 and args.anchor_weight > 0.0:
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                        r_gain, _, r_query = ref_model.canvas_net(x_in)
                    r_gain_f = r_gain.float()
                    r_query_f = r_query.float()
                anchor_gain = F.smooth_l1_loss(gain_f, r_gain_f, beta=0.5)
                anchor_query = (1.0 - (query_f * r_query_f).sum(dim=2)).mean()
                anchor_brush = (1.0 - (brush_z_f32 * ref_brush_z).sum(dim=-1)).mean()
                loss_anchor_acc = anchor_gain + 0.5 * anchor_query + 0.5 * anchor_brush

            sel_gain, x, y, sc, rot, sel_q = select_peak_differentiable(
                model,
                gain_f,
                geom_f,
                query_f,
                canvas_size=(H, W),
                explore_top_k=args.explore_top_k,
                nms_kernel=3,
            )

            # Straight-Through Gumbel-Softmax brush matching (`q · Z^T / tau`)
            logits = model.match_brushes(sel_q, brush_z_f32)  # [B, N]
            y_soft = F.gumbel_softmax(logits, tau=gumbel_tau, hard=False, dim=-1)
            idx_hard = y_soft.argmax(dim=-1)
            y_hard = F.one_hot(idx_hard, num_classes=N).to(y_soft.dtype)
            y_st = y_hard - y_soft.detach() + y_soft  # Exact 1-hot forward, smooth backward!

            # [B, N] @ [N, 4*S*S] -> [B, 4, S, S]
            sel_rgba = torch.matmul(y_st, textures_flat).view(B, 4, S, S)

            # Analytical 16x16 vanilla dye selection for two-tone tropical fish (detached dye RGB)
            mode, body_rgb, pat_rgb = dye_solvers[oklab].solve(target, idx_hard, x, y, sc, rot)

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

            new_err_map = pixel_error(
                new_canvas, target, luma_weight=cfg.luma_weight, use_oklab=oklab
            )
            new_err_total = new_err_map.sum(dim=(1, 2, 3))
            delta_e = new_err_total - cur_err_total.detach()  # Negative = improvement!

            # Normalize painting loss by number of pixels; detaching cur_err_total ensures
            # every rollout step minimizes both immediate error E_{r+1} and downstream errors E_{>r+1}.
            loss_paint_acc = loss_paint_acc + (delta_e / float(H * W)).mean()

            # Calibrate gain head to the true realized gain of the model's own stroke
            true_log_gain = torch.log1p((-delta_e.detach()).clamp(min=0.0))
            loss_gain_cal_acc = loss_gain_cal_acc + F.smooth_l1_loss(
                sel_gain, true_log_gain, beta=0.5
            )

            # Anti-giant-fill & brush diversity penalty (docs/research/visual-variety-over-mse.md)
            giant_pen = F.relu(sc - args.scale_soft_cap).pow(2).mean()
            p_mean = y_soft.mean(dim=0)  # [N]
            conc_pen = (p_mean * p_mean).sum()  # 1/N when uniform, 1.0 when collapsed to 1 brush
            loss_variety_acc = loss_variety_acc + giant_pen + 0.5 * conc_pen

            with torch.no_grad():
                improved_step_frac += float((delta_e < 0.0).float().mean().item())
                mean_scale_acc += float(sc.mean().item())

            canvas = new_canvas.detach() if args.detach_rollout else new_canvas
            cur_err_total = new_err_total.detach() if args.detach_rollout else new_err_total

        R = float(args.rollout_steps)
        loss_paint = loss_paint_acc / R
        loss_gain_cal = loss_gain_cal_acc / R
        loss_variety = loss_variety_acc / R
        loss = (
            args.paint_weight * loss_paint
            + args.gain_cal_weight * loss_gain_cal
            + args.variety_weight * loss_variety
            + args.anchor_weight * loss_anchor_acc
        )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at Stage 3 step {step}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            rollout_red_pct = float(
                ((init_err_total - cur_err_total) / init_err_total.clamp(min=1.0e-6)).mean().item()
            )
            step_m = {
                "loss": float(loss.item()),
                "loss_paint": float(loss_paint.item()),
                "loss_gain_cal": float(loss_gain_cal.item()),
                "loss_variety": float(loss_variety.item()),
                "loss_anchor": float(loss_anchor_acc.item()),
                "rollout_dE_pct": rollout_red_pct,
                "improved_frac": improved_step_frac / R,
                "mean_scale": mean_scale_acc / R,
                "gumbel_tau": gumbel_tau,
            }

        for k, v in step_m.items():
            running[k] = running.get(k, 0.0) + v
        window_steps += 1

        step_num = step + 1
        if step_num % args.log_every == 0 or step_num == args.steps or step_num == 1:
            now = time.perf_counter()
            dt = max(now - t_window, 1.0e-6)
            sps = window_steps / dt
            avg = {k: v / window_steps for k, v in running.items()}
            vram_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"step {step_num:5d}/{args.steps} | lr={lr:.2e} | tau={gumbel_tau:.2f} | "
                f"{sps:.1f} it/s | vram={vram_gb:.2f}GB | loss={avg['loss']:.4f} "
                f"(paint={avg['loss_paint']:.4f}, cal={avg['loss_gain_cal']:.3f}, "
                f"var={avg['loss_variety']:.3f}, anc={avg['loss_anchor']:.3f}) | "
                f"dE_red={avg['rollout_dE_pct']*100:.2f}% imp={avg['improved_frac']*100:.0f}% "
                f"sc={avg['mean_scale']:.2f}"
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"phase": "train", "step": step_num, "lr": lr, "it_per_s": sps, **avg}
                    )
                    + "\n"
                )
            running.clear()
            window_steps = 0
            t_window = now

        if step_num % args.val_every == 0 or step_num == args.steps:
            val_m = evaluate_stage3_rollout(
                model,
                brush_set,
                dye_solvers,
                val_loader,
                rollout_steps=args.val_rollout_steps,
                max_batches=args.max_val_batches,
                luma_weight=cfg.luma_weight,
                use_oklab=cfg.oklab_scoring,
                device=device,
            )
            metric_tag = ""
            if "val_bt709_dE_pct" in val_m and "val_oklab_dE_pct" in val_m:
                metric_tag = (
                    f" [bt709={val_m['val_bt709_dE_pct']*100:.2f}% "
                    f"oklab={val_m['val_oklab_dE_pct']*100:.2f}%]"
                )
            print(
                f"  [VAL step {step_num:5d}] {args.val_rollout_steps}-stroke dE_red="
                f"{val_m['val_rollout_dE_pct']*100:.2f}%{metric_tag} | step1_gain={val_m['val_step1_gain']:.1f} | "
                f"imp={val_m['val_improved_frac']*100:.0f}% | "
                f"mean_sc={val_m['val_mean_scale']:.2f} | uniq_brushes={int(val_m['val_unique_brushes'])}"
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"phase": "val", "step": step_num, **val_m}) + "\n")

            if val_m["val_rollout_dE_pct"] > best_rollout_pct:
                best_rollout_pct = val_m["val_rollout_dE_pct"]
                torch.save(
                    {
                        "step": step_num,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "best_rollout_pct": best_rollout_pct,
                        "val_metrics": val_m,
                    },
                    args.out / "best.pt",
                )

        if step_num % args.save_every == 0 or step_num == args.steps:
            torch.save(
                {
                    "step": step_num,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_rollout_pct": best_rollout_pct,
                },
                args.out / "latest.pt",
            )

    total_sec = time.perf_counter() - t_start
    print(
        f"Finished Stage 3 ({args.steps} steps) in {total_sec:.1f}s | "
        f"best {args.val_rollout_steps}-stroke dE_red={best_rollout_pct*100:.2f}%"
    )

    if args.export_onnx:
        from export_onnx import export_all

        best_ckpt = args.out / "best.pt"
        if best_ckpt.is_file():
            ckpt = torch.load(best_ckpt, map_location="cpu")
            model.load_state_dict(ckpt["model"])
        export_all(model, args.out / "onnx")


if __name__ == "__main__":
    main()
