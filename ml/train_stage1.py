"""Stage 1: Self-Supervised Synthetic Pretraining for MobPainter.

Designed to run locally for quick smoke/overfit verification (RTX 3050 Ti) and
at full scale on Vast.ai (RTX 3090 / 4090) with zero CPU dataloader bottleneck
(synthetic batches are rendered on-the-fly on GPU via the WGSL-verified compositor).

Examples:
    # Local 2-minute sanity / overfit check on RTX 3050 Ti (4 GB VRAM):
    py -3.10 ml/train_stage1.py --steps 150 --batch-size 4 --height 256 --width 256 --overfit-batches 2 --log-every 25 --val-every 50 --out ml/artifacts/stage1_smoke

    # Full Stage 1 pretraining on Vast.ai RTX 4090 (24 GB VRAM, ~25-40 min):
    python ml/train_stage1.py --steps 20000 --batch-size 32 --aspect-mix --amp bf16 --lr 4e-4 --export-onnx --out ml/artifacts/stage1_v1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from mobpainter.brushes import load_brush_set
from mobpainter.compositor import build_proposal_input
from mobpainter.config import DEFAULT_MOB_EXPORT_DIR, MobPainterConfig
from mobpainter.losses import LossWeights, compute_stage1_loss, evaluate_delta_e_recovery
from mobpainter.model import MobPainter
from mobpainter.synthetic import SyntheticBatch, SyntheticStrokeGenerator


ASPECT_SHAPES: Tuple[Tuple[int, int], ...] = (
    (256, 256),
    (256, 448),
    (320, 256),
)


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Self-Supervised Pretraining for MobPainter.")
    p.add_argument("--mob-dir", type=Path, default=DEFAULT_MOB_EXPORT_DIR)
    p.add_argument("--out", type=Path, default=ML_DIR / "artifacts" / "stage1")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--aspect-mix", action="store_true", help="Mix 1:1, 16:9, and portrait resolutions")
    p.add_argument("--num-gt-strokes", type=int, default=6)
    p.add_argument("--max-bg-strokes", type=int, default=10)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--amp", choices=["fp16", "bf16", "none"], default="fp16")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--val-batches", type=int, default=4)
    p.add_argument("--overfit-batches", type=int, default=0, help="If >0, overfit N fixed batches")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--export-onnx", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = not args.aspect_mix

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = MobPainterConfig(mob_export_dir=args.mob_dir)
    brush_set = load_brush_set(
        args.mob_dir,
        shape_resolution=cfg.shape_resolution,
        encoder_resolution=cfg.brush_encoder_size,
        preserve_color=True,
    ).to(device)
    group_of_brush = torch.tensor(
        [m.group_id for m in brush_set.meta], dtype=torch.long, device=device
    )

    model = MobPainter(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    use_amp = device.type == "cuda" and args.amp != "none"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    start_step = 0
    best_recovery = -1.0
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        best_recovery = float(ckpt.get("best_recovery", -1.0))
        print(f"Resumed from {args.resume} at step {start_step} (best_recovery={best_recovery:.4f})")

    synth = SyntheticStrokeGenerator(
        brush_set,
        device=device,
        luma_weight=cfg.luma_weight,
        use_oklab=cfg.oklab_scoring,
        max_bg_strokes=args.max_bg_strokes,
        num_gt_strokes=args.num_gt_strokes,
        noise_prob=0.0 if args.overfit_batches > 0 else 0.35,
    )

    # Fixed validation batches (or fixed overfit batches when debugging)
    val_gen = torch.Generator(device=device)
    val_gen.manual_seed(args.seed + 10_000)

    fixed_train_batches: Optional[List[SyntheticBatch]] = None
    if args.overfit_batches > 0:
        ov_gen = torch.Generator(device=device)
        ov_gen.manual_seed(args.seed + 123)
        fixed_train_batches = [
            synth.sample_batch(args.batch_size, args.height, args.width, generator=ov_gen)
            for _ in range(args.overfit_batches)
        ]
        val_batches = fixed_train_batches
    else:
        val_batches = [
            synth.sample_batch(args.batch_size, args.height, args.width, generator=val_gen)
            for _ in range(args.val_batches)
        ]

    loss_weights = LossWeights()
    metrics_path = args.out / "metrics.jsonl"
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Stage 1 MobPainter | device={device} | amp={args.amp} | params={n_params:,} | "
        f"brushes={brush_set.num_brushes} ({brush_set.num_groups} groups) | "
        f"batch={args.batch_size} | steps={args.steps} | out={args.out}"
    )

    t_start = time.perf_counter()
    t_window = t_start
    window_steps = 0
    running: Dict[str, float] = {}

    for step in range(start_step, args.steps):
        lr = cosine_lr(
            step,
            args.steps,
            base_lr=args.lr,
            warmup_steps=min(args.warmup_steps, max(1, args.steps // 10)),
            min_lr=args.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if fixed_train_batches is not None:
            batch = fixed_train_batches[step % len(fixed_train_batches)]
        else:
            if args.aspect_mix:
                h, w = ASPECT_SHAPES[step % len(ASPECT_SHAPES)]
            else:
                h, w = args.height, args.width
            batch = synth.sample_batch(args.batch_size, h, w)

        x_in = build_proposal_input(
            batch.target, batch.canvas, luma_weight=cfg.luma_weight, use_oklab=cfg.oklab_scoring
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            brush_z = model.encode_brushes(brush_set.encoder_textures)
            gain_pred, geom_pred, query_pred = model.canvas_net(x_in)
            loss, step_metrics = compute_stage1_loss(
                model=model,
                gain_pred=gain_pred,
                geom_pred=geom_pred,
                query_pred=query_pred,
                brush_embeddings=brush_z,
                batch=batch,
                weights=loss_weights,
                group_of_brush=group_of_brush,
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {step_metrics}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        for k, v in step_metrics.items():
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
                f"step {step_num:5d}/{args.steps} | lr={lr:.2e} | {sps:.1f} it/s | "
                f"vram={vram_gb:.2f}GB | loss={avg['loss']:.3f} "
                f"(gain={avg['loss_gain']:.3f}, xy={avg['loss_xy']:.3f}, "
                f"sc={avg['loss_scale']:.3f}, rot={avg['loss_rot']:.3f}, br={avg['loss_brush']:.3f}) | "
                f"top1={avg['top1_acc']*100:.1f}% top5={avg['top5_acc']*100:.1f}% "
                f"grp={avg.get('group_top1_acc', 0.0)*100:.1f}% | "
                f"xy={avg['xy_err_px']:.2f}px sc={avg['scale_rel_err']*100:.1f}% "
                f"ang={avg['ang_err_deg']:.1f}deg"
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
            model.eval()
            val_acc: Dict[str, float] = {}
            with torch.no_grad():
                brush_z_val = model.encode_brushes(brush_set.encoder_textures)
                for vb in val_batches:
                    vx = build_proposal_input(
                        vb.target, vb.canvas, luma_weight=cfg.luma_weight, use_oklab=cfg.oklab_scoring
                    )
                    with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                        vg, vgeo, vq = model.canvas_net(vx)
                        _, vm = compute_stage1_loss(
                            model=model,
                            gain_pred=vg,
                            geom_pred=vgeo,
                            query_pred=vq,
                            brush_embeddings=brush_z_val,
                            batch=vb,
                            weights=loss_weights,
                            group_of_brush=group_of_brush,
                        )
                    rec = evaluate_delta_e_recovery(
                        model, brush_set, vb, luma_weight=cfg.luma_weight, use_oklab=cfg.oklab_scoring
                    )
                    for k, v in {**vm, **rec}.items():
                        val_acc[k] = val_acc.get(k, 0.0) + v / len(val_batches)

            print(
                f"  [VAL step {step_num:5d}] loss={val_acc['loss']:.3f} | "
                f"top1={val_acc['top1_acc']*100:.1f}% top5={val_acc['top5_acc']*100:.1f}% "
                f"grp={val_acc.get('group_top1_acc', 0.0)*100:.1f}% | "
                f"xy={val_acc['xy_err_px']:.2f}px ang={val_acc['ang_err_deg']:.1f}deg | "
                f"dE_recovery={val_acc['val_gain_recovery']*100:.1f}% "
                f"(improved={val_acc['val_improved_frac']*100:.0f}%)"
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"phase": "val", "step": step_num, **val_acc}) + "\n")

            if val_acc["val_gain_recovery"] > best_recovery:
                best_recovery = val_acc["val_gain_recovery"]
                torch.save(
                    {
                        "step": step_num,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "best_recovery": best_recovery,
                        "val_metrics": val_acc,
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
                    "best_recovery": best_recovery,
                },
                args.out / "latest.pt",
            )

    total_sec = time.perf_counter() - t_start
    print(f"Finished Stage 1 ({args.steps} steps) in {total_sec:.1f}s | best dE_recovery={best_recovery*100:.1f}%")

    if args.export_onnx:
        from export_onnx import export_all

        best_ckpt = args.out / "best.pt"
        if best_ckpt.is_file():
            ckpt = torch.load(best_ckpt, map_location="cpu")
            model.load_state_dict(ckpt["model"])
        export_all(model, args.out / "onnx")


if __name__ == "__main__":
    main()
