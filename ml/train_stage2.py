"""Stage 2: Teacher Distillation on Multi-Domain Images (Photos + Anime + Cartoons).

Fine-tunes a Stage 1 pretrained MobPainter checkpoint on real-image evolutionary teacher
trajectories collected by `collect_teacher_data.py`, using rotation-only augmentations
(no mirror flips - Minecraft mob sprites are asymmetric!) and optional synthetic replay
to prevent rare-mob embedding drift.

Examples:
    # Local smoke test on RTX 3050 Ti:
    py -3.10 ml/train_stage2.py --data-dir ml/data/smoke_shards --init-ckpt ml/artifacts/stage1_overfit_smoke/latest.pt --steps 40 --batch-size 4 --log-every 10 --val-every 20 --out ml/artifacts/stage2_smoke

    # Full Stage 2 distillation on Vast.ai RTX 4090:
    python ml/train_stage2.py --data-dir ml/data/teacher_shards --init-ckpt ml/artifacts/stage1_v1/best.pt --steps 15000 --batch-size 24 --amp bf16 --lr 2e-4 --export-onnx --out ml/artifacts/stage2_v1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import torch
from torch.utils.data import DataLoader

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from mobpainter.brushes import BrushSet, load_brush_set
from mobpainter.compositor import build_proposal_input
from mobpainter.config import DEFAULT_MOB_EXPORT_DIR, MobPainterConfig
from mobpainter.losses import LossWeights, compute_stage1_loss, evaluate_delta_e_recovery
from mobpainter.model import MobPainter
from mobpainter.shard_dataset import (
    AspectBucketBatchSampler,
    TeacherShardDataset,
    collate_teacher_batch,
    move_batch_to_device,
)
from mobpainter.synthetic import SyntheticBatch, SyntheticStrokeGenerator


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Teacher Distillation for MobPainter.")
    p.add_argument(
        "--data-dir", type=Path, nargs="+", required=True, help="Directories containing train/val shards"
    )
    p.add_argument("--mob-dir", type=Path, default=DEFAULT_MOB_EXPORT_DIR)
    p.add_argument("--init-ckpt", type=Path, default=None, help="Stage 1 checkpoint to initialize from")
    p.add_argument("--resume", type=Path, default=None, help="Stage 2 checkpoint to resume")
    p.add_argument("--out", type=Path, default=ML_DIR / "artifacts" / "stage2")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--brush-lr-mult", type=float, default=0.5, help="LR multiplier for BrushEncoder")
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--amp", choices=["fp16", "bf16", "none"], default="fp16")
    p.add_argument(
        "--synth-mix",
        type=float,
        default=0.15,
        help="Fraction of steps using Stage 1 synthetic replay (prevents rare-mob forgetting)",
    )
    p.add_argument("--no-rot-aug", action="store_true", help="Disable 90k rotation augmentation")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--max-val-batches", type=int, default=16)
    p.add_argument("--oklab", action="store_true", help="Train with exact OKLab perceptual scoring")
    p.add_argument(
        "--metric-input",
        action="store_true",
        help="One model for both metrics: each shard's metric scores its batches and feeds a flag plane",
    )
    p.add_argument(
        "--tinted-input",
        action="store_true",
        help="One model for both color modes: a flag plane tells it the brushes are tinted",
    )
    p.add_argument(
        "--aspect-output",
        action="store_true",
        help="Also predict log(scale_y / scale_x), learned from jobs with non-uniform scaling",
    )
    p.add_argument(
        "--group-table",
        action="store_true",
        help="Predict the mob group, not the brush: one learned embedding per group (MobPainter v4)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-onnx", action="store_true")
    return p.parse_args()


def _infinite_loader(loader: DataLoader) -> Iterator[SyntheticBatch]:
    while True:
        for batch in loader:
            yield batch


BrushKey = Optional[Tuple[str, bool]]


def load_brush_sets(
    keys: set, default: BrushSet, cfg: MobPainterConfig, device: torch.device
) -> Dict[BrushKey, BrushSet]:
    """Every brush set the shards name. Only the encoder textures stay on the GPU; the
    full ones are needed only to render validation strokes."""
    sets: Dict[BrushKey, BrushSet] = {None: default}
    for key in sorted(k for k in keys if k is not None):
        folder, tinted = key
        bs = load_brush_set(
            folder,
            shape_resolution=cfg.shape_resolution,
            encoder_resolution=cfg.brush_encoder_size,
            preserve_color=not tinted,
        )
        sets[key] = replace(bs, encoder_textures=bs.encoder_textures.to(device))
    return sets


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.tinted_input and not args.metric_input:
        raise SystemExit("--tinted-input needs --metric-input")
    in_channels = 12 if args.tinted_input else 11 if args.metric_input else 10
    cfg = MobPainterConfig(
        mob_export_dir=args.mob_dir,
        oklab_scoring=args.oklab,
        in_channels=in_channels,
        aspect_output=args.aspect_output,
    )
    # Without a metric input every batch is scored in the one metric of the run.
    metric_of = (lambda b: b.oklab) if cfg.metric_input else (lambda b: cfg.oklab_scoring)
    brush_set = load_brush_set(
        args.mob_dir,
        shape_resolution=cfg.shape_resolution,
        encoder_resolution=cfg.brush_encoder_size,
        preserve_color=True,
    ).to(device)
    group_of_brush = torch.tensor(
        [m.group_id for m in brush_set.meta], dtype=torch.long, device=device
    )

    train_ds = TeacherShardDataset(
        args.data_dir, split="train", augment_rot90=not args.no_rot_aug
    )
    val_ds = TeacherShardDataset(args.data_dir, split="val", augment_rot90=False)
    # Labels on the --mob-dir brushes in original colors share the default set.
    mob_dir = args.mob_dir.resolve()
    for ds in (train_ds, val_ds):
        ds.brush_keys = [
            None if k is not None and not k[1] and Path(k[0]).resolve() == mob_dir else k
            for k in ds.brush_keys
        ]
    brush_sets = load_brush_sets(set(train_ds.brush_keys) | set(val_ds.brush_keys), brush_set, cfg, device)
    groups_of = {
        key: torch.tensor([m.group_id for m in bs.meta], dtype=torch.long, device=device)
        for key, bs in brush_sets.items()
    }
    names = {**train_ds.set_names, **val_ds.set_names}
    set_name = lambda key: "mobs" if key is None else names[key] + ("/tinted" if key[1] else "")
    if len(brush_sets) > 1:
        print(f"{len(brush_sets)} brush sets, {sum(bs.num_brushes for bs in brush_sets.values())} brushes")
    if args.group_table and set(train_ds.brush_keys) != {None}:
        raise SystemExit("--group-table trains on the default mob set only")

    train_sampler = AspectBucketBatchSampler(
        train_ds.shapes,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        seed=args.seed,
        groups=list(zip(train_ds.metrics, train_ds.brush_keys, train_ds.stretch)),
    )
    val_sampler = AspectBucketBatchSampler(
        val_ds.shapes,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        seed=args.seed,
        groups=list(zip(val_ds.metrics, val_ds.brush_keys, val_ds.stretch)),
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=collate_teacher_batch,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        collate_fn=collate_teacher_batch,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = MobPainter(cfg).to(device)
    if args.init_ckpt is not None and args.resume is None:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        model.load_weights(ckpt["model"])
        print(f"Initialized Stage 2 weights from {args.init_ckpt} (step={ckpt.get('step', '?')})")
    # Brush index the group-table model renders each group as: its first natural look.
    group_brushes = None
    if args.group_table:
        group_brushes = torch.tensor([m[0] for m in brush_set.group_natural], dtype=torch.long, device=device)
        with torch.no_grad():
            z = model.encode_brushes(brush_set.encoder_textures)
        init = torch.stack([z[members].mean(dim=0) for members in brush_set.group_natural])
        model.enable_group_table(torch.nn.functional.normalize(init, dim=-1))
        print(f"Group table: {brush_set.num_groups} groups from {brush_set.num_brushes} brushes")

    canvas_params = list(model.canvas_net.parameters()) + [model.logit_scale]
    if model.group_table is not None:
        canvas_params.append(model.group_table)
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
    best_recovery = -1.0
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        best_recovery = float(ckpt.get("best_recovery", -1.0))
        print(f"Resumed Stage 2 from {args.resume} at step {start_step} (best_recovery={best_recovery:.4f})")

    synth: Dict[bool, SyntheticStrokeGenerator] = {}
    if args.synth_mix > 0.0:
        for oklab in (False, True) if cfg.metric_input else (cfg.oklab_scoring,):
            synth[oklab] = SyntheticStrokeGenerator(
                brush_set,
                device=device,
                luma_weight=cfg.luma_weight,
                use_oklab=oklab,
                max_bg_strokes=10,
                num_gt_strokes=6,
                noise_prob=0.25,
            )

    loss_weights = LossWeights()
    metrics_path = args.out / "metrics.jsonl"
    train_iter = _infinite_loader(train_loader)
    print(
        f"Stage 2 Distillation | device={device} | amp={args.amp} | "
        f"train_snaps={len(train_ds)} val_snaps={len(val_ds)} | "
        f"batch={args.batch_size} | steps={args.steps} | synth_mix={args.synth_mix:.2f} | out={args.out}"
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
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

        use_synth = bool(synth) and (torch.rand(1).item() < args.synth_mix)
        if use_synth:
            oklab = random.choice(list(synth))
            batch = replace(synth[oklab].sample_batch(args.batch_size, 256, 256), oklab=oklab)
        else:
            batch = move_batch_to_device(next(train_iter), device)
        if group_brushes is not None:
            batch = replace(batch, shape_index=group_of_brush[batch.shape_index])
        batch_brushes = brush_sets[batch.brush_key]
        tinted = batch.brush_key is not None and batch.brush_key[1]

        x_in = build_proposal_input(
            batch.target,
            batch.canvas,
            luma_weight=cfg.luma_weight,
            use_oklab=metric_of(batch),
            metric_plane=cfg.metric_input,
            tinted=tinted if cfg.tinted_input else None,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            brush_z = model.brush_embeddings(batch_brushes.encoder_textures)
            gain_pred, geom_pred, query_pred = model.canvas_net(x_in)
            loss, step_metrics = compute_stage1_loss(
                model=model,
                gain_pred=gain_pred,
                geom_pred=geom_pred,
                query_pred=query_pred,
                brush_embeddings=brush_z,
                batch=batch,
                weights=loss_weights,
                group_of_brush=None if group_brushes is not None else groups_of[batch.brush_key],
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at Stage 2 step {step}: {step_metrics}")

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
            val_by_metric: Dict[bool, Dict[str, float]] = {}
            n_by_metric: Dict[bool, int] = {}
            rec_by_set: Dict[str, list] = {}
            n_val = 0
            with torch.no_grad():
                brush_z_val = {
                    key: model.brush_embeddings(bs.encoder_textures) for key, bs in brush_sets.items()
                }
                for vi, vb_cpu in enumerate(val_loader):
                    if vi >= args.max_val_batches:
                        break
                    vb = move_batch_to_device(vb_cpu, device)
                    if group_brushes is not None:
                        vb = replace(vb, shape_index=group_of_brush[vb.shape_index])
                    v_oklab = metric_of(vb)
                    v_tinted = vb.brush_key is not None and vb.brush_key[1]
                    vx = build_proposal_input(
                        vb.target,
                        vb.canvas,
                        luma_weight=cfg.luma_weight,
                        use_oklab=v_oklab,
                        metric_plane=cfg.metric_input,
                        tinted=v_tinted if cfg.tinted_input else None,
                    )
                    with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                        vg, vgeo, vq = model.canvas_net(vx)
                        _, vm = compute_stage1_loss(
                            model=model,
                            gain_pred=vg,
                            geom_pred=vgeo,
                            query_pred=vq,
                            brush_embeddings=brush_z_val[vb.brush_key],
                            batch=vb,
                            weights=loss_weights,
                            group_of_brush=None if group_brushes is not None else groups_of[vb.brush_key],
                        )
                    rec = evaluate_delta_e_recovery(
                        model,
                        brush_sets[vb.brush_key],
                        vb,
                        luma_weight=cfg.luma_weight,
                        use_oklab=v_oklab,
                        group_brushes=group_brushes,
                        tinted=v_tinted,
                    )
                    merged = {**vm, **rec}
                    m_acc = val_by_metric.setdefault(v_oklab, {})
                    for k, v in merged.items():
                        val_acc[k] = val_acc.get(k, 0.0) + v
                        m_acc[k] = m_acc.get(k, 0.0) + v
                    n_by_metric[v_oklab] = n_by_metric.get(v_oklab, 0) + 1
                    rec_by_set.setdefault(set_name(vb.brush_key), []).append(rec["val_gain_recovery"])
                    n_val += 1

            if n_val > 0:
                val_acc = {k: v / n_val for k, v in val_acc.items()}
                metric_tag = ""
                if cfg.metric_input and len(val_by_metric) > 1:
                    per_m = {
                        m: {k: v / n_by_metric[m] for k, v in acc.items()}
                        for m, acc in val_by_metric.items()
                    }
                    # Unweighted average across metrics so best.pt reflects both BT.709 and OKLab.
                    val_acc["val_gain_recovery"] = sum(
                        per_m[m]["val_gain_recovery"] for m in per_m
                    ) / float(len(per_m))
                    val_acc["bt709_gain_recovery"] = per_m[False]["val_gain_recovery"]
                    val_acc["oklab_gain_recovery"] = per_m[True]["val_gain_recovery"]
                    metric_tag = (
                        f" [bt709={per_m[False]['val_gain_recovery']*100:.1f}% "
                        f"oklab={per_m[True]['val_gain_recovery']*100:.1f}%]"
                    )
                print(
                    f"  [VAL step {step_num:5d}] loss={val_acc['loss']:.3f} | "
                    f"top1={val_acc['top1_acc']*100:.1f}% top5={val_acc['top5_acc']*100:.1f}% "
                    f"grp={val_acc.get('group_top1_acc', 0.0)*100:.1f}% | "
                    f"xy={val_acc['xy_err_px']:.2f}px ang={val_acc['ang_err_deg']:.1f}deg | "
                    f"dE_recovery={val_acc['val_gain_recovery']*100:.1f}%{metric_tag} "
                    f"(improved={val_acc['val_improved_frac']*100:.0f}%)"
                )
                if len(rec_by_set) > 1:
                    per_set = {name: sum(r) / len(r) for name, r in sorted(rec_by_set.items())}
                    val_acc["recovery_by_set"] = per_set
                    print("    by set: " + ", ".join(f"{n}={r*100:.1f}%" for n, r in per_set.items()))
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
    print(f"Finished Stage 2 ({args.steps} steps) in {total_sec:.1f}s | best dE_recovery={best_recovery*100:.1f}%")

    if args.export_onnx:
        from export_onnx import export_all

        best_ckpt = args.out / "best.pt"
        if best_ckpt.is_file():
            ckpt = torch.load(best_ckpt, map_location="cpu")
            model.load_state_dict(ckpt["model"])
        export_all(model, args.out / "onnx", group_keys=brush_set.group_keys if args.group_table else None)


if __name__ == "__main__":
    main()
