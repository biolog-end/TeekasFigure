"""Dense multi-scale anchor assignment, multi-task losses, and evaluation metrics for MobPainter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .brushes import BrushSet
from .compositor import eval_delta_error, solve_tinted_color
from .model import MAX_LOG_ASPECT, MobPainter, split_aspect
from .synthetic import SyntheticBatch


@dataclass
class LossWeights:
    gain: float = 2.0
    xy: float = 1.5
    scale: float = 1.5
    rot: float = 1.0
    brush: float = 1.0
    pos_gain_weight: float = 12.0
    brush_label_smoothing: float = 0.05


def build_dense_targets(
    batch: SyntheticBatch,
    *,
    h4: int,
    w4: int,
    stride: int,
    anchor_log_scales: torch.Tensor,
    shape_res: float = 128.0,
) -> Dict[str, torch.Tensor]:
    """Assign each GT stroke to its nearest log-scale anchor and stride-4 grid cell.

    Returns:
        gain_map: `[B, A, H4, W4]` Gaussian-splatted `log1p(gain)` targets
        pos_b, pos_a, pos_r, pos_c: `[P]` indices of all valid positive strokes
        gt_dx, gt_dy, gt_dlog_s, gt_cos, gt_sin, gt_shape_idx, gt_gain: `[P]` targets
        gt_log_aspect: `[P]` `log(scale_y / scale)`; scales are their geometric mean
    """
    dev = batch.x.device
    B, M = batch.x.shape
    A = int(anchor_log_scales.shape[0])

    valid_idx = batch.valid.nonzero(as_tuple=False)  # [P, 2] -> (b, m)
    pos_b = valid_idx[:, 0]
    pos_m = valid_idx[:, 1]

    x = batch.x[pos_b, pos_m]
    y = batch.y[pos_b, pos_m]
    scale = batch.scale[pos_b, pos_m]
    rot = batch.rotation[pos_b, pos_m]
    shape_idx = batch.shape_index[pos_b, pos_m]
    gain = batch.gain[pos_b, pos_m]

    log_s = torch.log(scale.clamp(min=1.0e-5))
    gt_log_aspect = torch.zeros_like(log_s)
    if batch.scale_y is not None:
        log_sy = torch.log(batch.scale_y[pos_b, pos_m].clamp(min=1.0e-5))
        gt_log_aspect = (log_sy - log_s).clamp(-MAX_LOG_ASPECT, MAX_LOG_ASPECT)
        log_s = 0.5 * (log_s + log_sy)
        scale = torch.exp(log_s)
    # Nearest anchor in log-scale space
    pos_a = torch.argmin(
        (log_s.unsqueeze(1) - anchor_log_scales.view(1, A)).abs(), dim=1
    )  # [P]

    pos_c = torch.floor(x / float(stride)).long().clamp(0, w4 - 1)
    pos_r = torch.floor(y / float(stride)).long().clamp(0, h4 - 1)

    gt_dx = (x / float(stride) - (pos_c.float() + 0.5)).clamp(-1.0, 1.0)
    gt_dy = (y / float(stride) - (pos_r.float() + 0.5)).clamp(-1.0, 1.0)
    gt_dlog_s = (log_s - anchor_log_scales[pos_a]).clamp(-1.5, 1.5)
    gt_cos = torch.cos(rot)
    gt_sin = torch.sin(rot)
    gt_log_gain = torch.log1p(gain.clamp(min=0.0))

    # Build soft Gaussian gain heatmap `[B, A, H4, W4]` around every positive peak
    gain_map = torch.zeros(B, A, h4, w4, device=dev, dtype=torch.float32)
    P = int(pos_b.shape[0])
    if P > 0:
        rr = torch.arange(h4, device=dev, dtype=torch.float32).view(1, h4, 1)
        cc = torch.arange(w4, device=dev, dtype=torch.float32).view(1, 1, w4)
        # Gaussian radius scales gently with stroke size (1.2..3.5 cells)
        sigma = (scale * shape_res / (6.0 * float(stride))).clamp(1.2, 3.5).view(P, 1, 1)
        dist2 = (rr - pos_r.float().view(P, 1, 1)).pow(2) + (
            cc - pos_c.float().view(P, 1, 1)
        ).pow(2)
        blobs = gt_log_gain.view(P, 1, 1) * torch.exp(-0.5 * dist2 / (sigma * sigma))

        # Scatter-max each blob into its (b, a) slice
        flat_ba = pos_b * A + pos_a  # [P]
        gain_flat = gain_map.view(B * A, h4, w4)
        gain_flat.index_reduce_(0, flat_ba, blobs, reduce="amax", include_self=True)
        gain_map = gain_flat.view(B, A, h4, w4)

    return {
        "gain_map": gain_map,
        "pos_b": pos_b,
        "pos_a": pos_a,
        "pos_r": pos_r,
        "pos_c": pos_c,
        "gt_dx": gt_dx,
        "gt_dy": gt_dy,
        "gt_dlog_s": gt_dlog_s,
        "gt_cos": gt_cos,
        "gt_sin": gt_sin,
        "gt_log_aspect": gt_log_aspect,
        "gt_shape_idx": shape_idx,
        "gt_log_gain": gt_log_gain,
        "gt_gain": gain,
    }


def compute_stage1_loss(
    model: MobPainter,
    gain_pred: torch.Tensor,
    geom_pred: torch.Tensor,
    query_pred: torch.Tensor,
    brush_embeddings: torch.Tensor,
    batch: SyntheticBatch,
    weights: Optional[LossWeights] = None,
    group_of_brush: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Stage 1 multi-task loss and diagnostic metrics."""
    w = weights or LossWeights()
    _, _, h4, w4 = gain_pred.shape
    targets = build_dense_targets(
        batch,
        h4=h4,
        w4=w4,
        stride=model.cfg.stride,
        anchor_log_scales=model.canvas_net.anchor_log_scales,
        shape_res=float(model.cfg.shape_resolution),
    )

    gain_target = targets["gain_map"]
    # Positive-weighted SmoothL1 so sparse positive peaks aren't drowned out by background zeros
    is_pos_region = (gain_target > 0.05).float()
    gain_elem = F.smooth_l1_loss(gain_pred, gain_target, beta=0.5, reduction="none")
    gain_weight_map = 1.0 + w.pos_gain_weight * is_pos_region
    loss_gain = (gain_elem * gain_weight_map).mean()

    pos_b = targets["pos_b"]
    pos_a = targets["pos_a"]
    pos_r = targets["pos_r"]
    pos_c = targets["pos_c"]
    P = int(pos_b.shape[0])

    if P == 0:
        total = w.gain * loss_gain
        return total, {"loss": float(total.item()), "loss_gain": float(loss_gain.item())}

    # Supervise geometry & brush query over the 3x3 neighborhood around each positive peak
    # so even a +/-1 cell shift in the predicted gain peak decodes accurate (x, y, scale, rot, brush).
    offsets = (
        (0, 0, 1.0),
        (-1, 0, 0.5),
        (1, 0, 0.5),
        (0, -1, 0.5),
        (0, 1, 0.5),
        (-1, -1, 0.25),
        (-1, 1, 0.25),
        (1, -1, 0.25),
        (1, 1, 0.25),
    )
    gt_idx = targets["gt_shape_idx"]
    gt_dlog_s = targets["gt_dlog_s"]
    gt_cos = targets["gt_cos"]
    gt_sin = targets["gt_sin"]
    gt_dx0 = targets["gt_dx"]
    gt_dy0 = targets["gt_dy"]

    nb_b_list, nb_a_list, nb_r_list, nb_c_list = [], [], [], []
    nb_dx_list, nb_dy_list, nb_w_list, nb_p_list = [], [], [], []
    p_arange = torch.arange(P, device=gain_pred.device, dtype=torch.long)
    for dr, dc, ow in offsets:
        nr = pos_r + dr
        nc = pos_c + dc
        ok = (nr >= 0) & (nr < h4) & (nc >= 0) & (nc < w4)
        if not bool(ok.any()):
            continue
        nb_b_list.append(pos_b[ok])
        nb_a_list.append(pos_a[ok])
        nb_r_list.append(nr[ok])
        nb_c_list.append(nc[ok])
        nb_dx_list.append((gt_dx0[ok] - float(dc)).clamp(-1.5, 1.5))
        nb_dy_list.append((gt_dy0[ok] - float(dr)).clamp(-1.5, 1.5))
        nb_w_list.append(torch.full((int(ok.sum()),), ow, device=gain_pred.device))
        nb_p_list.append(p_arange[ok])

    nb_b = torch.cat(nb_b_list)
    nb_a = torch.cat(nb_a_list)
    nb_r = torch.cat(nb_r_list)
    nb_c = torch.cat(nb_c_list)
    nb_dx = torch.cat(nb_dx_list)
    nb_dy = torch.cat(nb_dy_list)
    nb_w = torch.cat(nb_w_list)
    nb_p = torch.cat(nb_p_list)
    w_norm = nb_w.sum().clamp(min=1.0e-6)

    pred_geo_nb = geom_pred[nb_b, nb_a, :, nb_r, nb_c]
    loss_xy = (
        nb_w
        * (
            F.smooth_l1_loss(pred_geo_nb[:, 0], nb_dx, beta=0.2, reduction="none")
            + F.smooth_l1_loss(pred_geo_nb[:, 1], nb_dy, beta=0.2, reduction="none")
        )
    ).sum() / w_norm
    loss_scale = (
        nb_w * F.smooth_l1_loss(pred_geo_nb[:, 2], gt_dlog_s[nb_p], beta=0.2, reduction="none")
    ).sum() / w_norm
    cos_sim_nb = (
        pred_geo_nb[:, 3] * gt_cos[nb_p] + pred_geo_nb[:, 4] * gt_sin[nb_p]
    ).clamp(-1.0, 1.0)
    loss_rot = (nb_w * (1.0 - cos_sim_nb)).sum() / w_norm
    # Only strokes that could stretch say what aspect fits; uniform ones say nothing.
    loss_aspect = torch.zeros((), device=gain_pred.device)
    if model.cfg.aspect_output and batch.stretch:
        loss_aspect = (
            nb_w
            * F.smooth_l1_loss(
                pred_geo_nb[:, 5], targets["gt_log_aspect"][nb_p], beta=0.2, reduction="none"
            )
        ).sum() / w_norm

    pred_q_nb = query_pred[nb_b, nb_a, :, nb_r, nb_c]
    logits_nb = model.match_brushes(pred_q_nb, brush_embeddings)
    ce_nb = F.cross_entropy(
        logits_nb, gt_idx[nb_p], label_smoothing=w.brush_label_smoothing, reduction="none"
    )
    loss_brush = (nb_w * ce_nb).sum() / w_norm

    total = (
        w.gain * loss_gain
        + w.xy * loss_xy
        + w.scale * (loss_scale + loss_aspect)
        + w.rot * loss_rot
        + w.brush * loss_brush
    )

    with torch.no_grad():
        # Report clean center-cell metrics on the first P entries (dr=0, dc=0)
        pred_geo = pred_geo_nb[:P]
        logits = logits_nb[:P]
        cos_sim = cos_sim_nb[:P]
        top5 = logits.topk(k=min(5, logits.shape[-1]), dim=-1).indices
        top1_acc = (top5[:, 0] == gt_idx).float().mean().item()
        top5_acc = (top5 == gt_idx.unsqueeze(1)).any(dim=1).float().mean().item()

        xy_err_px = (
            torch.hypot(pred_geo[:, 0] - gt_dx0, pred_geo[:, 1] - gt_dy0)
            * float(model.cfg.stride)
        ).mean().item()
        scale_rel_err = (torch.exp((pred_geo[:, 2] - gt_dlog_s).abs()) - 1.0).mean().item()
        ang_err_deg = (torch.acos(cos_sim.clamp(-1.0 + 1e-6, 1.0 - 1e-6)) * (180.0 / math.pi)).mean().item()

        metrics = {
            "loss": float(total.item()),
            "loss_gain": float(loss_gain.item()),
            "loss_xy": float(loss_xy.item()),
            "loss_scale": float(loss_scale.item()),
            "loss_rot": float(loss_rot.item()),
            "loss_aspect": float(loss_aspect.item()),
            "loss_brush": float(loss_brush.item()),
            "top1_acc": top1_acc,
            "top5_acc": top5_acc,
            "xy_err_px": xy_err_px,
            "scale_rel_err": scale_rel_err,
            "ang_err_deg": ang_err_deg,
            "temp": float(1.0 / model.temperature_scale().item()),
        }
        if group_of_brush is not None:
            pred_g = group_of_brush[top5[:, 0]]
            gt_g = group_of_brush[gt_idx]
            metrics["group_top1_acc"] = float((pred_g == gt_g).float().mean().item())

    return total, metrics


@torch.no_grad()
def evaluate_delta_e_recovery(
    model: MobPainter,
    brush_set: BrushSet,
    batch: SyntheticBatch,
    *,
    luma_weight: float = 1.0,
    use_oklab: bool = False,
    group_brushes: Optional[torch.Tensor] = None,
    tinted: bool = False,
) -> Dict[str, float]:
    """End-to-end validation metric: render top-1 decoded proposal and measure real `ΔE` gain.

    With `group_brushes` (`[G]` brush index per group) the model picks groups,
    and each is rendered as that brush. Tinted strokes take their best color."""
    from .compositor import build_proposal_input

    model_was_training = model.training
    model.eval()
    device = batch.target.device
    brushes = brush_set.textures.to(device)
    z = model.brush_embeddings(brush_set.encoder_textures.to(device))
    x_in = build_proposal_input(
        batch.target,
        batch.canvas,
        luma_weight=luma_weight,
        use_oklab=use_oklab,
        metric_plane=model.cfg.metric_input,
        tinted=tinted if model.cfg.tinted_input else None,
    )
    gain, geom, query = model.canvas_net(x_in)
    H, W = batch.target.shape[-2:]
    props = model.decode_proposals(
        gain, geom, query, z, top_k=1, nms_kernel=3, canvas_size=(H, W)
    )

    # Render top-1 predicted proposal (for non-two-tone directly; two-tone rendered white/white baseline)
    pred_idx = props.shape_index[:, 0]
    if group_brushes is not None:
        pred_idx = group_brushes[pred_idx]
    is_two_tone = torch.tensor(
        [brush_set.meta[int(i)].is_two_tone for i in pred_idx.cpu().tolist()],
        device=device,
        dtype=torch.bool,
    )
    mode = torch.where(
        is_two_tone,
        torch.full_like(props.x[:, 0], 2.0),
        torch.full_like(props.x[:, 0], 1.0),
    )
    scale_x = scale_y = props.scale[:, 0]
    if batch.stretch:
        scale_x, scale_y = split_aspect(props.scale[:, 0], props.log_aspect[:, 0])
    color = None
    if tinted:
        mode = torch.zeros_like(props.x[:, 0])
        color = solve_tinted_color(
            batch.canvas,
            batch.target,
            brushes[pred_idx],
            props.x[:, 0],
            props.y[:, 0],
            scale_x,
            props.rotation[:, 0],
            scale_y=scale_y,
        )
    delta_e = eval_delta_error(
        canvas_rgb=batch.canvas,
        target_rgb=batch.target,
        shape_rgba=brushes[pred_idx],
        x=props.x[:, 0],
        y=props.y[:, 0],
        scale=scale_x,
        scale_y=scale_y,
        rotation=props.rotation[:, 0],
        use_original_color=mode,
        color_rgb=color,
        luma_weight=luma_weight,
        use_oklab=use_oklab,
        sampling="nearest",
    )
    real_gain = (-delta_e).clamp(min=0.0)
    max_gt_gain = batch.gain.amax(dim=1).clamp(min=1.0e-5)
    recovery = (real_gain / max_gt_gain).mean().item()
    improved_frac = (delta_e < 0.0).float().mean().item()

    if model_was_training:
        model.train()

    return {
        "val_top1_real_gain": float(real_gain.mean().item()),
        "val_top1_gt_gain": float(max_gt_gain.mean().item()),
        "val_gain_recovery": float(recovery),
        "val_improved_frac": float(improved_frac),
    }
