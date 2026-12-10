"""Fast GPU-vectorized Evolutionary Teacher for Stage 2 Distillation.

Mirrors TeekasFigure's strong-selection evolutionary search (`Мобы - качество` / `0.02 x 49`
+ `BrushVariants::recolor` including analytical 16x16 vanilla dyes for two-tone tropical fish),
accelerated ~100x in PyTorch CUDA via inverse-warped brush-space evaluation (`P x P` local
patches sampled from `(canvas, target)`), followed by exact full-resolution `eval_delta_error`
verification (`mse_eval.wgsl` exact!) on the top-M non-overlapping NMS finalists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .brushes import DYES_RGB, BrushSet
from .compositor import color_error, composite_shape, eval_delta_error, oklab, pixel_error


@dataclass
class TeacherConfig:
    """Parameters of the GPU evolutionary teacher."""

    population_size: int = 2048
    generations: int = 12
    survival_rate: float = 0.04
    patch_size: int = 32  # Inverse-warped brush patch size for fast fitness screening
    top_m_proposals: int = 8  # Number of non-overlapping teacher candidates saved per snapshot
    verify_top_k: int = 48  # Candidates re-scored with exact full-res `eval_delta_error`
    luma_weight: float = 1.0
    use_oklab: bool = False
    scale_min: float = 0.10
    # Allow large base shapes on early strokes while preventing full-screen degenerate fills
    scale_max: float = 5.50
    max_dyed_share: float = 0.40


def _perceptual_vec(rgb: torch.Tensor, luma_weight: float, use_oklab: bool = False) -> torch.Tensor:
    """Port of `brush_variants::perceptual` / OKLab metric on `[..., 3]` tensors."""
    if use_oklab:
        orig_shape = rgb.shape
        flat = rgb.reshape(-1, 3, 1, 1)
        lab = oklab(flat).reshape(*orig_shape)
        lw = math.sqrt(max(luma_weight, 1.0e-4))
        return torch.stack([lw * lab[..., 0], lab[..., 1], lab[..., 2]], dim=-1)
    if luma_weight <= 0.0:
        return rgb
    y = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    cb = (rgb[..., 2] - y) / 1.8556
    cr = (rgb[..., 0] - y) / 1.5748
    return torch.stack([math.sqrt(luma_weight) * y, cb, cr], dim=-1)


class EvolutionaryTeacher:
    """Strong-selection GPU teacher producing top-M non-overlapping candidates per canvas state."""

    def __init__(
        self,
        brush_set: BrushSet,
        cfg: Optional[TeacherConfig] = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg or TeacherConfig()
        self.device = torch.device(device)
        self.brush_set = brush_set.to(self.device)
        self.textures = self.brush_set.textures  # [N, 4, S, S]
        self.shape_res = float(brush_set.shape_resolution)
        self.num_brushes = brush_set.num_brushes

        # Downsampled brush textures `[N, 4, P, P]` for ultra-fast inverse-warped screening
        P = self.cfg.patch_size
        self.patch_brushes = F.interpolate(
            self.textures, size=(P, P), mode="bilinear", align_corners=False
        ).contiguous()
        # Local UV coordinates `[-0.5, 0.5]` centered at patch texels
        lin = (torch.arange(P, device=self.device, dtype=torch.float32) + 0.5) / float(P) - 0.5
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # [P, P]
        self.local_u = gx.view(1, P, P)
        self.local_v = gy.view(1, P, P)

        # Group-uniform brush sampling & metadata
        probs = torch.zeros(self.num_brushes, device=self.device)
        for members in brush_set.group_members:
            w = 1.0 / (brush_set.num_groups * len(members))
            for idx in members:
                probs[idx] = w
        self.brush_probs = probs / probs.sum()

        self.is_two_tone = torch.tensor(
            [m.is_two_tone for m in brush_set.meta], dtype=torch.bool, device=self.device
        )
        self.is_counted_dyed = torch.tensor(
            [m.is_dyed and m.counted_as_dyed for m in brush_set.meta],
            dtype=torch.bool,
            device=self.device,
        )
        self.dyes_rgb = torch.from_numpy(DYES_RGB).to(self.device)  # [16, 3]
        self.dyes_perc = _perceptual_vec(
            self.dyes_rgb, self.cfg.luma_weight, use_oklab=self.cfg.use_oklab
        )  # [16, 3]
        self.dyes_sq = (self.dyes_perc * self.dyes_perc).sum(dim=-1)  # [16]

        # Precompute effective radius of each brush (in units of shape_res) for NMS
        area = (self.textures[:, 3] > 0.25).float().mean(dim=(1, 2)).clamp(min=0.04)
        self.brush_eff_radius = torch.sqrt(area / math.pi)

        # Group member lookup for fast color-variant recoloring (non-two-tone)
        self.group_of = torch.tensor(
            [m.group_id for m in brush_set.meta], dtype=torch.long, device=self.device
        )
        # Mean opaque color per brush in perceptual/OKLab space `[N, 3]`
        opaque = (self.textures[:, 3:4] > 0.5).float()
        mean_rgb = (self.textures[:, :3] * opaque).sum(dim=(2, 3)) / opaque.sum(dim=(2, 3)).clamp(min=1.0)
        self.brush_perc_color = _perceptual_vec(
            mean_rgb, self.cfg.luma_weight, use_oklab=self.cfg.use_oklab
        )  # [N, 3]

        # Group -> padded member table `[G, max_M]` for vectorized recolor
        max_m = max(len(m) for m in brush_set.group_members)
        G = brush_set.num_groups
        self.group_member_table = torch.zeros(G, max_m, dtype=torch.long, device=self.device)
        self.group_member_valid = torch.zeros(G, max_m, dtype=torch.bool, device=self.device)
        self.group_nat_table = torch.zeros(G, max_m, dtype=torch.long, device=self.device)
        self.group_nat_valid = torch.zeros(G, max_m, dtype=torch.bool, device=self.device)
        for gid, members in enumerate(brush_set.group_members):
            for j, idx in enumerate(members):
                self.group_member_table[gid, j] = idx
                self.group_member_valid[gid, j] = True
            for j, idx in enumerate(brush_set.group_natural[gid]):
                self.group_nat_table[gid, j] = idx
                self.group_nat_valid[gid, j] = True

    def _sample_patch_canvas_target(
        self,
        canvas_rgb: torch.Tensor,  # [1, 3, H, W]
        target_rgb: torch.Tensor,  # [1, 3, H, W]
        x: torch.Tensor,  # [K]
        y: torch.Tensor,
        scale: torch.Tensor,
        rotation: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inverse-warp `(canvas, target)` into each candidate's `P x P` local brush frame.

        Returns `(c_patch [K, 3, P, P], t_patch [K, 3, P, P], in_bounds [K, 1, P, P])`.
        """
        K = x.shape[0]
        _, _, H, W = canvas_rgb.shape
        P = self.cfg.patch_size

        size = (scale * self.shape_res).view(K, 1, 1)
        cos_r = torch.cos(rotation).view(K, 1, 1)
        sin_r = torch.sin(rotation).view(K, 1, 1)

        lx = self.local_u * size  # [K, P, P]
        ly = self.local_v * size
        # Forward rotate from brush-local to canvas pixels
        px = x.view(K, 1, 1) + lx * cos_r - ly * sin_r
        py = y.view(K, 1, 1) + lx * sin_r + ly * cos_r

        in_bounds = ((px >= 0.0) & (px <= float(W)) & (py >= 0.0) & (py <= float(H))).unsqueeze(1).float()
        gx = (2.0 * px / float(W)) - 1.0
        gy = (2.0 * py / float(H)) - 1.0
        grid = torch.stack([gx, gy], dim=-1)  # [K, P, P, 2]

        ct = torch.cat([canvas_rgb, target_rgb], dim=1).expand(K, -1, -1, -1)  # [K, 6, H, W]
        sampled = F.grid_sample(ct, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return sampled[:, :3], sampled[:, 3:], in_bounds

    def _recolor_vectorized(
        self,
        shape_idx: torch.Tensor,  # [K]
        t_patch: torch.Tensor,  # [K, 3, P, P]
        in_bounds: torch.Tensor,  # [K, 1, P, P]
        allow_dyed: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized port of `BrushVariants::recolor` on sampled `P x P` patches.

        Returns `(new_shape_idx [K], mode [K], body_rgb [K, 3], pattern_rgb [K, 3])`.
        """
        K = shape_idx.shape[0]
        dev = self.device
        brush = self.patch_brushes[shape_idx]  # [K, 4, P, P]
        alpha_mask = (brush[:, 3:4] >= 0.5).float() * in_bounds  # [K, 1, P, P]
        two_tone = self.is_two_tone[shape_idx]

        # 1. Non-two-tone: pick member in mob group whose perceptual/OKLab mean color best matches target
        denom = alpha_mask.sum(dim=(2, 3)).clamp(min=1.0e-5)  # [K, 1]
        t_mean = (t_patch * alpha_mask).sum(dim=(2, 3)) / denom  # [K, 3]
        t_perc = _perceptual_vec(t_mean, self.cfg.luma_weight, use_oklab=self.cfg.use_oklab)  # [K, 3]

        gid = self.group_of[shape_idx]
        if allow_dyed:
            pool_idx = self.group_member_table[gid]  # [K, max_M]
            pool_ok = self.group_member_valid[gid]
        else:
            pool_idx = self.group_nat_table[gid]
            pool_ok = self.group_nat_valid[gid]

        pool_colors = self.brush_perc_color[pool_idx]  # [K, max_M, 3]
        dist2 = (pool_colors - t_perc.unsqueeze(1)).pow(2).sum(dim=-1)  # [K, max_M]
        dist2 = dist2.masked_fill(~pool_ok, 1.0e9)
        best_j = dist2.argmin(dim=1)
        recolored_idx = pool_idx[torch.arange(K, device=dev), best_j]
        new_idx = torch.where(two_tone, shape_idx, recolored_idx)

        # 2. Two-tone tropical fish: analytical least-squares pick from 16x16 vanilla dyes
        body_rgb = torch.ones(K, 3, device=dev)
        pat_rgb = torch.ones(K, 3, device=dev)
        if bool(two_tone.any()):
            tt_ids = two_tone.nonzero(as_tuple=False).squeeze(-1)
            if allow_dyed:
                b_tex = brush[tt_ids]  # [T, 4, P, P]
                t_tt = t_patch[tt_ids]  # [T, 3, P, P]
                m_tt = alpha_mask[tt_ids]  # [T, 1, P, P]

                body_shade = b_tex[:, 0:1] * m_tt
                pat_shade = b_tex[:, 1:2] * m_tt

                b_sum = (body_shade * t_tt).sum(dim=(2, 3))  # [T, 3]
                b_sq = (body_shade * body_shade).sum(dim=(1, 2, 3))  # [T]
                p_sum = (pat_shade * t_tt).sum(dim=(2, 3))
                p_sq = (pat_shade * pat_shade).sum(dim=(1, 2, 3))

                if self.cfg.use_oklab:
                    b_mean = (b_sum / b_sq.clamp(min=1e-6).unsqueeze(1)).clamp(0.0, 1.0)
                    p_mean = (p_sum / p_sq.clamp(min=1e-6).unsqueeze(1)).clamp(0.0, 1.0)
                    b_lab = _perceptual_vec(b_mean, self.cfg.luma_weight, use_oklab=True)
                    p_lab = _perceptual_vec(p_mean, self.cfg.luma_weight, use_oklab=True)
                    b_cost = (b_lab.unsqueeze(1) - self.dyes_perc.unsqueeze(0)).pow(2).sum(dim=-1)
                    p_cost = (p_lab.unsqueeze(1) - self.dyes_perc.unsqueeze(0)).pow(2).sum(dim=-1)
                else:
                    b_sum_p = _perceptual_vec(b_sum, self.cfg.luma_weight)  # [T, 3]
                    p_sum_p = _perceptual_vec(p_sum, self.cfg.luma_weight)
                    # cost(d) = sq * |d|^2 - 2 * dot(d, sum)
                    b_cost = b_sq.unsqueeze(1) * self.dyes_sq.unsqueeze(0) - 2.0 * (b_sum_p @ self.dyes_perc.T)
                    p_cost = p_sq.unsqueeze(1) * self.dyes_sq.unsqueeze(0) - 2.0 * (p_sum_p @ self.dyes_perc.T)
                best_b = torch.where(b_sq > 1e-6, b_cost.argmin(dim=1), torch.zeros_like(tt_ids))
                best_p = torch.where(p_sq > 1e-6, p_cost.argmin(dim=1), torch.zeros_like(tt_ids))
                body_rgb[tt_ids] = self.dyes_rgb[best_b]
                pat_rgb[tt_ids] = self.dyes_rgb[best_p]
            else:
                body_rgb[tt_ids] = self.dyes_rgb[0]
                pat_rgb[tt_ids] = self.dyes_rgb[0]

        mode = torch.where(
            two_tone,
            torch.full((K,), 2.0, device=dev),
            torch.full((K,), 1.0, device=dev),
        )
        return new_idx, mode, body_rgb, pat_rgb

    @torch.no_grad()
    def _screen_batch(
        self,
        canvas_rgb: torch.Tensor,
        target_rgb: torch.Tensor,
        shape_idx: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        rotation: torch.Tensor,
        allow_dyed: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Screen K candidates via inverse-warped `P x P` patches + analytical recolor.

        Returns `(approx_delta_e [K], recolored_idx [K], mode [K], body_rgb [K, 3], pat_rgb [K, 3])`.
        """
        c_patch, t_patch, in_bounds = self._sample_patch_canvas_target(
            canvas_rgb, target_rgb, x, y, scale, rotation
        )
        new_idx, mode, body_rgb, pat_rgb = self._recolor_vectorized(
            shape_idx, t_patch, in_bounds, allow_dyed=allow_dyed
        )
        b_patch = self.patch_brushes[new_idx]  # [K, 4, P, P]
        alpha = b_patch[:, 3:4] * in_bounds

        is_tt = (mode > 1.5).view(-1, 1, 1, 1)
        tt_col = b_patch[:, 0:1] * body_rgb.view(-1, 3, 1, 1) + b_patch[:, 1:2] * pat_rgb.view(-1, 3, 1, 1)
        out_col = torch.where(is_tt, tt_col, b_patch[:, :3])

        comp = out_col * alpha + c_patch * (1.0 - alpha)
        cur_e = pixel_error(c_patch, t_patch, luma_weight=self.cfg.luma_weight, use_oklab=self.cfg.use_oklab)
        new_e = pixel_error(comp, t_patch, luma_weight=self.cfg.luma_weight, use_oklab=self.cfg.use_oklab)

        # Area Jacobian converts patch-pixel sum into true canvas-pixel delta error
        area_scale = (scale * self.shape_res / float(self.cfg.patch_size)).pow(2)
        approx_delta = (new_e - cur_e).sum(dim=(1, 2, 3)) * area_scale
        return approx_delta, new_idx, mode, body_rgb, pat_rgb

    @torch.no_grad()
    def search_step(
        self,
        canvas_rgb: torch.Tensor,  # [1, 3, H, W]
        target_rgb: torch.Tensor,  # [1, 3, H, W]
        *,
        allow_dyed: bool = True,
        step_frac: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Run evolutionary search and return Top-M verified non-overlapping candidates."""
        dev = self.device
        _, _, H, W = canvas_rgb.shape
        B = self.cfg.population_size

        # Aim initial positions toward high-error pixels (mirrors `aim_at_error` in hill_climber.rs)
        err_map = pixel_error(
            canvas_rgb, target_rgb, luma_weight=self.cfg.luma_weight, use_oklab=self.cfg.use_oklab
        ).reshape(-1)
        err_sum = float(err_map.sum().item())
        if err_sum > 1.0e-5:
            flat_pos = torch.multinomial(err_map / err_sum, num_samples=B, replacement=True)
            y = (flat_pos // W).float() + torch.rand(B, device=dev)
            x = (flat_pos % W).float() + torch.rand(B, device=dev)
        else:
            x = torch.rand(B, device=dev) * W
            y = torch.rand(B, device=dev) * H

        # Scale range adapts smoothly with progress while keeping multi-scale coverage
        s_max = min(self.cfg.scale_max, (min(H, W) * 1.1) / self.shape_res)
        s_min = self.cfg.scale_min
        log_min = math.log(s_min)
        log_max = math.log(max(s_max, s_min * 1.2))
        log_scale = log_min + torch.rand(B, device=dev) * (log_max - log_min)
        scale = torch.exp(log_scale)
        rotation = (torch.rand(B, device=dev) * 2.0 - 1.0) * math.pi
        shape_idx = torch.multinomial(self.brush_probs, num_samples=B, replacement=True)

        n_surv = max(8, int(round(B * self.cfg.survival_rate)))
        children_per = max(1, (B - n_surv) // n_surv)

        # Keep a spatially-niched archive (best candidate per 4x4 spatial cell) across generations
        # so multi-peak supervision survives even after the main population converges onto peak #0.
        grid_n = 4
        arch_x, arch_y, arch_sc, arch_rot = [], [], [], []
        arch_idx, arch_mode, arch_body, arch_pat, arch_scores = [], [], [], [], []

        for gen in range(self.cfg.generations):
            scores, shape_idx, mode, body_rgb, pat_rgb = self._screen_batch(
                canvas_rgb, target_rgb, shape_idx, x, y, scale, rotation, allow_dyed=allow_dyed
            )

            # Snapshot per-cell best candidates on early/mid/final generations for multi-peak diversity
            if gen in (0, max(1, self.cfg.generations // 2), self.cfg.generations - 1):
                gx_cell = (x / max(float(W), 1.0) * grid_n).long().clamp(0, grid_n - 1)
                gy_cell = (y / max(float(H), 1.0) * grid_n).long().clamp(0, grid_n - 1)
                cell_id = gy_cell * grid_n + gx_cell
                order_all = torch.argsort(scores)
                seen_cells = set()
                picked = []
                for ci in order_all[: min(B, 512)].tolist():
                    cid = int(cell_id[ci].item())
                    if cid not in seen_cells and float(scores[ci].item()) < -0.5:
                        seen_cells.add(cid)
                        picked.append(ci)
                        if len(seen_cells) >= grid_n * grid_n:
                            break
                if picked:
                    p_t = torch.tensor(picked, dtype=torch.long, device=dev)
                    arch_x.append(x[p_t])
                    arch_y.append(y[p_t])
                    arch_sc.append(scale[p_t])
                    arch_rot.append(rotation[p_t])
                    arch_idx.append(shape_idx[p_t])
                    arch_mode.append(mode[p_t])
                    arch_body.append(body_rgb[p_t])
                    arch_pat.append(pat_rgb[p_t])
                    arch_scores.append(scores[p_t])

            order = torch.argsort(scores)[:n_surv]

            sx, sy = x[order], y[order]
            ssc, srot = scale[order], rotation[order]
            sidx = shape_idx[order]

            if gen == self.cfg.generations - 1:
                break

            # Anneal mutation strength across generations
            decay = 1.0 - 0.75 * (gen / max(1, self.cfg.generations - 1))
            rep_x = sx.repeat_interleave(children_per)
            rep_y = sy.repeat_interleave(children_per)
            rep_sc = ssc.repeat_interleave(children_per)
            rep_rot = srot.repeat_interleave(children_per)
            rep_idx = sidx.repeat_interleave(children_per)

            # Spatial jitter proportional to shape size
            pos_std = (rep_sc * self.shape_res * 0.22 * decay).clamp(min=2.0, max=40.0)
            cx = (rep_x + torch.randn_like(rep_x) * pos_std).clamp(0.0, float(W))
            cy = (rep_y + torch.randn_like(rep_y) * pos_std).clamp(0.0, float(H))
            csc = (rep_sc * torch.exp(torch.randn_like(rep_sc) * (0.28 * decay))).clamp(s_min, s_max)
            crot = rep_rot + torch.randn_like(rep_rot) * (0.55 * decay)
            crot = torch.atan2(torch.sin(crot), torch.cos(crot))

            # 25% of children try a fresh mob brush at the surviving location/scale
            swap = torch.rand(rep_idx.shape[0], device=dev) < (0.30 * decay + 0.08)
            fresh_idx = torch.multinomial(self.brush_probs, num_samples=rep_idx.shape[0], replacement=True)
            cidx = torch.where(swap, fresh_idx, rep_idx)

            x = torch.cat([sx, cx], dim=0)[:B]
            y = torch.cat([sy, cy], dim=0)[:B]
            scale = torch.cat([ssc, csc], dim=0)[:B]
            rotation = torch.cat([srot, crot], dim=0)[:B]
            shape_idx = torch.cat([sidx, cidx], dim=0)[:B]

        # Combine converged top-16 finalists + spatially-niched archive for exact verification
        k_final = min(16, scores.shape[0])
        top_final = torch.argsort(scores)[:k_final]
        vx = torch.cat([x[top_final]] + arch_x, dim=0)
        vy = torch.cat([y[top_final]] + arch_y, dim=0)
        vsc = torch.cat([scale[top_final]] + arch_sc, dim=0)
        vrot = torch.cat([rotation[top_final]] + arch_rot, dim=0)
        vshape = torch.cat([shape_idx[top_final]] + arch_idx, dim=0)
        vmode = torch.cat([mode[top_final]] + arch_mode, dim=0)
        vbody = torch.cat([body_rgb[top_final]] + arch_body, dim=0)
        vpat = torch.cat([pat_rgb[top_final]] + arch_pat, dim=0)
        vapprox = torch.cat([scores[top_final]] + arch_scores, dim=0)

        # Cap total exact full-res evaluations at verify_top_k (keeping best approx scores)
        k_ver = min(self.cfg.verify_top_k, vx.shape[0])
        if vx.shape[0] > k_ver:
            keep = torch.argsort(vapprox)[:k_ver]
            vx, vy, vsc, vrot = vx[keep], vy[keep], vsc[keep], vrot[keep]
            vshape, vmode, vbody, vpat = vshape[keep], vmode[keep], vbody[keep], vpat[keep]

        # Score exact delta_e in chunks of 16 to stay well within VRAM
        exact_scores_list = []
        for start in range(0, k_ver, 16):
            end = min(start + 16, k_ver)
            c_len = end - start
            de = eval_delta_error(
                canvas_rgb=canvas_rgb.expand(c_len, -1, -1, -1),
                target_rgb=target_rgb.expand(c_len, -1, -1, -1),
                shape_rgba=self.textures[vshape[start:end]],
                x=vx[start:end],
                y=vy[start:end],
                scale=vsc[start:end],
                rotation=vrot[start:end],
                use_original_color=vmode[start:end],
                color_rgb=vbody[start:end],
                pattern_rgb=vpat[start:end],
                luma_weight=self.cfg.luma_weight,
                use_oklab=self.cfg.use_oklab,
                sampling="bilinear",
            )
            exact_scores_list.append(de)
        exact_delta = torch.cat(exact_scores_list, dim=0)
        exact_order = torch.argsort(exact_delta)

        # Greedy spatial NMS to extract Top-M non-overlapping positive-gain proposals
        M = self.cfg.top_m_proposals
        sel_x, sel_y, sel_sc, sel_rot, sel_idx, sel_gain = [], [], [], [], [], []
        sel_mode, sel_body, sel_pat, sel_rad = [], [], [], []

        for oi in exact_order.tolist():
            gain_val = -float(exact_delta[oi].item())
            if gain_val <= 0.10:
                break
            cx_v = float(vx[oi].item())
            cy_v = float(vy[oi].item())
            sc_v = float(vsc[oi].item())
            sh_v = int(vshape[oi].item())
            rad_v = float(self.brush_eff_radius[sh_v].item()) * sc_v * self.shape_res

            too_close = False
            for px_v, py_v, prad_v in zip(sel_x, sel_y, sel_rad):
                if math.hypot(cx_v - px_v, cy_v - py_v) < 0.60 * (rad_v + prad_v) + 6.0:
                    too_close = True
                    break
            if too_close:
                continue

            sel_x.append(cx_v)
            sel_y.append(cy_v)
            sel_sc.append(sc_v)
            sel_rot.append(float(vrot[oi].item()))
            sel_idx.append(sh_v)
            sel_gain.append(gain_val)
            sel_mode.append(float(vmode[oi].item()))
            sel_body.append(vbody[oi].cpu())
            sel_pat.append(vpat[oi].cpu())
            sel_rad.append(rad_v)
            if len(sel_x) >= M:
                break

        # Pad to M
        n_found = len(sel_x)
        pad = M - n_found
        return {
            "x": torch.tensor(sel_x + [0.0] * pad, dtype=torch.float32),
            "y": torch.tensor(sel_y + [0.0] * pad, dtype=torch.float32),
            "scale": torch.tensor(sel_sc + [1.0] * pad, dtype=torch.float32),
            "rotation": torch.tensor(sel_rot + [0.0] * pad, dtype=torch.float32),
            "shape_index": torch.tensor(sel_idx + [0] * pad, dtype=torch.long),
            "gain": torch.tensor(sel_gain + [0.0] * pad, dtype=torch.float32),
            "valid": torch.tensor([True] * n_found + [False] * pad, dtype=torch.bool),
            # Winner render metadata for stepping the canvas forward
            "winner_mode": torch.tensor(sel_mode[0] if n_found else 1.0, dtype=torch.float32),
            "winner_body": sel_body[0] if n_found else torch.ones(3),
            "winner_pat": sel_pat[0] if n_found else torch.ones(3),
        }

    @torch.no_grad()
    def _fast_neural_step(
        self,
        canvas_rgb: torch.Tensor,
        target_rgb: torch.Tensor,
        *,
        rollout_model: object,
        rollout_brush_z: torch.Tensor,
        allow_dyed: bool,
        top_k: int = 16,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Fast 1-pass neural proposal + exact OKLab/perceptual verification for DAgger stepping."""
        from .compositor import build_proposal_input

        _, _, H, W = canvas_rgb.shape
        metric_input = rollout_model.cfg.metric_input
        x_in = build_proposal_input(
            target_rgb,
            canvas_rgb,
            luma_weight=self.cfg.luma_weight,
            use_oklab=self.cfg.use_oklab if metric_input else rollout_model.cfg.oklab_scoring,
            metric_plane=metric_input,
        )
        with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
            gain, geom, query = rollout_model.canvas_net(x_in)
        gain_f, geom_f, query_f = gain.float(), geom.float(), query.float()
        brush_mask = None if allow_dyed else (~self.is_counted_dyed)
        dec = rollout_model.decode_proposals(
            gain_f,
            geom_f,
            query_f,
            rollout_brush_z,
            top_k=top_k,
            nms_kernel=3,
            brush_mask=brush_mask,
            canvas_size=(H, W),
        )
        # Expand top-2 brushes per peak (32 candidates total) for clean color variety
        top2_idx = torch.topk(dec.brush_logits[0], k=min(2, self.num_brushes), dim=-1).indices  # [K, 2]
        K, B2 = top2_idx.shape
        vx = dec.x[0].unsqueeze(1).expand(K, B2).reshape(-1)
        vy = dec.y[0].unsqueeze(1).expand(K, B2).reshape(-1)
        vsc = dec.scale[0].unsqueeze(1).expand(K, B2).reshape(-1).clamp(self.cfg.scale_min, self.cfg.scale_max)
        vrot = dec.rotation[0].unsqueeze(1).expand(K, B2).reshape(-1)
        vshape = top2_idx.reshape(-1)

        _, t_patch, in_bounds = self._sample_patch_canvas_target(canvas_rgb, target_rgb, vx, vy, vsc, vrot)
        vshape, vmode, vbody, vpat = self._recolor_vectorized(
            vshape, t_patch, in_bounds, allow_dyed=allow_dyed
        )

        # Exact full-res scoring in chunks of 16
        exact_scores_list = []
        total_c = vx.shape[0]
        for start in range(0, total_c, 16):
            end = min(start + 16, total_c)
            c_len = end - start
            de = eval_delta_error(
                canvas_rgb=canvas_rgb.expand(c_len, -1, -1, -1),
                target_rgb=target_rgb.expand(c_len, -1, -1, -1),
                shape_rgba=self.textures[vshape[start:end]],
                x=vx[start:end],
                y=vy[start:end],
                scale=vsc[start:end],
                rotation=vrot[start:end],
                use_original_color=vmode[start:end],
                color_rgb=vbody[start:end],
                pattern_rgb=vpat[start:end],
                luma_weight=self.cfg.luma_weight,
                use_oklab=self.cfg.use_oklab,
                sampling="bilinear",
            )
            exact_scores_list.append(de)
        exact_delta = torch.cat(exact_scores_list, dim=0)
        best_i = int(torch.argmin(exact_delta).item())
        if -float(exact_delta[best_i].item()) <= 0.10:
            return None
        return {
            "x": vx[best_i : best_i + 1].cpu(),
            "y": vy[best_i : best_i + 1].cpu(),
            "scale": vsc[best_i : best_i + 1].cpu(),
            "rotation": vrot[best_i : best_i + 1].cpu(),
            "shape_index": vshape[best_i : best_i + 1].cpu(),
            "winner_mode": vmode[best_i].cpu(),
            "winner_body": vbody[best_i].cpu(),
            "winner_pat": vpat[best_i].cpu(),
            "valid": torch.tensor([True]),
        }

    @torch.no_grad()
    def paint_trajectory(
        self,
        target_rgb: torch.Tensor,  # [1, 3, H, W]
        *,
        num_steps: int = 80,
        snapshot_steps: Optional[List[int]] = None,
        rollout_model: Optional[object] = None,
        rollout_brush_z: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, torch.Tensor]]:
        """Roll forward a full painting trajectory and collect `(canvas, top-M proposals)` snapshots.

        When `rollout_model` + `rollout_brush_z` are provided, non-snapshot steps advance via
        on-policy DAgger neural proposals (verified under exact `eval_delta_error`), while every
        snapshot step runs the full strong evolutionary teacher - ~10x faster and directly fixes
        late-stage covariate shift across 0..200+ strokes!
        """
        _, _, H, W = target_rgb.shape
        canvas = torch.zeros_like(target_rgb)

        if snapshot_steps is None:
            # Cover empty canvas, early coarse shapes, mid-stage, and fine detail
            snap_set = {
                s
                for s in [0, 1, 2, 4, 7, 11, 16, 23, 32, 44, 60, 79, 100, 130, 160, 200]
                if s < num_steps
            }
        else:
            snap_set = set(snapshot_steps)

        snapshots: List[Dict[str, torch.Tensor]] = []
        dyed_placed = 0
        max_dyed = int(round(num_steps * self.cfg.max_dyed_share))
        last_snap = max(snap_set) if snap_set else (num_steps - 1)

        for step in range(min(num_steps, last_snap + 1)):
            allow_dyed = dyed_placed < max_dyed
            is_snap = step in snap_set

            res = None
            if (not is_snap) and (rollout_model is not None) and (rollout_brush_z is not None):
                res = self._fast_neural_step(
                    canvas,
                    target_rgb,
                    rollout_model=rollout_model,
                    rollout_brush_z=rollout_brush_z,
                    allow_dyed=allow_dyed,
                )

            if res is None:
                res = self.search_step(
                    canvas, target_rgb, allow_dyed=allow_dyed, step_frac=step / max(1, num_steps)
                )

            if not bool(res["valid"][0]):
                break

            if is_snap:
                snapshots.append(
                    {
                        "step": step,
                        "canvas_u8": torch.round(canvas.squeeze(0).clamp(0, 1) * 255.0).to(torch.uint8).cpu(),
                        "x": res["x"],
                        "y": res["y"],
                        "scale": res["scale"],
                        "rotation": res["rotation"],
                        "shape_index": res["shape_index"],
                        "gain": res["gain"],
                        "valid": res["valid"],
                    }
                )
                if step >= last_snap:
                    break

            # Composite winner #0 onto canvas (quantize to u8 to match `composite.wgsl` Rgba8Unorm!)
            w_idx = int(res["shape_index"][0].item())
            if bool(self.is_counted_dyed[w_idx]) or float(res["winner_mode"].item()) > 1.5:
                dyed_placed += 1

            canvas = composite_shape(
                canvas_rgb=canvas,
                shape_rgba=self.textures[w_idx : w_idx + 1],
                x=res["x"][0:1].to(self.device),
                y=res["y"][0:1].to(self.device),
                scale=res["scale"][0:1].to(self.device),
                rotation=res["rotation"][0:1].to(self.device),
                use_original_color=res["winner_mode"].view(1).to(self.device),
                color_rgb=res["winner_body"].view(1, 3).to(self.device),
                pattern_rgb=res["winner_pat"].view(1, 3).to(self.device),
                sampling="bilinear",
                quantize_u8=True,
            )

        return snapshots
