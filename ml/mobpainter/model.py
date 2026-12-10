"""MobPainter: Dual-Encoder Dense Multi-Scale Proposal Network.

Architecture:
- `BrushEncoder`: encodes arbitrary `[N, 4, 64, 64]` RGBA brushes into L2-normalized
  embeddings `Z in R^(N x D)` (run once per brush set).
- `CanvasProposalNet`: takes 10-channel canvas/target/residual/error input `[B, 10, H, W]`,
  extracts multi-scale features down to `H/32 x W/32`, fuses via FPN to `H/4 x W/4`,
  and predicts per-anchor (`A = 3`: Small / Medium / Large):
    1. `gain`: `[B, A, H/4, W/4]` - predicted `log1p(max(0, -delta_E))`
    2. `geom`: `[B, A, 5, H/4, W/4]` - `(dx, dy, d_log_scale, cos_r, sin_r)`, plus
       `log_aspect` with `aspect_output`
    3. `query`: `[B, A, D, H/4, W/4]` - L2-normalized brush query vector
- `MobPainter`: binds `CanvasProposalNet` + `BrushEncoder` + learnable temperature `tau`
  (`q · Z^T / tau`), with runtime brush masking and NMS proposal decoding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MobPainterConfig


class ConvBnAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU (fuses cleanly in ONNX/DirectML)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Lightweight residual 3x3 block (fast Winograd kernels on DirectML/CUDA)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBnAct(in_ch, out_ch, kernel_size=3, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


def _make_stage(in_ch: int, out_ch: int, depth: int, stride: int = 2) -> nn.Sequential:
    blocks: List[nn.Module] = [ResBlock(in_ch, out_ch, stride=stride)]
    for _ in range(1, depth):
        blocks.append(ResBlock(out_ch, out_ch, stride=1))
    return nn.Sequential(*blocks)


class BrushEncoder(nn.Module):
    """Encodes `[N, 4, 64, 64]` brush RGBA textures into L2-normalized `[N, D]` embeddings."""

    def __init__(self, in_channels: int = 4, embed_dim: int = 128) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        self.stem = ConvBnAct(in_channels, 32, kernel_size=3, stride=2)  # 64 -> 32
        self.stage1 = _make_stage(32, 64, depth=2, stride=2)  # 32 -> 16
        self.stage2 = _make_stage(64, 128, depth=2, stride=2)  # 16 -> 8
        self.stage3 = _make_stage(128, 192, depth=2, stride=2)  # 8 -> 4

        # Combine average pooling (color/fill mass) and max pooling (silhouette/pattern peaks)
        self.proj = nn.Sequential(
            nn.Linear(192 * 2, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, embed_dim),
        )

    def forward(self, brushes: torch.Tensor) -> torch.Tensor:
        x = self.stem(brushes)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        avg_p = x.mean(dim=(2, 3))
        max_p = x.amax(dim=(2, 3))
        z = self.proj(torch.cat([avg_p, max_p], dim=1))
        return F.normalize(z, p=2, dim=-1, eps=1.0e-6)


# scale_y / scale_x within exp(+-2.5) ~= [0.08x, 12x].
MAX_LOG_ASPECT = 2.5


def split_aspect(scale: torch.Tensor, log_aspect: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(scale_x, scale_y)` of a stroke whose geometric-mean scale is `scale`."""
    half = 0.5 * log_aspect
    return scale * torch.exp(-half), scale * torch.exp(half)


class CanvasProposalNet(nn.Module):
    """Dense multi-scale FPN proposal network outputting `H/4 x W/4` dense maps."""

    def __init__(self, cfg: MobPainterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c2, c3, c4, c5 = cfg.stage_channels
        d2, d3, d4, d5 = cfg.stage_depths
        fpn_dim = cfg.fpn_dim
        num_anchors = cfg.num_anchors
        embed_dim = cfg.embed_dim

        # Encoder: H -> H/2 -> H/4 -> H/8 -> H/16 -> H/32
        self.stem = ConvBnAct(cfg.in_channels, cfg.stem_channels, kernel_size=3, stride=2)
        self.stage2 = _make_stage(cfg.stem_channels, c2, depth=d2, stride=2)  # H/4
        self.stage3 = _make_stage(c2, c3, depth=d3, stride=2)  # H/8
        self.stage4 = _make_stage(c3, c4, depth=d4, stride=2)  # H/16
        self.stage5 = _make_stage(c4, c5, depth=d5, stride=2)  # H/32

        # Top-down FPN -> P2 at H/4 x W/4
        self.lat5 = nn.Conv2d(c5, fpn_dim, kernel_size=1, bias=False)
        self.lat4 = nn.Conv2d(c4, fpn_dim, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(c3, fpn_dim, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(c2, fpn_dim, kernel_size=1, bias=False)

        self.smooth4 = ConvBnAct(fpn_dim, fpn_dim, kernel_size=3)
        self.smooth3 = ConvBnAct(fpn_dim, fpn_dim, kernel_size=3)
        self.smooth2 = ConvBnAct(fpn_dim, fpn_dim, kernel_size=3)

        # Prediction towers at H/4 x W/4
        self.geo_tower = nn.Sequential(
            ConvBnAct(fpn_dim, fpn_dim, kernel_size=3),
            ConvBnAct(fpn_dim, fpn_dim, kernel_size=3),
        )
        self.query_tower = nn.Sequential(
            ConvBnAct(fpn_dim, fpn_dim, kernel_size=3),
            ConvBnAct(fpn_dim, fpn_dim, kernel_size=3),
        )

        self.gain_head = nn.Conv2d(fpn_dim, num_anchors, kernel_size=1)
        self.geom_head = nn.Conv2d(fpn_dim, num_anchors * cfg.geom_dims, kernel_size=1)
        self.query_head = nn.Conv2d(fpn_dim, num_anchors * embed_dim, kernel_size=1)

        # Register anchor scales for geometry decoding
        self.register_buffer(
            "anchor_log_scales",
            torch.tensor([math.log(s) for s in cfg.anchor_scales], dtype=torch.float32),
            persistent=True,
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: `[B, 10, H, W]` proposal input (H, W divisible by 32 recommended for DirectML).

        Returns:
            gain: `[B, A, H/4, W/4]` predicted `log1p(gain)`
            geom: `[B, A, 5 or 6, H/4, W/4]` `(dx, dy, d_log_scale, cos_r, sin_r[, log_aspect])`
            query: `[B, A, D, H/4, W/4]` L2-normalized brush query vectors
        """
        s1 = self.stem(x)
        c2 = self.stage2(s1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)

        p5 = self.lat5(c5)
        p4 = self.smooth4(
            self.lat4(c4)
            + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3 = self.smooth3(
            self.lat3(c3)
            + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth2(
            self.lat2(c2)
            + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )

        B, _, H4, W4 = p2.shape
        A = self.cfg.num_anchors
        D = self.cfg.embed_dim

        geo_feat = self.geo_tower(p2)
        gain = self.gain_head(geo_feat)  # [B, A, H4, W4]

        raw_geom = self.geom_head(geo_feat).view(B, A, self.cfg.geom_dims, H4, W4)
        dx = 1.5 * torch.tanh(raw_geom[:, :, 0:1])
        dy = 1.5 * torch.tanh(raw_geom[:, :, 1:2])
        # Bounded log-scale residual: exp(+-1.5) ~= [0.22x, 4.48x] around each anchor
        d_log_scale = 1.5 * torch.tanh(raw_geom[:, :, 2:3])
        rot_vec = F.normalize(raw_geom[:, :, 3:5], p=2, dim=2, eps=1.0e-6)
        parts = [dx, dy, d_log_scale, rot_vec]
        if self.cfg.aspect_output:
            parts.append(MAX_LOG_ASPECT * torch.tanh(raw_geom[:, :, 5:6]))
        geom = torch.cat(parts, dim=2)  # [B, A, 5 or 6, H4, W4]

        q_feat = self.query_tower(p2)
        query = self.query_head(q_feat).view(B, A, D, H4, W4)
        query = F.normalize(query, p=2, dim=2, eps=1.0e-6)

        return gain, geom, query


@dataclass
class DecodedProposals:
    """Top-K decoded candidate proposals ready for evaluation or Rust `HillClimber::evolve_seeded`."""

    x: torch.Tensor  # [B, K] pixels
    y: torch.Tensor  # [B, K] pixels
    scale: torch.Tensor  # [B, K]
    rotation: torch.Tensor  # [B, K] radians
    log_aspect: torch.Tensor  # [B, K] log(scale_y / scale_x), 0 without `aspect_output`
    shape_index: torch.Tensor  # [B, K] int64
    gain: torch.Tensor  # [B, K] predicted log1p gain
    brush_logits: torch.Tensor  # [B, K, N]


class MobPainter(nn.Module):
    """Full Dual-Encoder MobPainter model combining canvas proposals and brush matching."""

    def __init__(self, cfg: Optional[MobPainterConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MobPainterConfig()
        self.canvas_net = CanvasProposalNet(self.cfg)
        self.brush_encoder = BrushEncoder(in_channels=4, embed_dim=self.cfg.embed_dim)
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / self.cfg.init_temperature), dtype=torch.float32)
        )
        # `[G, D]` when the model picks a mob group instead of a brush.
        self.register_parameter("group_table", None)

    def enable_group_table(self, init: torch.Tensor) -> None:
        """Learn one embedding per mob group, starting from `init` `[G, D]`."""
        self.group_table = nn.Parameter(init.detach().clone().float())

    def brush_embeddings(self, encoder_textures: torch.Tensor) -> torch.Tensor:
        """`Z`: the group table when enabled, else the encoded brushes."""
        if self.group_table is not None:
            return F.normalize(self.group_table, dim=-1)
        return self.encode_brushes(encoder_textures)

    def load_weights(self, state: Dict[str, torch.Tensor]) -> None:
        """`load_state_dict` that also takes a checkpoint with fewer input planes or
        without the aspect output: the missing weights start at zero, so the model
        first behaves as the old one."""
        own_state = self.state_dict()
        key = "canvas_net.stem.conv.weight"
        own = own_state[key]
        if key in state and state[key].shape[1] < own.shape[1]:
            widened = torch.zeros_like(own)
            widened[:, : state[key].shape[1]] = state[key]
            state = {**state, key: widened}
        anchors, dims = self.cfg.num_anchors, self.cfg.geom_dims
        for key in ("canvas_net.geom_head.weight", "canvas_net.geom_head.bias"):
            old = state.get(key)
            if old is not None and old.shape[0] < own_state[key].shape[0]:
                old_dims = old.shape[0] // anchors
                widened = torch.zeros_like(own_state[key]).view(anchors, dims, *old.shape[1:])
                widened[:, :old_dims] = old.view(anchors, old_dims, *old.shape[1:])
                state = {**state, key: widened.view_as(own_state[key])}
        self.load_state_dict(state)

    def encode_brushes(self, brush_textures: torch.Tensor) -> torch.Tensor:
        """Compute L2-normalized brush embeddings `Z in R^(N x D)`."""
        return self.brush_encoder(brush_textures)

    def temperature_scale(self) -> torch.Tensor:
        """Returns `1 / tau`, clamped for numerical stability (CLIP-style)."""
        return self.logit_scale.exp().clamp(min=1.0, max=50.0)

    def match_brushes(
        self,
        query: torch.Tensor,
        brush_embeddings: torch.Tensor,
        brush_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute scaled cosine similarity `q · Z^T / tau`.

        Args:
            query: `[..., D]` L2-normalized query vectors.
            brush_embeddings: `[N, D]` L2-normalized brush embeddings `Z`.
            brush_mask: Optional `[N]` bool tensor (`True` = allowed).

        Returns:
            `[..., N]` brush logits.
        """
        logits = torch.matmul(query, brush_embeddings.transpose(0, 1)) * self.temperature_scale()
        if brush_mask is not None:
            mask = brush_mask.to(device=logits.device, dtype=torch.bool)
            logits = logits.masked_fill(~mask, -1.0e4)
        return logits

    def forward(
        self,
        x: torch.Tensor,
        brush_embeddings: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        gain, geom, query = self.canvas_net(x)
        out = {"gain": gain, "geom": geom, "query": query}
        if brush_embeddings is not None:
            out["brush_embeddings"] = brush_embeddings
        return out

    @torch.no_grad()
    def decode_proposals(
        self,
        gain: torch.Tensor,
        geom: torch.Tensor,
        query: torch.Tensor,
        brush_embeddings: torch.Tensor,
        *,
        top_k: int = 64,
        nms_kernel: int = 3,
        brush_mask: Optional[torch.Tensor] = None,
        canvas_size: Optional[Tuple[int, int]] = None,
    ) -> DecodedProposals:
        """Decode top-K non-overlapping proposals from dense outputs via spatial NMS.

        Args:
            gain: `[B, A, H4, W4]`
            geom: `[B, A, 5 or 6, H4, W4]`
            query: `[B, A, D, H4, W4]`
            brush_embeddings: `[N, D]`
            top_k: Number of proposals to keep per image.
            nms_kernel: Odd kernel size for 2D local-max NMS on gain heatmap (1 disables NMS).
            brush_mask: Optional `[N]` bool tensor masking disallowed brushes at runtime.
            canvas_size: Optional `(H, W)` to clamp `(x, y)` inside valid canvas pixels.
        """
        B, A, H4, W4 = gain.shape
        D = query.shape[2]
        stride = float(self.cfg.stride)

        if nms_kernel > 1:
            pad = nms_kernel // 2
            pooled = F.max_pool2d(gain, kernel_size=nms_kernel, stride=1, padding=pad)
            is_peak = gain >= (pooled - 1.0e-7)
            scores = torch.where(is_peak, gain, torch.full_like(gain, -1.0e9))
        else:
            scores = gain

        flat_scores = scores.reshape(B, A * H4 * W4)
        k = min(top_k, flat_scores.shape[1])
        top_gain, flat_idx = torch.topk(flat_scores, k=k, dim=1)  # [B, K]

        hw = H4 * W4
        anchor_idx = flat_idx // hw
        rem = flat_idx % hw
        row_idx = rem // W4
        col_idx = rem % W4

        # Gather geom [B, K, G] and query [B, K, D]
        G = geom.shape[2]
        geom_flat = geom.permute(0, 1, 3, 4, 2).reshape(B, A * H4 * W4, G)
        query_flat = query.permute(0, 1, 3, 4, 2).reshape(B, A * H4 * W4, D)
        idx_geo = flat_idx.unsqueeze(-1).expand(B, k, G)
        idx_q = flat_idx.unsqueeze(-1).expand(B, k, D)

        sel_geom = torch.gather(geom_flat, dim=1, index=idx_geo)  # [B, K, G]
        sel_query = torch.gather(query_flat, dim=1, index=idx_q)  # [B, K, D]

        x = (col_idx.to(gain.dtype) + 0.5 + sel_geom[..., 0]) * stride
        y = (row_idx.to(gain.dtype) + 0.5 + sel_geom[..., 1]) * stride
        if canvas_size is not None:
            h_lim, w_lim = float(canvas_size[0]), float(canvas_size[1])
            x = x.clamp(0.0, w_lim)
            y = y.clamp(0.0, h_lim)

        base_log_s = self.canvas_net.anchor_log_scales[anchor_idx]
        scale = torch.exp(base_log_s + sel_geom[..., 2]).clamp(
            self.cfg.scale_min, self.cfg.scale_max
        )
        rotation = torch.atan2(sel_geom[..., 4], sel_geom[..., 3])

        brush_logits = self.match_brushes(sel_query, brush_embeddings, brush_mask=brush_mask)
        shape_index = brush_logits.argmax(dim=-1)

        return DecodedProposals(
            x=x,
            y=y,
            scale=scale,
            rotation=rotation,
            log_aspect=sel_geom[..., 5] if G > 5 else torch.zeros_like(rotation),
            shape_index=shape_index,
            gain=top_gain,
            brush_logits=brush_logits,
        )


def pick_peaks(
    gain: torch.Tensor, cell_weight: torch.Tensor, max_peaks: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strongest 3x3 peaks of `gain` `[1, A, H4, W4]`, the way the app picks them.

    A cell is a peak when no valid cell of its 3x3 neighbourhood on the same anchor
    beats it by more than `1e-7`. `cell_weight` `[1, 1, H4, W4]` scales positive
    gains; `0` marks padding cells, which are neither peaks nor neighbours.

    Returns `(score [K], flat_index [K])`, strongest first; past the last peak the
    score is `-inf`.
    """
    valid = cell_weight > 0
    neg_inf = torch.full_like(gain, float("-inf"))
    masked = torch.where(valid, gain, neg_inf)
    pooled = F.max_pool2d(masked, kernel_size=3, stride=1, padding=1)
    peak = valid & ~(pooled > masked + 1.0e-7)
    weighted = torch.where(masked > 0, masked * cell_weight, masked)
    return torch.topk(torch.where(peak, weighted, neg_inf).reshape(-1), max_peaks)


class MobPainterPeaksOnnxWrapper(nn.Module):
    """The app's ONNX graph: the dense net, `pick_peaks` and brush matching.

    Only the picked peaks leave the GPU instead of the ~11 MB query map, while
    brush embeddings stay a runtime input (any brush set, no re-export).
    """

    def __init__(self, model: MobPainter, max_peaks: int = 256) -> None:
        super().__init__()
        self.canvas_net = model.canvas_net
        self.max_peaks = max_peaks

    def forward(
        self,
        x: torch.Tensor,  # [1, 10, H, W]
        cell_weight: torch.Tensor,  # [1, 1, H/4, W/4]
        brush_embeddings: torch.Tensor,  # [N, D]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(peak_score [K], peak_index [K], peak_geom [K, G], peak_logits [K, N])`.

        `peak_index` is the flat `(anchor, row, col)` cell, `peak_geom` the raw
        `(dx, dy, d_log_scale, cos_r, sin_r[, log_aspect])` and `peak_logits` the unscaled `q · Z^T`.
        """
        gain, geom, query = self.canvas_net(x)
        anchors, dims, dim = gain.shape[1], geom.shape[2], query.shape[2]
        score, index = pick_peaks(gain, cell_weight, self.max_peaks)
        geom_cells = geom.reshape(anchors, dims, -1).permute(0, 2, 1).reshape(-1, dims)
        query_cells = query.reshape(anchors, dim, -1).permute(0, 2, 1).reshape(-1, dim)
        peak_geom = geom_cells.index_select(0, index)
        peak_query = query_cells.index_select(0, index)
        logits = torch.matmul(peak_query, brush_embeddings.transpose(0, 1))
        return score, index, peak_geom, logits
