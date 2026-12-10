"""Configuration for MobPainter architecture, rendering, and datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOB_EXPORT_DIR = (
    REPO_ROOT
    / "minecraft"
    / "mob-exporter"
    / "run"
    / "teekasfigure_exports"
    / "mobs_top_20261120_195419_277"
)


@dataclass(frozen=True)
class MobPainterConfig:
    """Shared hyperparameters for MobPainter model, compositor, and export."""

    # Brush & compositor geometry (matches `Мобы - качество.toml`)
    shape_resolution: int = 128
    brush_encoder_size: int = 64
    scale_min: float = 0.10
    scale_max: float = 8.50
    luma_weight: float = 1.0
    oklab_scoring: bool = False

    # Dense proposal grid & scale anchors (Small / Medium / Large)
    # Log-spaced across [scale_min, scale_max] so each anchor handles ~3.7x scale band.
    stride: int = 4
    anchor_scales: Tuple[float, float, float] = (0.20, 0.75, 2.80)

    # Network widths (tuned for fast DirectML inference on RTX 3050 Ti)
    # target(3) + canvas(3) + (target-canvas)(3) + perceptual_error(1), plus an OKLab flag
    # plane (11) when one model serves both scoring metrics and a tinted flag plane (12)
    # when it serves both color modes
    in_channels: int = 10
    stem_channels: int = 32
    stage_channels: Tuple[int, int, int, int] = (48, 96, 160, 256)
    stage_depths: Tuple[int, int, int, int] = (2, 2, 3, 2)
    fpn_dim: int = 128
    embed_dim: int = 128
    init_temperature: float = 0.07
    # A sixth geometry output: log(scale_y / scale_x), for brushes stretched by
    # `evolve_non_uniform_scale`; the scale outputs are then the geometric mean.
    aspect_output: bool = False

    # Default paths
    mob_export_dir: Path = field(default_factory=lambda: DEFAULT_MOB_EXPORT_DIR)

    @property
    def num_anchors(self) -> int:
        return len(self.anchor_scales)

    @property
    def geom_dims(self) -> int:
        return 6 if self.aspect_output else 5

    @property
    def metric_input(self) -> bool:
        """The input carries the scoring metric as a flag plane."""
        return self.in_channels >= 11

    @property
    def tinted_input(self) -> bool:
        """The input also carries the color mode as a flag plane."""
        return self.in_channels == 12
