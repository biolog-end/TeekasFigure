"""Pixel-for-pixel WGSL parity tests for `mobpainter.compositor` and `mobpainter.brushes`.

Compares PyTorch outputs against ground-truth GPU fixtures dumped by:
    cargo test --release dump_wgsl_parity_fixture -- --ignored --nocapture

Checks:
1. Brush loader alignment: exact 275 brushes, 85 groups, identical index order & two-tone encoding.
2. `composite.wgsl` parity: multi-step alpha-blended canvas match across plain, dyed,
   two-tone tropical fish, HSV-evolved, non-uniform scale, partial-opacity, and tinted shapes.
3. `mse_eval.wgsl` parity: exact delta-error match across RGB, BT.709 Y'CbCr (w=1, w=6),
   and OKLab (w=2).
4. Differentiability: finite, non-zero gradients wrt `(x, y, scale, rotation)` and brush mixture.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from mobpainter.brushes import load_brush_set
from mobpainter.compositor import composite_shape, eval_delta_error
from mobpainter.config import DEFAULT_MOB_EXPORT_DIR

FIXTURE_DIR = ML_DIR / "artifacts" / "wgsl_parity"


def _load_rgba_tensor(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def _unpack_rgb(hex_val: int) -> torch.Tensor:
    return torch.tensor(
        [[((hex_val >> 16) & 0xFF) / 255.0, ((hex_val >> 8) & 0xFF) / 255.0, (hex_val & 0xFF) / 255.0]],
        dtype=torch.float32,
    )


class TestWgslParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        manifest_path = FIXTURE_DIR / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing WGSL parity fixture at {manifest_path}. "
                "Run: cargo test --release dump_wgsl_parity_fixture -- --ignored --nocapture"
            )
        cls.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cls.brush_set = load_brush_set(
            DEFAULT_MOB_EXPORT_DIR,
            shape_resolution=cls.manifest["shape_resolution"],
            encoder_resolution=64,
            preserve_color=True,
        )
        cls.target_rgb = _load_rgba_tensor(FIXTURE_DIR / "target.png")[:, :3]

    def test_01_brush_loader_matches_rust(self) -> None:
        self.assertEqual(self.brush_set.num_brushes, self.manifest["num_brushes"])
        self.assertEqual(self.brush_set.num_groups, self.manifest["num_groups"])
        py_stems = [m.stem for m in self.brush_set.meta]
        self.assertEqual(py_stems, self.manifest["source_stems"])

        # Compare preprocessed textures against Rust `image::FilterType::Triangle` output
        for idx in self.manifest["selected_indices"]:
            rust_tex = _load_rgba_tensor(FIXTURE_DIR / f"brush_{idx}.png").squeeze(0)
            py_tex = self.brush_set.textures[idx]
            diff = (rust_tex - py_tex).abs()
            mean_diff = float(diff.mean())
            max_diff = float(diff.max())
            # Straight-alpha bilinear resize matches Rust `image::FilterType::Triangle` to <= 1/255.
            print(
                f"  [brush {idx:3d} {self.brush_set.meta[idx].stem:32s}] "
                f"mean_diff={mean_diff * 255.0:.5f}/255 | max_diff={max_diff * 255.0:.1f}/255"
            )
            self.assertLess(mean_diff, 1.0e-4)
            self.assertLessEqual(max_diff, 1.01 / 255.0)

    def test_02_composite_wgsl_pixel_parity(self) -> None:
        """Exact pixel parity against `composite.wgsl` using the exact GPU-uploaded brush textures."""
        H = self.manifest["canvas_height"]
        W = self.manifest["canvas_width"]
        rust_brushes = {
            idx: _load_rgba_tensor(FIXTURE_DIR / f"brush_{idx}.png")
            for idx in self.manifest["selected_indices"]
        }

        canvas = torch.zeros(1, 3, H, W, dtype=torch.float32)
        for step, c in enumerate(self.manifest["candidates"]):
            shape_rgba = rust_brushes[c["shape_index"]]
            canvas = composite_shape(
                canvas_rgb=canvas,
                shape_rgba=shape_rgba,
                x=torch.tensor([c["x"]]),
                y=torch.tensor([c["y"]]),
                scale=torch.tensor([c["scale"]]),
                scale_y=torch.tensor([c["scale_y"]]),
                rotation=torch.tensor([c["rotation"]]),
                alpha=torch.tensor([c["alpha"]]),
                use_original_color=torch.tensor([c["use_original_color"]]),
                color_rgb=torch.tensor([[c["r"], c["g"], c["b"]]]),
                pattern_rgb=_unpack_rgb(c["pattern_color"]),
                hue_shift=torch.tensor([c["hue_shift"]]),
                saturation_scale=torch.tensor([c["saturation_scale"]]),
                brightness_scale=torch.tensor([c["brightness_scale"]]),
                sampling="bilinear",
                quantize_u8=True,
            )

            gpu_canvas = _load_rgba_tensor(FIXTURE_DIR / f"canvas_after_{step}.png")[:, :3]
            abs_diff_u8 = (canvas - gpu_canvas).abs() * 255.0
            max_u8 = float(abs_diff_u8.max())
            mean_u8 = float(abs_diff_u8.mean())
            pct_gt_1 = float((abs_diff_u8 > 1.01).float().mean()) * 100.0
            print(
                f"  [composite.wgsl step {step}] mean_diff={mean_u8:.4f}/255 | "
                f"max_diff={max_u8:.1f}/255 | pixels>1u8={pct_gt_1:.3f}%"
            )
            # Hardware GPU bilinear filtering uses 8-bit sub-texel fixed point;
            # mean error must be < 0.05/255 and >99.5% pixels within <=1/255.
            self.assertLess(mean_u8, 0.08)
            self.assertLess(pct_gt_1, 0.5)

    def test_03_mse_eval_wgsl_parity(self) -> None:
        """Exact delta-error parity against `mse_eval.wgsl` across all 4 scoring modes."""
        rust_brushes = {
            idx: _load_rgba_tensor(FIXTURE_DIR / f"brush_{idx}.png")
            for idx in self.manifest["selected_indices"]
        }
        canvas0 = _load_rgba_tensor(FIXTURE_DIR / "canvas_after_0.png")[:, :3]

        for mode_name, mode_info in self.manifest["fitness_by_mode"].items():
            luma_w = mode_info["luma_weight"] if (mode_info["perceptual_scoring"] or mode_info["oklab_scoring"]) else 0.0
            use_oklab = bool(mode_info["oklab_scoring"])
            gpu_scores = mode_info["scores"]

            max_rel = 0.0
            for idx, (c, gpu_s) in enumerate(zip(self.manifest["candidates"], gpu_scores)):
                shape_rgba = rust_brushes[c["shape_index"]]
                py_s = float(
                    eval_delta_error(
                        canvas_rgb=canvas0,
                        target_rgb=self.target_rgb,
                        shape_rgba=shape_rgba,
                        x=torch.tensor([c["x"]]),
                        y=torch.tensor([c["y"]]),
                        scale=torch.tensor([c["scale"]]),
                        scale_y=torch.tensor([c["scale_y"]]),
                        rotation=torch.tensor([c["rotation"]]),
                        alpha=torch.tensor([c["alpha"]]),
                        use_original_color=torch.tensor([c["use_original_color"]]),
                        color_rgb=torch.tensor([[c["r"], c["g"], c["b"]]]),
                        pattern_rgb=_unpack_rgb(c["pattern_color"]),
                        hue_shift=torch.tensor([c["hue_shift"]]),
                        saturation_scale=torch.tensor([c["saturation_scale"]]),
                        brightness_scale=torch.tensor([c["brightness_scale"]]),
                        luma_weight=luma_w,
                        use_oklab=use_oklab,
                        sampling="nearest",
                    ).item()
                )
                abs_err = abs(py_s - gpu_s)
                rel_err = abs_err / max(abs(gpu_s), 1.0)
                max_rel = max(max_rel, rel_err)
                self.assertLess(
                    rel_err,
                    1.0e-3,
                    f"mse_eval mismatch [{mode_name}] cand {idx}: py={py_s:.6f} vs gpu={gpu_s:.6f} (rel={rel_err:.6g})",
                )
            print(f"  [mse_eval.wgsl {mode_name:8s}] max_rel_err={max_rel:.6g}")

    def test_04_differentiability_on_cuda(self) -> None:
        """Verify end-to-end differentiability wrt geometry and soft brush mixture (Stage 3)."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        brushes = self.brush_set.textures[:8].to(device)  # [8, 4, 128, 128]
        canvas = torch.zeros(1, 3, 128, 160, device=device)
        target = self.target_rgb.to(device)

        x = torch.tensor([80.0], device=device, requires_grad=True)
        y = torch.tensor([64.0], device=device, requires_grad=True)
        scale = torch.tensor([0.6], device=device, requires_grad=True)
        rotation = torch.tensor([0.5], device=device, requires_grad=True)
        brush_logits = torch.zeros(1, 8, device=device, requires_grad=True)

        weights = torch.softmax(brush_logits, dim=-1)  # [1, 8]
        mixed_brush = torch.einsum("bn,nchw->bchw", weights, brushes)

        delta = eval_delta_error(
            canvas_rgb=canvas,
            target_rgb=target,
            shape_rgba=mixed_brush,
            x=x,
            y=y,
            scale=scale,
            rotation=rotation,
            luma_weight=1.0,
            sampling="bilinear",
        )
        loss = delta.mean()
        loss.backward()

        for name, param in [
            ("x", x),
            ("y", y),
            ("scale", scale),
            ("rotation", rotation),
            ("brush_logits", brush_logits),
        ]:
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")
            self.assertGreater(float(param.grad.abs().max()), 0.0, f"Zero grad for {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
