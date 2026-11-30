"""Unit & smoke tests for MobPainter Dual-Encoder Proposal Network."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from mobpainter.brushes import load_brush_set
from mobpainter.compositor import build_proposal_input
from mobpainter.config import DEFAULT_MOB_EXPORT_DIR, MobPainterConfig
from mobpainter.model import MobPainter, pick_peaks


class TestMobPainterModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.cfg = MobPainterConfig()
        cls.brush_set = load_brush_set(
            DEFAULT_MOB_EXPORT_DIR,
            shape_resolution=cls.cfg.shape_resolution,
            encoder_resolution=cls.cfg.brush_encoder_size,
        )

    def test_forward_shapes_and_normalization(self) -> None:
        model = MobPainter(self.cfg).to(self.device).eval()
        z = model.encode_brushes(self.brush_set.encoder_textures.to(self.device))
        self.assertEqual(tuple(z.shape), (275, self.cfg.embed_dim))
        norms = z.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1.0e-5))

        for h, w in [(256, 448), (320, 320)]:
            target = torch.rand(2, 3, h, w, device=self.device)
            canvas = torch.rand(2, 3, h, w, device=self.device)
            x = build_proposal_input(target, canvas, luma_weight=self.cfg.luma_weight)
            self.assertEqual(tuple(x.shape), (2, 10, h, w))

            with torch.no_grad():
                out = model(x, z)
            self.assertEqual(tuple(out["gain"].shape), (2, 3, h // 4, w // 4))
            self.assertEqual(tuple(out["geom"].shape), (2, 3, 5, h // 4, w // 4))
            self.assertEqual(tuple(out["query"].shape), (2, 3, self.cfg.embed_dim, h // 4, w // 4))

            # Rotation vector (cos, sin) and query vectors are unit-normalized
            rot_norm = out["geom"][:, :, 3:5].norm(dim=2)
            self.assertTrue(torch.allclose(rot_norm, torch.ones_like(rot_norm), atol=1.0e-5))
            q_norm = out["query"].norm(dim=2)
            self.assertTrue(torch.allclose(q_norm, torch.ones_like(q_norm), atol=1.0e-5))

    def test_runtime_brush_masking(self) -> None:
        """Disabling dyed brushes / carpets / shulkers must work zero-shot without retraining."""
        model = MobPainter(self.cfg).to(self.device).eval()
        z = model.encode_brushes(self.brush_set.encoder_textures.to(self.device))
        x = torch.rand(1, 10, 256, 448, device=self.device)
        with torch.no_grad():
            gain, geom, query = model.canvas_net(x)

        mask = self.brush_set.allowed_mask(
            allow_dyed=False, llama_carpet_colors=False, shulker_colors=False
        )
        self.assertLess(int(mask.sum()), 275)
        self.assertGreater(int(mask.sum()), 100)

        proposals = model.decode_proposals(
            gain,
            geom,
            query,
            z,
            top_k=64,
            nms_kernel=3,
            brush_mask=mask,
            canvas_size=(256, 448),
        )
        chosen = proposals.shape_index[0].cpu()
        self.assertTrue(bool(mask[chosen].all()), "Masked brush was selected!")
        self.assertTrue(bool((proposals.scale >= self.cfg.scale_min).all()))
        self.assertTrue(bool((proposals.scale <= self.cfg.scale_max).all()))

    def test_dual_encoder_training_step(self) -> None:
        """Smoke test that gradients flow cleanly into CanvasProposalNet, BrushEncoder, and tau."""
        model = MobPainter(self.cfg).to(self.device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-4)

        brushes = self.brush_set.encoder_textures[:32].to(self.device)
        z = model.encode_brushes(brushes)
        x = torch.rand(2, 10, 128, 128, device=self.device)
        gain, geom, query = model.canvas_net(x)

        # Sample queries at center pixel
        q_sample = query[:, :, :, 16, 16]  # [2, 3, D]
        logits = model.match_brushes(q_sample, z)  # [2, 3, 32]
        targets = torch.randint(0, 32, (2, 3), device=self.device)

        loss = (
            torch.nn.functional.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
            + gain.pow(2).mean()
            + geom.pow(2).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

        self.assertIsNotNone(model.logit_scale.grad)
        self.assertGreater(float(model.logit_scale.grad.abs()), 0.0)
        self.assertGreater(float(model.brush_encoder.stem.conv.weight.grad.abs().max()), 0.0)
        self.assertGreater(float(model.canvas_net.stem.conv.weight.grad.abs().max()), 0.0)


class TestPickPeaks(unittest.TestCase):
    @staticmethod
    def reference(gain: np.ndarray, weight: np.ndarray) -> dict:
        """Port of the peak loop the app ran on CPU: `{flat_index: weighted score}`."""
        anchors, h, w = gain.shape
        eps = np.float32(1.0e-7)
        peaks = {}
        for a in range(anchors):
            for r in range(h):
                for c in range(w):
                    if weight[r, c] <= 0:
                        continue
                    v = gain[a, r, c]
                    beaten = any(
                        gain[a, nr, nc] > v + eps
                        for nr in range(max(r - 1, 0), min(r + 2, h))
                        for nc in range(max(c - 1, 0), min(c + 2, w))
                        if weight[nr, nc] > 0
                    )
                    if not beaten:
                        peaks[(a * h + r) * w + c] = v * weight[r, c] if v > 0 else v
        return peaks

    def test_matches_the_cpu_peak_loop(self) -> None:
        rng = np.random.default_rng(7)
        for trial in range(20):
            gain = rng.normal(size=(3, 12, 17)).astype(np.float32)
            if trial % 2:
                gain = np.round(gain * 2) / 2  # plateaus of equal neighbours
            gain[0, 2:5, 3:7] = -1.0
            gain[0, 3, 5] = 0.25
            gain[0, 3, 4] = np.float32(0.25) + np.float32(6.0e-8)  # both within the tolerance
            weight = (rng.random((12, 17)) + 0.3).astype(np.float32)
            weight[-(trial % 3):, :] = 0.0
            weight[:, 17 - (trial % 4):] = 0.0
            expected = self.reference(gain, weight)

            score, index = pick_peaks(
                torch.from_numpy(gain)[None], torch.from_numpy(weight)[None, None], 3 * 12 * 17
            )
            finite = torch.isfinite(score)
            got = dict(zip(index[finite].tolist(), score[finite].tolist()))
            self.assertEqual(got.keys(), expected.keys())
            for key, value in expected.items():
                self.assertEqual(np.float32(got[key]), value)
            self.assertTrue(bool((score[finite][:-1] >= score[finite][1:]).all()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
