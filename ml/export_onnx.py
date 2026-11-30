"""Export MobPainter (`BrushEncoder`, dense & peaks `CanvasProposalNet`) to ONNX.

Usage:
    py -3.10 ml/export_onnx.py --out ml/artifacts/onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnx
import onnxruntime as ort
import torch

from mobpainter.config import MobPainterConfig
from mobpainter.model import MobPainter, MobPainterPeaksOnnxWrapper


def _check_onnx_parity(
    onnx_path: Path,
    inputs: Dict[str, np.ndarray],
    expected_outputs: Dict[str, np.ndarray],
    atol: float = 1.0e-4,
    output_atol: Optional[Dict[str, float]] = None,
    row_key: Optional[str] = None,
) -> Dict[str, float]:
    """Max abs diff per output. With `row_key`, rows of every output are compared
    after sorting both sides by that output (near-tied peaks may swap places)."""
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    ort_outs = dict(zip(out_names, sess.run(out_names, inputs)))
    if row_key is not None:
        got_order = np.argsort(ort_outs[row_key], kind="stable")
        exp_order = np.argsort(expected_outputs[row_key], kind="stable")
        ort_outs = {name: val[got_order] for name, val in ort_outs.items()}
        expected_outputs = {name: val[exp_order] for name, val in expected_outputs.items()}

    diffs: Dict[str, float] = {}
    for name, ort_val in ort_outs.items():
        if name not in expected_outputs:
            continue
        exp = expected_outputs[name]
        max_diff = float(np.max(np.abs(ort_val.astype(np.float64) - exp)))
        diffs[name] = max_diff
        limit = (output_atol or {}).get(name, atol)
        if max_diff > limit:
            raise AssertionError(
                f"ONNX parity failed for {onnx_path.name}:{name}: max_diff={max_diff:.6g} > {limit}"
            )
    return diffs


def export_all(
    model: MobPainter,
    out_dir: Path,
    *,
    sample_h: int = 256,
    sample_w: int = 448,
    num_brushes: int = 275,
    max_peaks: int = 256,
    opset: int = 17,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    cfg = model.cfg

    torch.manual_seed(42)
    dummy_brushes = torch.rand(num_brushes, 4, cfg.brush_encoder_size, cfg.brush_encoder_size)
    dummy_input = torch.rand(1, cfg.in_channels, sample_h, sample_w)
    dummy_weight = torch.rand(1, 1, sample_h // cfg.stride, sample_w // cfg.stride) + 0.3
    dummy_weight[..., -2:, :] = 0.0  # padding rows

    # (cos, sin) are normalised from a raw vector that can be near zero, which
    # magnifies rounding (~6e-4 seen while dx, dy and scale stay ~1e-6).
    geom_atol = 1.0e-3

    with torch.no_grad():
        dummy_z = model.encode_brushes(dummy_brushes)
        gain_ref, geom_ref, query_ref = model.canvas_net(dummy_input)
        peaks_wrapper = MobPainterPeaksOnnxWrapper(model, max_peaks=max_peaks).eval()
        peaks_ref = peaks_wrapper(dummy_input, dummy_weight, dummy_z)

    # 1. BrushEncoder
    brush_path = out_dir / "brush_encoder.onnx"
    torch.onnx.export(
        model.brush_encoder,
        (dummy_brushes,),
        str(brush_path),
        opset_version=opset,
        input_names=["brushes"],
        output_names=["embeddings"],
        dynamic_axes={"brushes": {0: "n_brushes"}, "embeddings": {0: "n_brushes"}},
        do_constant_folding=True,
    )
    brush_diffs = _check_onnx_parity(
        brush_path,
        {"brushes": dummy_brushes.numpy()},
        {"embeddings": dummy_z.numpy()},
    )

    # 2. Dense CanvasProposalNet
    dense_path = out_dir / "mob_painter_dense.onnx"
    torch.onnx.export(
        model.canvas_net,
        (dummy_input,),
        str(dense_path),
        opset_version=opset,
        input_names=["input"],
        output_names=["gain", "geom", "query"],
        dynamic_axes={
            "input": {2: "h", 3: "w"},
            "gain": {2: "h4", 3: "w4"},
            "geom": {3: "h4", 4: "w4"},
            "query": {3: "h4", 4: "w4"},
        },
        do_constant_folding=True,
    )
    dense_diffs = _check_onnx_parity(
        dense_path,
        {"input": dummy_input.numpy()},
        {
            "gain": gain_ref.numpy(),
            "geom": geom_ref.numpy(),
            "query": query_ref.numpy(),
        },
        output_atol={"geom": geom_atol},
    )

    # 3. Dense net + peak picking + brush matching: the graph the app runs
    peaks_path = out_dir / "mob_painter_peaks.onnx"
    torch.onnx.export(
        peaks_wrapper,
        (dummy_input, dummy_weight, dummy_z),
        str(peaks_path),
        opset_version=opset,
        input_names=["input", "cell_weight", "brush_embeddings"],
        output_names=["peak_score", "peak_index", "peak_geom", "peak_logits"],
        dynamic_axes={
            "input": {2: "h", 3: "w"},
            "cell_weight": {2: "h4", 3: "w4"},
            "brush_embeddings": {0: "n_brushes"},
            "peak_logits": {1: "n_brushes"},
        },
        do_constant_folding=True,
    )
    peaks_diffs = _check_onnx_parity(
        peaks_path,
        {
            "input": dummy_input.numpy(),
            "cell_weight": dummy_weight.numpy(),
            "brush_embeddings": dummy_z.numpy(),
        },
        dict(
            zip(["peak_score", "peak_index", "peak_geom", "peak_logits"], (t.numpy() for t in peaks_ref))
        ),
        output_atol={"peak_geom": geom_atol},
        row_key="peak_index",
    )

    n_params_canvas = sum(p.numel() for p in model.canvas_net.parameters())
    n_params_brush = sum(p.numel() for p in model.brush_encoder.parameters())
    print(
        f"Exported MobPainter ONNX models to {out_dir}\n"
        f"  CanvasProposalNet: {n_params_canvas:,} params\n"
        f"  BrushEncoder:      {n_params_brush:,} params\n"
        f"  brush_encoder.onnx:     {brush_path.stat().st_size / 1e6:.2f} MB | parity={brush_diffs}\n"
        f"  mob_painter_dense.onnx: {dense_path.stat().st_size / 1e6:.2f} MB | parity={dense_diffs}\n"
        f"  mob_painter_peaks.onnx: {peaks_path.stat().st_size / 1e6:.2f} MB | parity={peaks_diffs}"
    )

    return {
        "brush_encoder": brush_path,
        "dense": dense_path,
        "peaks": peaks_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MobPainter models to ONNX.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "onnx",
        help="Output directory for ONNX models",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional .pt checkpoint")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--max-peaks", type=int, default=256)
    args = parser.parse_args()

    cfg = MobPainterConfig()
    model = MobPainter(cfg)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state["model"] if "model" in state else state)

    export_all(model, args.out, sample_h=args.height, sample_w=args.width, max_peaks=args.max_peaks)


if __name__ == "__main__":
    main()
