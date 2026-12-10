"""Export MobPainter (`BrushEncoder`, dense & peaks `CanvasProposalNet`) to ONNX.

Usage:
    py -3.10 ml/export_onnx.py --out ml/artifacts/onnx
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnx
import onnxruntime as ort
import torch

from mobpainter.config import DEFAULT_MOB_EXPORT_DIR, MobPainterConfig
from mobpainter.model import MobPainter, MobPainterPeaksOnnxWrapper


# The app sets the input sizes by the names given in `dynamic_axes`; the dynamo
# exporter (the default from PyTorch 2.9) renames them and needs onnxscript.
LEGACY_EXPORT = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}


def _check_onnx_parity(
    onnx_path: Path,
    inputs: Dict[str, np.ndarray],
    expected_outputs: Dict[str, np.ndarray],
    atol: float = 1.0e-4,
    output_atol: Optional[Dict[str, float]] = None,
    row_key: Optional[str] = None,
) -> Dict[str, float]:
    """Max abs diff per output. With `row_key`, rows of every output are matched by
    that output: near-tied peaks may swap places, and two neighbours equal within
    rounding may each be the peak on one side, so up to 2% of rows may differ."""
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    ort_outs = dict(zip(out_names, sess.run(out_names, inputs)))
    if row_key is not None:
        common, got_rows, exp_rows = np.intersect1d(
            ort_outs[row_key], expected_outputs[row_key], return_indices=True
        )
        rows = len(expected_outputs[row_key])
        if len(common) < 0.98 * rows:
            raise AssertionError(f"ONNX parity failed for {onnx_path.name}: {len(common)}/{rows} rows match")
        ort_outs = {name: val[got_rows] for name, val in ort_outs.items()}
        expected_outputs = {name: val[exp_rows] for name, val in expected_outputs.items()}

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


def _export_brush_encoder(
    model: MobPainter, dummy_brushes: torch.Tensor, dummy_z: torch.Tensor, path: Path, opset: int
) -> Dict[str, float]:
    torch.onnx.export(
        model.brush_encoder,
        (dummy_brushes,),
        str(path),
        opset_version=opset,
        input_names=["brushes"],
        output_names=["embeddings"],
        dynamic_axes={"brushes": {0: "n_brushes"}, "embeddings": {0: "n_brushes"}},
        do_constant_folding=True,
        **LEGACY_EXPORT,
    )
    return _check_onnx_parity(
        path,
        {"brushes": dummy_brushes.numpy()},
        {"embeddings": dummy_z.numpy()},
    )


def export_all(
    model: MobPainter,
    out_dir: Path,
    *,
    sample_h: int = 256,
    sample_w: int = 448,
    num_brushes: int = 275,
    max_peaks: int = 256,
    opset: int = 17,
    group_keys: Optional[List[str]] = None,
) -> Dict[str, Path]:
    """With `group_keys` the model has a group table: it is written to
    `mob_painter_groups.json` instead of exporting the brush encoder."""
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
        dummy_z = model.brush_embeddings(dummy_brushes)
        gain_ref, geom_ref, query_ref = model.canvas_net(dummy_input)
        peaks_wrapper = MobPainterPeaksOnnxWrapper(model, max_peaks=max_peaks).eval()
        peaks_ref = peaks_wrapper(dummy_input, dummy_weight, dummy_z)

    # 1. BrushEncoder, or the group table
    if group_keys is not None:
        assert len(group_keys) == dummy_z.shape[0], (len(group_keys), tuple(dummy_z.shape))
        brush_path = out_dir / "mob_painter_groups.json"
        brush_path.write_text(
            json.dumps({"groups": group_keys, "embeddings": dummy_z.tolist()}), encoding="utf-8"
        )
        brush_diffs = {}
    else:
        brush_path = out_dir / "brush_encoder.onnx"
        brush_diffs = _export_brush_encoder(model, dummy_brushes, dummy_z, brush_path, opset)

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
        **LEGACY_EXPORT,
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
        **LEGACY_EXPORT,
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
        f"  {brush_path.name}:     {brush_path.stat().st_size / 1e6:.2f} MB | parity={brush_diffs}\n"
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
    parser.add_argument("--mob-dir", type=Path, default=DEFAULT_MOB_EXPORT_DIR, help="Group names of a group-table checkpoint")
    args = parser.parse_args()

    state = None
    cfg = MobPainterConfig()
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        state = state["model"] if "model" in state else state
        cfg = MobPainterConfig(
            in_channels=state["canvas_net.stem.conv.weight"].shape[1],
            aspect_output=state["canvas_net.geom_head.weight"].shape[0] == 6 * cfg.num_anchors,
        )
    model = MobPainter(cfg)
    group_keys = None
    if state is not None:
        if "group_table" in state:
            from mobpainter.brushes import load_brush_set

            model.enable_group_table(state["group_table"])
            group_keys = load_brush_set(args.mob_dir, preserve_color=True).group_keys
        model.load_state_dict(state)

    export_all(
        model,
        args.out,
        sample_h=args.height,
        sample_w=args.width,
        max_peaks=args.max_peaks,
        group_keys=group_keys,
    )


if __name__ == "__main__":
    main()
