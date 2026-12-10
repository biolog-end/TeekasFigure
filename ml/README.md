# MobPainter ML Module

Neural dense multi-scale stroke proposal network (**MobPainter**) for TeekasFigure.

## Layout

- `mobpainter/config.py` - Shared hyperparameters (`MobPainterConfig`) and default 275-mob export path.
- `mobpainter/brushes.py` - Exact Python port of `src/io/shape_preprocessor.rs` and `src/algorithm/brush_variants.rs` (1-to-1 brush indexing, two-tone tropical fish encoding, mob groups, runtime variant masks).
- `mobpainter/compositor.py` - Differentiable 2D shape compositor and perceptual error (`BT.709 Y'CbCr`, `OKLab`, `RGB`) matching `src/gpu/shaders/composite.wgsl` and `src/gpu/shaders/mse_eval.wgsl`.
- `mobpainter/model.py` - Dual-Encoder architecture:
  - `BrushEncoder`: `[N, 4, 64, 64] -> [N, 128]` L2-normalized brush embeddings (computed once per brush set).
  - `CanvasProposalNet`: `[B, 10, H, W]` (`target`, `canvas`, `target - canvas`, `perceptual_error`) -> FPN `H/4 x W/4` -> `A=3` anchors (`Small 0.20`, `Medium 0.75`, `Large 2.80`) with `gain`, `geom (dx, dy, d_log_scale, cos, sin)`, and `query` heads.
  - `MobPainterPeaksOnnxWrapper`: the graph the app runs (`mob_painter_peaks.onnx`): dense net + `pick_peaks` (3×3 NMS, importance-weighted Top-256) + `q · Z^T` for the peaks, so only the peaks leave the GPU (7.4 ms vs 10.0 ms for the dense net plus ~1.9 ms of CPU decoding at 256×448 on DirectML).
- `mobpainter/synthetic.py` - Stage 1 GPU-native synthetic canvas & multi-stroke target generator.
- `mobpainter/losses.py` - Dense anchor assignment, Gaussian gain heatmap targets, 3×3 neighborhood geometry & Dual-Encoder query supervision, and real rendered `dE` recovery evaluation.
- `mobpainter/teacher.py` - Fast GPU-vectorized strong-selection `EvolutionaryTeacher` (inverse-warped `32x32` patch screening + vectorized `BrushVariants::recolor` + exact full-res `eval_delta_error` verification + greedy spatial NMS).
- `mobpainter/shard_dataset.py` - Compact `.pt` shard loader, exact 90°/180°/270° rotation-only augmentation (no mirror flips for asymmetric mobs), and aspect-bucket batching.
- `prepare_dataset.py` - Multi-domain dataset builder (COCO val2017 photos + HuggingFace anime/cartoons + local images/videos via ffmpeg) with strict source-level `split.json`.
- `collect_teacher_data.py` - Runs `EvolutionaryTeacher` on `split.json` to emit resumable Stage 2 `.pt` shards.
- `train_stage1.py` - Stage 1 Self-Supervised Synthetic Pretraining.
- `train_stage2.py` - Stage 2 Teacher Distillation on real multi-domain images (+ optional synthetic replay).
- `train_stage3.py` - Stage 3 End-to-End Differentiable Multi-Step Fine-Tuning (Straight-Through Gumbel-Softmax + analytical vanilla dyes + variety regularization + frozen Stage 2 anchor).
- `export_onnx.py` - Exports `brush_encoder.onnx`, `mob_painter_dense.onnx` (reference) and `mob_painter_peaks.onnx` with `onnx.checker` and numerical parity check against PyTorch. The app loads `brush_encoder_v3.onnx` + `mob_painter_peaks_v3.onnx` (11 input channels, both metrics) and falls back to `brush_encoder.onnx` + `mob_painter_peaks.onnx` (BT.709) or the `_oklab` pair; ship the Stage 2 export, Stage 3 makes the app worse.
- `export_neuflow.py` - Exports NeuFlow v2 optical flow (https://github.com/neufieldrobotics/NeuFlow_v2, Apache-2.0, `neuflow_mixed.pth`) as `neuflow.onnx` for video keyframes: fixed `[1, 3, 272, 464]` input, fp16 weights with fp32 inputs and output (DirectML fuses the fp16 graph but not the fp32 one), checked against fp32 PyTorch. Needs a NeuFlow_v2 checkout and CUDA.
- `tests/` - `test_model.py`, `test_wgsl_parity.py`, `test_stage23.py`.

## Verification Commands (Local)

```powershell
# 1. Export ONNX models & check PyTorch vs ONNX Runtime parity
py -3.10 ml/export_onnx.py --out ml/artifacts/onnx

# NeuFlow v2 optical flow for video (git clone https://github.com/neufieldrobotics/NeuFlow_v2)
py -3.10 ml/export_neuflow.py --repo <NeuFlow_v2 checkout> --out release/models/neuflow.onnx

# 2. Dump ground-truth WGSL fixture on GPU and verify PyTorch parity
cargo test --release dump_wgsl_parity_fixture -- --ignored --nocapture
py -3.10 ml/tests/test_wgsl_parity.py

# 3. Run unit & Stage 2/3 gradient/rotation tests
py -3.10 ml/tests/test_model.py
py -3.10 ml/tests/test_stage23.py

# 4. Benchmark ONNX inference through production ort + DirectML.dll
cargo test --release benchmark_mobpainter_directml -- --ignored --nocapture
```

## Full End-to-End Training Pipeline (Vast.ai RTX 3090 / 4090)

```bash
# 0. Install dependencies
pip install -r ml/requirements.txt

# 1. Build balanced multi-domain dataset (photos + anime + cartoons, strict source-level split)
python ml/prepare_dataset.py --out ml/data/dataset --photos 600 --anime 600 --cartoons 300

# 2. Stage 1: Self-Supervised Synthetic Pretraining (~25-40 min on RTX 4090)
python ml/train_stage1.py --steps 20000 --batch-size 32 --aspect-mix --max-bg-strokes 6 --amp bf16 --lr 4e-4 --warmup-steps 500 --out ml/artifacts/stage1_v1

# 3. Collect Stage 2 Evolutionary Teacher Distillation shards (~20-35 min on RTX 4090)
python ml/collect_teacher_data.py --dataset ml/data/dataset --out ml/data/teacher_shards --steps-per-image 80 --max-snapshots 14 --pop 2048 --gens 12 --max-side 320

# 4. Stage 2: Teacher Distillation (~20-30 min on RTX 4090)
python ml/train_stage2.py --data-dir ml/data/teacher_shards --init-ckpt ml/artifacts/stage1_v1/best.pt --steps 15000 --batch-size 24 --amp bf16 --lr 2e-4 --synth-mix 0.15 --out ml/artifacts/stage2_v1

# 5. Stage 3: End-to-End Differentiable Multi-Step Fine-Tuning (~25-40 min on RTX 4090)
python ml/train_stage3.py --data-dir ml/data/teacher_shards --init-ckpt ml/artifacts/stage2_v1/best.pt --steps 6000 --batch-size 12 --rollout-steps 3 --amp bf16 --lr 5e-5 --export-onnx --out ml/artifacts/stage3_v1
```
