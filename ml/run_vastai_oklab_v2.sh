#!/usr/bin/env bash
# MobPainter v2 (OKLab + Deep On-Policy DAgger Trajectories 0..200) for Vast.ai RTX 4090.
# Reuses existing multi-domain dataset (ml/data/dataset) and Stage 3 v1 checkpoint on disk!
#
# Pipeline:
#   [1/3] Collect deep OKLab DAgger teacher shards (0..200 strokes, 18 snapshots/img,
#         strong pop=2560 gens=14 teacher on snapshots, fast neural rollout between snapshots,
#         scale_max=5.5, max_side=352, exact OKLab scoring)
#   [2/3] Stage 2 OKLab Distillation (14,000 steps initialized from v1 stage3/best.pt)
#   [3/3] Stage 3 OKLab Differentiable Rollout Fine-Tuning (6,000 steps, 4-stroke rollout,
#         scale_soft_cap=4.0) + ONNX export as *_oklab.onnx
#
# Usage:
#   bash ml/run_vastai_oklab_v2.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
MOB_DIR="${MOB_DIR:-minecraft/mob-exporter/run/teekasfigure_exports/mobs_top_20261120_195419_277}"
DATA_DIR="${DATA_DIR:-ml/data/dataset}"
SHARDS_DIR="${SHARDS_DIR:-ml/data/teacher_shards_oklab_v2}"
V1_CKPT="${V1_CKPT:-ml/artifacts/vastai_run/stage3_best.pt}"
OUT_ROOT="${OUT_ROOT:-ml/artifacts/vastai_oklab_v2}"
AMP="${AMP:-bf16}"

PHOTOS="${PHOTOS:-400}"
REAL_VIDEO="${REAL_VIDEO:-400}"
ANIME="${ANIME:-400}"
CARTOONS="${CARTOONS:-400}"

MAX_TRAIN_IMAGES="${MAX_TRAIN_IMAGES:-960}"
MAX_VAL_IMAGES="${MAX_VAL_IMAGES:-128}"
TEACHER_STEPS="${TEACHER_STEPS:-200}"
MAX_SNAPSHOTS="${MAX_SNAPSHOTS:-18}"
TEACHER_POP="${TEACHER_POP:-2560}"
TEACHER_GENS="${TEACHER_GENS:-14}"
STAGE2_STEPS="${STAGE2_STEPS:-14000}"
STAGE3_STEPS="${STAGE3_STEPS:-6000}"

echo "=== [0/3] Installing Python dependencies & checking GPU / v1 checkpoint ==="
"$PYTHON" -m pip install -q Pillow opencv-python-headless "onnx==1.16.1" onnxruntime einops "datasets==3.2.0" "pyarrow<19" "numpy<2.0.0"
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print('GPU:', torch.cuda.get_device_name(0), 'VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"
if [ ! -f "$V1_CKPT" ] && [ -f "ml/artifacts/vastai_run/stage3/best.pt" ]; then
    V1_CKPT="ml/artifacts/vastai_run/stage3/best.pt"
fi
test -f "$V1_CKPT" || { echo "Missing $V1_CKPT"; exit 1; }

if [ ! -f "$DATA_DIR/split.json" ]; then
    echo "=== [0.5/3] Preparing multi-domain dataset (photos=$PHOTOS, real_video=$REAL_VIDEO, anime=$ANIME, cartoons=$CARTOONS) ==="
    "$PYTHON" ml/prepare_dataset.py \
        --out "$DATA_DIR" \
        --photos "$PHOTOS" \
        --real-video "$REAL_VIDEO" \
        --anime "$ANIME" \
        --cartoons "$CARTOONS" \
        --max-side 512
else
    echo "Found existing $DATA_DIR/split.json - reusing dataset."
fi

echo "=== [1/3] Collecting Deep OKLab DAgger Teacher Shards (0..$TEACHER_STEPS strokes, pop=$TEACHER_POP x $TEACHER_GENS) ==="
"$PYTHON" ml/collect_teacher_data.py \
    --dataset "$DATA_DIR" \
    --out "$SHARDS_DIR" \
    --mob-dir "$MOB_DIR" \
    --steps-per-image "$TEACHER_STEPS" \
    --max-snapshots "$MAX_SNAPSHOTS" \
    --pop "$TEACHER_POP" \
    --gens "$TEACHER_GENS" \
    --top-m 10 \
    --verify-top-k 64 \
    --scale-max 5.5 \
    --max-side 352 \
    --max-train-images "$MAX_TRAIN_IMAGES" \
    --max-val-images "$MAX_VAL_IMAGES" \
    --oklab \
    --rollout-ckpt "$V1_CKPT"

echo "=== [2/3] Stage 2 OKLab Distillation ($STAGE2_STEPS steps from v1 Stage 3) ==="
S2_OUT="$OUT_ROOT/stage2"
S2_RESUME=()
[ -f "$S2_OUT/latest.pt" ] && S2_RESUME=(--resume "$S2_OUT/latest.pt")
"$PYTHON" ml/train_stage2.py \
    --data-dir "$SHARDS_DIR" \
    --mob-dir "$MOB_DIR" \
    --init-ckpt "$V1_CKPT" \
    --out "$S2_OUT" \
    --steps "$STAGE2_STEPS" \
    --batch-size 24 \
    --amp "$AMP" \
    --lr 1.5e-4 \
    --min-lr 1e-5 \
    --synth-mix 0.10 \
    --val-every 500 \
    --save-every 2000 \
    --oklab \
    "${S2_RESUME[@]}"

S2_CKPT="$S2_OUT/best.pt"
[ ! -f "$S2_CKPT" ] && S2_CKPT="$S2_OUT/latest.pt"

echo "=== [3/3] Stage 3 OKLab Differentiable Rollout Fine-Tuning ($STAGE3_STEPS steps, 4-stroke rollout) ==="
S3_OUT="$OUT_ROOT/stage3"
S3_RESUME=()
[ -f "$S3_OUT/latest.pt" ] && S3_RESUME=(--resume "$S3_OUT/latest.pt")
"$PYTHON" ml/train_stage3.py \
    --data-dir "$SHARDS_DIR" \
    --mob-dir "$MOB_DIR" \
    --init-ckpt "$S2_CKPT" \
    --out "$S3_OUT" \
    --steps "$STAGE3_STEPS" \
    --batch-size 12 \
    --rollout-steps 4 \
    --val-rollout-steps 6 \
    --scale-soft-cap 4.0 \
    --amp "$AMP" \
    --lr 4e-5 \
    --min-lr 4e-6 \
    --val-every 250 \
    --save-every 1000 \
    --oklab \
    --export-onnx \
    "${S3_RESUME[@]}"

RELEASE_OUT="$OUT_ROOT/release_models"
mkdir -p "$RELEASE_OUT"
cp -f "$S3_OUT/onnx/brush_encoder.onnx" "$RELEASE_OUT/brush_encoder_oklab.onnx"
cp -f "$S3_OUT/onnx/mob_painter_peaks.onnx" "$RELEASE_OUT/mob_painter_peaks_oklab.onnx"
test -s "$RELEASE_OUT/brush_encoder_oklab.onnx"
test -s "$RELEASE_OUT/mob_painter_peaks_oklab.onnx"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_ROOT/DONE.ok"

echo "=== DONE OKLab v2! Exported models: ==="
ls -lh "$RELEASE_OUT/brush_encoder_oklab.onnx" "$RELEASE_OUT/mob_painter_peaks_oklab.onnx"
