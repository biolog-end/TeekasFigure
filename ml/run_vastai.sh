#!/usr/bin/env bash
# End-to-end MobPainter training pipeline for Vast.ai (RTX 3090 / 4090, 24 GB VRAM).
# Runs Dataset Prep -> Stage 1 -> Teacher Collection -> Stage 2 -> Stage 3 -> ONNX Export.
# Every stage is resumable; safe to re-run if interrupted.
#
# Usage (from repository root):
#   bash ml/run_vastai.sh
#
# Optional overrides:
#   MOB_DIR=... OUT_ROOT=... STAGE1_STEPS=20000 STAGE2_STEPS=15000 STAGE3_STEPS=6000 bash ml/run_vastai.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
MOB_DIR="${MOB_DIR:-minecraft/mob-exporter/run/teekasfigure_exports/mobs_top_20261120_195419_277}"
DATA_DIR="${DATA_DIR:-ml/data/dataset}"
SHARDS_DIR="${SHARDS_DIR:-ml/data/teacher_shards}"
OUT_ROOT="${OUT_ROOT:-ml/artifacts/vastai_run}"
AMP="${AMP:-bf16}"

PHOTOS="${PHOTOS:-400}"
REAL_VIDEO="${REAL_VIDEO:-400}"
ANIME="${ANIME:-400}"
CARTOONS="${CARTOONS:-400}"

STAGE1_STEPS="${STAGE1_STEPS:-20000}"
STAGE2_STEPS="${STAGE2_STEPS:-15000}"
STAGE3_STEPS="${STAGE3_STEPS:-6000}"
TEACHER_STEPS="${TEACHER_STEPS:-60}"
TEACHER_POP="${TEACHER_POP:-1536}"
TEACHER_GENS="${TEACHER_GENS:-10}"

echo "=== [0/5] Installing Python dependencies & verifying CUDA ==="
if "$PYTHON" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    "$PYTHON" -m pip install -q Pillow opencv-python-headless "onnx==1.16.1" onnxruntime einops "datasets>=2.19.0" "numpy<2.0.0"
else
    "$PYTHON" -m pip install -q --upgrade pip
    "$PYTHON" -m pip install -q -r ml/requirements.txt
fi
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print('GPU:', torch.cuda.get_device_name(0), 'VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"

echo "=== [1/5] Preparing multi-domain dataset (photos=$PHOTOS, real_video=$REAL_VIDEO, anime=$ANIME, cartoons=$CARTOONS) ==="
if [ ! -f "$DATA_DIR/split.json" ]; then
    "$PYTHON" ml/prepare_dataset.py \
        --out "$DATA_DIR" \
        --photos "$PHOTOS" \
        --real-video "$REAL_VIDEO" \
        --anime "$ANIME" \
        --cartoons "$CARTOONS" \
        --max-side 512
else
    echo "Found existing $DATA_DIR/split.json - skipping dataset download."
fi

echo "=== [2/5] Stage 1: Self-Supervised Synthetic Pretraining ($STAGE1_STEPS steps) ==="
S1_OUT="$OUT_ROOT/stage1"
S1_RESUME=()
[ -f "$S1_OUT/latest.pt" ] && S1_RESUME=(--resume "$S1_OUT/latest.pt")
"$PYTHON" ml/train_stage1.py \
    --mob-dir "$MOB_DIR" \
    --out "$S1_OUT" \
    --steps "$STAGE1_STEPS" \
    --batch-size 32 \
    --aspect-mix \
    --max-bg-strokes 6 \
    --amp "$AMP" \
    --lr 4e-4 \
    --warmup-steps 500 \
    --val-every 500 \
    --save-every 2000 \
    "${S1_RESUME[@]}"

S1_CKPT="$S1_OUT/best.pt"
[ ! -f "$S1_CKPT" ] && S1_CKPT="$S1_OUT/latest.pt"

echo "=== [3/5] Collecting Stage 2 Evolutionary Teacher Shards (resumable per shard) ==="
"$PYTHON" ml/collect_teacher_data.py \
    --dataset "$DATA_DIR" \
    --out "$SHARDS_DIR" \
    --mob-dir "$MOB_DIR" \
    --steps-per-image "$TEACHER_STEPS" \
    --max-snapshots 14 \
    --pop "$TEACHER_POP" \
    --gens "$TEACHER_GENS" \
    --max-side 320

echo "=== [4/5] Stage 2: Teacher Distillation ($STAGE2_STEPS steps) ==="
S2_OUT="$OUT_ROOT/stage2"
S2_RESUME=()
[ -f "$S2_OUT/latest.pt" ] && S2_RESUME=(--resume "$S2_OUT/latest.pt")
"$PYTHON" ml/train_stage2.py \
    --data-dir "$SHARDS_DIR" \
    --mob-dir "$MOB_DIR" \
    --init-ckpt "$S1_CKPT" \
    --out "$S2_OUT" \
    --steps "$STAGE2_STEPS" \
    --batch-size 24 \
    --amp "$AMP" \
    --lr 2e-4 \
    --synth-mix 0.15 \
    --val-every 500 \
    --save-every 2000 \
    "${S2_RESUME[@]}"

S2_CKPT="$S2_OUT/best.pt"
[ ! -f "$S2_CKPT" ] && S2_CKPT="$S2_OUT/latest.pt"

echo "=== [5/5] Stage 3: End-to-End Differentiable Rollout Fine-Tuning ($STAGE3_STEPS steps) + ONNX Export ==="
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
    --rollout-steps 3 \
    --val-rollout-steps 4 \
    --amp "$AMP" \
    --lr 5e-5 \
    --val-every 250 \
    --save-every 1000 \
    --export-onnx \
    "${S3_RESUME[@]}"

RELEASE_OUT="$OUT_ROOT/release_models"
mkdir -p "$RELEASE_OUT"
cp -f "$S3_OUT/onnx/brush_encoder.onnx" "$RELEASE_OUT/"
cp -f "$S3_OUT/onnx/mob_painter_peaks.onnx" "$RELEASE_OUT/"
test -s "$RELEASE_OUT/brush_encoder.onnx"
test -s "$RELEASE_OUT/mob_painter_peaks.onnx"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_ROOT/DONE.ok"

echo "=== DONE! Copy these two files into TeekasFigure's release/models/ folder: ==="
ls -lh "$RELEASE_OUT/brush_encoder.onnx" "$RELEASE_OUT/mob_painter_peaks.onnx"
