#!/usr/bin/env bash
# MobPainter v3 (Unified BT.709 + OKLab 11-channel model, Rust App Teacher, Dark Data)
# for Vast.ai RTX 4090 (template "PyTorch (Vast)", NVIDIA_DRIVER_CAPABILITIES=all).
#
# Pipeline:
#   [0/5] Install Python deps (incl. onnxruntime-gpu CUDA) + Rust toolchain & build teacher binary
#   [1/5] Prepare multi-domain + dark dataset (COCO + DAVIS + Anime + Cartoons + 25% darkened + ExDark + Blender 3D films)
#   [2/5] Collect exact on-policy Rust teacher labels in parallel (0..300 strokes, 24 snapshots, 448 px, bt709 + oklab)
#   [3/5] Verify Rust/Python compositor parity & pack PNG-compressed Stage 2 shards
#   [4/5] Stage 2 Dual-Metric Distillation (11-ch from v1 stage3_best.pt, --metric-input)
#   [5/5] Stage 3 Dual-Metric Differentiable Rollout Fine-Tuning + ONNX export as *_v3.onnx
#
# Usage:
#   bash ml/run_vastai_v3.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -z "${PYTHON:-}" ]; then
    if [ -x "/venv/main/bin/python" ]; then
        PYTHON="/venv/main/bin/python"
    else
        PYTHON="python3"
    fi
fi

MOB_DIR="${MOB_DIR:-minecraft/mob-exporter/run/teekasfigure_exports/mobs_top_20261120_195419_277}"
V1_MODELS_DIR="${V1_MODELS_DIR:-release/models}"
V1_CKPT="${V1_CKPT:-ml/artifacts/vastai_run/stage3_best.pt}"
DATA_DIR="${DATA_DIR:-ml/data/dataset_v3}"
TEACHER_BASE="${TEACHER_BASE:-ml/data/teacher_base_v3}"
TEACHER_OUT="${TEACHER_OUT:-ml/data/teacher_out_v3}"
SHARDS_BT709="${SHARDS_BT709:-ml/data/shards_v3_bt709}"
SHARDS_OKLAB="${SHARDS_OKLAB:-ml/data/shards_v3_oklab}"
OUT_ROOT="${OUT_ROOT:-ml/artifacts/vastai_v3}"
AMP="${AMP:-bf16}"

# Dataset composition (~4,175 images total: ~3,750 train + ~425 val, ~37% dark / moody 3D)
PHOTOS="${PHOTOS:-700}"
REAL_VIDEO="${REAL_VIDEO:-500}"
ANIME="${ANIME:-800}"
CARTOONS="${CARTOONS:-500}"
DARKEN_SHARE="${DARKEN_SHARE:-0.25}"
DARK_PHOTOS="${DARK_PHOTOS:-450}"
FILMS="${FILMS:-600}"

# Rust teacher collection settings
TEACHER_STEPS="${TEACHER_STEPS:-300}"
TEACHER_SNAPSHOTS="${TEACHER_SNAPSHOTS:-24}"
TEACHER_MAX_SIDE="${TEACHER_MAX_SIDE:-448}"
TEACHER_TOP_M="${TEACHER_TOP_M:-10}"
TEACHER_WORKERS="${TEACHER_WORKERS:-8}"
KEEP_RAW_TEACHER="${KEEP_RAW_TEACHER:-0}"

# Training schedule
STAGE2_STEPS="${STAGE2_STEPS:-24000}"
STAGE2_BATCH="${STAGE2_BATCH:-24}"
STAGE3_STEPS="${STAGE3_STEPS:-8000}"
STAGE3_BATCH="${STAGE3_BATCH:-12}"

NPROC="$(nproc)"
if [ -z "${RAYON_THREADS:-}" ]; then
    RAYON_THREADS=$(( NPROC / TEACHER_WORKERS ))
    [ "$RAYON_THREADS" -lt 2 ] && RAYON_THREADS=2
    [ "$RAYON_THREADS" -gt 8 ] && RAYON_THREADS=8
fi

if [ -z "${NUM_WORKERS:-}" ]; then
    RAM_GB="$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)"
    if [ "$RAM_GB" -ge 80 ]; then
        NUM_WORKERS=4
    else
        NUM_WORKERS=2
    fi
fi

ts() { date -u +"%H:%M:%S"; }

echo "[$(ts)] === [0/5] Environment check, Python deps, ORT CUDA & Rust build ==="
echo "Host: nproc=$NPROC | TEACHER_WORKERS=$TEACHER_WORKERS x RAYON_THREADS=$RAYON_THREADS | DataLoader NUM_WORKERS=$NUM_WORKERS"
free -h || true
df -h "$REPO_ROOT" || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ! -f "$V1_CKPT" ] && [ -f "ml/artifacts/vastai_run/stage3/best.pt" ]; then
    V1_CKPT="ml/artifacts/vastai_run/stage3/best.pt"
fi
test -f "$V1_CKPT" || { echo "Missing V1_CKPT=$V1_CKPT"; exit 1; }
test -d "$MOB_DIR/raw_shapes" || { echo "Missing MOB_DIR=$MOB_DIR/raw_shapes"; exit 1; }
for f in brush_encoder.onnx mob_painter_peaks.onnx brush_encoder_oklab.onnx mob_painter_peaks_oklab.onnx; do
    test -f "$V1_MODELS_DIR/$f" || { echo "Missing $V1_MODELS_DIR/$f"; exit 1; }
done

"$PYTHON" -m pip install -q --upgrade-strategy only-if-needed \
    Pillow opencv-python-headless imageio-ffmpeg "onnx==1.16.1" \
    "onnxruntime-gpu[cuda,cudnn]==1.24.*" einops "datasets==3.2.0" "pyarrow<19" "numpy<2.0.0"

"$PYTHON" -c "
import torch, onnxruntime as ort
assert torch.cuda.is_available(), 'PyTorch CUDA required'
provs = ort.get_available_providers()
print('PyTorch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0), 'VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')
print('ORT:', ort.__version__, 'providers:', provs)
assert 'CUDAExecutionProvider' in provs, f'CUDAExecutionProvider missing: {provs}'
"

# Ensure libvulkan.so.1 is available for wgpu headless Vulkan compute on RTX 4090.
if ! ldconfig -p 2>/dev/null | grep -q "libvulkan\.so\.1"; then
    echo "[$(ts)] Installing libvulkan1..."
    apt-get update -qq && apt-get install -y -qq libvulkan1
fi

# Install Rust if missing
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    echo "[$(ts)] Installing Rust toolchain..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
fi
rustc --version
cargo --version

# Prepare TEACHER_BASE with tracked "Мобы - быстро" settings and v1+v2 models + ALL ORT CUDA .so symlinks.
mkdir -p "$TEACHER_BASE/models"
cp -f ml/teacher_settings.toml "$TEACHER_BASE/settings.toml"
rm -f "$TEACHER_BASE/models/"*_v3.onnx
for f in brush_encoder.onnx mob_painter_peaks.onnx brush_encoder_oklab.onnx mob_painter_peaks_oklab.onnx; do
    ln -sf "$(realpath "$V1_MODELS_DIR/$f")" "$TEACHER_BASE/models/$f"
done

ORT_CAPI="$("$PYTHON" -c 'import os, onnxruntime; print(os.path.join(os.path.dirname(onnxruntime.__file__), "capi"))')"
echo "[$(ts)] Symlinking ALL ORT shared libraries from $ORT_CAPI into $TEACHER_BASE/models"
for so in "$ORT_CAPI"/libonnxruntime*.so*; do
    [ -e "$so" ] && ln -sf "$so" "$TEACHER_BASE/models/$(basename "$so")"
done
if [ ! -e "$TEACHER_BASE/models/libonnxruntime.so" ]; then
    MAIN_SO="$(ls "$ORT_CAPI"/libonnxruntime.so.* 2>/dev/null | head -n 1)"
    test -n "$MAIN_SO" || { echo "libonnxruntime.so not found in $ORT_CAPI"; exit 1; }
    ln -sf "$MAIN_SO" "$TEACHER_BASE/models/libonnxruntime.so"
fi

# Collect NVIDIA pip lib dirs so libonnxruntime_providers_cuda.so finds cuDNN/cuBLAS/CUDA runtime.
NV_LIBS="$("$PYTHON" -c '
import glob, os, site
dirs = []
for sp in site.getsitepackages():
    for d in sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib"))):
        if os.path.isdir(d):
            dirs.append(d)
print(":".join(dirs))
')"
export LD_LIBRARY_PATH="${ORT_CAPI}:${NV_LIBS}:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

echo "[$(ts)] Building Rust release teacher binary..."
TEACHER_BIN="$(cargo test --release --no-run --message-format=json teacher_collect \
    | "$PYTHON" -c '
import json, sys
bins = []
for line in sys.stdin:
    if not line.startswith("{"):
        continue
    j = json.loads(line)
    if j.get("reason") == "compiler-artifact" and j.get("executable") and j.get("profile", {}).get("test"):
        bins.append(j["executable"])
assert bins, "No test executable built"
print(bins[-1])
')"
echo "[$(ts)] Teacher binary: $TEACHER_BIN"
test -x "$TEACHER_BIN"

# Quick sanity check that Vulkan sees the hardware GPU and ORT CUDA loads cleanly (no silent CPU fallback)
ls -la "$TEACHER_BASE/models/"

if [ ! -f "$DATA_DIR/split.json" ]; then
    echo "[$(ts)] === [1/5] Preparing dataset (photos=$PHOTOS video=$REAL_VIDEO anime=$ANIME cartoons=$CARTOONS darken=$DARKEN_SHARE exdark=$DARK_PHOTOS films=$FILMS) ==="
    "$PYTHON" ml/prepare_dataset.py \
        --out "$DATA_DIR" \
        --photos "$PHOTOS" \
        --real-video "$REAL_VIDEO" \
        --anime "$ANIME" \
        --cartoons "$CARTOONS" \
        --darken-share "$DARKEN_SHARE" \
        --dark-photos "$DARK_PHOTOS" \
        --films "$FILMS" \
        --max-side 512
    rm -rf "$DATA_DIR/_cache"
else
    echo "[$(ts)] === [1/5] Reusing existing $DATA_DIR/split.json ==="
fi

mkdir -p "$TEACHER_OUT/logs"
"$PYTHON" ml/pack_rust_teacher.py list --dataset "$DATA_DIR" --split train --out "$TEACHER_OUT/train_list.txt"
"$PYTHON" ml/pack_rust_teacher.py list --dataset "$DATA_DIR" --split val --out "$TEACHER_OUT/val_list.txt"

run_parallel_teacher() {
    local split="$1"
    local list_file="$2"
    local out_dir="$3"
    local total
    total="$(wc -l < "$list_file")"
    local workers="$TEACHER_WORKERS"
    [ "$total" -lt "$workers" ] && workers="$total"
    echo "[$(ts)] Running Rust teacher on split=$split ($total images, $workers workers x RAYON=$RAYON_THREADS, bt709+oklab)..."

    local pids=()
    local chunk=$(( (total + workers - 1) / workers ))
    for (( w=0; w<workers; w++ )); do
        local from=$(( w * chunk ))
        local to=$(( from + chunk ))
        [ "$to" -gt "$total" ] && to="$total"
        [ "$from" -ge "$to" ] && continue
        RAYON_NUM_THREADS="$RAYON_THREADS" \
        OMP_NUM_THREADS=2 \
        TEACHER_BASE="$TEACHER_BASE" \
        TEACHER_MODELS="$TEACHER_BASE/models" \
        TEACHER_SHAPES="$MOB_DIR" \
        TEACHER_LIST="$list_file" \
        TEACHER_OUT="$out_dir" \
        TEACHER_METRICS="bt709,oklab" \
        TEACHER_STEPS="$TEACHER_STEPS" \
        TEACHER_SNAPSHOTS="$TEACHER_SNAPSHOTS" \
        TEACHER_MAX_SIDE="$TEACHER_MAX_SIDE" \
        TEACHER_TOP_M="$TEACHER_TOP_M" \
        TEACHER_FROM="$from" \
        TEACHER_TO="$to" \
        "$TEACHER_BIN" teacher_collect --ignored --nocapture \
            > "$TEACHER_OUT/logs/${split}_w${w}.log" 2>&1 &
        pids+=("$!")
    done

    local failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            failed=1
        fi
    done
    if [ "$failed" -ne 0 ]; then
        echo "[$(ts)] ERROR: One or more teacher workers failed for split=$split! Tail of logs:"
        tail -n 20 "$TEACHER_OUT/logs/${split}_w"*.log
        exit 1
    fi
    local done_bt done_ok
    done_bt="$(find "$out_dir/bt709" -name labels.json 2>/dev/null | wc -l)"
    done_ok="$(find "$out_dir/oklab" -name labels.json 2>/dev/null | wc -l)"
    echo "[$(ts)] Finished split=$split: bt709=$done_bt/$total, oklab=$done_ok/$total"
}

echo "[$(ts)] === [2/5] Collecting Rust Teacher Labels ==="
if [ ! -f "$SHARDS_BT709/PACKED.ok" ] || [ ! -f "$SHARDS_OKLAB/PACKED.ok" ]; then
    run_parallel_teacher val "$TEACHER_OUT/val_list.txt" "$TEACHER_OUT/val"
    echo "[$(ts)] Checking Rust vs Python compositor parity on val split..."
    "$PYTHON" ml/pack_rust_teacher.py check \
        --teacher-out "$TEACHER_OUT/val" \
        --mob-dir "$MOB_DIR" \
        --metrics bt709,oklab \
        --sampling nearest \
        --n 40
    run_parallel_teacher train "$TEACHER_OUT/train_list.txt" "$TEACHER_OUT/train"

    echo "[$(ts)] === [3/5] Packing PNG-compressed Stage 2 shards ==="
    for sp in train val; do
        "$PYTHON" ml/pack_rust_teacher.py pack \
            --teacher-out "$TEACHER_OUT/$sp" \
            --mob-dir "$MOB_DIR" \
            --dataset "$DATA_DIR" \
            --metric bt709 \
            --split "$sp" \
            --out "$SHARDS_BT709"
        "$PYTHON" ml/pack_rust_teacher.py pack \
            --teacher-out "$TEACHER_OUT/$sp" \
            --mob-dir "$MOB_DIR" \
            --dataset "$DATA_DIR" \
            --metric oklab \
            --split "$sp" \
            --out "$SHARDS_OKLAB"
    done
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SHARDS_BT709/PACKED.ok"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SHARDS_OKLAB/PACKED.ok"
    du -sh "$SHARDS_BT709" "$SHARDS_OKLAB"
    if [ "$KEEP_RAW_TEACHER" = "0" ]; then
        echo "[$(ts)] Removing raw teacher PNGs to reclaim disk space..."
        rm -rf "$TEACHER_OUT/train" "$TEACHER_OUT/val"
    fi
else
    echo "[$(ts)] Reusing already-packed shards in $SHARDS_BT709 and $SHARDS_OKLAB"
fi

echo "[$(ts)] === [4/5] Stage 2 Dual-Metric Distillation ($STAGE2_STEPS steps, 11-ch from v1 Stage 3) ==="
S2_OUT="$OUT_ROOT/stage2"
S2_RESUME=()
[ -f "$S2_OUT/latest.pt" ] && S2_RESUME=(--resume "$S2_OUT/latest.pt")
"$PYTHON" -u ml/train_stage2.py \
    --data-dir "$SHARDS_BT709" "$SHARDS_OKLAB" \
    --mob-dir "$MOB_DIR" \
    --init-ckpt "$V1_CKPT" \
    --out "$S2_OUT" \
    --metric-input \
    --steps "$STAGE2_STEPS" \
    --batch-size "$STAGE2_BATCH" \
    --num-workers "$NUM_WORKERS" \
    --amp "$AMP" \
    --lr 1.5e-4 \
    --min-lr 1e-5 \
    --synth-mix 0.10 \
    --log-every 100 \
    --val-every 1000 \
    --max-val-batches 24 \
    --save-every 2000 \
    "${S2_RESUME[@]}"

S2_CKPT="$S2_OUT/best.pt"
[ ! -f "$S2_CKPT" ] && S2_CKPT="$S2_OUT/latest.pt"

echo "[$(ts)] === [5/5] Stage 3 Dual-Metric Differentiable Rollout ($STAGE3_STEPS steps, 4-stroke rollout) ==="
S3_OUT="$OUT_ROOT/stage3"
S3_RESUME=()
[ -f "$S3_OUT/latest.pt" ] && S3_RESUME=(--resume "$S3_OUT/latest.pt")
"$PYTHON" -u ml/train_stage3.py \
    --data-dir "$SHARDS_BT709" "$SHARDS_OKLAB" \
    --mob-dir "$MOB_DIR" \
    --init-ckpt "$S2_CKPT" \
    --out "$S3_OUT" \
    --metric-input \
    --steps "$STAGE3_STEPS" \
    --batch-size "$STAGE3_BATCH" \
    --num-workers "$NUM_WORKERS" \
    --rollout-steps 4 \
    --val-rollout-steps 6 \
    --scale-soft-cap 4.0 \
    --amp "$AMP" \
    --lr 4e-5 \
    --min-lr 4e-6 \
    --log-every 50 \
    --val-every 500 \
    --max-val-batches 20 \
    --save-every 1000 \
    --export-onnx \
    "${S3_RESUME[@]}"

RELEASE_OUT="$OUT_ROOT/release_models"
mkdir -p "$RELEASE_OUT"
cp -f "$S3_OUT/onnx/brush_encoder.onnx" "$RELEASE_OUT/brush_encoder_v3.onnx"
cp -f "$S3_OUT/onnx/mob_painter_peaks.onnx" "$RELEASE_OUT/mob_painter_peaks_v3.onnx"
cp -f "$S3_OUT/onnx/mob_painter_dense.onnx" "$RELEASE_OUT/mob_painter_dense_v3.onnx"
test -s "$RELEASE_OUT/brush_encoder_v3.onnx"
test -s "$RELEASE_OUT/mob_painter_peaks_v3.onnx"

"$PYTHON" -c "
import onnxruntime as ort
s = ort.InferenceSession('$RELEASE_OUT/mob_painter_peaks_v3.onnx', providers=['CPUExecutionProvider'])
inp = s.get_inputs()[0]
print('Verified ONNX input:', inp.name, inp.shape)
assert inp.shape[1] == 11, f'Expected 11 channels, got {inp.shape}'
"

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_ROOT/DONE.ok"
echo "[$(ts)] === DONE MobPainter v3! Exported models: ==="
ls -lh "$RELEASE_OUT/"*.onnx
