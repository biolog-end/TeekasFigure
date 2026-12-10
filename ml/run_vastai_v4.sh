#!/usr/bin/env bash
# MobPainter v4 (82 mob groups) and AllPainter v1 (any brush, both color modes) from one
# Rust teacher run, for Vast.ai RTX 4090 (template "PyTorch (Vast)",
# NVIDIA_DRIVER_CAPABILITIES=all). Pick a host with many CPU cores: the teacher is CPU-bound.
#
# Pipeline:
#   [0/4] Python deps (incl. onnxruntime-gpu CUDA), Rust toolchain, teacher binary
#   [1/4] Rust teacher with v3 as the painting policy (0..300 strokes, 24 snapshots,
#         448 px) on the jobs of JOBS_SPEC: mobs in original colors on all of dataset_v3
#         in bt709 + oklab, other sets on samples of it, tinted brushes in bt709 only,
#         runes and triangles stretched (triangles also with opacity), emoji and OpenMoji
#         as a random subset of 40..400 brushes per chunk of 50 images
#   [2/4] Rust/Python parity check and Stage 2 shards, one folder per set and mode
#   [3/4] Stage 2 for both models side by side, from the v3 Stage 2 checkpoint:
#         AllPainter v1 on every set with a tinted flag plane and an aspect output,
#         MobPainter v4 on the mob groups in original colors only
#   [4/4] ONNX export and checks
#
# Needs uploaded: ml/data/dataset_v3, ml/data/brush_sets, ml/teacher_jobs_v4.json,
# ml/artifacts/vastai_v3/stage2/best_model.pt, release/models/*_v3.onnx and the mob
# export in MOB_DIR. Raw teacher output takes ~25 GB of disk.
#
# Usage:
#   bash ml/run_vastai_v4.sh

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
POLICY_MODELS_DIR="${POLICY_MODELS_DIR:-release/models}"
V3_CKPT="${V3_CKPT:-ml/artifacts/vastai_v3/stage2/best_model.pt}"
DATA_DIR="${DATA_DIR:-ml/data/dataset_v3}"
TEACHER_BASE="${TEACHER_BASE:-ml/data/teacher_base_v4}"
TEACHER_OUT="${TEACHER_OUT:-ml/data/teacher_out_v4}"
JOBS_SPEC="${JOBS_SPEC:-ml/teacher_jobs_v4.json}"
SHARDS="${SHARDS:-ml/data/shards_v4}"
OUT_ROOT="${OUT_ROOT:-ml/artifacts/vastai_v4}"
AMP="${AMP:-bf16}"

# Rust teacher collection settings
TEACHER_STEPS="${TEACHER_STEPS:-300}"
TEACHER_SNAPSHOTS="${TEACHER_SNAPSHOTS:-24}"
TEACHER_MAX_SIDE="${TEACHER_MAX_SIDE:-448}"
TEACHER_TOP_M="${TEACHER_TOP_M:-10}"
KEEP_RAW_TEACHER="${KEEP_RAW_TEACHER:-0}"

# Training schedule: AllPainter sees about twice the data of v4.
ALL_STEPS="${ALL_STEPS:-16000}"
V4_STEPS="${V4_STEPS:-10000}"
STAGE2_BATCH="${STAGE2_BATCH:-24}"

NPROC="$(nproc)"
if [ -z "${TEACHER_WORKERS:-}" ]; then
    TEACHER_WORKERS=$(( NPROC / 4 ))
    [ "$TEACHER_WORKERS" -lt 4 ] && TEACHER_WORKERS=4
    [ "$TEACHER_WORKERS" -gt 16 ] && TEACHER_WORKERS=16
fi
if [ -z "${RAYON_THREADS:-}" ]; then
    RAYON_THREADS=$(( NPROC / TEACHER_WORKERS ))
    [ "$RAYON_THREADS" -lt 2 ] && RAYON_THREADS=2
    [ "$RAYON_THREADS" -gt 8 ] && RAYON_THREADS=8
fi

if [ -z "${NUM_WORKERS:-}" ]; then
    RAM_GB="$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)"
    # Two trainings share the host.
    if [ "$RAM_GB" -ge 80 ]; then
        NUM_WORKERS=3
    else
        NUM_WORKERS=1
    fi
fi

ts() { date -u +"%H:%M:%S"; }

echo "[$(ts)] === [0/4] Environment check, Python deps, ORT CUDA & Rust build ==="
echo "Host: nproc=$NPROC | TEACHER_WORKERS=$TEACHER_WORKERS x RAYON_THREADS=$RAYON_THREADS | DataLoader NUM_WORKERS=$NUM_WORKERS"
free -h || true
df -h "$REPO_ROOT" || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

test -f "$V3_CKPT" || { echo "Missing V3_CKPT=$V3_CKPT"; exit 1; }
test -d "$MOB_DIR/raw_shapes" || { echo "Missing MOB_DIR=$MOB_DIR/raw_shapes"; exit 1; }
test -f "$DATA_DIR/split.json" || { echo "Missing $DATA_DIR/split.json"; exit 1; }
test -f "$JOBS_SPEC" || { echo "Missing JOBS_SPEC=$JOBS_SPEC"; exit 1; }
"$PYTHON" -c "
import json, os, sys
for s in json.load(open('$JOBS_SPEC'))['sets']:
    assert os.path.isdir(s['source']), 'missing brush set ' + s['source']
"
for f in brush_encoder_v3.onnx mob_painter_peaks_v3.onnx; do
    test -f "$POLICY_MODELS_DIR/$f" || { echo "Missing $POLICY_MODELS_DIR/$f"; exit 1; }
done

"$PYTHON" -m pip install -q --upgrade-strategy only-if-needed \
    Pillow opencv-python-headless "onnx==1.16.1" \
    "onnxruntime-gpu[cuda,cudnn]==1.24.*" einops "numpy<2.0.0"

"$PYTHON" -c "
import torch, onnxruntime as ort
assert torch.cuda.is_available(), 'PyTorch CUDA required'
provs = ort.get_available_providers()
print('PyTorch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0), 'VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')
print('ORT:', ort.__version__, 'providers:', provs)
assert 'CUDAExecutionProvider' in provs, f'CUDAExecutionProvider missing: {provs}'
"

# wgpu runs the teacher through headless Vulkan.
if ! ldconfig -p 2>/dev/null | grep -q "libvulkan\.so\.1"; then
    echo "[$(ts)] Installing libvulkan1..."
    apt-get update -qq && apt-get install -y -qq libvulkan1
fi

export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    echo "[$(ts)] Installing Rust toolchain..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
fi
rustc --version
cargo --version

# TEACHER_BASE: tracked "Мобы - быстро" settings, the v3 policy models and every ORT .so,
# or the CUDA EP silently falls back to CPU.
mkdir -p "$TEACHER_BASE/models"
cp -f ml/teacher_settings.toml "$TEACHER_BASE/settings.toml"
for f in brush_encoder_v3.onnx mob_painter_peaks_v3.onnx; do
    ln -sf "$(realpath "$POLICY_MODELS_DIR/$f")" "$TEACHER_BASE/models/$f"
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

# NVIDIA pip lib dirs, so libonnxruntime_providers_cuda.so finds cuDNN/cuBLAS/CUDA runtime.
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
ls -la "$TEACHER_BASE/models/"

mkdir -p "$TEACHER_OUT/logs"

# One teacher process per chunk folder made by `pack_rust_teacher.py plan`; DONE marks it finished.
run_chunk() {
    local chunk="$1"
    [ -f "$chunk/DONE" ] && return 0
    local brush_dir metrics tinted stretch opacity
    read -r brush_dir metrics tinted stretch opacity < <("$PYTHON" -c '
import json, sys
j = json.load(open(sys.argv[1]))
print(j["brush_dir"], j["metrics"], *(str(j[f]).lower() for f in ("tinted", "stretch", "opacity")))' "$chunk/job.json")
    RAYON_NUM_THREADS="$RAYON_THREADS" \
    OMP_NUM_THREADS=2 \
    TEACHER_BASE="$TEACHER_BASE" \
    TEACHER_MODELS="$TEACHER_BASE/models" \
    TEACHER_SHAPES="$brush_dir" \
    TEACHER_TINTED="$tinted" \
    TEACHER_STRETCH="$stretch" \
    TEACHER_OPACITY="$opacity" \
    TEACHER_LIST="$chunk/images.txt" \
    TEACHER_OUT="$chunk" \
    TEACHER_METRICS="$metrics" \
    TEACHER_STEPS="$TEACHER_STEPS" \
    TEACHER_SNAPSHOTS="$TEACHER_SNAPSHOTS" \
    TEACHER_MAX_SIDE="$TEACHER_MAX_SIDE" \
    TEACHER_TOP_M="$TEACHER_TOP_M" \
    "$TEACHER_BIN" teacher_collect --ignored --nocapture \
        >> "$TEACHER_OUT/logs/$(basename "$(dirname "$chunk")")_$(basename "$chunk").log" 2>&1 \
        && touch "$chunk/DONE"
}

run_parallel_teacher() {
    local split="$1"
    "$PYTHON" ml/pack_rust_teacher.py plan --spec "$JOBS_SPEC" --dataset "$DATA_DIR" --split "$split" --out "$TEACHER_OUT"
    # Reverse order starts the slow tinted rune and triangle chunks first.
    local chunks
    mapfile -t chunks < <(ls -d "$TEACHER_OUT/$split"/*/ | sort -r)
    echo "[$(ts)] Running Rust teacher on split=$split (${#chunks[@]} chunks, $TEACHER_WORKERS workers x RAYON=$RAYON_THREADS)..."
    local running=0 failed=0
    for chunk in "${chunks[@]}"; do
        run_chunk "${chunk%/}" &
        running=$(( running + 1 ))
        if [ "$running" -ge "$TEACHER_WORKERS" ]; then
            wait -n || failed=1
            running=$(( running - 1 ))
        fi
    done
    while [ "$running" -gt 0 ]; do
        wait -n || failed=1
        running=$(( running - 1 ))
    done
    local done_chunks
    done_chunks="$(find "$TEACHER_OUT/$split" -mindepth 2 -maxdepth 2 -name DONE | wc -l)"
    echo "[$(ts)] Finished split=$split: $done_chunks/${#chunks[@]} chunks"
    if [ "$failed" -ne 0 ]; then
        echo "[$(ts)] ERROR: teacher chunks failed for split=$split! Tails of their logs:"
        for chunk in "${chunks[@]}"; do
            chunk="${chunk%/}"
            [ -f "$chunk/DONE" ] || tail -n 20 "$TEACHER_OUT/logs/${split}_$(basename "$chunk").log"
        done
        exit 1
    fi
}

echo "[$(ts)] === [1/4] Collecting Rust Teacher Labels ==="
if [ ! -f "$SHARDS/PACKED.ok" ]; then
    run_parallel_teacher val
    echo "[$(ts)] Checking Rust vs Python compositor parity on val split..."
    "$PYTHON" ml/pack_rust_teacher.py check \
        --teacher-out "$TEACHER_OUT/val"/*/ \
        --mob-dir "$MOB_DIR" \
        --metrics bt709,oklab \
        --sampling nearest \
        --n 6
    run_parallel_teacher train

    echo "[$(ts)] === [2/4] Packing PNG-compressed Stage 2 shards ==="
    for sp in train val; do
        for metric in bt709 oklab; do
            "$PYTHON" ml/pack_rust_teacher.py pack \
                --teacher-out "$TEACHER_OUT/$sp"/*/ \
                --mob-dir "$MOB_DIR" \
                --dataset "$DATA_DIR" \
                --metric "$metric" \
                --split "$sp" \
                --out "$SHARDS/$metric" | tail -n 1
        done
    done
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SHARDS/PACKED.ok"
    du -sh "$SHARDS"/*/*
    if [ "$KEEP_RAW_TEACHER" = "0" ]; then
        # The chunk folders stay: the subsets of brushes the shards point to live there.
        echo "[$(ts)] Removing raw teacher PNGs to reclaim disk space..."
        rm -rf "$TEACHER_OUT"/train/*/bt709 "$TEACHER_OUT"/train/*/oklab "$TEACHER_OUT"/val/*/bt709 "$TEACHER_OUT"/val/*/oklab
    fi
else
    echo "[$(ts)] Reusing already-packed shards in $SHARDS"
fi

echo "[$(ts)] === [3/4] Stage 2 for AllPainter v1 ($ALL_STEPS steps) and MobPainter v4 ($V4_STEPS steps), side by side ==="
train_model() {
    local name="$1"
    local steps="$2"
    shift 2
    local out="$OUT_ROOT/$name"
    local resume=()
    [ -f "$out/latest.pt" ] && resume=(--resume "$out/latest.pt")
    mkdir -p "$out"
    "$PYTHON" -u ml/train_stage2.py \
        --mob-dir "$MOB_DIR" \
        --init-ckpt "$V3_CKPT" \
        --out "$out" \
        --metric-input \
        --steps "$steps" \
        --batch-size "$STAGE2_BATCH" \
        --num-workers "$NUM_WORKERS" \
        --amp "$AMP" \
        --lr 1.5e-4 \
        --min-lr 1e-5 \
        --synth-mix 0.10 \
        --log-every 100 \
        --val-every 1000 \
        --save-every 2000 \
        --export-onnx \
        "$@" \
        "${resume[@]}" \
        > "$out/train.log" 2>&1
}
# 11 validation groups (set, mode, metric): 64 batches give each about six.
train_model allpainter_v1 "$ALL_STEPS" \
    --data-dir "$SHARDS"/bt709/*/ "$SHARDS"/oklab/*/ --tinted-input --aspect-output --max-val-batches 64 &
PID_ALL=$!
train_model mobpainter_v4 "$V4_STEPS" \
    --data-dir "$SHARDS/bt709/mobs_original" "$SHARDS/oklab/mobs_original" --group-table --max-val-batches 24 &
PID_V4=$!
FAILED=0
wait "$PID_ALL" || { echo "[$(ts)] AllPainter v1 training failed:"; tail -n 30 "$OUT_ROOT/allpainter_v1/train.log"; FAILED=1; }
wait "$PID_V4" || { echo "[$(ts)] MobPainter v4 training failed:"; tail -n 30 "$OUT_ROOT/mobpainter_v4/train.log"; FAILED=1; }
[ "$FAILED" -eq 0 ] || exit 1
grep -h "Finished Stage 2" "$OUT_ROOT/allpainter_v1/train.log" "$OUT_ROOT/mobpainter_v4/train.log"

echo "[$(ts)] === [4/4] Release models ==="
RELEASE_OUT="$OUT_ROOT/release_models"
mkdir -p "$RELEASE_OUT"
cp -f "$OUT_ROOT/allpainter_v1/onnx/brush_encoder.onnx" "$RELEASE_OUT/brush_encoder_allpainter_v1.onnx"
cp -f "$OUT_ROOT/allpainter_v1/onnx/mob_painter_peaks.onnx" "$RELEASE_OUT/painter_peaks_allpainter_v1.onnx"
cp -f "$OUT_ROOT/mobpainter_v4/onnx/mob_painter_groups.json" "$RELEASE_OUT/mob_painter_groups_v4.json"
cp -f "$OUT_ROOT/mobpainter_v4/onnx/mob_painter_peaks.onnx" "$RELEASE_OUT/mob_painter_peaks_v4.onnx"

"$PYTHON" -c "
import json, numpy as np, onnxruntime as ort
for name, planes, dims in (('painter_peaks_allpainter_v1', 12, 6), ('mob_painter_peaks_v4', 11, 5)):
    s = ort.InferenceSession('$RELEASE_OUT/' + name + '.onnx', providers=['CPUExecutionProvider'])
    shape = s.get_inputs()[0].shape
    assert shape[1] == planes, f'Expected {planes} channels, got {shape}'
    out = s.run(None, {
        'input': np.random.rand(1, planes, 128, 128).astype(np.float32),
        'cell_weight': np.ones((1, 1, 32, 32), np.float32),
        'brush_embeddings': np.random.rand(7, 128).astype(np.float32),
    })
    assert out[2].shape[1] == dims, f'Expected {dims} geometry values, got {out[2].shape}'
    print('Verified', name, shape, 'peak_geom', out[2].shape)
groups = json.load(open('$RELEASE_OUT/mob_painter_groups_v4.json'))
print('Groups:', len(groups['groups']), 'x', len(groups['embeddings'][0]))
"

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_ROOT/DONE.ok"
echo "[$(ts)] === DONE MobPainter v4 + AllPainter v1 ==="
ls -lh "$RELEASE_OUT/"
