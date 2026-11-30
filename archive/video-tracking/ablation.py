"""Tracking ablation on the motion clips, both scoring modes; one CSV row per run.

usage: py -3.10 ablation.py <repeats> <out.csv> [config ...]
"""
import csv
import glob
import os
import re
import subprocess
import sys

REPO = r"D:\vibe\videofigure"
SCR = os.path.dirname(os.path.abspath(__file__))
CLIPS = sorted(glob.glob(os.path.join(REPO, r"release\input_media\clips\*.mp4")))
MODES = {
    "ok": os.path.join(REPO, r"ml\artifacts\bench_mobpainter_v2_base"),
    "bt": os.path.join(REPO, r"release"),
}


def test_binary():
    exes = glob.glob(os.path.join(REPO, r"target\release\deps\gpu_image_approximator-*.exe"))
    return max(exes, key=os.path.getmtime)


def run(exe, clip, base, extra, out):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "BENCH_BASE": base,
        "BENCH_VIDEO": clip,
        "BENCH_OUT": out,
        "BENCH_NEURAL": "1",
        "BENCH_TRACE": "0",
    })
    env.update(extra)
    for key in ("BENCH_MODELS", "BENCH_FLOW_DIR", "BENCH_AFFINE", "BENCH_OCCLUSION", "BENCH_FLOW"):
        if key not in extra:
            env.pop(key, None)
    proc = subprocess.run(
        [exe, "--ignored", "--nocapture", "--exact", "bench_video::bench_video"],
        cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    text = proc.stdout + proc.stderr
    open(os.path.join(out, "log.txt"), "w", encoding="utf-8").write(text)
    summary = re.search(r"mean weighted ([\d.]+) \| flicker ([\d.]+) \| died (\d+)", text)
    if not summary:
        print(text[-3000:])
        raise SystemExit("run failed: " + out)
    rows = list(csv.DictReader(open(os.path.join(out, "stats.csv"))))
    frame_s = [float(r["adapt_s"]) + float(r["grow_s"]) + float(r["prune_s"]) for r in rows]
    cuts, died_kept = [], 0
    for i in range(1, len(rows)):
        died = int(rows[i]["died"])
        if died >= 0.9 * int(rows[i - 1]["population"]) and died > 20:
            cuts.append(i)
        else:
            died_kept += died
    weighted = [float(r["weighted_rmse"]) for r in rows]
    return {
        "frames": len(rows),
        "solver": round(sum(frame_s), 2),
        "adapt": round(sum(float(r["adapt_s"]) for r in rows[1:]), 2),
        "err": round(sum(weighted[1:]) / max(1, len(weighted) - 1), 3),
        "f0_err": round(weighted[0], 3),
        "flicker": float(summary.group(2)),
        "died": died_kept,
        "cuts": " ".join(map(str, cuts)),
    }


FLOWS = os.path.join(SCR, "flows")
CONFIGS = {
    "none": {"BENCH_FLOW": "0"},
    "block": {},
    "block_aff": {"BENCH_AFFINE": "1"},
    "nf": {"BENCH_FLOW_DIR": "neuflow", "BENCH_OCCLUSION": "0"},
    "nf_occ": {"BENCH_FLOW_DIR": "neuflow"},
    "nf_aff": {"BENCH_FLOW_DIR": "neuflow", "BENCH_OCCLUSION": "0", "BENCH_AFFINE": "1"},
    "nf_aff_occ": {"BENCH_FLOW_DIR": "neuflow", "BENCH_AFFINE": "1"},
    "raft_aff_occ": {"BENCH_FLOW_DIR": "raft", "BENCH_AFFINE": "1"},
}


def main():
    repeats, out_csv = int(sys.argv[1]), sys.argv[2]
    names = sys.argv[3:] or list(CONFIGS)
    exe = test_binary()
    print("exe", exe, flush=True)
    fields = ["clip", "mode", "config", "rep", "frames", "solver", "adapt", "err", "f0_err", "flicker", "died", "cuts"]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        turn = 0
        for rep in range(repeats):
            for clip in CLIPS:
                name = os.path.splitext(os.path.basename(clip))[0]
                for mode, base in MODES.items():
                    order = names[turn % len(names):] + names[:turn % len(names)]
                    turn += 1
                    for config in order:
                        extra = dict(CONFIGS[config])
                        if "BENCH_FLOW_DIR" in extra:
                            extra["BENCH_FLOW_DIR"] = os.path.join(FLOWS, extra["BENCH_FLOW_DIR"], name)
                        tag = f"{name}_{mode}_{config}_{rep}"
                        res = run(exe, clip, base, extra, os.path.join(SCR, "ablation_runs", tag))
                        writer.writerow({"clip": name, "mode": mode, "config": config, "rep": rep, **res})
                        f.flush()
                        print(tag, res, flush=True)


main()
