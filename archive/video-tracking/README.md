# Video tracking ablation (archived)

Similarity tracking (shift + scale + turn per shape) and a forward-backward
occlusion mask for riding shapes along with the motion between keyframes.
Measured on 11 motion clips in both scoring modes, neither added anything over
NeuFlow v2's median shift, so the app runs without them. Results and reasons:
`docs/research/video-tracking-ablation.md`.

Nothing here is compiled.

- `motion.rs` - `src/algorithm/motion.rs` with `Track`, `fit_similarity`,
  `trim`, `Motion::dense` with the round-trip occlusion check, and their tests.
- `hooks.rs` - where it plugged into `video_pipeline.rs` (anchors that scale
  and turn, `adapt_reach` for grown anchors, `external_motion`) and into
  `bench_video.rs` (`BENCH_AFFINE`, `BENCH_FLOW_DIR`, `BENCH_OCCLUSION`).
- `flow_dump.py` - NeuFlow v2 / RAFT forward and backward flow for the
  `target_*.png` keyframes a `bench_video` run saved, as `flow_<k>.f32`.
- `ablation.py`, `ablation_summary.py`, `ablation.csv` - the 8-config ×
  11-clip × 2-mode run and its results.

To rerun: put `motion.rs` back, apply the hooks, dump flows with
`flow_dump.py` for each clip, then run `ablation.py` (paths inside point at the
session scratch folder it ran from).
