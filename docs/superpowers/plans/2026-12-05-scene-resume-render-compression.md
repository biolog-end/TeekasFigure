# Video resume, scene re-render and compact scene frames — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resume video runs from a time/frame, re-render scenes at any resolution, store scene frames ~20× smaller, and teach the mod and datapack script the new format.

**Architecture:** A new frame codec (`src/io/scene_codec.rs`) turns `(id, CandidateParams)` lists into zlib records; `SceneWriter` writes `frames.bin` (schema 2) and can reopen/truncate an existing scene; a `SceneReader` reads schema 1 and 2. Resume math lives in `src/io/resume.rs`; `app.rs` restores `VideoPipeline` state from a scene frame. Re-render (`src/io/scene_render.rs`) composites with the existing GPU pipeline on a larger canvas with mip-mapped brushes and pipes frames to ffmpeg.

**Tech Stack:** Rust (wgpu, egui, flate2 1.1.9 — already in the lock file), ffmpeg CLI, Java 21 Fabric mod (`java.util.zip.Inflater`), Python 3 (`zlib`).

**Spec:** `docs/superpowers/specs/2026-12-05-scene-resume-render-compression-design.md`

## Global Constraints

- `frames.bin`: header `TKFS` + u16 version 2 + u16 0; records `u32 LE length` + zlib stream; layout per the spec §1, little-endian, positions/sizes in 1/64 px.
- `scene.json` schema 2 adds `frames_file`, `brush_folder`, `source_path`, `first_output_frame`, `start_seconds`.
- Old scenes (schema 1, `frames.jsonl`) stay readable by the app, the mod and the datapack script.
- Start point is not persisted in `settings.toml`; it resets to "beginning" when another media file is selected.
- Starting from the beginning keeps deleting all leftover `frame_*.png`.
- Code, comments, names in English; UI strings in both languages via `lang.t(en, ru)`.

## Review Focus

- Resume with interpolation on: `K` must snap to a keyframe; interpolated frames between `K` and the next keyframe are regenerated, no gap in `frame_*.png` numbering (test in Task 2).
- A remembered scene that was renamed on finish (`_<N>frames_`) and is resumed and finished again must not accumulate two `frames` parts (test in Task 1).
- Pause snapshot during a resumed run: snapshot `frame_count` counts the kept frames plus new ones (covered by Task 1 resume test asserting `frame_count`).
- Two-tone (tropical fish) shapes survive the round trip with `use_original_color = 2` and their pattern color (test in Task 1).
- Re-render of an incomplete scene renders exactly `frame_count` frames and ignores bytes past them (test in Task 4).

---

### Task 1: Frame codec, schema-2 writer, reader, resume of a scene folder

**Files:**
- Create: `src/io/scene_codec.rs`
- Modify: `src/io/scene.rs`, `src/io/mod.rs`, `Cargo.toml` (add `flate2 = "1.1"`), `src/algorithm/brush_variants.rs` (pub `dye_rgb(id: u8) -> u32`)
- Test: in-module tests

**Interfaces:**
- Produces:
  - `scene_codec::encode_frame(frame_index: u64, shapes: &[(u64, CandidateParams)], resolution: u32) -> Vec<u8>` (zlib record without length prefix)
  - `scene_codec::decode_frame(record: &[u8], resolution: u32) -> Result<(u64, Vec<(u64, CandidateParams)>), String>`
  - `scene::SceneMeta { brush_folder: PathBuf, first_output_frame: u64, start_seconds: f64 }`
  - `SceneWriter::new(output, source, size, fps, is_video, settings, layers, sources, meta: &SceneMeta)`
  - `SceneWriter::resume(folder: &Path, keep_frames: u64) -> Result<(SceneWriter, Vec<(u64, CandidateParams)>), AppError>` — converts schema 1 to 2, truncates to `keep_frames`, marks incomplete, returns the last kept frame's shapes.
  - `SceneWriter::folder(&self) -> &Path`
  - `scene::SceneReader::open(folder: &Path) -> Result<(Manifest, SceneReader), AppError>`; `SceneReader::next_frame(&mut self) -> Option<Result<Vec<(u64, CandidateParams)>, AppError>>` (stops at `manifest.frame_count`).
  - `Manifest` gains `#[serde(default)]` fields `frames_file: String` (empty = `frames.jsonl`), `brush_folder: Option<PathBuf>`, `source_path: Option<PathBuf>`, `first_output_frame: u64`, `start_seconds: f64`.

- [ ] Tests: `v2_round_trip_keeps_every_field_within_quantization` (tinted, original, two-tone with pattern 0x1D1D21, hue/sat/brightness, non-uniform size, rotation wrap), `writer_writes_bin_and_reader_reads_it`, `reader_reads_schema1_jsonl`, `resume_truncates_and_appends` (write 5, resume keep 3 → last shapes == frame 2, append 2 → reader yields 5, `frame_count` 5), `resume_converts_schema1`, `finish_after_resume_replaces_frames_part_of_name`, existing tests adapted to `frames.bin`.
- [ ] Implement; `cargo test --lib io::scene` passes.

### Task 2: Resume math, output-frame cleanup, last-scene memory

**Files:**
- Create: `src/io/resume.rs`
- Modify: `src/io/output.rs` (frame-index parsing helpers), `src/ui/settings_screen.rs` (`UiState.last_scene_folder`, pub `remember_last_scene`, pub `last_scene_folder`)

**Interfaces:**
- Produces:
  - `resume::StartPoint { Beginning, Time(f64), Frame(u64) }` (Clone, Copy, PartialEq, Debug)
  - `resume::StartRequest { point: StartPoint, new_part_only: bool }` (Default = Beginning, false)
  - `resume::resume_keyframe(point: StartPoint, output_fps: f64, stride: u64) -> u64`
  - `resume::delete_frames_from(folder: &Path, first: u64) -> usize`
  - `resume::lowest_frame_index(folder: &Path) -> Option<u64>`
  - `resume::check_scene_match(m: &Manifest, source_name: &str, canvas: (u32,u32), brush_names: &[String], interpolation_steps: u32, keyframe: u64) -> Result<(), String>`
  - `settings_screen::remember_last_scene(base_dir: &Path, folder: &Path)`, `settings_screen::last_scene_folder(base_dir: &Path) -> Option<PathBuf>`
- [ ] Tests: keyframe math (`Time(300.0)` at 30 fps stride 1 → 9000; stride 3 `Frame(10)` → 9; `Time` at stride 2), delete keeps lower indices, lowest index, scene-match messages for each mismatch and `keyframe >= frame_count`.
- [ ] Implement; tests pass.

### Task 3: Wire resume into the run, UI, final/partial MP4

**Files:**
- Modify: `src/io/video.rs` (`new_scaled_from(input, output, target_fps, max_size, start_frame: u64)` with `-ss start_frame/target_fps` before `-i`), `src/algorithm/video_pipeline.rs` (`restore(&mut self, shapes: Vec<(u64, CandidateParams)>, frame_index: u32, target: &[u8], size: (u32,u32))`), `src/app.rs`, `src/ui/settings_screen.rs` (start controls, export label rename, `ScreenAction::Start { start: StartRequest, .. }`).
- [ ] Test: `video_pipeline::restore_sets_ids_and_state` (next id above max, `just_born` false, `prev_params == params`).
- [ ] Test (ignored, needs ffmpeg): decoder started at frame 10 yields the same first frame as a full decode's 11th.
- [ ] Implement run wiring per spec §3–4; final and partial MP4 use `-start_number` and audio `-ss`.
- [ ] Verify end-to-end on a short clip: run, stop, resume by frame → frames around `K` continuous, scene frame_count right, MP4 in both modes.

### Task 4: Scene re-render at any resolution

**Files:**
- Create: `src/io/scene_render.rs`
- Modify: `src/gpu/context.rs` (render-mode constructor flag: mip chain for the shape array, linear+mip sampler), `src/ui/settings_screen.rs` (button, height choice, progress, cancel)
- **Interfaces:** `scene_render::render_scene(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, base_dir: &Path, folder: &Path, out_height: u32, control: &RenderControl) -> Result<PathBuf, AppError>`; `RenderControl { cancelled: AtomicBool, done: AtomicU64, total: AtomicU64 }`.
- [ ] Tests: brush lookup order (folder → set → `brushes/`); GPU (ignored): `k = 1` render equals generation canvas; incomplete scene renders `frame_count` frames.
- [ ] Implement; verify a real scene renders at 1080p and looks right (screenshot of a frame).

### Task 5: Mod and datapack script

**Files:**
- Modify: `minecraft/mob-exporter/src/main/java/dev/teekasfigure/exporter/SceneTimeline.java`, smoke/verify sources reading `frames.jsonl`, `build.gradle` (version 0.3.0), `scripts/minecraft_datapack.py`, `release/scripts/minecraft_datapack.py`, `tests/test_minecraft_datapack.py`
- [ ] Python test for schema 2 passes; `gradlew build` passes; jar copied to `release/`.

### Task 6: Release

- [ ] `cargo test`, `cargo build --release`, copy exe to `release/TeekasFigure.exe`.
