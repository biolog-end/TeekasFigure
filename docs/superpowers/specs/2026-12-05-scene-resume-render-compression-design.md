# Video resume, scene re-render and compact scene frames — design

Date: 2026-12-05

## Intent

Long videos take many hours. The user wants to:

1. **Resume** a video run from a chosen point (a time or the last ready output frame), e.g. continue
   yesterday's run today, or redo everything after minute 5.
2. **Re-render** a finished (or partial) scene into an MP4 at **any resolution**, from the per-frame
   shape data of the scene export and the brushes' original images.
3. **Shrink** the scene frame data (`frames.jsonl` reaches 85–545 MB today).
4. **Update the Minecraft mod** (and the datapack script) to read the new format.

The scene export is no longer Minecraft-only, so its UI label is renamed (e.g. "Экспорт сцены" /
"Scene export"); the `export_scene` setting key stays.

## Goals

- Resume by time (mm:ss) or by output frame number (the number in `frame_XXXXX.png`).
- When the scene export is on, resuming continues the **last scene folder the app created**,
  restoring the mob state at the resume point so the seam is invisible and the mod plays one scene.
- Resuming from an earlier point than the run reached deletes everything after it (PNG frames and
  scene frames) and regenerates from there.
- A switch for the final MP4: only the newly generated part, or everything from the first frame
  present in the output folder.
- A button that renders an MP4 from a scene folder at a chosen resolution.
- Scene frames compressed ~20×, still readable while generation is running (pause snapshot).
- Mod and `scripts/minecraft_datapack.py` read both the old (`frames.jsonl`, schema 1) and new
  (`frames.bin`, schema 2) formats.

## Non-goals

- Choosing among several older runs to resume: always the last scene folder the app made. If the
  user made video A, then video B, and wants to continue A, that is not supported.
- Copying brush originals into the scene folder (the user moves brushes themselves if needed).
- Re-render quality knobs beyond resolution.

## Anti-goals

- A visible seam/pop at the resume point when a scene was available.
- Silently resuming a scene that belongs to another video, brush set, canvas size or interpolation
  setting — that must be refused with a clear message.
- Breaking playback of existing schema-1 scenes in the mod.

## Measured basis

On `Mob_Psycho_100_Opening_99_video_280mobs_1201frames` (84.0 MB `frames.jsonl`):

| Encoding | Size |
|---|---|
| JSON as today | 84.0 MB |
| gzip of the JSON | 13.4 MB |
| quantized binary, one deflate stream | 4.2 MB |
| quantized binary, **each frame its own zlib record** | 4.4 MB |
| quantized binary + delta vs previous frame | ≈ same as without delta |

Independent per-frame records cost ~5% vs one stream and make truncation, appending and random
access trivial, so delta coding and stream flushing are not worth their complexity.

## Approaches considered

**Compression** — (a) gzip the JSON: simplest, 6×, readable with any archiver; (b) quantized binary,
one zlib record per frame: 19×, needs a reader on each side; (c) binary with delta coding and a
continuous deflate stream: 20×, but resume/truncate need re-encoding. **Picked (b)**; user agreed.

**Resume state** — (a) restore the mob state at the resume point from the scene; (b) build the
first resumed keyframe from scratch. **Picked (a) when the scene export is on and the remembered
scene matches; (b) otherwise** (export off, no remembered scene).

**Re-render brush source** — (a) originals from the brush set folder, falling back to the scene's
`brushes/`; (b) copy originals into every scene. **Picked (a)**; user: folders are shared rarely and
they move brushes themselves. The scene records which set/folder was used.

## Design

### 1. Scene format v2 (`frames.bin`)

- `scene.json` gets `schema_version: 2`, `frames_file: "frames.bin"`, plus:
  - `brush_folder`: absolute path of the folder the brushes were loaded from (the set is already in
    `settings.shape_set`);
  - `source_path`: absolute path of the source media (for audio in re-render);
  - `first_output_frame`: output frame index of scene frame 0 (non-zero only for a fresh scene
    started mid-video), and `start_seconds` = its source time.
- `frames.bin`: an 8-byte header (`TKFS`, u16 version = 2, u16 reserved), then one record per
  frame: `u32 little-endian length` + a zlib stream. Decompressed record:
  - `u64 frame_index`, `u32 shape_count`, then per shape, bottom-to-top, little-endian:
    `u64 id`, `u16 brush_index`, `u8 kind` (0 tinted, 1 original colors, 2 two-tone),
    `i32 x, y, size_x, size_y` in 1/64 px, `u16 rotation` (full turn / 65536), `u8 opacity`,
    `u8 r, g, b` (body/tint), `u8 pattern_r, g, b` (two-tone pattern), `u16 hue` (turn / 65536),
    `u16 saturation, brightness` (/1000).
  - Every field of `CandidateParams` needed to render or resume is present; `cover_layer` is
    evaluation-only and is not stored. `dyes` are derivable from body/pattern colors; the writer
    still emits them for the mod's convenience if the builder finds that simpler (builder's call).
- `time_seconds` is derived (`frame_index / fps`), not stored.
- A frame is committed only when its whole record is written and flushed; the writer keeps
  `committed_bytes` and truncates to it on failure, as today. Readers stop at `frame_count` from the
  manifest/snapshot, so a reader during generation never sees a partial record.
- A `scene` reader module in Rust (`read_frames`, `read_frame_at`) serves resume, re-render and tests;
  it reads both schema 1 and 2.

### 2. Remembering the last scene

- `ui_state.toml` gets `last_scene_folder`. Updated when a scene folder is created and after the
  finish-time rename (`<base>_<N>frames_<rand>`; on resume the old `_<N>frames` part is replaced).

### 3. Resume

UI (settings screen, visible only when a video is selected; not persisted to `settings.toml`, reset
when another file is chosen — so a forgotten "start at 5:00" never leaks into the next video):

```
Начать с:  (•) начала   ( ) времени [05:00]   ( ) кадра [12345]
[x] В итоговое видео — только новая часть
    Продолжу сцену: Bad_Apple_video_280mobs_2629frames_5usz6e      (or why it can't)
```

Terms: `stride = interpolation_steps + 1`; output frames are numbered as in `frame_XXXXX.png`;
keyframes are output frames that are multiples of `stride`; `output_fps = target fps × stride`.

Resume keyframe `K`:
- time `T`: `K = floor(T × output_fps / stride) × stride`;
- frame `N` (the last ready frame): `K = floor(N / stride) × stride`.

**With a matching scene** (export on, `last_scene_folder` exists, same source file name, canvas
size, brush list by name and order, `interpolation_steps`; `K < frame_count`):
1. Read scene frame `K`, rebuild `VideoPipeline.shapes` (`params = prev_params` = stored params,
   `just_born = false`, `birth_score = None`), set `next_id` above the largest id seen,
   `frame_index` and `previous_target` (from the decoded source frame at `K`).
2. Truncate the scene to `K + 1` frames (a schema-1 scene is converted to `frames.bin` first),
   mark it incomplete, and keep appending to it.
3. Delete output PNGs with index `> K`; keep `≤ K`.
4. Start decoding the source at source frame `K / stride + 1` and generate the next keyframe
   (output `K + stride`) with interpolation from `K`, exactly as a running pipeline would.

**Without a matching scene** (export off, or nothing remembered): delete PNGs `≥ K`, start decoding
at source frame `K / stride`, build keyframe `K` from scratch and number output frames from `K`.
If export is on, a fresh scene is made with `first_output_frame = K`.

**Refusal**: a remembered scene that doesn't match, or `K` beyond its frames, stops the start with a
message saying what differs (other video / brush set / canvas / interpolation, or "scene has only X
frames"). The user can then switch export off to resume without the scene.

Starting from the beginning keeps today's behavior: all leftover `frame_*.png` are deleted.

Seeking: the decoder takes a start time (`-ss` before `-i`, then the existing `fps`/`scale`
filters). The builder verifies the first decoded frame matches a full decode at that index.

### 4. Final MP4 and partial (pause) MP4

- "Only the new part": `-start_number` = first generated output frame; source audio offset by that
  frame's time (`-ss` on the audio input). File `<stem>_from_<frame>_result.mp4`.
- Otherwise: `-start_number` = the lowest `frame_*.png` index present in the output folder; audio
  offset by its time (0 for a normal run). File `<stem>_result.mp4`.
- The pause-time partial MP4 follows the same switch.

### 5. Re-render a scene at any resolution

- Settings screen button "Видео из сцены…": pick a scene folder (or its `scene.json`), choose an
  output height (720 / 1080 / 1440 / 2160 / custom; width keeps the aspect ratio, both even).
  Complete and incomplete scenes are both allowed (incomplete: renders `frame_count` frames).
- Brushes: for each manifest brush, `brush_folder/<source_name>` (two-tone brushes with their
  `variant_layers` capture, as `shape_preprocessor` loads them); if missing, the set resolved from
  `settings.shape_set`; if still missing, `brushes/<index>.png` from the scene. The existing shader
  tints/dyes them, so no separate recolor step.
- Brush texture resolution: large enough that the biggest on-screen brush is not upsampled much,
  capped by the source image's own size, the GPU limits and `vram_budget_mb` (builder's call).
- Rendering uses the existing GPU compositing (`GpuContext::composite_shape`) on a canvas of the
  output size, shapes scaled by `k = out_height / canvas_height` (`scale = size_px × k /
  brush_resolution`), black background as in generation. Frames are piped to ffmpeg (libx264,
  yuv420p, high quality CRF). Source audio is muxed when `source_path` exists and `preserve_audio`
  is on, offset by `start_seconds`.
- Downscaled brushes must not shimmer (nearest sampling of a large texture aliases): sample with
  mipmaps or linear filtering in render mode — builder's call, verified by eye. Scoring keeps
  nearest compositing.
- Runs on a worker thread with a progress bar and Cancel; the settings UI stays responsive. Output:
  `output/<scene folder name>_<height>p.mp4`.

### 6. Mod and datapack script

- `SceneTimeline` accepts schema 1 (`frames.jsonl`) and 2 (`frames.bin`, via `java.util.zip.Inflater`),
  feeding the same playback cache. Smoke/verify sources that read `frames.jsonl` are updated.
- Mod version bump; the jar is rebuilt and replaces the one in `release/`.
- `scripts/minecraft_datapack.py` (and its copy in `release/scripts/`) reads both formats; its test
  covers schema 2.

## Constraints

- Vanilla authenticity unchanged: dyes and variants only as today.
- Pause snapshot semantics unchanged: a completed sidecar manifest with `frame_count`; append-only frames.
- Existing schema-1 scenes keep playing in the mod and keep working as resume sources.
- Windows: close the frames file before renaming a scene folder.

## Verification

- Rust unit tests: v2 round trip of every field within quantization; truncation on failed write;
  schema-1 → 2 conversion; resume keyframe math for time/frame with and without interpolation;
  output-frame cleanup rules.
- GPU test: re-render at `k = 1` reproduces the generation canvas (as the existing
  `exported_scene_reconstructs_keyframes_and_interpolated_frames` test does); at `k = 2` the frame is
  the same picture at double size (downscaled comparison).
- End-to-end: generate a short clip with export on, stop midway, resume by frame number → no seam
  (compare frames around `K`), scene plays in the mod, final MP4 in both switch modes has the right
  length and audio offset.
- Mod: plays an old schema-1 scene and a new schema-2 scene (smoke run).
- `cargo test`, Python datapack tests, release exe and jar rebuilt.

## Left to the builder

Exact UI wording/placement, brush texture resolution policy, render filtering method, CRF value,
ffmpeg seek details, module layout of the reader/writer.
