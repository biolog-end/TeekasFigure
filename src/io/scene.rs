//! Streaming, versioned scene packages. No extra GPU readback or fitness work.
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::scene_codec;
use crate::error::AppError;
use crate::settings::Settings;
use crate::types::{CandidateParams, ShapeLayer};

pub const SCHEMA_VERSION: u32 = 2;
pub const FRAMES_BIN: &str = "frames.bin";
const FRAMES_JSONL: &str = "frames.jsonl";

#[derive(Debug, Serialize, Deserialize)]
pub struct Brush {
    pub index: u32,
    pub source_name: String,
    pub texture: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub source_name: String,
    pub canvas_px: [u32; 2],
    pub brush_resolution: u32,
    pub fps: f64,
    pub is_video: bool,
    pub complete: bool,
    pub frame_count: u64,
    pub coordinates: String,
    pub layer_order: String,
    /// Empty in schema 1, whose frames are in `frames.jsonl`.
    #[serde(default)]
    pub frames_file: String,
    /// Folder the brushes were loaded from, for re-rendering from originals.
    #[serde(default)]
    pub brush_folder: Option<PathBuf>,
    #[serde(default)]
    pub source_path: Option<PathBuf>,
    /// Output frame (`frame_XXXXX.png`) that scene frame 0 belongs to.
    #[serde(default)]
    pub first_output_frame: u64,
    /// Source time of scene frame 0.
    #[serde(default)]
    pub start_seconds: f64,
    pub brushes: Vec<Brush>,
    pub settings: Settings,
}

/// A schema-1 shape, as `frames.jsonl` stores it.
#[derive(Debug, Serialize, Deserialize)]
pub struct FrameShape {
    pub id: u64,
    pub brush_index: u32,
    pub center_px: [f32; 2],
    pub size_px: [f32; 2],
    pub rotation_radians: f32,
    pub opacity: f32,
    pub original_colors: bool,
    pub tint_rgb: [f32; 3],
    pub hue_turns: f32,
    pub saturation: f32,
    pub brightness: f32,
    /// Two-tone brushes: Minecraft `DyeColor` ids of the body and pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dyes: Option<[u8; 2]>,
}

impl FrameShape {
    fn to_params(&self, resolution: u32) -> CandidateParams {
        let res = resolution as f32;
        let (mut kind, mut rgb, mut pattern) = (
            if self.original_colors { 1.0 } else { 0.0 },
            self.tint_rgb,
            0xF9FFFE,
        );
        if let Some([body, pat]) = self.dyes {
            let c = crate::algorithm::brush_variants::dye_rgb(body);
            kind = 2.0;
            rgb = [(c >> 16) & 255, (c >> 8) & 255, c & 255].map(|v| v as f32 / 255.0);
            pattern = crate::algorithm::brush_variants::dye_rgb(pat);
        }
        CandidateParams {
            shape_index: self.brush_index,
            x: self.center_px[0],
            y: self.center_px[1],
            rotation: self.rotation_radians,
            scale: self.size_px[0] / res,
            scale_y: self.size_px[1] / res,
            r: rgb[0],
            g: rgb[1],
            b: rgb[2],
            alpha: self.opacity,
            use_original_color: kind,
            hue_shift: self.hue_turns,
            saturation_scale: self.saturation,
            brightness_scale: self.brightness,
            cover_layer: 0.0,
            pattern_color: pattern,
        }
    }
}

/// A schema-1 frame line.
#[derive(Debug, Serialize, Deserialize)]
pub struct Frame {
    pub frame_index: u64,
    pub time_seconds: f64,
    pub shapes: Vec<FrameShape>,
}

pub type Shapes = Vec<(u64, CandidateParams)>;

/// What a new scene records besides the run's settings.
#[derive(Debug, Clone, Default)]
pub struct SceneMeta {
    pub brush_folder: PathBuf,
    pub first_output_frame: u64,
    pub start_seconds: f64,
}

pub struct SceneWriter {
    folder: PathBuf,
    frames: Option<BufWriter<File>>,
    committed_bytes: u64,
    manifest: Manifest,
    /// Brushes are Happy Wheels letters or shapes: the scene becomes a level on finish.
    happy_wheels: Option<super::happy_wheels::Brushes>,
    last_frame: Shapes,
    happy_wheels_level: Option<(PathBuf, super::happy_wheels::Level)>,
}

fn failure(error: impl std::fmt::Display) -> AppError {
    AppError::SaveFailed {
        reason: format!("Scene export: {error}"),
    }
}

/// Keep only characters that are safe in a filename on Windows and Linux.
/// Everything else (spaces, Cyrillic, punctuation) is collapsed to '_' so the
/// folder name stays searchable and copy-pasteable from a terminal.
fn sanitize_stem(stem: &str) -> String {
    let mut out = String::with_capacity(stem.len());
    let mut prev_underscore = false;
    for c in stem.chars() {
        let keep = c.is_ascii_alphanumeric() || c == '-' || c == '.';
        if keep {
            out.push(c);
            prev_underscore = false;
        } else if !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    // Trim leading/trailing junk and cap to a readable 40 chars.
    let trimmed: String = out.trim_matches(['_', '.', '-']).chars().take(40).collect();
    if trimmed.is_empty() {
        "source".into()
    } else {
        trimmed
    }
}

/// Short alphanumeric tag so parallel runs on the same source don't collide.
/// Uses the system time's low bits — reseeding `thread_rng` here would add
/// a dependency the module otherwise doesn't need.
fn short_random_suffix() -> String {
    const ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64 ^ d.as_secs())
        .unwrap_or(0);
    // Fold the pointer address of a stack var in to decorrelate rapid calls.
    let mix = &n as *const u64 as usize as u64;
    n ^= mix.rotate_left(13);
    let mut out = String::with_capacity(6);
    for _ in 0..6 {
        out.push(ALPHABET[(n % ALPHABET.len() as u64) as usize] as char);
        n /= ALPHABET.len() as u64;
        if n == 0 {
            n = mix.rotate_left(29);
        }
    }
    out
}

fn scene_folder_prefix(source: &Path, is_video: bool, max_shapes: u32) -> String {
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("source");
    let safe = sanitize_stem(stem);
    let kind = if is_video { "video" } else { "image" };
    format!("{safe}_{kind}_{max_shapes}mobs")
}

/// `base` without a trailing `_<N>frames` left by an earlier finish.
fn strip_frames_part(base: &str) -> &str {
    match base.rsplit_once('_') {
        Some((head, tail))
            if tail.len() > "frames".len()
                && tail.ends_with("frames")
                && tail[..tail.len() - "frames".len()].bytes().all(|b| b.is_ascii_digit()) =>
        {
            head
        }
        _ => base,
    }
}

pub fn read_manifest(folder: &Path) -> Result<Manifest, AppError> {
    serde_json::from_slice(&fs::read(folder.join("scene.json")).map_err(failure)?).map_err(failure)
}

fn validate(shapes: &[(u64, CandidateParams)], brushes: usize) -> bool {
    shapes.iter().all(|(_, p)| {
        [
            p.x,
            p.y,
            p.scale,
            p.scale_y,
            p.rotation,
            p.alpha,
            p.r,
            p.g,
            p.b,
            p.hue_shift,
            p.saturation_scale,
            p.brightness_scale,
        ]
        .iter()
        .all(|x| x.is_finite())
            && p.scale > 0.0
            && p.scale_y > 0.0
            && (p.shape_index as usize) < brushes
    })
}

impl SceneWriter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        output: &Path,
        source: &Path,
        size: (u32, u32),
        fps: f64,
        is_video: bool,
        settings: &Settings,
        layers: &[ShapeLayer],
        sources: &[PathBuf],
        meta: &SceneMeta,
    ) -> Result<Self, AppError> {
        if layers.len() != sources.len() || !fps.is_finite() || fps <= 0.0 {
            return Err(failure("invalid source mapping or frame rate"));
        }
        fs::create_dir_all(output).map_err(failure)?;
        super::output::check_disk_space(
            output,
            layers.iter().map(|l| l.pixels.len() as u64).sum(),
        )?;
        // `<source>_video_<N>mobs_<rand>`; the frame count joins the name on finish.
        let base_name = scene_folder_prefix(source, is_video, settings.max_shapes);
        let mut folder = output.join(format!("{base_name}_{}", short_random_suffix()));
        for _ in 0..256 {
            match fs::create_dir(&folder) {
                Ok(()) => break,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    folder = output.join(format!("{base_name}_{}", short_random_suffix()));
                }
                Err(e) => return Err(failure(e)),
            }
        }
        if !folder.is_dir() {
            return Err(failure("could not reserve a unique scene folder"));
        }
        let absolute = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        // Create the incomplete manifest first: a failed asset write must never
        // leave a scene which advertises itself as a finished export.
        let manifest = Manifest {
            schema_version: SCHEMA_VERSION,
            source_name: source
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            canvas_px: [size.0, size.1],
            brush_resolution: settings.shape_resolution,
            fps,
            is_video,
            complete: false,
            frame_count: 0,
            coordinates:
                "pixels; centers; origin top-left; x right; y down; rotation clockwise radians"
                    .into(),
            layer_order: "shapes array is bottom-to-top; IDs persist; absence means removal".into(),
            frames_file: FRAMES_BIN.into(),
            brush_folder: Some(absolute(&meta.brush_folder)),
            source_path: Some(absolute(source)),
            first_output_frame: meta.first_output_frame,
            start_seconds: meta.start_seconds,
            brushes: sources
                .iter()
                .enumerate()
                .map(|(i, source)| Brush {
                    index: i as u32,
                    source_name: source
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    texture: format!("brushes/{i:04}.png"),
                })
                .collect(),
            settings: settings.clone(),
        };
        let mut frames = BufWriter::new(File::create(folder.join(FRAMES_BIN)).map_err(failure)?);
        frames.write_all(&scene_codec::HEADER).map_err(failure)?;
        frames.flush().map_err(failure)?;
        let mut writer = Self {
            frames: Some(frames),
            committed_bytes: scene_codec::HEADER.len() as u64,
            folder,
            manifest,
            happy_wheels: super::happy_wheels::brushes(sources),
            last_frame: Vec::new(),
            happy_wheels_level: None,
        };
        writer.save_manifest()?;
        fs::create_dir(writer.folder.join("brushes")).map_err(failure)?;
        for (i, layer) in layers.iter().enumerate() {
            image::save_buffer_with_format(
                writer.folder.join(format!("brushes/{i:04}.png")),
                &layer.pixels,
                settings.shape_resolution,
                settings.shape_resolution,
                image::ColorType::Rgba8,
                image::ImageFormat::Png,
            )
            .map_err(failure)?;
        }
        let mapping = super::mob_library::scene_mapping(sources).map_err(failure)?;
        fs::write(
            writer.folder.join("minecraft_mapping.json"),
            serde_json::to_vec_pretty(&mapping).map_err(failure)?,
        )
        .map_err(failure)?;
        fs::write(
            writer.folder.join("README.txt"),
            include_str!("../../scripts/minecraft_scene_README.txt"),
        )
        .map_err(failure)?;
        Ok(writer)
    }

    /// Reopens `folder` for appending after its first `keep_frames` frames,
    /// dropping the rest. Returns the last kept frame, with sizes relative to
    /// `resolution`. A schema-1 scene is converted to `frames.bin` first.
    pub fn resume(folder: &Path, keep_frames: u64, resolution: u32) -> Result<(Self, Shapes), AppError> {
        let manifest = read_manifest(folder)?;
        if keep_frames == 0 || keep_frames > manifest.frame_count {
            return Err(failure(format!(
                "scene has {} frames, cannot keep {keep_frames}",
                manifest.frame_count
            )));
        }
        if manifest.schema_version < SCHEMA_VERSION {
            convert_to_bin(folder, &manifest)?;
        }
        let mut manifest = read_manifest(folder)?;
        let path = folder.join(FRAMES_BIN);
        let mut file = OpenOptions::new().read(true).write(true).open(&path).map_err(failure)?;
        let mut header = [0u8; 8];
        file.read_exact(&mut header).map_err(failure)?;
        if header != scene_codec::HEADER {
            return Err(failure("frames.bin has an unknown header"));
        }
        let mut offset = header.len() as u64;
        let mut last = Vec::new();
        for i in 0..keep_frames {
            let record = read_record(&mut file).map_err(failure)?;
            offset += 4 + record.len() as u64;
            if i + 1 == keep_frames {
                last = scene_codec::decode_frame(&record, resolution).map_err(failure)?.1;
            }
        }
        file.set_len(offset).map_err(failure)?;
        file.seek(SeekFrom::End(0)).map_err(failure)?;
        // Snapshots of the dropped frames would replay frames that no longer exist.
        for entry in fs::read_dir(folder).map_err(failure)?.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("scene_snapshot_") {
                let _ = fs::remove_file(entry.path());
            }
        }
        manifest.complete = false;
        manifest.frame_count = keep_frames;
        let sources: Vec<PathBuf> = manifest
            .brush_folder
            .iter()
            .flat_map(|dir| manifest.brushes.iter().map(move |b| dir.join(&b.source_name)))
            .collect();
        let mut writer = Self {
            folder: folder.to_path_buf(),
            frames: Some(BufWriter::new(file)),
            committed_bytes: offset,
            happy_wheels: super::happy_wheels::brushes(&sources),
            last_frame: last.clone(),
            happy_wheels_level: None,
            manifest,
        };
        writer.save_manifest()?;
        Ok((writer, last))
    }

    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// The Happy Wheels level written by `finish`, if the brushes are letters or shapes.
    pub fn happy_wheels_level(&self) -> Option<&(PathBuf, super::happy_wheels::Level)> {
        self.happy_wheels_level.as_ref()
    }

    /// Only one frame is held in RAM. The same iterator also drives rendering.
    pub fn write_frame(
        &mut self,
        shapes: impl IntoIterator<Item = (u64, CandidateParams)>,
    ) -> Result<(), AppError> {
        if self.manifest.complete {
            return Err(failure("cannot append to a completed scene"));
        }
        let shapes: Shapes = shapes.into_iter().collect();
        if !validate(&shapes, self.manifest.brushes.len()) {
            return Err(failure("invalid transform or brush index"));
        }
        let record = scene_codec::encode_frame(
            self.manifest.frame_count,
            &shapes,
            self.manifest.settings.shape_resolution,
        );
        super::output::check_disk_space(&self.folder, record.len() as u64 + 4)?;
        let frames = self.frames.as_mut().unwrap();
        frames
            .write_all(&(record.len() as u32).to_le_bytes())
            .map_err(failure)?;
        frames.write_all(&record).map_err(failure)?;
        frames.flush().map_err(failure)?;
        self.committed_bytes += record.len() as u64 + 4;
        self.manifest.frame_count += 1;
        if self.happy_wheels.is_some() && !self.manifest.is_video {
            self.last_frame = shapes;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<PathBuf, AppError> {
        let frames = self.frames.as_mut().unwrap();
        frames.flush().map_err(failure)?;
        frames.get_ref().sync_all().map_err(failure)?;
        self.manifest.complete = true;
        let level = if self.manifest.is_video {
            self.video_level(Vec::new())?
        } else {
            self.happy_wheels.as_ref().map(|brushes| {
                let frames = [std::mem::take(&mut self.last_frame)];
                let resolution = self.manifest.settings.shape_resolution;
                super::happy_wheels::level_xml(brushes, self.manifest.canvas_px, frames, resolution, self.manifest.fps)
            })
        };
        if let Some(level) = level {
            let path = self.folder.join(super::happy_wheels::LEVEL_FILE);
            fs::write(&path, &level.xml).map_err(failure)?;
            self.happy_wheels_level = Some((path, level));
        }
        if let Err(e) = self.save_manifest() {
            self.manifest.complete = false;
            return Err(e);
        }
        // Windows refuses to rename a folder with an open file inside.
        if self.manifest.is_video {
            let _ = self.frames.take();
            if let Ok(new_folder) = self.rename_with_frame_count() {
                self.folder = new_folder;
                if let Some((path, _)) = &mut self.happy_wheels_level {
                    *path = self.folder.join(super::happy_wheels::LEVEL_FILE);
                }
            }
        }
        Ok(self.folder.clone())
    }

    /// The Happy Wheels level of the frames written so far followed by `pending`,
    /// if the brushes are letters or shapes. The frames file must be flushed.
    fn video_level(&self, pending: Vec<Shapes>) -> Result<Option<super::happy_wheels::Level>, AppError> {
        let Some(brushes) = &self.happy_wheels else {
            return Ok(None);
        };
        let resolution = self.manifest.settings.shape_resolution;
        let mut error = None;
        let mut file = File::open(self.folder.join(FRAMES_BIN)).map_err(failure)?;
        file.seek(SeekFrom::Start(scene_codec::HEADER.len() as u64)).map_err(failure)?;
        let frames = (0..self.manifest.frame_count).map_while(|_| {
            let frame = read_record(&mut file)
                .map_err(|e| e.to_string())
                .and_then(|record| scene_codec::decode_frame(&record, resolution));
            frame.map(|(_, shapes)| shapes).map_err(|e| error = Some(e)).ok()
        });
        let frames = frames.chain(pending);
        let (canvas, fps) = (self.manifest.canvas_px, self.manifest.fps);
        let level = match brushes {
            _ if self.manifest.settings.video_mode == crate::settings::VideoMode::StaticScreen => {
                super::happy_wheels::static_level_xml(brushes, canvas, frames, resolution, fps)
            }
            // Only text boxes can slide; shapes fall back to a group per frame.
            super::happy_wheels::Brushes::Letters(letters) if self.manifest.settings.move_only => {
                super::happy_wheels::motion_level_xml(letters, canvas, frames, resolution, fps)
            }
            _ => super::happy_wheels::level_xml(brushes, canvas, frames, resolution, fps),
        };
        match error {
            Some(error) => Err(failure(error)),
            None => Ok(Some(level)),
        }
    }

    /// Write `happy_wheels_level_partial_<time>.xml` from the frames written so far
    /// followed by `pending`, if the brushes are letters or shapes.
    pub fn snapshot_happy_wheels_level(
        &mut self,
        pending: Vec<Shapes>,
    ) -> Result<Option<(PathBuf, super::happy_wheels::Level)>, AppError> {
        if self.happy_wheels.is_none() || !self.manifest.is_video {
            return Ok(None);
        }
        self.frames.as_mut().unwrap().flush().map_err(failure)?;
        let Some(level) = self.video_level(pending)? else {
            return Ok(None);
        };
        let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
        let path = self.folder.join(format!("happy_wheels_level_partial_{stamp}.xml"));
        fs::write(&path, &level.xml).map_err(failure)?;
        Ok(Some((path, level)))
    }

    /// `<base>_<rand>` → `<base>_<N>frames_<rand>`; an earlier `_<M>frames` is replaced.
    fn rename_with_frame_count(&self) -> Result<PathBuf, AppError> {
        let parent = self.folder.parent().ok_or_else(|| failure("no parent"))?;
        let old_name = self
            .folder
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| failure("non-utf-8 folder"))?;
        let Some((base, rand)) = old_name.rsplit_once('_') else {
            return Err(failure("unexpected folder layout"));
        };
        let new_name = format!(
            "{}_{}frames_{rand}",
            strip_frames_part(base),
            self.manifest.frame_count
        );
        let new_folder = parent.join(new_name);
        if new_folder != self.folder {
            fs::rename(&self.folder, &new_folder).map_err(failure)?;
        }
        Ok(new_folder)
    }

    /// Write a *completed* copy of the current manifest alongside `scene.json`.
    /// Minecraft can load this snapshot while the generator keeps running —
    /// the frames file is append-only, so a reader that stops at `frame_count`
    /// never sees a partial append. The live `scene.json` stays incomplete so
    /// a cancellation after the snapshot still produces an accurate record of
    /// everything that eventually finished.
    pub fn snapshot_scene_json(&mut self) -> Result<PathBuf, AppError> {
        let frames = self.frames.as_mut().unwrap();
        frames.flush().map_err(failure)?;
        frames.get_ref().sync_all().map_err(failure)?;

        let was_complete = self.manifest.complete;
        self.manifest.complete = true;
        let data = serde_json::to_vec_pretty(&self.manifest).map_err(failure)?;
        self.manifest.complete = was_complete;

        let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
        let out = self
            .folder
            .join(format!("scene_snapshot_{stamp}.json"));
        let pending = out.with_extension("json.pending");
        fs::write(&pending, data).map_err(failure)?;
        fs::rename(pending, &out).map_err(failure)?;
        Ok(out)
    }

    fn save_manifest(&mut self) -> Result<(), AppError> {
        let data = serde_json::to_vec_pretty(&self.manifest).map_err(failure)?;
        let pending = self.folder.join("scene.json.pending");
        fs::write(&pending, data).map_err(failure)?;
        fs::rename(pending, self.folder.join("scene.json")).map_err(failure)
    }
}

impl Drop for SceneWriter {
    fn drop(&mut self) {
        if !self.manifest.complete {
            // Cancellation/failure retains useful partial frames, explicitly
            // marked incomplete. Never overwrite any previous run's files.
            if let Some(frames) = self.frames.take() {
                // Discard buffered/truncated data from a failed frame write.
                let (file, _) = frames.into_parts();
                let _ = file.set_len(self.committed_bytes);
            }
            let _ = self.save_manifest();
        }
    }
}

fn read_record(reader: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut len = [0u8; 4];
    reader.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len) as usize;
    if len > 1 << 30 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "frame record too large"));
    }
    let mut record = vec![0u8; len];
    reader.read_exact(&mut record)?;
    Ok(record)
}

/// Rewrites a schema-1 scene's frames into `frames.bin` and updates its manifest.
fn convert_to_bin(folder: &Path, manifest: &Manifest) -> Result<(), AppError> {
    let (_, mut reader) = SceneReader::open(folder)?;
    let resolution = manifest.settings.shape_resolution;
    let pending = folder.join("frames.bin.pending");
    let mut out = BufWriter::new(File::create(&pending).map_err(failure)?);
    out.write_all(&scene_codec::HEADER).map_err(failure)?;
    let mut index = 0u64;
    while let Some(frame) = reader.next_frame() {
        let record = scene_codec::encode_frame(index, &frame?, resolution);
        out.write_all(&(record.len() as u32).to_le_bytes()).map_err(failure)?;
        out.write_all(&record).map_err(failure)?;
        index += 1;
    }
    out.flush().map_err(failure)?;
    drop(out);
    drop(reader);
    fs::rename(&pending, folder.join(FRAMES_BIN)).map_err(failure)?;
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(folder.join("scene.json")).map_err(failure)?).map_err(failure)?;
    value["schema_version"] = SCHEMA_VERSION.into();
    value["frames_file"] = FRAMES_BIN.into();
    value["frame_count"] = index.into();
    let pending = folder.join("scene.json.pending");
    fs::write(&pending, serde_json::to_vec_pretty(&value).map_err(failure)?).map_err(failure)?;
    fs::rename(pending, folder.join("scene.json")).map_err(failure)?;
    let _ = fs::remove_file(folder.join(FRAMES_JSONL));
    Ok(())
}

enum Source {
    Lines(std::io::Lines<BufReader<File>>),
    Records(BufReader<File>),
}

/// Reads the frames of a scene of either schema, up to its manifest's `frame_count`.
pub struct SceneReader {
    source: Source,
    remaining: u64,
    /// Brush resolution that returned `scale`/`scale_y` are relative to.
    pub resolution: u32,
}

impl SceneReader {
    pub fn open(folder: &Path) -> Result<(Manifest, Self), AppError> {
        let manifest = read_manifest(folder)?;
        let resolution = manifest.settings.shape_resolution.max(1);
        let source = if manifest.frames_file.is_empty() || manifest.schema_version < SCHEMA_VERSION {
            Source::Lines(BufReader::new(File::open(folder.join(FRAMES_JSONL)).map_err(failure)?).lines())
        } else {
            let mut file = BufReader::new(File::open(folder.join(&manifest.frames_file)).map_err(failure)?);
            let mut header = [0u8; 8];
            file.read_exact(&mut header).map_err(failure)?;
            if header[..4] != scene_codec::MAGIC[..]
                || u16::from_le_bytes([header[4], header[5]]) != scene_codec::VERSION
            {
                return Err(failure("frames file has an unknown header"));
            }
            Source::Records(file)
        };
        let remaining = manifest.frame_count;
        Ok((manifest, Self { source, remaining, resolution }))
    }

    pub fn next_frame(&mut self) -> Option<Result<Shapes, AppError>> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let resolution = self.resolution;
        Some(match &mut self.source {
            Source::Lines(lines) => match lines.next() {
                Some(Ok(line)) => serde_json::from_str::<Frame>(&line).map_err(failure).map(|f| {
                    f.shapes.iter().map(|s| (s.id, s.to_params(resolution))).collect()
                }),
                Some(Err(e)) => Err(failure(e)),
                None => Err(failure("scene has fewer frames than its manifest says")),
            },
            Source::Records(file) => read_record(file)
                .map_err(failure)
                .and_then(|r| scene_codec::decode_frame(&r, resolution).map_err(failure))
                .map(|(_, shapes)| shapes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate() -> CandidateParams {
        CandidateParams {
            shape_index: 0,
            x: 10.5,
            y: 20.25,
            rotation: 0.75,
            scale: 2.0,
            scale_y: 2.0,
            r: 0.1,
            g: 0.2,
            b: 0.3,
            alpha: 1.0,
            use_original_color: 1.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        }
    }

    fn settings() -> Settings {
        Settings {
            shape_resolution: 16,
            export_scene: true,
            ..Settings::default()
        }
    }

    fn writer(output: &Path) -> SceneWriter {
        SceneWriter::new(
            output,
            Path::new("видео.mp4"),
            (100, 80),
            24.0,
            true,
            &settings(),
            &[ShapeLayer {
                pixels: [37, 81, 129, 200].repeat(256),
            }],
            &[PathBuf::from("крипер.png")],
            &SceneMeta {
                brush_folder: PathBuf::from("raw_shapes"),
                ..SceneMeta::default()
            },
        )
        .unwrap()
    }

    fn read_all(folder: &Path) -> Vec<Shapes> {
        let (_, mut reader) = SceneReader::open(folder).unwrap();
        std::iter::from_fn(|| reader.next_frame()).map(Result::unwrap).collect()
    }

    #[test]
    fn writer_writes_bin_and_reader_reads_it() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        let p = candidate();
        writer.write_frame([(40, p), (7, p)]).unwrap();
        writer
            .write_frame([(7, CandidateParams { x: 11.0, ..p })])
            .unwrap();
        let folder = writer.finish().unwrap();
        let manifest = read_manifest(&folder).unwrap();
        assert!(manifest.complete);
        assert_eq!(manifest.schema_version, 2);
        assert_eq!(manifest.frames_file, "frames.bin");
        assert_eq!(manifest.frame_count, 2);
        assert_eq!(manifest.brushes[0].source_name, "крипер.png");
        assert_eq!(manifest.source_name, "видео.mp4");
        assert!(manifest.brush_folder.unwrap().is_absolute());
        assert!(manifest.source_path.unwrap().is_absolute());
        assert!(!folder.join("frames.jsonl").exists());
        let frames = read_all(&folder);
        assert_eq!(frames[0].iter().map(|s| s.0).collect::<Vec<_>>(), [40, 7]);
        assert_eq!(frames[1][0].0, 7);
        assert_eq!(frames[1][0].1.x, 11.0);
        assert_eq!(frames[0][0].1.scale, 2.0);
        assert!((frames[0][0].1.rotation - 0.75).abs() < 1e-4);
        assert_eq!(
            image::open(folder.join("brushes/0000.png"))
                .unwrap()
                .to_rgba8()
                .get_pixel(0, 0)
                .0,
            [37, 81, 129, 200]
        );
        assert!(folder.join("minecraft_mapping.json").is_file());
        let other = self::writer(tmp.path());
        assert_ne!(other.folder, folder);
    }

    #[test]
    fn two_tone_shapes_survive_the_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        let fish = CandidateParams {
            use_original_color: 2.0,
            r: 249.0 / 255.0,
            g: 128.0 / 255.0,
            b: 29.0 / 255.0,
            pattern_color: 0x1D1D21,
            ..candidate()
        };
        writer.write_frame([(1, fish)]).unwrap();
        let folder = writer.finish().unwrap();
        let shape = read_all(&folder)[0][0].1;
        assert_eq!(shape.use_original_color, 2.0);
        assert_eq!(shape.pattern_color, 0x1D1D21);
        assert_eq!(crate::algorithm::brush_variants::dye_ids(&shape), Some([1, 15]));
    }

    #[test]
    fn reader_reads_schema1_jsonl() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = schema1_scene(tmp.path(), 3);
        let frames = read_all(&folder);
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[2][0].1.x, 12.0);
        assert_eq!(frames[0][0].1.scale, 2.0);
        assert_eq!(frames[0][1].1.use_original_color, 2.0);
        assert_eq!(frames[0][1].1.pattern_color, 0x1D1D21);
    }

    /// A schema-1 scene as earlier versions wrote it: `frames` frames, the
    /// first shape moving one pixel per frame, the second a dyed fish.
    fn schema1_scene(output: &Path, frames: u64) -> PathBuf {
        let folder = output.join("old_video_10mobs_abcdef");
        fs::create_dir_all(&folder).unwrap();
        let mut value = serde_json::to_value(read_manifest_of_new(output)).unwrap();
        value["schema_version"] = 1.into();
        value.as_object_mut().unwrap().remove("frames_file");
        value["frame_count"] = frames.into();
        value["complete"] = true.into();
        fs::write(folder.join("scene.json"), serde_json::to_vec(&value).unwrap()).unwrap();
        let mut lines = String::new();
        for i in 0..frames {
            let frame = serde_json::json!({
                "frame_index": i, "time_seconds": 0.0, "shapes": [
                {"id": 1, "brush_index": 0, "center_px": [10.0 + i as f32, 5.0], "size_px": [32.0, 32.0],
                 "rotation_radians": 0.5, "opacity": 1.0, "original_colors": true,
                 "tint_rgb": [0.1, 0.2, 0.3], "hue_turns": 0.0, "saturation": 1.0, "brightness": 1.0},
                {"id": 2, "brush_index": 0, "center_px": [3.0, 4.0], "size_px": [16.0, 16.0],
                 "rotation_radians": 0.0, "opacity": 1.0, "original_colors": true,
                 "tint_rgb": [0.0, 0.0, 0.0], "hue_turns": 0.0, "saturation": 1.0, "brightness": 1.0,
                 "dyes": [1, 15]}]});
            lines.push_str(&frame.to_string());
            lines.push('\n');
        }
        fs::write(folder.join("frames.jsonl"), lines).unwrap();
        folder
    }

    fn read_manifest_of_new(output: &Path) -> Manifest {
        let scratch = output.join("scratch");
        let mut w = writer(&scratch);
        let folder = w.folder.clone();
        drop(w.frames.take());
        read_manifest(&folder).unwrap()
    }

    #[test]
    fn resume_truncates_and_appends() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        for i in 0..5 {
            writer
                .write_frame([(1, CandidateParams { x: i as f32, ..candidate() })])
                .unwrap();
        }
        let folder = writer.finish().unwrap();
        fs::write(folder.join("scene_snapshot_x.json"), "{}").unwrap();
        let (mut resumed, last) = SceneWriter::resume(&folder, 3, 16).unwrap();
        assert_eq!(last[0].1.x, 2.0);
        assert!(!read_manifest(&folder).unwrap().complete);
        assert!(!folder.join("scene_snapshot_x.json").exists());
        for x in [10.0, 11.0] {
            resumed
                .write_frame([(1, CandidateParams { x, ..candidate() })])
                .unwrap();
        }
        let snapshot = resumed.snapshot_scene_json().unwrap();
        let snap: Manifest = serde_json::from_slice(&fs::read(snapshot).unwrap()).unwrap();
        assert_eq!(snap.frame_count, 5);
        let folder = resumed.finish().unwrap();
        let xs: Vec<f32> = read_all(&folder).iter().map(|f| f[0].1.x).collect();
        assert_eq!(xs, [0.0, 1.0, 2.0, 10.0, 11.0]);
    }

    #[test]
    fn resume_converts_schema1() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = schema1_scene(tmp.path(), 4);
        let (mut resumed, last) = SceneWriter::resume(&folder, 2, 16).unwrap();
        assert_eq!(last[0].1.x, 11.0);
        assert_eq!(last[1].1.pattern_color, 0x1D1D21);
        assert!(!folder.join("frames.jsonl").exists());
        resumed.write_frame([(1, candidate())]).unwrap();
        let folder = resumed.finish().unwrap();
        let manifest = read_manifest(&folder).unwrap();
        assert_eq!((manifest.schema_version, manifest.frame_count), (2, 3));
        assert_eq!(read_all(&folder).len(), 3);
    }

    #[test]
    fn resume_rescales_sizes_to_the_new_resolution() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        writer.write_frame([(1, candidate())]).unwrap();
        let folder = writer.finish().unwrap();
        let (_resumed, last) = SceneWriter::resume(&folder, 1, 32).unwrap();
        assert_eq!(last[0].1.scale, 1.0);
    }

    #[test]
    fn resume_rejects_keeping_more_frames_than_exist() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        writer.write_frame([(1, candidate())]).unwrap();
        let folder = writer.finish().unwrap();
        assert!(SceneWriter::resume(&folder, 2, 16).is_err());
        assert!(SceneWriter::resume(&folder, 0, 16).is_err());
    }

    #[test]
    fn finish_after_resume_replaces_frames_part_of_name() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        for _ in 0..3 {
            writer.write_frame([(1, candidate())]).unwrap();
        }
        let folder = writer.finish().unwrap();
        let rand = folder.file_name().unwrap().to_string_lossy().rsplit('_').next().unwrap().to_string();
        let (mut resumed, _) = SceneWriter::resume(&folder, 2, 16).unwrap();
        for _ in 0..5 {
            resumed.write_frame([(1, candidate())]).unwrap();
        }
        let folder = resumed.finish().unwrap();
        let name = folder.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.ends_with(&format!("mobs_7frames_{rand}")), "{name}");
        assert_eq!(name.matches("frames").count(), 1, "{name}");
    }

    #[test]
    fn interrupted_scene_retains_complete_frames_and_incomplete_manifest() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        let folder = writer.folder.clone();
        writer.write_frame([(3, candidate())]).unwrap();
        assert!(writer
            .write_frame([(3, CandidateParams { x: f32::NAN, ..candidate() })])
            .is_err());
        assert!(writer
            .write_frame([(3, CandidateParams { shape_index: 9, ..candidate() })])
            .is_err());
        drop(writer);
        let manifest = read_manifest(&folder).unwrap();
        assert!(!manifest.complete);
        assert_eq!(manifest.frame_count, 1);
        assert_eq!(read_all(&folder).len(), 1);
    }

    #[test]
    fn failed_write_does_not_commit_a_frame_or_flush_its_buffer_later() {
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = writer(tmp.path());
        let folder = writer.folder.clone();
        writer.write_frame([(3, candidate())]).unwrap();
        let committed = fs::metadata(folder.join(FRAMES_BIN)).unwrap().len();
        // Inject a write failure without modifying disk permissions or globals.
        writer.frames = Some(BufWriter::new(File::open(folder.join(FRAMES_BIN)).unwrap()));
        assert!(writer.write_frame([(4, candidate())]).is_err());
        drop(writer);
        assert_eq!(fs::metadata(folder.join(FRAMES_BIN)).unwrap().len(), committed);
        let frames = read_all(&folder);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0][0].0, 3);
        let manifest = read_manifest(&folder).unwrap();
        assert_eq!(manifest.frame_count, 1);
        assert!(!manifest.complete);
    }

    #[test]
    fn folder_name_carries_source_type_and_mob_count() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = Settings {
            max_shapes: 300,
            ..settings()
        };
        let layers = vec![ShapeLayer {
            pixels: [37, 81, 129, 200].repeat(256),
        }];
        let sources = vec![PathBuf::from("creeper.png")];
        let meta = SceneMeta::default();
        let mut w = SceneWriter::new(
            tmp.path(),
            Path::new("bad apple.mp4"),
            (64, 48),
            24.0,
            true,
            &settings,
            &layers,
            &sources,
            &meta,
        )
        .unwrap();
        for i in 0..3 {
            w.write_frame([(i, candidate())]).unwrap();
        }
        let folder = w.finish().unwrap();
        let name = folder.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("bad_apple_video_300mobs_3frames_"), "{name}");
        let suffix = name.rsplit('_').next().unwrap();
        assert_eq!(suffix.len(), 6);
        assert!(suffix.chars().all(|c| c.is_ascii_alphanumeric()));

        let mut w = SceneWriter::new(
            tmp.path(),
            Path::new("cat.png"),
            (64, 48),
            1.0,
            false,
            &settings,
            &layers,
            &sources,
            &meta,
        )
        .unwrap();
        w.write_frame([(0, candidate())]).unwrap();
        let folder = w.finish().unwrap();
        let name = folder.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("cat_image_300mobs_"), "{name}");
        assert!(!name.contains("frames"), "{name}");
    }

    #[test]
    fn happy_wheels_snapshot_adds_pending_frames_and_keeps_the_scene() {
        let set = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("release/builtin_shapes/happy_wheels_letters_small/input_shapes");
        let sources = vec![set.join("f3_073.png.png")];
        let layers = vec![ShapeLayer {
            pixels: [255, 255, 255, 255].repeat(256),
        }];
        let tmp = tempfile::tempdir().unwrap();
        let mut w = SceneWriter::new(
            tmp.path(),
            Path::new("clip.mp4"),
            (64, 48),
            10.0,
            true,
            &settings(),
            &layers,
            &sources,
            &SceneMeta::default(),
        )
        .unwrap();
        w.write_frame([(0, candidate())]).unwrap();
        w.write_frame([(0, candidate())]).unwrap();
        let (path, level) = w
            .snapshot_happy_wheels_level(vec![vec![(1, candidate())]])
            .unwrap()
            .unwrap();
        assert_eq!(level.frames, 3);
        assert!(path.file_name().unwrap().to_str().unwrap().starts_with("happy_wheels_level_partial_"));
        assert_eq!(fs::read_to_string(&path).unwrap(), level.xml);
        w.write_frame([(0, candidate())]).unwrap();
        w.finish().unwrap();
        let (_, finished) = w.happy_wheels_level().unwrap();
        assert_eq!(finished.frames, 3);
        assert_eq!(read_all(w.folder()).len(), 3);
    }

    #[test]
    fn strip_frames_part_only_strips_a_count() {
        assert_eq!(strip_frames_part("a_video_5mobs_12frames"), "a_video_5mobs");
        assert_eq!(strip_frames_part("a_video_5mobs"), "a_video_5mobs");
        assert_eq!(strip_frames_part("a_frames"), "a_frames");
    }

    /// CONVERT_SCENE = a scene folder copy to rewrite as schema 2 in place.
    #[test]
    #[ignore = "rewrites a scene folder; needs CONVERT_SCENE"]
    fn convert_scene_to_v2() {
        let folder = PathBuf::from(std::env::var("CONVERT_SCENE").unwrap());
        let manifest = read_manifest(&folder).unwrap();
        let (mut writer, _) =
            SceneWriter::resume(&folder, manifest.frame_count, manifest.settings.shape_resolution).unwrap();
        println!("{}", writer.finish().unwrap().display());
    }
}
