// Settings module: TOML loading, validation, and defaults

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::AppError;

/// Default TOML content with inline comments documenting each parameter.
const DEFAULT_SETTINGS_TOML: &str = r#"# GPU Image Approximator Configuration

# Documented numeric ranges are recommended slider ranges, not manual-entry caps.
# Larger values are allowed if they fit mathematical, GPU and memory constraints.

# Number of candidates in initial population (1–4096)
batch_size = 1000

# Maximum shapes to place before stopping (1–1000000)
max_shapes = 4000

# Successful placements per rendered frame (1–100)
mutations_per_frame = 1

# Maximum texture dimension for input media (16–2048 pixels)
max_texture_size = 512

# VRAM budget in megabytes (128–4096)
vram_budget_mb = 2048

# Compare BT.709 luma/chroma instead of RGB in ALL generation modes.
# The luma weight is a tunable artistic preference, not a physiological constant.
perceptual_scoring = false
# Compare colors in OKLab instead; cannot be on together with perceptual_scoring.
# luma_weight then weighs OKLab lightness L against a and b.
oklab_scoring = false
luma_weight = 1.0

# Minimum scale factor at max_shapes (0.01–1.0)
scale_min = 0.02

# Maximum scale factor at start (0.1–20.0)
scale_max = 5.0

# Shape texture resolution in pixels (16–1024)
shape_resolution = 128

# Mutation attempts per shape in video mode (1–50)
mutations_per_shape = 10

# Displacement penalty weight for video temporal coherence (0.0–100.0)
displacement_weight = 0.01

# Scene-change tolerance for video mode (-10.0–10.0). A living shape only dies when,
# even at its best low-movement position with resampled color, it makes its own
# region worse than this per-pixel error threshold (i.e. the target pixels under it
# changed drastically - a real scene change). Larger = shapes are kept more
# aggressively (denser, more coherent); smaller = shapes die more eagerly.
# NEGATIVE values are allowed and make the test STRICT: a shape must actively
# IMPROVE its region by at least |value| per pixel to survive (and a reborn shape
# must improve by that much to be placed) - more turnover, more aggressive rebuild.
scene_change_tolerance = 0.005

# Number of linearly-interpolated frames inserted between two evolved keyframes (0–20).
# 0 disables interpolation (every saved frame is fully evolved). When > 0, output
# framerate becomes target_fps * (interpolation_steps + 1) and motion looks much smoother.
interpolation_steps = 2

# Target FPS for video processing (1–60). Video is resampled to this framerate.
target_fps = 12

# Whether shapes can have variable opacity (true) or always fully opaque (false)
evolve_opacity = true

# Allow rotation. Disable for side-view mob images.
evolve_rotation = true

# Save a streaming scene package (brushes, stable IDs and frame transforms).
export_scene = false

# Use the shapes' ORIGINAL colors instead of tinting them (true/false). Default false.
# When false (default), shapes are loaded from input_shapes/ as grayscale brushes and
# tinted with colors sampled from the target image (classic behaviour). When true,
# shapes are loaded from raw_shapes/ KEEPING their original RGB colors - the algorithm
# never recolors them, it only places/moves/rotates/scales them as-is. Put your colored
# PNG shapes (ideally with transparency) into a raw_shapes/ folder next to the executable.
use_original_colors = false

# Place new shapes by an exhaustive grid search instead of the evolution (true/false).
# Only with up to 4 tinted brushes: several times faster, slightly coarser.
# Ignores diversity mode and non-uniform scale.
grid_search = false

# Spend more shapes where a viewer looks: the main object and its focal points
# (faces, eyes). Needs the models/ folder next to the executable.
importance_map = false

# Use MobPainter neural stroke proposals instead of the plain evolution (original
# colors with BT.709 or OKLab scoring) when its models are present in models/.
neural_proposals = true

# Allow NON-UNIFORM (per-axis) scaling of shapes (true/false). Default false.
# When false (default), a shape's width and height scale together (uniform zoom).
# When true, a shape can scale independently along its X and Y axes, so it can stretch
# and squash (e.g. a circle can become an ellipse, a square a rectangle) during evolution.
evolve_non_uniform_scale = false

# Longest side over shortest side a stretched shape may reach (>= 1). Default 4.
# Thin slivers cover little area, so the error barely charges them, yet they stand out.
max_aspect = 4.0

# --- Real-color mode evolution (only used when use_original_colors = true) ---

# Evolve the HUE of the shapes' original colors (true/false). Default false.
# Only has an effect in real-color mode (use_original_colors = true). When true,
# each shape may rotate the hue of its original texture colors to better match the
# target, searching the full color wheel while keeping the shape's brightness.
evolve_hue = false

# Evolve the SATURATION of the shapes' original colors (true/false). Default false.
# Only has an effect in real-color mode (use_original_colors = true). When true,
# each shape may scale the saturation of its original texture colors (toward
# greyscale or more vivid) to better match the target.
evolve_saturation = false

# Evolve the BRIGHTNESS (value) of the shapes' original colors (true/false). Default false.
# Only has an effect in real-color mode (use_original_colors = true). When true,
# each shape may darken or brighten its original texture colors to better match the target.
evolve_brightness = false

# Whether existing shapes RE-COLOR themselves to match the new frame during video
# adaptation (true) or keep their original color and only move/rotate/scale (false).
# Default is false: a shape placed on frame 1 keeps its color for the whole video and
# only its position/rotation/scale adapt. Set true to let shapes resample the new
# frame's colors as they adapt. (Reborn shapes filling gaps always
# take a fresh color regardless, since they have no previous color.)
video_recolor = false

# Replace a shape only when it makes its region worse (true), not also when it lost
# most of the improvement it was placed for (false). Default false. Fewer mob
# replacements in Minecraft exports at some cost in quality.
fewer_replacements = false

# On a full canvas, trade the weakest shapes for stronger new ones, so content that
# appears where no shape stands (a second line of text) still gets shapes. Default true.
swap_weak = true
# A new shape is tried in the weakest one's slot only when it adds this many times
# more (1.0 or more). Default 1.5.
swap_margin = 1.5
# A swap is kept only if the whole frame's error drops by at least this many percent.
# Default 0.05.
swap_min_gain = 0.05
# Largest share of max_shapes one keyframe may swap (0.0–1.0). Default 0.05.
swap_share = 0.05
# After a keyframe without swaps, this many keyframes skip the swap search. Default 2.
swap_idle_keyframes = 2

# Once placed, a video shape only moves: its brush, size, rotation, color and opacity
# stay as they were born. Default false. A Happy Wheels level of letters then plays the
# video by sliding them, instead of storing every frame.
move_only = false

# With move_only, the error a move must win back per pixel of the shape (0.0–1.0).
# Every move is one trigger action in a Happy Wheels level: higher = fewer moves and
# a smaller level, slightly lower quality; past ~0.02 shapes die instead of moving.
move_cost = 0.01

# Largest share of max_shapes that may be recolored mobs (dyed sheep and shulkers,
# tinted tropical fish), 0.0–1.0; 1.0 = no limit. Past it, such mobs are placed in
# their plain colors. Llama carpets and natural looks (horse coats, cat breeds) do
# not count. Only matters for shape sets with color variants.
max_dyed_share = 0.4

# Let llamas wear carpets in any color. Default true.
llama_carpet_colors = true

# Let shulkers take any color. Java Edition gives colored shulkers only through
# commands. Default true.
shulker_colors = true

# After each completed keyframe (video) or image, drop shapes whose visible pixel
# footprint is zero (fully covered by later shapes) and evolve replacements into
# the freed slots. Important for Minecraft exports - a hidden mob still eats the
# playback budget without contributing anything. Default false. Slower.
efficient_figure_usage = false

# Preserve the original audio track of the source video in the rendered MP4
# (true/false). Default true. If the source has no audio this is a no-op.
preserve_audio = true

# --- Progress GIF (image mode only) ---

# Save an animated GIF of the creation process next to the result image (true/false).
# Default false. Only applies when the input is an image: as shapes are placed, the
# canvas is periodically captured and assembled into <name>_process.gif.
save_progress_gif = false

# Playback speed of the progress GIF in frames per second (1–50).
gif_fps = 20

# Approximate number of frames captured for the progress GIF (2–2000). Captures are
# spread evenly across the shape-placement process.
gif_frames = 120

# Maximum width (px) of the progress GIF; larger canvases are downscaled to keep the
# file small (16–2048). Height scales to preserve aspect ratio.
gif_max_width = 480

# --- Evolution Algorithm Parameters ---

# Number of evolutionary generations per shape placement (1–20)
num_generations = 4

# Minimum improvement threshold (negative = must improve by this much)
# If best candidate improves less than this, shape is rejected
min_improvement = -0.5

# Whether to use min_improvement threshold (true) or always accept best candidate (false)
use_min_improvement = true

# How many consecutive rejections before stopping (1–500)
max_rejections = 50

# Fraction of population that survives each generation (0.01–1.0)
survival_rate = 0.10

# Number of children per surviving parent (1–50)
children_per_parent = 9

# --- Shape Diversity Mode ---

# Enable shape diversity mode (true/false). When enabled, frequently-used shapes
# get a penalty, encouraging the algorithm to use a variety of shapes.
diversity_mode = false

# Penalty added to a shape each time it is placed on the canvas (0.0–10.0)
diversity_penalty_increment = 0.1

# Whether other shapes' penalties decrease when one shape is chosen (true/false)
diversity_decay_enabled = true

# Amount by which other shapes' penalties decrease per placement (0.0–10.0)
diversity_decay_amount = 0.01

# --- Video Mode & Static Screen Mode ---

# Video engine mode: "adaptive" (frame-by-frame moving shapes) or "static_screen"
# (stationary shapes whose opacity switches across frames).
video_mode = "adaptive"

# How static_screen splits a video into chunks: "scene_cuts", "whole_video", or "fixed_window".
static_chunk_mode = "scene_cuts"

# Chunk length in frames when static_chunk_mode = "fixed_window" (10–2000).
static_chunk_frames = 180

# Scene-cut sensitivity (lost block share, 0.15–0.95) when static_chunk_mode = "scene_cuts".
static_scene_cut_threshold = 0.45

# Penalty per opacity switch in equivalent full-contrast pixels (0.0–100.0).
# 0 = maximum accuracy; higher = fewer toggles and less flicker.
static_switch_penalty = 2.0

# Number of evenly spaced opacity levels when evolve_opacity = true (2–20).
# 2 = binary on/off (0%/100%), 5 = 0/25/50/75/100%, etc.
static_opacity_levels = 5

# Analytically refine the constant RGB color of tinted shapes across their active frames.
static_color_refine = true

# Every 10 placed shapes, re-solve each shape's timeline against the shapes placed over
# it; shapes left with no visible frame free their slots. About 8% slower.
static_backfit = false
"#;

/// How video generation represents frames over time.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum VideoMode {
    /// Classic frame-by-frame adaptive video mode (shapes move, mutate, die and respawn).
    #[default]
    Adaptive,
    /// Static screen mode: a fixed layered stack of stationary shapes whose opacity
    /// turns on/off (or varies) over time across the chunk/video.
    StaticScreen,
}

/// How StaticScreen mode partitions a video into optimization chunks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StaticChunkMode {
    /// Automatically split on detected scene cuts (also capped by VRAM budget).
    #[default]
    SceneCuts,
    /// Optimize the entire video as one shared dictionary (splits only if VRAM requires).
    WholeVideo,
    /// Fixed-size windows of `static_chunk_frames` frames.
    FixedWindow,
}

/// All configurable parameters loaded from settings.toml.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// Adapter label chosen on the settings screen; None prefers a discrete GPU.
    pub gpu_adapter: Option<String>,
    #[serde(default)]
    pub shape_set: Option<String>,
    /// Number of candidates evaluated per batch (1–4096).
    pub batch_size: u32,
    /// Maximum shapes to place before stopping (1–1000000).
    pub max_shapes: u32,
    /// Successful placements per rendered frame (1–100).
    pub mutations_per_frame: u32,
    /// Maximum texture dimension for input media (16–2048 pixels).
    pub max_texture_size: u32,
    /// VRAM budget in megabytes (128–4096).
    pub vram_budget_mb: u32,
    /// Use normalized weighted BT.709 Y'CbCr squared error in all modes.
    pub perceptual_scoring: bool,
    /// Use normalized weighted OKLab squared error instead.
    pub oklab_scoring: bool,
    /// Relative weight of luma (OKLab: lightness); each chroma channel has weight 1.
    pub luma_weight: f32,
    /// Saved preparation controls; preparation creates a separate target file.
    pub palette_adaptation: crate::io::palette_adaptation::Options,
    /// Minimum scale factor at max_shapes (0.01–1.0).
    pub scale_min: f32,
    /// Maximum scale factor at start (0.1–2.0).
    pub scale_max: f32,
    /// Shape texture resolution in pixels (16–1024).
    pub shape_resolution: u32,
    /// Mutation attempts per shape in video mode (1–50).
    pub mutations_per_shape: u32,
    /// Displacement penalty weight for video temporal coherence (0.0–100.0).
    pub displacement_weight: f32,
    /// Scene-change tolerance for video mode (-10.0–10.0). Per-pixel error threshold
    /// above which a living shape is considered no longer matching the target and dies.
    /// Negative values require a shape to actively improve its region to survive.
    pub scene_change_tolerance: f32,
    /// Number of linearly interpolated frames inserted between two evolved keyframes (0–20).
    pub interpolation_steps: u32,
    /// Target FPS for video processing (1–60). Video is resampled to this framerate before processing.
    pub target_fps: u32,
    /// Whether shapes can have variable opacity (true) or are always fully opaque (false).
    pub evolve_opacity: bool,
    /// Allow rotation of shapes. Disable for side-view entity photographs.
    pub evolve_rotation: bool,
    /// Export each output frame's ordered shapes and source assets as JSON.
    pub export_scene: bool,
    /// Use the shapes' original RGB colors (true) instead of tinting grayscale brushes (false).
    /// When true, shapes are loaded from `raw_shapes/` keeping their colors and are never recolored.
    pub use_original_colors: bool,
    /// Place new shapes by grid search instead of the evolution, with at most
    /// `grid_search::MAX_BRUSHES` tinted brushes.
    pub grid_search: bool,
    /// Weight the error by an importance map of the object and its focal points.
    pub importance_map: bool,
    /// Seed evolutionary search with MobPainter neural proposals when models exist in `models/`.
    pub neural_proposals: bool,
    /// Allow non-uniform (per-axis) scaling so shapes can stretch/squash along a single axis (true)
    /// or only scale uniformly (false).
    pub evolve_non_uniform_scale: bool,
    /// Longest over shortest side a stretched shape may reach.
    pub max_aspect: f32,
    /// Evolve the hue of shapes' original colors (only in real-color mode). Default false.
    pub evolve_hue: bool,
    /// Evolve the saturation of shapes' original colors (only in real-color mode). Default false.
    pub evolve_saturation: bool,
    /// Evolve the brightness (value) of shapes' original colors (only in real-color mode). Default false.
    pub evolve_brightness: bool,
    /// Whether existing shapes re-color to the new frame during video adaptation (true)
    /// or keep their original color and only adapt geometry (false). Default false.
    pub video_recolor: bool,
    /// Replace a shape only when it makes its region worse, not when it is merely worn out.
    pub fewer_replacements: bool,
    /// On a full canvas, trade the weakest shapes for stronger new ones.
    pub swap_weak: bool,
    /// How many times more a new shape must add than the weakest one to try its slot.
    pub swap_margin: f32,
    /// Percent the whole frame's error must drop for a swap to stay.
    pub swap_min_gain: f32,
    /// Largest share of `max_shapes` one keyframe may swap.
    pub swap_share: f32,
    /// Keyframes to skip the swap search after one without swaps.
    pub swap_idle_keyframes: u32,
    /// Once placed, a video shape only moves; everything else stays as it was born.
    pub move_only: bool,
    /// With `move_only`, the error a move must win back per pixel of the shape.
    pub move_cost: f32,
    /// Largest share of `max_shapes` that may be recolored mobs; 1.0 = no limit.
    pub max_dyed_share: f32,
    /// Llamas may wear carpets in any color.
    pub llama_carpet_colors: bool,
    /// Shulkers may take any color.
    pub shulker_colors: bool,
    /// After each completed keyframe, remove shapes whose final visible footprint
    /// is zero (hidden entirely behind later shapes), evolve replacements for the
    /// freed slots, and repeat the scan. Important for Minecraft exports where a
    /// hidden mob still eats the playback budget without contributing anything.
    pub efficient_figure_usage: bool,
    /// Preserve the source video's audio track in the rendered MP4 (true) if present.
    pub preserve_audio: bool,
    /// Save an animated GIF of the creation process (image mode only).
    pub save_progress_gif: bool,
    /// Progress GIF playback speed in frames per second (1–50).
    pub gif_fps: u32,
    /// Approximate number of frames captured for the progress GIF (2–2000).
    pub gif_frames: u32,
    /// Maximum width (px) of the progress GIF; larger canvases are downscaled (16–2048).
    pub gif_max_width: u32,
    /// Number of evolutionary generations per shape placement (1–20).
    pub num_generations: u32,
    /// Minimum improvement threshold (negative). Shape rejected if best delta > this.
    pub min_improvement: f32,
    /// Whether to use min_improvement threshold (true) or always accept best (false).
    pub use_min_improvement: bool,
    /// Consecutive rejections before stopping (1–500).
    pub max_rejections: u32,
    /// Fraction of population that survives each generation (0.01–1.0).
    pub survival_rate: f32,
    /// Number of children per surviving parent (1–50).
    pub children_per_parent: u32,
    /// Enable shape diversity mode.
    pub diversity_mode: bool,
    /// Penalty added to a shape each time it is placed on the canvas.
    pub diversity_penalty_increment: f32,
    /// Whether other shapes' penalties decrease when one shape is chosen.
    pub diversity_decay_enabled: bool,
    /// Amount by which other shapes' penalties decrease per placement.
    pub diversity_decay_amount: f32,
    /// Video engine mode: adaptive (moving shapes per frame) or static screen (stationary toggle shapes).
    pub video_mode: VideoMode,
    /// How StaticScreen partitions the video into chunks.
    pub static_chunk_mode: StaticChunkMode,
    /// Chunk length in frames when `static_chunk_mode == StaticChunkMode::FixedWindow`.
    pub static_chunk_frames: u32,
    /// Lost-block threshold for automatic scene-cut splitting in StaticScreen mode.
    pub static_scene_cut_threshold: f32,
    /// Cost per opacity state transition (in equivalent full-contrast pixels) in StaticScreen mode.
    pub static_switch_penalty: f32,
    /// Number of discrete opacity levels (including 0%) when `evolve_opacity = true` in StaticScreen mode.
    pub static_opacity_levels: u32,
    /// Analytically solve optimal constant RGB color of tinted shapes across their active frames.
    pub static_color_refine: bool,
    /// Every 10 placed shapes, re-solve their timelines against the shapes over them.
    pub static_backfit: bool,
    /// Per brush index, true when the brush may only scale uniformly (a Happy Wheels
    /// circle). Comes from the loaded brush set, never from the settings file.
    #[serde(skip)]
    pub uniform_brushes: Vec<bool>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gpu_adapter: None,
            shape_set: None,
            batch_size: 1000,
            max_shapes: 4000,
            mutations_per_frame: 1,
            max_texture_size: 512,
            vram_budget_mb: 2048,
            perceptual_scoring: false,
            oklab_scoring: false,
            luma_weight: 1.0,
            palette_adaptation: crate::io::palette_adaptation::Options::default(),
            scale_min: 0.02,
            scale_max: 8.0,
            shape_resolution: 128,
            mutations_per_shape: 10,
            displacement_weight: 0.01,
            scene_change_tolerance: 0.005,
            interpolation_steps: 2,
            target_fps: 12,
            evolve_opacity: true,
            evolve_rotation: true,
            export_scene: false,
            use_original_colors: false,
            grid_search: false,
            importance_map: false,
            neural_proposals: true,
            evolve_non_uniform_scale: false,
            max_aspect: 4.0,
            evolve_hue: false,
            evolve_saturation: false,
            evolve_brightness: false,
            video_recolor: false,
            fewer_replacements: false,
            swap_weak: true,
            swap_margin: 1.5,
            swap_min_gain: 0.05,
            swap_share: 0.05,
            swap_idle_keyframes: 2,
            move_only: false,
            move_cost: 0.01,
            max_dyed_share: 0.4,
            llama_carpet_colors: true,
            shulker_colors: true,
            efficient_figure_usage: false,
            preserve_audio: true,
            save_progress_gif: false,
            gif_fps: 20,
            gif_frames: 120,
            gif_max_width: 480,
            num_generations: 4,
            min_improvement: -0.5,
            use_min_improvement: true,
            max_rejections: 50,
            survival_rate: 0.10,
            children_per_parent: 9,
            diversity_mode: false,
            diversity_penalty_increment: 0.1,
            diversity_decay_enabled: true,
            diversity_decay_amount: 0.01,
            video_mode: VideoMode::Adaptive,
            static_chunk_mode: StaticChunkMode::SceneCuts,
            static_chunk_frames: 180,
            static_scene_cut_threshold: 0.45,
            static_switch_penalty: 2.0,
            static_opacity_levels: 5,
            static_color_refine: true,
            static_backfit: false,
            uniform_brushes: Vec::new(),
        }
    }
}

impl Settings {
    /// Brings a stretched candidate within what its brush allows, keeping its area:
    /// square for a brush that may only scale uniformly, else at most `max_aspect`.
    pub fn keep_proportions(&self, c: &mut crate::types::CandidateParams) {
        if c.scale == c.scale_y {
            return;
        }
        let limit = if self.uniform_brushes.get(c.shape_index as usize) == Some(&true) {
            1.0
        } else {
            self.max_aspect.max(1.0)
        };
        let aspect = c.scale_y / c.scale;
        if aspect > limit || aspect < 1.0 / limit {
            let side = (c.scale * c.scale_y).sqrt();
            let half = aspect.clamp(1.0 / limit, limit).sqrt();
            c.scale = side / half;
            c.scale_y = side * half;
        }
    }

    /// Load settings from the given TOML file path, or create a default file if missing.
    ///
    /// - If the file does not exist, creates it with documented defaults and returns `Settings::default()`.
    /// - If the file exists but contains malformed TOML, returns `AppError::SettingsParse`.
    /// - If the file parses successfully, returns the deserialized `Settings`.
    pub fn load_or_create(path: &Path) -> Result<Self, AppError> {
        if !path.exists() {
            // Create parent directories if needed
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| AppError::SettingsParse {
                    location: path.display().to_string(),
                    message: format!("failed to create directory: {}", e),
                })?;
            }
            fs::write(path, DEFAULT_SETTINGS_TOML).map_err(|e| AppError::SettingsParse {
                location: path.display().to_string(),
                message: format!("failed to write default settings: {}", e),
            })?;
            log::info!("Created default settings file at {}", path.display());
            return Ok(Self::default());
        }

        let content = fs::read_to_string(path).map_err(|e| AppError::SettingsParse {
            location: path.display().to_string(),
            message: format!("failed to read file: {}", e),
        })?;

        let settings: Settings = toml::from_str(&content).map_err(|e| {
            let location = if let Some(span) = e.span() {
                // Convert byte offset to line:column
                let line = content[..span.start].lines().count();
                let col = content[..span.start]
                    .lines()
                    .last()
                    .map(|l| l.len() + 1)
                    .unwrap_or(1);
                format!("{}:{}:{}", path.display(), line, col)
            } else {
                path.display().to_string()
            };
            AppError::SettingsParse {
                location,
                message: e.message().to_string(),
            }
        })?;

        Ok(settings)
    }

    /// Serialize these settings to a TOML file, overwriting any existing file.
    ///
    /// Unlike the documented `DEFAULT_SETTINGS_TOML`, this writes a plain
    /// serialized form (all fields present, no comments). Used by the Settings
    /// UI so that changing values in the form persists to `settings.toml`.
    pub fn save(&self, path: &Path) -> Result<(), AppError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| AppError::SaveFailed {
                reason: format!("failed to create settings directory: {}", e),
            })?;
        }
        let toml = toml::to_string_pretty(self).map_err(|e| AppError::SaveFailed {
            reason: format!("failed to serialize settings: {}", e),
        })?;
        fs::write(path, toml).map_err(|e| AppError::SaveFailed {
            reason: format!("failed to write settings file: {}", e),
        })?;
        Ok(())
    }

    /// Luma weight the scoring uses; zero means plain RGB.
    pub fn scoring_luma_weight(&self) -> f32 {
        if self.perceptual_scoring || self.oklab_scoring {
            self.luma_weight
        } else {
            0.0
        }
    }

    /// Validate mathematical domains. Slider ranges are recommendations; physical
    /// GPU and working-memory checks happen separately before allocation.
    pub fn validate(&self) -> Result<(), AppError> {
        if let Some(name) = &self.shape_set {
            if name.is_empty() || name.starts_with('.') || name.contains(['/', '\\', ':']) {
                return Err(crate::gpu::safety::resource_error(
                    "Invalid shape set name / Неверное имя набора фигур",
                ));
            }
        }
        self.validate_u32("batch_size", self.batch_size, 1, u32::MAX)?;
        self.validate_u32("max_shapes", self.max_shapes, 1, u32::MAX)?;
        self.validate_u32("mutations_per_frame", self.mutations_per_frame, 1, u32::MAX)?;
        self.validate_u32("max_texture_size", self.max_texture_size, 1, u32::MAX)?;
        self.validate_u32("vram_budget_mb", self.vram_budget_mb, 1, u32::MAX)?;
        self.validate_u32("shape_resolution", self.shape_resolution, 1, u32::MAX)?;
        self.validate_u32("mutations_per_shape", self.mutations_per_shape, 1, u32::MAX)?;
        self.validate_u32("target_fps", self.target_fps, 1, u32::MAX)?;
        self.validate_u32("gif_fps", self.gif_fps, 1, u32::MAX)?;
        self.validate_u32("gif_frames", self.gif_frames, 1, u32::MAX)?;
        self.validate_u32("gif_max_width", self.gif_max_width, 1, u32::MAX)?;
        self.validate_u32("num_generations", self.num_generations, 1, u32::MAX)?;
        self.validate_u32("max_rejections", self.max_rejections, 1, u32::MAX)?;
        self.validate_u32("children_per_parent", self.children_per_parent, 1, u32::MAX)?;
        self.validate_f32("scale_min", self.scale_min, f32::MIN_POSITIVE, f32::MAX)?;
        self.validate_f32("scale_max", self.scale_max, f32::MIN_POSITIVE, f32::MAX)?;
        self.validate_f32("survival_rate", self.survival_rate, f32::MIN_POSITIVE, 1.0)?;
        self.validate_f32("luma_weight", self.luma_weight, f32::MIN_POSITIVE, f32::MAX)?;
        if self.perceptual_scoring && self.oklab_scoring {
            return Err(AppError::SettingsValidation {
                name: "oklab_scoring".to_string(),
                value: "true".to_string(),
                range: "false while perceptual_scoring = true".to_string(),
            });
        }
        self.validate_f32("max_dyed_share", self.max_dyed_share, 0.0, 1.0)?;
        self.validate_f32("move_cost", self.move_cost, 0.0, f32::MAX)?;
        self.validate_f32("swap_margin", self.swap_margin, 1.0, f32::MAX)?;
        self.validate_f32("swap_min_gain", self.swap_min_gain, 0.0, 100.0)?;
        self.validate_f32("swap_share", self.swap_share, 0.0, 1.0)?;
        self.validate_f32(
            "displacement_weight",
            self.displacement_weight,
            0.0,
            f32::MAX,
        )?;
        self.validate_f32(
            "scene_change_tolerance",
            self.scene_change_tolerance,
            -f32::MAX,
            f32::MAX,
        )?;
        self.validate_f32("min_improvement", self.min_improvement, -f32::MAX, f32::MAX)?;
        self.validate_f32(
            "diversity_penalty_increment",
            self.diversity_penalty_increment,
            0.0,
            f32::MAX,
        )?;
        self.validate_f32(
            "diversity_decay_amount",
            self.diversity_decay_amount,
            0.0,
            f32::MAX,
        )?;
        self.validate_u32("static_chunk_frames", self.static_chunk_frames, 1, u32::MAX)?;
        self.validate_f32(
            "static_scene_cut_threshold",
            self.static_scene_cut_threshold,
            0.01,
            1.0,
        )?;
        self.validate_f32(
            "static_switch_penalty",
            self.static_switch_penalty,
            0.0,
            f32::MAX,
        )?;
        self.validate_u32("static_opacity_levels", self.static_opacity_levels, 2, 101)?;
        if self.scale_min > self.scale_max
            || !(self.scale_max * self.shape_resolution as f32 * 2.0).is_finite()
        {
            return Err(AppError::GpuInit(
                "Scale range must be ordered and finite / Некорректный диапазон масштаба".into(),
            ));
        }
        Ok(())
    }

    fn validate_u32(&self, name: &str, value: u32, min: u32, max: u32) -> Result<(), AppError> {
        if value < min || value > max {
            return Err(AppError::SettingsValidation {
                name: name.to_string(),
                value: value.to_string(),
                range: format!("{min}-{max}"),
            });
        }
        Ok(())
    }

    fn validate_f32(&self, name: &str, value: f32, min: f32, max: f32) -> Result<(), AppError> {
        if value < min || value > max || value.is_nan() {
            return Err(AppError::SettingsValidation {
                name: name.to_string(),
                value: value.to_string(),
                range: format!("{min}-{max}"),
            });
        }
        Ok(())
    }
}

/// Sanitize a user-supplied preset name into a safe file stem.
/// Keeps alphanumerics, spaces, dashes and underscores; trims the result.
pub fn sanitize_preset_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect();
    cleaned.trim().to_string()
}

/// List the names (file stems) of all settings presets stored as `*.toml`
/// files in `dir`, sorted case-insensitively. Returns an empty list if the
/// directory does not exist.
pub fn list_presets(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = match fs::read_dir(dir) {
        Ok(entries) => entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("toml"))
                        .unwrap_or(false)
            })
            .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(String::from))
            .collect(),
        Err(_) => Vec::new(),
    };
    names.sort_by_key(|n| n.to_lowercase());
    names
}

/// Load a named preset from `dir`.
pub fn load_preset(dir: &Path, name: &str) -> Result<Settings, AppError> {
    let path = dir.join(format!("{}.toml", name));
    Settings::load_or_create(&path).and_then(|s| {
        // load_or_create would silently create a default file for a missing
        // preset; guard against that by validating existence first.
        if path.exists() {
            Ok(s)
        } else {
            Err(AppError::SettingsParse {
                location: path.display().to_string(),
                message: "preset not found".to_string(),
            })
        }
    })
}

/// Save `settings` as a named preset inside `dir` (created if missing).
pub fn save_preset(dir: &Path, name: &str, settings: &Settings) -> Result<(), AppError> {
    let name = sanitize_preset_name(name);
    if name.is_empty() {
        return Err(AppError::SaveFailed {
            reason: "preset name is empty".to_string(),
        });
    }
    fs::create_dir_all(dir).map_err(|e| AppError::SaveFailed {
        reason: format!("failed to create presets directory: {}", e),
    })?;
    settings.save(&dir.join(format!("{}.toml", name)))
}

/// Delete a named preset from `dir`.
pub fn delete_preset(dir: &Path, name: &str) -> Result<(), AppError> {
    let path = dir.join(format!("{}.toml", name));
    fs::remove_file(&path).map_err(|e| AppError::SaveFailed {
        reason: format!("failed to delete preset '{}': {}", name, e),
    })
}

/// Identifier of a preset bundled directly in the app.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinPresetId {
    MobsFast,
    MobsQuality,
    TintedFast,
    TintedQuality,
}

impl BuiltinPresetId {
    /// Stable identifier used when persisting the selected preset to `ui_state.toml`.
    pub fn key(self) -> &'static str {
        match self {
            Self::MobsFast => "mobs_fast",
            Self::MobsQuality => "mobs_quality",
            Self::TintedFast => "tinted_fast",
            Self::TintedQuality => "tinted_quality",
        }
    }

    /// Parse a persisted built-in preset key.
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "mobs_fast" => Some(Self::MobsFast),
            "mobs_quality" => Some(Self::MobsQuality),
            "tinted_fast" => Some(Self::TintedFast),
            "tinted_quality" => Some(Self::TintedQuality),
            _ => None,
        }
    }
}

/// A built-in preset available even when `presets/` is empty.
#[derive(Debug, Clone, Copy)]
pub struct BuiltinPreset {
    pub id: BuiltinPresetId,
    pub en: &'static str,
    pub ru: &'static str,
}

const BUILTIN_PRESETS: [BuiltinPreset; 4] = [
    BuiltinPreset {
        id: BuiltinPresetId::MobsFast,
        en: "Mobs - fast",
        ru: "Мобы - быстро",
    },
    BuiltinPreset {
        id: BuiltinPresetId::MobsQuality,
        en: "Mobs - accurate",
        ru: "Мобы - точные",
    },
    BuiltinPreset {
        id: BuiltinPresetId::TintedFast,
        en: "Tinted - fast",
        ru: "Тонированные - быстро",
    },
    BuiltinPreset {
        id: BuiltinPresetId::TintedQuality,
        en: "Tinted - accurate",
        ru: "Тонированные - точные",
    },
];

/// Return all built-in presets shipped with the app.
pub fn builtin_presets() -> &'static [BuiltinPreset] {
    &BUILTIN_PRESETS
}

/// Look up a built-in preset by its ID.
pub fn find_builtin_preset(id: BuiltinPresetId) -> &'static BuiltinPreset {
    BUILTIN_PRESETS
        .iter()
        .find(|p| p.id == id)
        .expect("all BuiltinPresetId variants are listed in BUILTIN_PRESETS")
}

impl BuiltinPreset {
    /// Build this preset's `Settings`.
    pub fn settings(&self) -> Settings {
        let base = Settings {
            max_shapes: 280,
            max_texture_size: 462,
            perceptual_scoring: true,
            oklab_scoring: false,
            luma_weight: 1.0,
            scale_min: 0.1,
            scale_max: 8.5,
            shape_resolution: 128,
            mutations_per_shape: 50,
            displacement_weight: 0.01,
            scene_change_tolerance: 0.005,
            interpolation_steps: 2,
            target_fps: 12,
            evolve_opacity: false,
            evolve_rotation: true,
            video_recolor: false,
            efficient_figure_usage: true,
            min_improvement: -0.5,
            use_min_improvement: true,
            max_rejections: 20,
            survival_rate: 0.02,
            children_per_parent: 49,
            ..Settings::default()
        };

        match self.id {
            BuiltinPresetId::MobsFast => Settings {
                use_original_colors: true,
                export_scene: true,
                neural_proposals: true,
                interpolation_steps: 0,
                batch_size: 5000,
                num_generations: 15,
                ..base
            },
            BuiltinPresetId::MobsQuality => Settings {
                use_original_colors: true,
                export_scene: true,
                // High-budget strong-selection evolution for maximum accuracy.
                neural_proposals: false,
                interpolation_steps: 0,
                batch_size: 15000,
                num_generations: 20,
                ..base
            },
            BuiltinPresetId::TintedFast => Settings {
                use_original_colors: false,
                export_scene: false,
                neural_proposals: false,
                interpolation_steps: 1,
                batch_size: 5000,
                num_generations: 15,
                ..base
            },
            BuiltinPresetId::TintedQuality => Settings {
                use_original_colors: false,
                export_scene: false,
                neural_proposals: false,
                interpolation_steps: 1,
                batch_size: 15000,
                num_generations: 15,
                ..base
            },
        }
    }

    /// Build this preset's `Settings` while keeping the user's selected GPU
    /// adapter, active shape set, and video mode intact.
    pub fn apply_preserving(&self, current: &Settings) -> Settings {
        let mut s = self.settings();
        s.gpu_adapter = current.gpu_adapter.clone();
        s.shape_set = current.shape_set.clone();
        s.video_mode = current.video_mode;
        s.static_chunk_mode = current.static_chunk_mode;
        s.static_chunk_frames = current.static_chunk_frames;
        s.static_scene_cut_threshold = current.static_scene_cut_threshold;
        s.static_switch_penalty = current.static_switch_penalty;
        s.static_opacity_levels = current.static_opacity_levels;
        s.static_color_refine = current.static_color_refine;
        s.static_backfit = current.static_backfit;
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn uniform_brushes_are_squared_keeping_their_area() {
        let settings = Settings { uniform_brushes: vec![false, true], ..Settings::default() };
        let mut stretched: crate::types::CandidateParams = bytemuck::Zeroable::zeroed();
        stretched.scale = 0.2;
        stretched.scale_y = 0.8;
        let mut free = stretched;
        settings.keep_proportions(&mut free);
        assert_eq!((free.scale, free.scale_y), (0.2, 0.8));
        let mut round = crate::types::CandidateParams { shape_index: 1, ..stretched };
        settings.keep_proportions(&mut round);
        assert!((round.scale - 0.4).abs() < 1e-6 && round.scale == round.scale_y);
        let narrow = Settings { max_aspect: 2.0, ..settings.clone() };
        let mut capped = stretched;
        narrow.keep_proportions(&mut capped);
        assert!((capped.scale_y / capped.scale - 2.0).abs() < 1e-5);
        assert!((capped.scale * capped.scale_y - 0.16).abs() < 1e-6);
        // A settings file never carries the brushes.
        assert!(!toml::to_string(&settings).unwrap().contains("uniform_brushes"));
    }

    #[test]
    fn test_default_values() {
        let settings = Settings::default();
        assert_eq!(settings.batch_size, 1000);
        assert_eq!(settings.max_shapes, 4000);
        assert_eq!(settings.mutations_per_frame, 1);
        assert_eq!(settings.max_texture_size, 512);
        assert_eq!(settings.vram_budget_mb, 2048);
        assert!((settings.scale_min - 0.02).abs() < f32::EPSILON);
        assert!((settings.scale_max - 8.0).abs() < f32::EPSILON);
        assert_eq!(settings.shape_resolution, 128);
        assert_eq!(settings.mutations_per_shape, 10);
        assert!((settings.displacement_weight - 0.01).abs() < f32::EPSILON);
        assert_eq!(settings.interpolation_steps, 2);
    }

    #[test]
    fn oklab_excludes_perceptual_scoring() {
        let both = Settings { perceptual_scoring: true, oklab_scoring: true, ..Settings::default() };
        assert!(both.validate().is_err());
        let oklab = Settings { oklab_scoring: true, luma_weight: 3.0, ..Settings::default() };
        assert!(oklab.validate().is_ok());
        assert_eq!(oklab.scoring_luma_weight(), 3.0);
        assert_eq!(Settings { luma_weight: 3.0, ..Settings::default() }.scoring_luma_weight(), 0.0);
    }

    #[test]
    fn test_validate_defaults_pass() {
        let settings = Settings::default();
        assert!(settings.validate().is_ok());
    }

    #[test]
    fn manual_values_above_slider_ranges_are_allowed() {
        let settings = Settings {
            batch_size: 5000,
            num_generations: 5_000_000,
            scale_min: 0.001,
            max_shapes: 2_000_000,
            ..Settings::default()
        };
        assert!(settings.validate().is_ok());
    }
    #[test]
    fn invalid_domains_are_rejected() {
        assert!(Settings {
            batch_size: 0,
            ..Settings::default()
        }
        .validate()
        .is_err());
        assert!(Settings {
            survival_rate: 1.1,
            ..Settings::default()
        }
        .validate()
        .is_err());
        assert!(Settings {
            scale_min: 10.0,
            scale_max: 1.0,
            ..Settings::default()
        }
        .validate()
        .is_err());
        assert!(Settings {
            scale_max: f32::INFINITY,
            ..Settings::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn test_load_or_create_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        let settings = Settings::load_or_create(&path).unwrap();
        assert_eq!(settings, Settings::default());
        assert!(path.exists());
    }

    #[test]
    fn test_load_or_create_malformed_toml() {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "batch_size = \"not a number\"").unwrap();
        let result = Settings::load_or_create(file.path());
        assert!(result.is_err());
        match result.unwrap_err() {
            AppError::SettingsParse { location, message } => {
                assert!(!location.is_empty());
                assert!(!message.is_empty());
            }
            _ => panic!("Expected SettingsParse error"),
        }
    }

    #[test]
    fn test_load_or_create_partial_toml_uses_defaults() {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "batch_size = 2048").unwrap();
        let settings = Settings::load_or_create(file.path()).unwrap();
        assert_eq!(settings.batch_size, 2048);
        // All other fields should be defaults
        assert_eq!(settings.max_shapes, 4000);
        assert_eq!(settings.mutations_per_frame, 1);
    }

    #[test]
    fn test_validate_nan_rejected() {
        let mut settings = Settings::default();
        settings.scale_min = f32::NAN;
        assert!(settings.validate().is_err());
    }

    #[test]
    fn test_validate_boundary_values_pass() {
        let mut settings = Settings::default();
        // Test minimum boundary values
        settings.batch_size = 1;
        settings.max_shapes = 1;
        settings.mutations_per_frame = 1;
        settings.max_texture_size = 16;
        settings.vram_budget_mb = 128;
        settings.scale_min = 0.01;
        settings.scale_max = 0.1;
        settings.shape_resolution = 16;
        settings.mutations_per_shape = 1;
        settings.displacement_weight = 0.0;
        assert!(settings.validate().is_ok());

        // Test maximum boundary values
        settings.batch_size = 4096;
        settings.max_shapes = 100_000;
        settings.mutations_per_frame = 100;
        settings.max_texture_size = 2048;
        settings.vram_budget_mb = 4096;
        settings.scale_min = 1.0;
        settings.scale_max = 2.0;
        settings.shape_resolution = 1024;
        settings.mutations_per_shape = 50;
        settings.displacement_weight = 10.0;
        assert!(settings.validate().is_ok());
    }

    #[test]
    fn builtin_presets_validate_and_preserve_device_and_set() {
        let current = Settings {
            gpu_adapter: Some("Test GPU".to_string()),
            shape_set: Some("mobs_top_demo".to_string()),
            ..Settings::default()
        };
        let presets = builtin_presets();
        assert_eq!(presets.len(), 4);
        for p in presets {
            let applied = p.apply_preserving(&current);
            assert!(applied.validate().is_ok(), "preset {} failed validate()", p.en);
            assert_eq!(applied.gpu_adapter.as_deref(), Some("Test GPU"));
            assert_eq!(applied.shape_set.as_deref(), Some("mobs_top_demo"));
        }
        let mobs_fast = find_builtin_preset(BuiltinPresetId::MobsFast).settings();
        let mobs_acc = find_builtin_preset(BuiltinPresetId::MobsQuality).settings();
        let tinted_fast = find_builtin_preset(BuiltinPresetId::TintedFast).settings();
        let tinted_acc = find_builtin_preset(BuiltinPresetId::TintedQuality).settings();
        assert!(mobs_fast.use_original_colors && mobs_fast.neural_proposals);
        assert!(mobs_acc.use_original_colors && !mobs_acc.neural_proposals);
        assert_eq!(mobs_fast.interpolation_steps, 0);
        assert_eq!(mobs_acc.interpolation_steps, 0);
        assert_eq!((mobs_fast.batch_size, mobs_fast.num_generations), (5000, 15));
        assert_eq!((mobs_acc.batch_size, mobs_acc.num_generations), (15000, 20));
        assert!(!tinted_fast.use_original_colors && !tinted_acc.use_original_colors);
        assert_eq!(tinted_fast.interpolation_steps, 1);
        assert_eq!(tinted_acc.interpolation_steps, 1);
        assert_eq!((tinted_fast.batch_size, tinted_fast.num_generations), (5000, 15));
        assert_eq!((tinted_acc.batch_size, tinted_acc.num_generations), (15000, 15));
    }
}
