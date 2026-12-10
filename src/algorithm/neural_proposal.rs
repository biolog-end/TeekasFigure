//! MobPainter: Dual-Encoder Dense Multi-Scale Neural Stroke Proposal engine.
//!
//! Runs `brush_encoder.onnx` once per brush set (encoding arbitrary RGBA brushes
//! into L2-normalized embeddings `Z ∈ R^(N×128)`) and `mob_painter_peaks.onnx`
//! per step on GPU via DirectML: the dense network, 3×3 spatial NMS, Top-K peaks
//! and `q · Z^T` cosine matching, so only the peaks come back. The CPU then
//! decodes their geometry, picks brushes with runtime masking and applies exact
//! `BrushVariants::recolor`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use image::{imageops, RgbaImage};
use ort::{session::Session, value::{Tensor, TensorRef}};
use rayon::prelude::*;

use crate::settings::Settings;
use crate::types::{CandidateParams, ShapeLayer};

use super::importance::ort_session;
use super::CandidateGenerator;

pub const PEAKS_MODEL: &str = "mob_painter_peaks.onnx";
pub const BRUSH_ENCODER_MODEL: &str = "brush_encoder.onnx";
pub const PEAKS_MODEL_OKLAB: &str = "mob_painter_peaks_oklab.onnx";
pub const BRUSH_ENCODER_MODEL_OKLAB: &str = "brush_encoder_oklab.onnx";
/// One model for both scoring metrics: an 11th input plane tells it which one.
pub const PEAKS_MODEL_V3: &str = "mob_painter_peaks_v3.onnx";
pub const BRUSH_ENCODER_MODEL_V3: &str = "brush_encoder_v3.onnx";
/// Mobs in original colors: one learned embedding per mob group, no brush
/// encoder; the zone recolor picks the look.
pub const PEAKS_MODEL_V4: &str = "mob_painter_peaks_v4.onnx";
pub const GROUPS_V4: &str = "mob_painter_groups_v4.json";
/// Any brush set in both color modes: a 12th input plane flags tinted brushes
/// and a 6th geometry value, `log(scale_y / scale_x)`, stretches strokes.
pub const PEAKS_MODEL_ALL: &str = "painter_peaks_allpainter_v1.onnx";
pub const BRUSH_ENCODER_MODEL_ALL: &str = "brush_encoder_allpainter_v1.onnx";

const BRUSH_ENCODER_SIZE: u32 = 64;
const STRIDE: usize = 4;
const NUM_ANCHORS: usize = 3;
const EMBED_DIM: usize = 128;
const ANCHOR_SCALES: [f32; NUM_ANCHORS] = [0.20, 0.75, 2.80];
/// Maximum network side length (px, multiple of 32) to keep DirectML latency ~15-25 ms.
const MAX_NET_SIDE: u32 = 448;

/// Tuning parameters for MobPainter neural proposal seeding + strong-selection evolutionary polish.
#[derive(Clone, Copy, Debug)]
pub struct NeuralProposalConfig {
    /// Number of top non-overlapping spatial NMS peaks decoded per step (the
    /// network returns at most 256).
    pub top_k_peaks: usize,
    /// Number of top-matching allowed brushes spawned per spatial peak.
    pub brushes_per_peak: usize,
    /// Number of evolutionary refinement generations run on GPU after neural seeding.
    pub refine_generations: u32,
    /// Minimum random exploration candidates mixed into generation 0 alongside neural seeds.
    pub random_tail: u32,
    /// Number of elite survivors kept per island and refinement generation (strong selection).
    pub refine_survivors: usize,
    /// Number of mutated children spawned per elite survivor during neural refinement.
    pub refine_children_per_parent: u32,
    /// Initial mutation reach multiplier for neural refinement (anneals across generations).
    pub refine_step_scale: f32,
    /// `settings.oklab_scoring`: picks `*_oklab.onnx` models when present, and the
    /// metric the `*_v3.onnx` model is told about.
    pub prefer_oklab: bool,
    /// Most non-overlapping strokes one network call may place.
    pub max_strokes: usize,
    /// An island keeps evolving past the race only if it scores at least this share of the leader.
    pub island_share: f32,
    /// The brushes are tinted (`!use_original_colors`).
    pub tinted: bool,
    pub model: ModelChoice,
}

/// Which network to load; `Auto` takes v4, else v3 for a mob set in original
/// colors, AllPainter for any other set, else v3, else the older pairs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelChoice {
    #[default]
    Auto,
    V3,
    V4,
    AllPainter,
}

impl std::str::FromStr for ModelChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "v3" => Ok(Self::V3),
            "v4" => Ok(Self::V4),
            "allpainter" => Ok(Self::AllPainter),
            other => Err(format!("unknown MobPainter model {other:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Legacy,
    V3,
    V4,
    AllPainter,
}

impl Default for NeuralProposalConfig {
    fn default() -> Self {
        Self {
            top_k_peaks: 192,
            brushes_per_peak: 4,
            refine_generations: 20,
            random_tail: 2000,
            refine_survivors: 16,
            refine_children_per_parent: 24,
            refine_step_scale: 0.65,
            prefer_oklab: false,
            max_strokes: 16,
            island_share: 0.25,
            tinted: false,
            model: ModelChoice::Auto,
        }
    }
}

/// Geometry mapping between actual canvas pixels and the stride-32 network input tensor.
#[derive(Clone, Copy, Debug)]
struct NetGeometry {
    canvas_w: u32,
    canvas_h: u32,
    /// Active (non-padded) region inside the network tensor.
    valid_w: u32,
    valid_h: u32,
    /// Network tensor dimensions (multiples of 32).
    net_w: usize,
    net_h: usize,
    /// True when the canvas was downscaled to fit `MAX_NET_SIDE`.
    downscaled: bool,
}

impl NetGeometry {
    fn for_canvas(canvas_size: (u32, u32)) -> Self {
        let (cw, ch) = canvas_size;
        if cw.max(ch) <= MAX_NET_SIDE {
            let net_w = (cw.div_ceil(32).max(2) * 32) as usize;
            let net_h = (ch.div_ceil(32).max(2) * 32) as usize;
            Self {
                canvas_w: cw,
                canvas_h: ch,
                valid_w: cw,
                valid_h: ch,
                net_w,
                net_h,
                downscaled: false,
            }
        } else {
            let ratio = MAX_NET_SIDE as f32 / cw.max(ch) as f32;
            let net_w = (((cw as f32 * ratio) / 32.0).round() as u32).clamp(2, MAX_NET_SIDE / 32) * 32;
            let net_h = (((ch as f32 * ratio) / 32.0).round() as u32).clamp(2, MAX_NET_SIDE / 32) * 32;
            Self {
                canvas_w: cw,
                canvas_h: ch,
                valid_w: net_w,
                valid_h: net_h,
                net_w: net_w as usize,
                net_h: net_h as usize,
                downscaled: true,
            }
        }
    }

    #[inline]
    fn coord_scale(&self) -> (f32, f32) {
        if self.downscaled {
            (
                self.canvas_w as f32 / self.net_w as f32,
                self.canvas_h as f32 / self.net_h as f32,
            )
        } else {
            (1.0, 1.0)
        }
    }
}

/// Loaded MobPainter DirectML sessions + cached brush embeddings `Z ∈ R^(N×128)`.
pub struct NeuralProposalModel {
    net: Session,
    /// One row per brush, or per mob group for v4.
    brush_embeddings: Vec<f32>,
    num_brushes: usize,
    /// v4: the brushes of each embedding row's group.
    group_members: Option<Vec<Vec<u32>>>,
    family: Family,
    geom: NetGeometry,
    /// Reusable planar `[1, channels, H, W]` input buffer to avoid per-step heap churn.
    input_buf: Vec<f32>,
    /// Input planes: 10; 11 with the metric flag plane (v3, v4); 12 with the tinted flag (AllPainter).
    channels: usize,
    /// Reusable `[1, 1, H/4, W/4]` peak weights.
    cell_weight: Vec<f32>,
    /// Present when the canvas is larger than the network input.
    downscaler: Option<Downscaler>,
    /// Reusable downscaled target RGBA buffer when `geom.downscaled == true`.
    cached_target_rgba: Vec<u8>,
    /// Reusable downscaled canvas RGBA buffer when `geom.downscaled == true`.
    canvas_small: Vec<u8>,
    /// Precomputed target OKLab `[L, a, b]` at network resolution (`valid_w * valid_h`),
    /// refreshed only when the target frame fingerprint changes.
    cached_target_oklab: Vec<[f32; 3]>,
    /// Fast content fingerprint of the target frame stored in `cached_target_rgba` / `cached_target_oklab`,
    /// so video keyframes automatically invalidate the caches.
    cached_target_fingerprint: u64,
    /// True when channel 9 carries the OKLab error: an OKLab model, or the
    /// `*_v3.onnx` model under OKLab scoring.
    uses_oklab_model: bool,
    config: NeuralProposalConfig,
}

impl NeuralProposalModel {
    /// Returns true if the OKLab v2 MobPainter ONNX pair exists in `models_dir`.
    pub fn oklab_models_present(models_dir: &Path) -> bool {
        models_dir.join(PEAKS_MODEL_OKLAB).is_file()
            && models_dir.join(BRUSH_ENCODER_MODEL_OKLAB).is_file()
    }

    /// Returns true if the standard (YCbCr luma) MobPainter ONNX pair exists in `models_dir`.
    pub fn standard_models_present(models_dir: &Path) -> bool {
        models_dir.join(PEAKS_MODEL).is_file() && models_dir.join(BRUSH_ENCODER_MODEL).is_file()
    }

    /// Returns true if the MobPainter v3 ONNX pair, serving both metrics, exists in `models_dir`.
    pub fn v3_models_present(models_dir: &Path) -> bool {
        models_dir.join(PEAKS_MODEL_V3).is_file() && models_dir.join(BRUSH_ENCODER_MODEL_V3).is_file()
    }

    /// Returns true if the v4 mob model exists in `models_dir`.
    pub fn v4_models_present(models_dir: &Path) -> bool {
        models_dir.join(PEAKS_MODEL_V4).is_file() && models_dir.join(GROUPS_V4).is_file()
    }

    /// Returns true if the AllPainter pair exists in `models_dir`.
    pub fn allpainter_present(models_dir: &Path) -> bool {
        models_dir.join(PEAKS_MODEL_ALL).is_file() && models_dir.join(BRUSH_ENCODER_MODEL_ALL).is_file()
    }

    /// Returns true if any MobPainter ONNX pair exists in `models_dir`.
    pub fn models_present(models_dir: &Path) -> bool {
        Self::allpainter_present(models_dir)
            || Self::v4_models_present(models_dir)
            || Self::v3_models_present(models_dir)
            || Self::standard_models_present(models_dir)
            || Self::oklab_models_present(models_dir)
    }

    /// Load a MobPainter network from `models_dir` (see `ModelChoice`), using
    /// ONNX Runtime / DirectML DLLs from `runtime_dir`, and precompute brush
    /// embeddings `Z` for `shapes` (loaded from `sources`) once.
    pub fn load(
        runtime_dir: &Path,
        models_dir: &Path,
        canvas_size: (u32, u32),
        shapes: &[ShapeLayer],
        sources: &[PathBuf],
        shape_resolution: u32,
        config: NeuralProposalConfig,
    ) -> Result<Self, String> {
        if shapes.is_empty() {
            return Err("MobPainter: empty brush set".into());
        }
        let n_brushes = shapes.len();
        let geom = NetGeometry::for_canvas(canvas_size);

        let v4_groups = if config.tinted || !Self::v4_models_present(models_dir) {
            None
        } else {
            v4_groups(&models_dir.join(GROUPS_V4), &sources[..n_brushes])?
        };
        // v3 learned only mobs in original colors: every brush is a mob of an export.
        let mob_set = || {
            !config.tinted
                && crate::io::mob_library::scene_mapping(&sources[..n_brushes])
                    .is_ok_and(|rows| rows.iter().all(|row| !row["entity_type"].is_null()))
        };
        let family = match config.model {
            ModelChoice::Auto if v4_groups.is_some() => Family::V4,
            ModelChoice::Auto if Self::v3_models_present(models_dir) && mob_set() => Family::V3,
            ModelChoice::Auto if Self::allpainter_present(models_dir) => Family::AllPainter,
            ModelChoice::Auto if Self::v3_models_present(models_dir) => Family::V3,
            ModelChoice::Auto => Family::Legacy,
            ModelChoice::V3 => Family::V3,
            ModelChoice::V4 if v4_groups.is_some() => Family::V4,
            ModelChoice::V4 => return Err("MobPainter v4 needs a mob set in original colors".into()),
            ModelChoice::AllPainter => Family::AllPainter,
        };
        let (brush_file, net_file, uses_oklab_model) = match family {
            Family::V4 => (GROUPS_V4, PEAKS_MODEL_V4, config.prefer_oklab),
            // Tinted strokes were labelled in BT.709 only: their color is solved anyway.
            Family::AllPainter => (BRUSH_ENCODER_MODEL_ALL, PEAKS_MODEL_ALL, config.prefer_oklab && !config.tinted),
            Family::V3 => (BRUSH_ENCODER_MODEL_V3, PEAKS_MODEL_V3, config.prefer_oklab),
            Family::Legacy if config.prefer_oklab && Self::oklab_models_present(models_dir) => {
                (BRUSH_ENCODER_MODEL_OKLAB, PEAKS_MODEL_OKLAB, true)
            }
            Family::Legacy if Self::standard_models_present(models_dir) => (BRUSH_ENCODER_MODEL, PEAKS_MODEL, false),
            Family::Legacy if Self::oklab_models_present(models_dir) => {
                (BRUSH_ENCODER_MODEL_OKLAB, PEAKS_MODEL_OKLAB, true)
            }
            Family::Legacy => (BRUSH_ENCODER_MODEL, PEAKS_MODEL, false),
        };

        log::info!(
            "MobPainter: loading {} + {} (oklab_model={}, tinted={})",
            brush_file,
            net_file,
            uses_oklab_model,
            config.tinted
        );

        let (group_members, rows) = match v4_groups.filter(|_| family == Family::V4) {
            Some((members, embeddings)) => (Some(members), Ok(embeddings)),
            None => (None, Err(())),
        };
        let n_rows = group_members.as_ref().map_or(n_brushes, Vec::len);
        // DirectML spends most of a session's creation compiling it, so the
        // brush encoder (run once, then dropped to free VRAM) and the proposal
        // network compile side by side.
        let (brush_embeddings, net) = std::thread::scope(|scope| {
            let encoder = scope.spawn(|| match rows {
                Ok(embeddings) => Ok(embeddings),
                Err(()) => encode_brushes_once(runtime_dir, &models_dir.join(brush_file), shapes, shape_resolution),
            });
            let net = ort_session(
                runtime_dir,
                &models_dir.join(net_file),
                &[
                    ("h", geom.net_h),
                    ("w", geom.net_w),
                    ("h4", geom.net_h / STRIDE),
                    ("w4", geom.net_w / STRIDE),
                    ("n_brushes", n_rows),
                ],
            );
            let embeddings = encoder
                .join()
                .unwrap_or_else(|_| Err("MobPainter: brush encoder thread panicked".into()));
            (embeddings, net)
        });
        let (brush_embeddings, net) = (brush_embeddings?, net?);
        if brush_embeddings.len() != n_rows * EMBED_DIM {
            return Err(format!(
                "MobPainter: expected {} brush embedding floats, got {}",
                n_rows * EMBED_DIM,
                brush_embeddings.len()
            ));
        }

        let channels = match family {
            Family::Legacy => 10,
            Family::V3 | Family::V4 => 11,
            Family::AllPainter => 12,
        };
        let plane = geom.net_h * geom.net_w;
        let mut input_buf = vec![0.0; channels * plane];
        // The flag planes never change; the per-step fill leaves them alone.
        if channels > 10 && uses_oklab_model {
            input_buf[10 * plane..11 * plane].fill(1.0);
        }
        if channels > 11 && config.tinted {
            input_buf[11 * plane..].fill(1.0);
        }
        Ok(Self {
            net,
            brush_embeddings,
            num_brushes: n_brushes,
            group_members,
            family,
            geom,
            input_buf,
            channels,
            cell_weight: Vec::new(),
            downscaler: geom.downscaled.then(|| {
                Downscaler::new((geom.canvas_w, geom.canvas_h), (geom.net_w as u32, geom.net_h as u32))
            }),
            cached_target_rgba: Vec::new(),
            canvas_small: Vec::new(),
            cached_target_oklab: Vec::new(),
            cached_target_fingerprint: 0,
            uses_oklab_model,
            config,
        })
    }

    pub fn config(&self) -> NeuralProposalConfig {
        self.config
    }

    pub fn num_brushes(&self) -> usize {
        self.num_brushes
    }

    pub fn uses_oklab_model(&self) -> bool {
        self.uses_oklab_model
    }

    /// The loaded network, for logs.
    pub fn family_name(&self) -> &'static str {
        match self.family {
            Family::Legacy => "v1/v2",
            Family::V3 => "v3",
            Family::V4 => "v4",
            Family::AllPainter => "AllPainter v1",
        }
    }

    /// Generate neural candidate proposals for the current `(canvas_rgba, generator.target_pixels())`,
    /// applying runtime brush masking and `BrushVariants::recolor`.
    pub fn propose(
        &mut self,
        canvas_rgba: &[u8],
        generator: &CandidateGenerator,
        settings: &Settings,
        shape_penalties: &[f32],
    ) -> Result<Vec<CandidateParams>, String> {
        let target_rgba = generator.target_pixels();
        let luma_weight = settings.scoring_luma_weight();
        // Feed the exact channel-9 error metric the loaded ONNX weights were trained on.
        let use_oklab_input = self.uses_oklab_model;

        let fp = target_fingerprint(target_rgba);
        let valid_pixels = self.geom.valid_w as usize * self.geom.valid_h as usize;

        // Refresh downscaled target RGBA and/or precomputed target OKLab once per target frame.
        if let Some(downscaler) = self.downscaler.as_mut() {
            let need_len = self.geom.net_w * self.geom.net_h * 4;
            if self.cached_target_rgba.len() != need_len || self.cached_target_fingerprint != fp {
                downscaler.run(target_rgba, &mut self.cached_target_rgba);
                if use_oklab_input {
                    precompute_oklab_rgba(&self.cached_target_rgba, valid_pixels, &mut self.cached_target_oklab);
                }
                self.cached_target_fingerprint = fp;
            } else if use_oklab_input && self.cached_target_oklab.len() != valid_pixels {
                precompute_oklab_rgba(&self.cached_target_rgba, valid_pixels, &mut self.cached_target_oklab);
            }
            downscaler.run(canvas_rgba, &mut self.canvas_small);
            fill_proposal_input(
                &mut self.input_buf,
                &self.cached_target_rgba,
                &self.canvas_small,
                if use_oklab_input { Some(&self.cached_target_oklab) } else { None },
                self.geom,
                luma_weight,
            );
        } else {
            if use_oklab_input
                && (self.cached_target_oklab.len() != valid_pixels
                    || self.cached_target_fingerprint != fp)
            {
                precompute_oklab_rgba(target_rgba, valid_pixels, &mut self.cached_target_oklab);
                self.cached_target_fingerprint = fp;
            }
            fill_proposal_input(
                &mut self.input_buf,
                target_rgba,
                canvas_rgba,
                if use_oklab_input { Some(&self.cached_target_oklab) } else { None },
                self.geom,
                luma_weight,
            );
        }

        fill_cell_weights(&mut self.cell_weight, self.geom, generator);

        let input_tensor = TensorRef::from_array_view((
            [1usize, self.channels, self.geom.net_h, self.geom.net_w],
            &*self.input_buf,
        ))
        .map_err(|e| e.to_string())?;
        let weight_tensor = TensorRef::from_array_view((
            [1usize, 1, self.geom.net_h / STRIDE, self.geom.net_w / STRIDE],
            &*self.cell_weight,
        ))
        .map_err(|e| e.to_string())?;
        // One row per brush, or per mob group for v4.
        let brush_tensor = TensorRef::from_array_view((
            [self.brush_embeddings.len() / EMBED_DIM, EMBED_DIM],
            &*self.brush_embeddings,
        ))
        .map_err(|e| e.to_string())?;

        let outputs = self
            .net
            .run(ort::inputs![input_tensor, weight_tensor, brush_tensor])
            .map_err(|e| e.to_string())?;
        let (geom_shape, geom) = outputs[2].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let peaks = Peaks {
            score: outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1,
            index: outputs[1].try_extract_tensor::<i64>().map_err(|e| e.to_string())?.1,
            geom,
            geom_dims: geom_shape[1] as usize,
            logits: outputs[3].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1,
        };

        let mask = generator.allowed_brush_mask(self.num_brushes);
        // v4 picks a group: any allowed look stands for it until the recolor.
        let (row_brush, row_allowed): (Vec<u32>, Vec<bool>) = match &self.group_members {
            None => ((0..self.num_brushes as u32).collect(), mask),
            Some(groups) => groups
                .iter()
                .map(|members| match members.iter().find(|&&b| mask[b as usize]) {
                    Some(&b) => (b, true),
                    None => (members[0], false),
                })
                .unzip(),
        };
        let mut proposals = decode_peaks(
            &peaks,
            &row_brush,
            &row_allowed,
            shape_penalties,
            self.geom,
            generator,
            settings,
            self.config,
        );

        // Apply exact vanilla BrushVariants::recolor (dyed sheep/shulker/llama + 16x16 tropical fish dyes)
        generator.recolor_all(&mut proposals);
        Ok(proposals)
    }
}

/// Resize every `ShapeLayer` to 64×64 straight-alpha RGBA and encode once through `brush_encoder.onnx`.
fn encode_brushes_once(
    runtime_dir: &Path,
    model_path: &Path,
    shapes: &[ShapeLayer],
    shape_resolution: u32,
) -> Result<Vec<f32>, String> {
    let n = shapes.len();
    let mut sess = ort_session(runtime_dir, model_path, &[("n_brushes", n)])?;

    let enc_side = BRUSH_ENCODER_SIZE as usize;
    let plane = enc_side * enc_side;
    let mut batch = vec![0.0f32; n * 4 * plane];

    for (bi, layer) in shapes.iter().enumerate() {
        let rgba64 = if shape_resolution == BRUSH_ENCODER_SIZE {
            layer.pixels.clone()
        } else {
            resize_rgba(
                &layer.pixels,
                shape_resolution,
                shape_resolution,
                BRUSH_ENCODER_SIZE,
                BRUSH_ENCODER_SIZE,
            )
        };
        let base = bi * 4 * plane;
        for i in 0..plane {
            let p = i * 4;
            batch[base + i] = f32::from(rgba64[p]) / 255.0;
            batch[base + plane + i] = f32::from(rgba64[p + 1]) / 255.0;
            batch[base + 2 * plane + i] = f32::from(rgba64[p + 2]) / 255.0;
            batch[base + 3 * plane + i] = f32::from(rgba64[p + 3]) / 255.0;
        }
    }

    let inp = Tensor::from_array(([n, 4, enc_side, enc_side], batch)).map_err(|e| e.to_string())?;
    let outs = sess.run(ort::inputs![inp]).map_err(|e| e.to_string())?;
    let (_, z) = outs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| e.to_string())?;
    Ok(z.to_vec())
}

fn resize_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let img = RgbaImage::from_raw(src_w, src_h, src.to_vec()).expect("rgba buffer size");
    imageops::resize(&img, dst_w, dst_h, imageops::FilterType::Triangle).into_raw()
}

/// First source index and normalized weights of one output sample.
type Taps = (usize, Vec<f32>);

/// Tent-filter taps (the `Triangle` filter widened by the downscale ratio).
fn tent_taps(src: usize, dst: usize) -> Vec<Taps> {
    let scale = src as f32 / dst as f32;
    let radius = scale.max(1.0);
    (0..dst)
        .map(|o| {
            let center = (o as f32 + 0.5) * scale;
            let lo = (center - radius).floor().max(0.0) as usize;
            let hi = ((center + radius).ceil() as usize).min(src).max(lo + 1);
            let mut weights: Vec<f32> = (lo..hi)
                .map(|t| (1.0 - ((t as f32 + 0.5) - center).abs() / radius).max(0.0))
                .collect();
            let sum: f32 = weights.iter().sum();
            if sum > 0.0 {
                weights.iter_mut().for_each(|w| *w /= sum);
            } else {
                weights.iter_mut().for_each(|w| *w = 1.0 / (hi - lo) as f32);
            }
            (lo, weights)
        })
        .collect()
}

/// Separable RGBA8 downscaler for one fixed size pair. `imageops::resize`
/// costs ~13 ms per 462 px frame; this runs rows in parallel in under 1 ms.
struct Downscaler {
    src_w: usize,
    dst_w: usize,
    dst_h: usize,
    taps_x: Vec<Taps>,
    taps_y: Vec<Taps>,
    /// Horizontally filtered source rows, `src_h × dst_w × 4`.
    rows: Vec<f32>,
}

impl Downscaler {
    fn new(src: (u32, u32), dst: (u32, u32)) -> Self {
        let (src_w, src_h) = (src.0 as usize, src.1 as usize);
        let (dst_w, dst_h) = (dst.0 as usize, dst.1 as usize);
        Self {
            src_w,
            dst_w,
            dst_h,
            taps_x: tent_taps(src_w, dst_w),
            taps_y: tent_taps(src_h, dst_h),
            rows: vec![0.0; src_h * dst_w * 4],
        }
    }

    fn run(&mut self, src: &[u8], dst: &mut Vec<u8>) {
        let (src_w, dst_w) = (self.src_w, self.dst_w);
        let taps_x = &self.taps_x;
        self.rows
            .par_chunks_mut(dst_w * 4)
            .zip(src.par_chunks(src_w * 4))
            .for_each(|(out, row)| {
                for (x, (lo, weights)) in taps_x.iter().enumerate() {
                    let mut acc = [0.0f32; 4];
                    for (k, &w) in weights.iter().enumerate() {
                        let p = &row[(lo + k) * 4..(lo + k) * 4 + 4];
                        for c in 0..4 {
                            acc[c] += w * f32::from(p[c]);
                        }
                    }
                    out[x * 4..x * 4 + 4].copy_from_slice(&acc);
                }
            });
        dst.resize(dst_w * self.dst_h * 4, 0);
        let (rows, taps_y) = (&self.rows, &self.taps_y);
        dst.par_chunks_mut(dst_w * 4)
            .zip(taps_y.par_iter())
            .for_each(|(out, (lo, weights))| {
                for (i, v) in out.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (k, &w) in weights.iter().enumerate() {
                        acc += w * rows[(lo + k) * dst_w * 4 + i];
                    }
                    *v = acc.round().clamp(0.0, 255.0) as u8;
                }
            });
    }
}

/// Fill the first 10 planes of the input, matching `compositor.py::build_proposal_input`
/// and `mse_eval.wgsl`.
fn fill_proposal_input(
    out: &mut [f32],
    target_rgba: &[u8],
    canvas_rgba: &[u8],
    target_oklab: Option<&[[f32; 3]]>,
    geom: NetGeometry,
    luma_weight: f32,
) {
    // The padding outside the valid region is never written, so it stays zero.
    let net_w = geom.net_w;
    let plane = net_w * geom.net_h;
    let valid_w = geom.valid_w as usize;
    let valid_h = geom.valid_h as usize;

    let inv_w = if luma_weight > 0.0 || target_oklab.is_some() {
        1.0 / (luma_weight + 2.0)
    } else {
        0.0
    };
    let lut = srgb_to_linear_lut();
    let mut planes: Vec<_> = out.chunks_mut(plane).map(|p| p.chunks_mut(net_w)).collect();
    let mut rows: Vec<[&mut [f32]; 10]> = (0..valid_h)
        .map(|_| std::array::from_fn(|c| planes[c].next().unwrap()))
        .collect();

    rows.par_iter_mut().enumerate().for_each(|(y, out)| {
        let mut prev_canvas_rgb = u32::MAX;
        let mut prev_canvas_lab = [0.0f32; 3];
        let row_pix = y * valid_w;
        let src_row = row_pix * 4;
        for x in 0..valid_w {
            let pix = row_pix + x;
            let si = src_row + x * 4;
            let di = x;

            let tr = f32::from(target_rgba[si]) * (1.0 / 255.0);
            let tg = f32::from(target_rgba[si + 1]) * (1.0 / 255.0);
            let tb = f32::from(target_rgba[si + 2]) * (1.0 / 255.0);

            let cr_u8 = canvas_rgba[si];
            let cg_u8 = canvas_rgba[si + 1];
            let cb_u8 = canvas_rgba[si + 2];
            let cr = f32::from(cr_u8) * (1.0 / 255.0);
            let cg = f32::from(cg_u8) * (1.0 / 255.0);
            let cb = f32::from(cb_u8) * (1.0 / 255.0);

            let dr = tr - cr;
            let dg = tg - cg;
            let db = tb - cb;

            let err = if let Some(t_lab) = target_oklab {
                let key = (u32::from(cr_u8) << 16) | (u32::from(cg_u8) << 8) | u32::from(cb_u8);
                let a = if key == prev_canvas_rgb {
                    prev_canvas_lab
                } else {
                    let lab = oklab_u8(cr_u8, cg_u8, cb_u8, lut);
                    prev_canvas_rgb = key;
                    prev_canvas_lab = lab;
                    lab
                };
                let b = t_lab[pix];
                let dl = a[0] - b[0];
                let da = a[1] - b[1];
                let db_l = a[2] - b[2];
                6.0 * ((luma_weight * inv_w) * (dl * dl) + inv_w * (da * da + db_l * db_l))
            } else if luma_weight <= 0.0 {
                dr * dr + dg * dg + db * db
            } else {
                let yy = 0.2126 * (-dr) + 0.7152 * (-dg) + 0.0722 * (-db);
                let u_cb = ((-db) - yy) / 1.8556;
                let u_cr = ((-dr) - yy) / 1.5748;
                3.0 * ((luma_weight * inv_w) * (yy * yy) + inv_w * (u_cb * u_cb + u_cr * u_cr))
            };

            for (channel, value) in [tr, tg, tb, cr, cg, cb, dr, dg, db, err].into_iter().enumerate() {
                out[channel][di] = value;
            }
        }
    });
}

fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let e = i as f32 / 255.0;
            *slot = if e > 0.04045 {
                ((e + 0.055) / 1.055).powf(2.4)
            } else {
                e / 12.92
            };
        }
        table
    })
}

#[inline]
fn oklab_u8(r_u8: u8, g_u8: u8, b_u8: u8, lut: &[f32; 256]) -> [f32; 3] {
    let r = lut[usize::from(r_u8)];
    let g = lut[usize::from(g_u8)];
    let b = lut[usize::from(b_u8)];
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(0.0).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(0.0).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(0.0).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

fn precompute_oklab_rgba(rgba: &[u8], num_pixels: usize, dst: &mut Vec<[f32; 3]>) {
    let lut = srgb_to_linear_lut();
    dst.clear();
    dst.reserve(num_pixels);
    let mut prev_rgb = u32::MAX;
    let mut prev_lab = [0.0f32; 3];
    for p in 0..num_pixels {
        let si = p * 4;
        let r = rgba[si];
        let g = rgba[si + 1];
        let b = rgba[si + 2];
        let key = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        if key == prev_rgb {
            dst.push(prev_lab);
        } else {
            let lab = oklab_u8(r, g, b, lut);
            prev_rgb = key;
            prev_lab = lab;
            dst.push(lab);
        }
    }
}

/// Peaks returned by `mob_painter_peaks.onnx`, strongest first.
struct Peaks<'a> {
    /// Gain weighted by `cell_weight`; `-inf` past the last peak.
    score: &'a [f32],
    /// Flat `(anchor, row, col)` cell of each peak.
    index: &'a [i64],
    /// `[K, geom_dims]` raw `(dx, dy, d_log_scale, cos_r, sin_r[, log_aspect])`.
    geom: &'a [f32],
    geom_dims: usize,
    /// `[K, N]` unscaled `q · Z^T`, one column per embedding row.
    logits: &'a [f32],
}

/// v4 embedding rows for a brush set: the brushes of each mob group present,
/// and that group's embedding. None when a brush's group is not in the table.
fn v4_groups(path: &Path, sources: &[PathBuf]) -> Result<Option<(Vec<Vec<u32>>, Vec<f32>)>, String> {
    #[derive(serde::Deserialize)]
    struct Table {
        groups: Vec<String>,
        embeddings: Vec<Vec<f32>>,
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let table: Table = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut members: Vec<Vec<u32>> = Vec::new();
    let mut rows: Vec<usize> = Vec::new();
    for (brush, source) in sources.iter().enumerate() {
        let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        let key = super::brush_variants::group_key(stem);
        let Some(row) = table.groups.iter().position(|g| g == key) else {
            return Ok(None);
        };
        match rows.iter().position(|&r| r == row) {
            Some(i) => members[i].push(brush as u32),
            None => {
                rows.push(row);
                members.push(vec![brush as u32]);
            }
        }
    }
    let embeddings = rows.iter().flat_map(|&r| table.embeddings[r].iter().copied()).collect();
    Ok(Some((members, embeddings)))
}

/// Peak weight per network cell: `sqrt` of the importance under the cell
/// centre. Padding cells get `0`, which the network reads as "no cell".
fn fill_cell_weights(weights: &mut Vec<f32>, net_geom: NetGeometry, generator: &CandidateGenerator) {
    let h4 = net_geom.net_h / STRIDE;
    let w4 = net_geom.net_w / STRIDE;
    let valid_h4 = (net_geom.valid_h as usize).div_ceil(STRIDE).min(h4);
    let valid_w4 = (net_geom.valid_w as usize).div_ceil(STRIDE).min(w4);
    let (sx, sy) = net_geom.coord_scale();
    let centre = |cell: usize, scale: f32, side: u32| {
        (((cell as f32 + 0.5) * STRIDE as f32) * scale).clamp(0.0, side.saturating_sub(1) as f32) as u32
    };
    weights.clear();
    weights.resize(h4 * w4, 0.0);
    for r in 0..valid_h4 {
        let py = centre(r, sy, net_geom.canvas_h);
        for c in 0..valid_w4 {
            let px = centre(c, sx, net_geom.canvas_w);
            weights[r * w4 + c] = generator.importance_at(px, py).max(0.1).sqrt();
        }
    }
}

/// Decodes the network's peaks into proposals: geometry, then the best
/// matching allowed brushes of each peak.
#[allow(clippy::too_many_arguments)]
fn decode_peaks(
    peaks: &Peaks,
    row_brush: &[u32],
    row_allowed: &[bool],
    shape_penalties: &[f32],
    net_geom: NetGeometry,
    generator: &CandidateGenerator,
    settings: &Settings,
    cfg: NeuralProposalConfig,
) -> Vec<CandidateParams> {
    let h4 = net_geom.net_h / STRIDE;
    let w4 = net_geom.net_w / STRIDE;
    let hw = h4 * w4;
    let (sx, sy) = net_geom.coord_scale();
    let scale_factor = 0.5 * (sx + sy);
    let anchor_log_scales = ANCHOR_SCALES.map(f32::ln);
    let num_rows = row_brush.len();
    let b_per_peak = cfg.brushes_per_peak.max(1).min(num_rows);

    let count = peaks.score.iter().take(cfg.top_k_peaks).take_while(|s| s.is_finite()).count();
    let mut proposals = Vec::with_capacity(count * b_per_peak);
    let mut brush_scores: Vec<(f32, u32)> = Vec::with_capacity(num_rows);

    for k in 0..count {
        let flat = peaks.index[k] as usize;
        let (a, cell) = (flat / hw, flat % hw);
        let (r, c) = (cell / w4, cell % w4);
        let g = &peaks.geom[k * peaks.geom_dims..(k + 1) * peaks.geom_dims];
        let [dx, dy, d_log_s, cos_r, sin_r]: [f32; 5] = g[..5].try_into().expect("5 geometry values per peak");

        let x = (((c as f32 + 0.5 + dx) * STRIDE as f32) * sx)
            .clamp(0.0, (net_geom.canvas_w.saturating_sub(1)) as f32);
        let y = (((r as f32 + 0.5 + dy) * STRIDE as f32) * sy)
            .clamp(0.0, (net_geom.canvas_h.saturating_sub(1)) as f32);
        let scale = (anchor_log_scales[a] + d_log_s).exp() * scale_factor;
        // The network's scale is the geometric mean of the two axes.
        let half_log_aspect = match g.get(5) {
            Some(&log_aspect) if settings.evolve_non_uniform_scale => 0.5 * log_aspect,
            _ => 0.0,
        };
        let scale_y = (scale * half_log_aspect.exp()).clamp(settings.scale_min, settings.scale_max);
        let scale = (scale * (-half_log_aspect).exp()).clamp(settings.scale_min, settings.scale_max);
        let rotation = if settings.evolve_rotation {
            sin_r.atan2(cos_r).rem_euclid(std::f32::consts::TAU)
        } else {
            0.0
        };

        brush_scores.clear();
        let logits = &peaks.logits[k * num_rows..(k + 1) * num_rows];
        for (row, &dot) in logits.iter().enumerate() {
            if !row_allowed[row] {
                continue;
            }
            let brush = row_brush[row];
            // Gently discourage heavily penalized shapes when diversity_mode is on
            let penalty = if settings.diversity_mode {
                0.05 * shape_penalties.get(brush as usize).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            brush_scores.push((dot - penalty, brush));
        }

        if brush_scores.is_empty() {
            continue;
        }
        let take_b = b_per_peak.min(brush_scores.len());
        if take_b < brush_scores.len() {
            brush_scores.select_nth_unstable_by(take_b - 1, |u, v| v.0.total_cmp(&u.0));
            brush_scores.truncate(take_b);
        }
        brush_scores.sort_by(|u, v| v.0.total_cmp(&u.0));

        let (cr, cg, cb) = generator.sample_color_at(x as u32, y as u32);
        let use_orig = if settings.use_original_colors { 1.0 } else { 0.0 };

        for &(_, shape_index) in &brush_scores {
            let mut proposal = CandidateParams {
                shape_index,
                x,
                y,
                rotation,
                scale,
                r: cr,
                g: cg,
                b: cb,
                alpha: 1.0,
                scale_y,
                use_original_color: use_orig,
                hue_shift: 0.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                cover_layer: 0.0,
                pattern_color: 0,
            };
            settings.keep_proportions(&mut proposal);
            proposals.push(proposal);
        }
    }

    proposals
}

/// Fast FNV-1a 64-bit content fingerprint over an RGBA target buffer so
/// video keyframes automatically invalidate `cached_target_rgba`.
fn target_fingerprint(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ (bytes.len() as u64);
    // Sample every 16th 4-byte pixel (~0.02 ms on 1080p) plus head/tail bytes.
    for chunk in bytes.chunks_exact(64) {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[32], chunk[33], chunk[34], chunk[35],
        ]);
        h = (h ^ word).wrapping_mul(0x100000001b3);
    }
    if let Some(tail) = bytes.get(bytes.len().saturating_sub(8)..) {
        for &b in tail {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn net_geometry_pads_small_and_scales_large_to_multiples_of_32() {
        let small = NetGeometry::for_canvas((256, 448));
        assert!(!small.downscaled);
        assert_eq!((small.net_w, small.net_h), (256, 448));

        let odd = NetGeometry::for_canvas((300, 200));
        assert!(!odd.downscaled);
        assert_eq!((odd.net_w, odd.net_h), (320, 224));
        assert_eq!((odd.valid_w, odd.valid_h), (300, 200));

        let large = NetGeometry::for_canvas((960, 540));
        assert!(large.downscaled);
        assert_eq!(large.net_w % 32, 0);
        assert_eq!(large.net_h % 32, 0);
        assert!(large.net_w <= MAX_NET_SIDE as usize);
        assert!(large.net_h <= MAX_NET_SIDE as usize);
    }

    #[test]
    fn decode_peaks_respects_runtime_mask_and_decodes_exact_peak() {
        let geom = NetGeometry::for_canvas((64, 64));
        let w4 = geom.net_w / STRIDE; // 16
        let hw = (geom.net_h / STRIDE) * w4;

        // One peak at anchor=1 (scale=0.75), row=5, col=7; the second slot is past the last peak.
        let (a, r, c) = (1usize, 5usize, 7usize);
        let score = [5.0, f32::NEG_INFINITY];
        let index = [(a * hw + r * w4 + c) as i64, 0];
        // dx=0.25, dy=-0.5, d_log_scale=0.0, cos=0, sin=1 (+pi/2)
        let peak_geom = [0.25, -0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        // Brush 0 matches best, brush 1 next, brush 2 not at all.
        let logits = [1.0, 0.8, 0.0, 1.0, 0.8, 0.0];
        let peaks = Peaks { score: &score, index: &index, geom: &peak_geom, geom_dims: 5, logits: &logits };

        let settings = Settings {
            use_original_colors: true,
            evolve_rotation: true,
            scale_min: 0.05,
            scale_max: 4.0,
            ..Settings::default()
        };
        let target = vec![128u8; 64 * 64 * 4];
        let gen = CandidateGenerator::new(settings.clone(), target, (64, 64));

        // Mask out brush 0 -> must pick brush 1 first!
        let mask = [false, true, true];
        let props = decode_peaks(
            &peaks,
            &[0, 1, 2],
            &mask,
            &[],
            geom,
            &gen,
            &settings,
            NeuralProposalConfig {
                top_k_peaks: 4,
                brushes_per_peak: 1,
                ..NeuralProposalConfig::default()
            },
        );
        assert_eq!(props.len(), 1);
        assert_eq!(props[0].shape_index, 1);
        assert!((props[0].x - (7.5 + 0.25) * 4.0).abs() < 1e-4);
        assert!((props[0].y - (5.5 - 0.5) * 4.0).abs() < 1e-4);
        assert!((props[0].scale - 0.75).abs() < 1e-4);
        assert!((props[0].rotation - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
    }

    #[test]
    fn decode_peaks_stretches_only_when_allowed_and_maps_rows_to_brushes() {
        let geom = NetGeometry::for_canvas((64, 64));
        let w4 = geom.net_w / STRIDE;
        let hw = (geom.net_h / STRIDE) * w4;
        let score = [5.0];
        let index = [(hw + 5 * w4 + 7) as i64];
        // Anchor 1 (0.75), log_aspect = ln 4: scale_x = 0.375, scale_y = 1.5.
        let peak_geom = [0.0, 0.0, 0.0, 1.0, 0.0, 4.0f32.ln()];
        // Row 1 matches best; it stands for brush 7.
        let logits = [0.2, 0.9];
        let peaks = Peaks { score: &score, index: &index, geom: &peak_geom, geom_dims: 6, logits: &logits };
        let target = vec![128u8; 64 * 64 * 4];
        let cfg = NeuralProposalConfig { top_k_peaks: 1, brushes_per_peak: 1, ..NeuralProposalConfig::default() };

        for (stretch, (scale, scale_y)) in [(true, (0.375, 1.5)), (false, (0.75, 0.75))] {
            let settings = Settings {
                use_original_colors: false,
                evolve_non_uniform_scale: stretch,
                scale_min: 0.05,
                scale_max: 4.0,
                ..Settings::default()
            };
            let gen = CandidateGenerator::new(settings.clone(), target.clone(), (64, 64));
            let props = decode_peaks(&peaks, &[3, 7], &[true, true], &[], geom, &gen, &settings, cfg);
            assert_eq!(props.len(), 1);
            assert_eq!(props[0].shape_index, 7);
            assert!((props[0].scale - scale).abs() < 1e-4, "{stretch}: {}", props[0].scale);
            assert!((props[0].scale_y - scale_y).abs() < 1e-4, "{stretch}: {}", props[0].scale_y);
        }
    }

    #[test]
    fn cell_weights_follow_importance_and_zero_the_padding() {
        // Padded to 64x64: 16x16 cells, of which 10x6 cover the canvas.
        let size = (40u32, 24u32);
        let geom = NetGeometry::for_canvas(size);
        let mut gen = CandidateGenerator::new(Settings::default(), vec![0u8; 40 * 24 * 4], size);
        let importance = (0..40 * 24).map(|i| if i % 40 < 20 { 4.0 } else { 0.01 }).collect();
        gen.set_importance(Some(std::sync::Arc::new(importance)));

        let mut weights = Vec::new();
        fill_cell_weights(&mut weights, geom, &gen);
        assert_eq!(weights.len(), 16 * 16);
        for r in 0..16 {
            for c in 0..16 {
                let expected = match (r < 6, c) {
                    (false, _) | (true, 10..) => 0.0,
                    (true, ..5) => 2.0,
                    // Importance is floored at 0.1.
                    (true, _) => 0.1f32.sqrt(),
                };
                assert_eq!(weights[r * 16 + c], expected, "cell ({r}, {c})");
            }
        }
    }

    #[test]
    #[ignore = "DirectML end-to-end MobPainter inference & BrushVariants::recolor test"]
    fn mobpainter_directml_propose_end_to_end() {
        let cwd = std::env::current_dir().unwrap();
        let runtime_dir = cwd.join("release\\models");
        let models_dir = cwd.join(
            std::env::var("MOBPAINTER_ONNX_DIR")
                .unwrap_or_else(|_| "ml\\artifacts\\stage3_smoke\\onnx".to_string()),
        );
        let shapes_dir = cwd.join(
            "minecraft\\mob-exporter\\run\\teekasfigure_exports\\mobs_top_20261120_195419_277\\raw_shapes",
        );

        let settings = Settings {
            use_original_colors: true,
            perceptual_scoring: true,
            luma_weight: 1.0,
            shape_resolution: 128,
            scale_min: 0.12,
            scale_max: 2.8,
            ..Settings::default()
        };
        let (shapes, sources) =
            crate::io::shape_preprocessor::load_with_sources(&shapes_dir, 128, true, 2048).unwrap();
        let variants =
            crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);

        let size = (320u32, 240u32); // non-multiple of 32 height (240 -> padded 256)
        let mut target = vec![0u8; (size.0 * size.1 * 4) as usize];
        for y in 0..size.1 {
            for x in 0..size.0 {
                let i = ((y * size.0 + x) * 4) as usize;
                target[i] = ((x * 255) / size.0) as u8;
                target[i + 1] = ((y * 255) / size.1) as u8;
                target[i + 2] = 180;
                target[i + 3] = 255;
            }
        }
        let canvas = vec![0u8; target.len()];

        let mut gen = CandidateGenerator::new(settings.clone(), target, size);
        gen.set_variants(variants);

        let t0 = std::time::Instant::now();
        let mut model = NeuralProposalModel::load(
            &runtime_dir,
            &models_dir,
            size,
            &shapes,
            &sources,
            settings.shape_resolution,
            NeuralProposalConfig::default(),
        )
        .unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Warmup + timed propose
        let _ = model.propose(&canvas, &gen, &settings, &[]).unwrap();
        let t1 = std::time::Instant::now();
        let props = model.propose(&canvas, &gen, &settings, &[]).unwrap();
        let prop_ms = t1.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "[MobPainter DirectML] load+encode({} brushes)={:.1} ms | propose({}x{})={:.2} ms | count={}",
            shapes.len(),
            load_ms,
            size.0,
            size.1,
            prop_ms,
            props.len()
        );
        assert!(!props.is_empty());
        assert!(props.len() <= 96 * 4);
        for p in &props {
            assert!((p.shape_index as usize) < shapes.len());
            assert!(p.x >= 0.0 && p.x < size.0 as f32);
            assert!(p.y >= 0.0 && p.y < size.1 as f32);
            assert!(p.scale >= settings.scale_min && p.scale <= settings.scale_max);
            assert!(p.rotation.is_finite());
        }
    }

    #[test]
    #[ignore = "End-to-end wgpu + DirectML + HillClimber MobPainter integration test"]
    fn mobpainter_hill_climber_places_strokes_on_wgpu_canvas() {
        use crate::algorithm::HillClimber;
        use crate::gpu::GpuContext;
        use crate::types::StepResult;

        let cwd = std::env::current_dir().unwrap();
        let runtime_dir = cwd.join("release\\models");
        let models_dir = cwd.join(
            std::env::var("MOBPAINTER_ONNX_DIR")
                .unwrap_or_else(|_| "ml\\artifacts\\stage3_smoke\\onnx".to_string()),
        );
        let shapes_dir = cwd.join(
            "minecraft\\mob-exporter\\run\\teekasfigure_exports\\mobs_top_20261120_195419_277\\raw_shapes",
        );

        let settings = Settings {
            use_original_colors: true,
            perceptual_scoring: true,
            luma_weight: 1.0,
            shape_resolution: 128,
            scale_min: 0.12,
            scale_max: 2.8,
            max_shapes: 8,
            ..Settings::default()
        };
        let (shapes, sources) =
            crate::io::shape_preprocessor::load_with_sources(&shapes_dir, 128, true, 2048).unwrap();
        let variants =
            crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);

        let size = (256u32, 192u32);
        let mut target = vec![0u8; (size.0 * size.1 * 4) as usize];
        for y in 0..size.1 {
            for x in 0..size.0 {
                let i = ((y * size.0 + x) * 4) as usize;
                let dx = x as f32 - 128.0;
                let dy = y as f32 - 96.0;
                let in_circle = dx * dx + dy * dy < 48.0 * 48.0;
                target[i] = if in_circle { 220 } else { ((x * 200) / size.0) as u8 };
                target[i + 1] = if in_circle { 70 } else { ((y * 200) / size.1) as u8 };
                target[i + 2] = if in_circle { 60 } else { 150 };
                target[i + 3] = 255;
            }
        }

        let gpu = GpuContext::new(&target, size, &shapes, &settings).unwrap();
        let mut gen = CandidateGenerator::new(settings.clone(), target.clone(), size);
        gen.set_variants(variants);

        let neural = NeuralProposalModel::load(
            &runtime_dir,
            &models_dir,
            size,
            &shapes,
            &sources,
            settings.shape_resolution,
            NeuralProposalConfig::default(),
        )
        .unwrap();

        let mut climber = HillClimber::new();
        climber.set_neural(Some(neural));

        let rmse_of = |canvas: &[u8]| -> f64 {
            let mut sum = 0.0f64;
            for (c, t) in canvas.chunks_exact(4).zip(target.chunks_exact(4)) {
                for ch in 0..3 {
                    let d = f64::from(c[ch]) - f64::from(t[ch]);
                    sum += d * d;
                }
            }
            (sum / ((canvas.len() / 4 * 3) as f64)).sqrt()
        };

        let init_canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
        let init_rmse = rmse_of(init_canvas.as_raw());

        let t0 = std::time::Instant::now();
        let mut placed = 0u32;
        for _ in 0..8 {
            match climber.step(&gpu, &mut gen, &settings) {
                StepResult::Accepted(_) => placed += 1,
                other => panic!("expected Accepted, got {other:?}"),
            }
        }
        gpu.device.poll(wgpu::Maintain::Wait);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let final_canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
        let final_rmse = rmse_of(final_canvas.as_raw());

        eprintln!(
            "[MobPainter wgpu+DirectML HillClimber] placed={} in {:.1} ms ({:.1} ms/stroke) | RMSE {:.2} -> {:.2}",
            placed,
            elapsed_ms,
            elapsed_ms / placed as f64,
            init_rmse,
            final_rmse
        );
        assert_eq!(placed, 8);
        assert!(
            final_rmse < init_rmse - 5.0,
            "expected RMSE drop, got {init_rmse:.2} -> {final_rmse:.2}"
        );
    }
}

