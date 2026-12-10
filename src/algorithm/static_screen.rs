// Static Screen video approximation algorithm.
//
// Instead of moving/mutating shapes frame-by-frame, this engine optimizes a fixed
// layered stack of stationary shapes across an entire video chunk (or whole video),
// paired with an optimal per-frame opacity timeline solved via exact 1D Viterbi DP.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::algorithm::brush_variants::BrushVariants;
use crate::algorithm::scene_cut;
use crate::error::AppError;
use crate::gpu::static_pipeline::{self, StaticGpuContext};
use crate::gpu::GpuContext;
use crate::settings::{Settings, StaticChunkMode};
use crate::types::CandidateParams;

/// One stationary shape in a static-screen chunk, with its per-frame opacity schedule.
#[derive(Clone, Debug)]
pub struct StaticShape {
    pub id: u64,
    pub params: CandidateParams,
    /// Opacity in `[0.0, 1.0]` for each frame in the chunk (`0.0` = hidden).
    pub alphas: Vec<f32>,
    /// Number of state transitions `alphas[t] != alphas[t - 1]` in this chunk.
    pub switches: u32,
}

/// Completed optimization result for one video chunk.
pub struct StaticChunkResult {
    pub shapes: Vec<StaticShape>,
    pub total_switches: u64,
    pub final_mean_error: f32,
}

/// Live progress reported after each shape placement (or rejection) in a chunk.
#[derive(Clone, Debug)]
pub struct StaticProgress {
    pub placed_shapes: u32,
    pub total_switches: u64,
    pub mean_frame_error: f32,
    pub preview_frame: u32,
    pub chunk_frames: u32,
}

/// Discrete opacity levels `[0.0, ..., 1.0]` used by the Viterbi timeline solver.
pub fn opacity_levels(settings: &Settings) -> Vec<f32> {
    if !settings.evolve_opacity {
        return vec![0.0, 1.0];
    }
    let n = settings.static_opacity_levels.max(2) as usize;
    (0..n).map(|i| i as f32 / (n - 1) as f32).collect()
}

/// Convert `static_switch_penalty` (in equivalent full-contrast pixels) to raw error units.
#[inline]
pub fn switch_cost_units(settings: &Settings) -> f32 {
    // One full black<->white pixel difference has RGB / BT.709 squared error = 3.0.
    settings.static_switch_penalty.max(0.0) * 3.0
}

/// Exact O(T * L) Viterbi DP score for one candidate's `(A, B)` coefficients across frames.
/// Returns the optimal total net cost (negative = improvement over leaving the shape off).
pub fn score_timeline_viterbi(ab: &[[f32; 2]], levels: &[f32], switch_cost: f32) -> f32 {
    let t_len = ab.len();
    let l_len = levels.len();
    if t_len == 0 || l_len < 2 {
        return 0.0;
    }

    // Small stack buffer for common level counts (<= 32), heap fallback otherwise.
    let mut dp = vec![0.0f32; l_len];
    let mut next_dp = vec![0.0f32; l_len];

    // Frame 0: starting in any state has no prior transition cost.
    let [a0, b0] = ab[0];
    dp[0] = 0.0;
    for l in 1..l_len {
        let alpha = levels[l];
        dp[l] = alpha * alpha * a0 - 2.0 * alpha * b0;
    }

    for &[a, b] in &ab[1..] {
        let mut min_prev = f32::INFINITY;
        for &v in &dp {
            if v < min_prev {
                min_prev = v;
            }
        }
        let switched = min_prev + switch_cost;
        next_dp[0] = dp[0].min(switched);
        for l in 1..l_len {
            let alpha = levels[l];
            let delta = alpha * alpha * a - 2.0 * alpha * b;
            next_dp[l] = dp[l].min(switched) + delta;
        }
        std::mem::swap(&mut dp, &mut next_dp);
    }

    dp.into_iter().fold(f32::INFINITY, f32::min)
}

/// Exact O(T * L) Viterbi DP with backtracking: returns `(net_score, alphas, switch_count)`.
pub fn solve_timeline_viterbi(
    ab: &[[f32; 2]],
    levels: &[f32],
    switch_cost: f32,
) -> (f32, Vec<f32>, u32) {
    let t_len = ab.len();
    let l_len = levels.len();
    if t_len == 0 || l_len < 2 {
        return (0.0, vec![0.0; t_len], 0);
    }

    let mut dp = vec![0.0f32; l_len];
    let mut next_dp = vec![0.0f32; l_len];
    let mut back = vec![0u16; t_len * l_len];

    let [a0, b0] = ab[0];
    dp[0] = 0.0;
    for l in 1..l_len {
        let alpha = levels[l];
        dp[l] = alpha * alpha * a0 - 2.0 * alpha * b0;
    }

    for (t, &[a, b]) in ab.iter().enumerate().skip(1) {
        let mut min_prev = f32::INFINITY;
        let mut min_idx = 0usize;
        for (l, &v) in dp.iter().enumerate() {
            if v < min_prev {
                min_prev = v;
                min_idx = l;
            }
        }
        let switched = min_prev + switch_cost;
        let row = t * l_len;
        for l in 0..l_len {
            let alpha = levels[l];
            let delta = if l == 0 {
                0.0
            } else {
                alpha * alpha * a - 2.0 * alpha * b
            };
            if dp[l] <= switched {
                next_dp[l] = dp[l] + delta;
                back[row + l] = l as u16;
            } else {
                next_dp[l] = switched + delta;
                back[row + l] = min_idx as u16;
            }
        }
        std::mem::swap(&mut dp, &mut next_dp);
    }

    let mut best_state = 0usize;
    let mut best_cost = dp[0];
    for (l, &v) in dp.iter().enumerate().skip(1) {
        if v < best_cost {
            best_cost = v;
            best_state = l;
        }
    }

    let mut states = vec![0u16; t_len];
    let mut cur = best_state as u16;
    for t in (0..t_len).rev() {
        states[t] = cur;
        if t > 0 {
            cur = back[t * l_len + cur as usize];
        }
    }

    let mut switches = 0u32;
    let mut alphas = Vec::with_capacity(t_len);
    for t in 0..t_len {
        if t > 0 && states[t] != states[t - 1] {
            switches += 1;
        }
        alphas.push(levels[states[t] as usize]);
    }

    (best_cost, alphas, switches)
}

/// Streaming chunk reader that pulls frames from a video decoder according to `StaticChunkMode`
/// while respecting the GPU's `max_vram_frames` cap.
pub struct ChunkReader {
    pending: Option<Vec<u8>>,
    canvas_size: (u32, u32),
    chunk_mode: StaticChunkMode,
    fixed_window: usize,
    scene_cut_threshold: f32,
    max_vram_frames: usize,
}

/// Minimum frames kept together before allowing an automatic scene cut.
const MIN_SCENE_FRAMES: usize = 6;

impl ChunkReader {
    pub fn new(
        first_frame: Vec<u8>,
        canvas_size: (u32, u32),
        settings: &Settings,
        max_vram_frames: usize,
    ) -> Self {
        Self {
            pending: Some(first_frame),
            canvas_size,
            chunk_mode: settings.static_chunk_mode,
            fixed_window: settings.static_chunk_frames.max(1) as usize,
            scene_cut_threshold: settings.static_scene_cut_threshold,
            max_vram_frames: max_vram_frames.max(1),
        }
    }

    /// Read the next chunk of RGBA8 frames from `next_frame` closure. Empty when video is finished.
    pub fn next_chunk<F>(&mut self, mut next_frame: F) -> Vec<Vec<u8>>
    where
        F: FnMut() -> Option<Vec<u8>>,
    {
        let Some(first) = self.pending.take().or_else(&mut next_frame) else {
            return Vec::new();
        };

        let limit = match self.chunk_mode {
            StaticChunkMode::FixedWindow => self.fixed_window.min(self.max_vram_frames),
            StaticChunkMode::WholeVideo | StaticChunkMode::SceneCuts => self.max_vram_frames,
        }
        .max(1);

        let mut frames = Vec::with_capacity(limit.min(256));
        let mut prev_luma = (self.chunk_mode == StaticChunkMode::SceneCuts)
            .then(|| scene_cut::Luma::from_rgba(&first, self.canvas_size));
        frames.push(first);

        while frames.len() < limit {
            let Some(frame) = next_frame() else {
                break;
            };
            if self.chunk_mode == StaticChunkMode::SceneCuts {
                let cur_luma = scene_cut::Luma::from_rgba(&frame, self.canvas_size);
                let is_cut = frames.len() >= MIN_SCENE_FRAMES
                    && prev_luma
                        .as_ref()
                        .is_some_and(|prev| scene_cut::lost_share(prev, &cur_luma) >= self.scene_cut_threshold);
                if is_cut {
                    self.pending = Some(frame);
                    break;
                }
                prev_luma = Some(cur_luma);
            }
            frames.push(frame);
        }

        frames
    }
}

/// Optional brush helpers reused from the main app.
pub struct StaticBrushHelpers {
    pub variants: Option<Arc<BrushVariants>>,
    pub similar: Option<Arc<Vec<Vec<u32>>>>,
}

/// Error-guided cell CDF for the worst-error frame in the chunk.
const ERROR_CELL: u32 = 4;

fn build_spatial_error_cdf(
    target: &[u8],
    canvas: &[u8],
    size: (u32, u32),
) -> (Vec<f32>, u32, u32) {
    let (w, h) = size;
    let cw = w.div_ceil(ERROR_CELL);
    let ch = h.div_ceil(ERROR_CELL);
    let mut cells = vec![0.0f32; (cw * ch) as usize];
    for y in 0..h {
        let cy = (y / ERROR_CELL) as usize;
        for x in 0..w {
            let cx = (x / ERROR_CELL) as usize;
            let i = ((y * w + x) * 4) as usize;
            let dr = (target[i] as f32 - canvas[i] as f32) / 255.0;
            let dg = (target[i + 1] as f32 - canvas[i + 1] as f32) / 255.0;
            let db = (target[i + 2] as f32 - canvas[i + 2] as f32) / 255.0;
            cells[cy * cw as usize + cx] += dr * dr + dg * dg + db * db;
        }
    }
    let mut sum = 0.0f32;
    for c in &mut cells {
        sum += *c;
        *c = sum;
    }
    (cells, cw, ch)
}

fn sample_cdf(cdf: &[f32], rng: &mut impl Rng) -> usize {
    let total = cdf.last().copied().unwrap_or(0.0);
    if total <= 0.0 || cdf.is_empty() {
        return rng.gen_range(0..cdf.len().max(1));
    }
    let pick = rng.gen::<f32>() * total;
    cdf.partition_point(|&v| v < pick).min(cdf.len() - 1)
}

fn sample_rgb_3x3(target: &[u8], size: (u32, u32), x: f32, y: f32) -> [f32; 3] {
    let (w, h) = (size.0 as i32, size.1 as i32);
    let cx = (x as i32).clamp(0, w - 1);
    let cy = (y as i32).clamp(0, h - 1);
    let mut sum = [0.0f32; 3];
    let mut count = 0.0f32;
    for dy in -1..=1 {
        let py = (cy + dy).clamp(0, h - 1);
        for dx in -1..=1 {
            let px = (cx + dx).clamp(0, w - 1);
            let i = ((py * w + px) * 4) as usize;
            sum[0] += target[i] as f32 / 255.0;
            sum[1] += target[i + 1] as f32 / 255.0;
            sum[2] += target[i + 2] as f32 / 255.0;
            count += 1.0;
        }
    }
    [sum[0] / count, sum[1] / count, sum[2] / count]
}

fn generate_initial_population(
    rng: &mut SmallRng,
    settings: &Settings,
    targets: &[Vec<u8>],
    frame_cdf: &[f32],
    worst_frame: usize,
    worst_spatial: &(Vec<f32>, u32, u32),
    canvas_size: (u32, u32),
    num_shapes: u32,
    helpers: &StaticBrushHelpers,
) -> (Vec<CandidateParams>, Vec<usize>) {
    let (w, h) = (canvas_size.0 as f32, canvas_size.1 as f32);
    let log_min = settings.scale_min.ln();
    let log_max = settings.scale_max.ln();
    let batch = settings.batch_size as usize;
    let mut out = Vec::with_capacity(batch);
    let mut frames = Vec::with_capacity(batch);

    for _ in 0..batch {
        let mode_roll: f32 = rng.gen();
        let (frame_idx, x, y) = if mode_roll < 0.50 && !worst_spatial.0.is_empty() {
            // Focus on remaining error hotspots of the worst frame in the chunk.
            let cell = sample_cdf(&worst_spatial.0, rng) as u32;
            let cx = cell % worst_spatial.1;
            let cy = cell / worst_spatial.1;
            let px = ((cx * ERROR_CELL) as f32 + rng.gen::<f32>() * ERROR_CELL as f32).min(w - 1.0);
            let py = ((cy * ERROR_CELL) as f32 + rng.gen::<f32>() * ERROR_CELL as f32).min(h - 1.0);
            (worst_frame, px, py)
        } else if mode_roll < 0.85 {
            // Error-weighted frame selection, uniform spatial exploration.
            let fi = sample_cdf(frame_cdf, rng);
            (fi, rng.gen::<f32>() * w, rng.gen::<f32>() * h)
        } else {
            // Pure uniform exploration across all frames & positions.
            let fi = rng.gen_range(0..targets.len());
            (fi, rng.gen::<f32>() * w, rng.gen::<f32>() * h)
        };

        let shape_index = match &helpers.variants {
            Some(v) => {
                let g = rng.gen_range(0..v.group_count());
                v.random_member(g, rng)
            }
            None => rng.gen_range(0..num_shapes),
        };

        let scale = (log_min + rng.gen::<f32>() * (log_max - log_min)).exp();
        let scale_y = if settings.evolve_non_uniform_scale {
            (log_min + rng.gen::<f32>() * (log_max - log_min)).exp()
        } else {
            scale
        };
        let rotation = if settings.evolve_rotation {
            rng.gen::<f32>() * std::f32::consts::TAU
        } else {
            0.0
        };

        let (r, g, b) = if settings.use_original_colors {
            (1.0, 1.0, 1.0)
        } else {
            let base = sample_rgb_3x3(&targets[frame_idx], canvas_size, x, y);
            let jitter = 0.08;
            (
                (base[0] + rng.gen_range(-jitter..=jitter)).clamp(0.0, 1.0),
                (base[1] + rng.gen_range(-jitter..=jitter)).clamp(0.0, 1.0),
                (base[2] + rng.gen_range(-jitter..=jitter)).clamp(0.0, 1.0),
            )
        };

        let hue_shift = if settings.use_original_colors && settings.evolve_hue {
            rng.gen::<f32>()
        } else {
            0.0
        };
        let saturation_scale = if settings.use_original_colors && settings.evolve_saturation {
            rng.gen_range(0.0..=2.0)
        } else {
            1.0
        };
        let brightness_scale = if settings.use_original_colors && settings.evolve_brightness {
            rng.gen_range(0.2..=2.0)
        } else {
            1.0
        };

        let mut cand = CandidateParams {
            shape_index,
            x,
            y,
            rotation,
            scale,
            r,
            g,
            b,
            alpha: 1.0,
            scale_y,
            use_original_color: if settings.use_original_colors { 1.0 } else { 0.0 },
            hue_shift,
            saturation_scale,
            brightness_scale,
            cover_layer: 0.0,
            pattern_color: 0x00F9_FFFE,
        };

        if let Some(variants) = &helpers.variants {
            let target = crate::algorithm::brush_variants::Target {
                pixels: &targets[frame_idx],
                size: canvas_size,
                shape_resolution: settings.shape_resolution,
            };
            cand = variants.recolor(cand, true, &target);
        }
        settings.keep_proportions(&mut cand);

        out.push(cand);
        frames.push(frame_idx);
    }

    (out, frames)
}

fn mutate_candidate(
    parent: &CandidateParams,
    step: f32,
    settings: &Settings,
    canvas_size: (u32, u32),
    num_shapes: u32,
    helpers: &StaticBrushHelpers,
    rng: &mut impl Rng,
) -> CandidateParams {
    let mut c = *parent;
    let (w, h) = (canvas_size.0 as f32, canvas_size.1 as f32);
    let pos_span_x = w * 0.12 * step;
    let pos_span_y = h * 0.12 * step;

    c.x = (c.x + rng.gen_range(-pos_span_x..=pos_span_x)).clamp(0.0, w - 1.0);
    c.y = (c.y + rng.gen_range(-pos_span_y..=pos_span_y)).clamp(0.0, h - 1.0);

    let scale_factor = (rng.gen_range(-0.35..=0.35) * step).exp();
    c.scale = (c.scale * scale_factor).clamp(settings.scale_min, settings.scale_max);
    if settings.evolve_non_uniform_scale {
        let sy_factor = (rng.gen_range(-0.35..=0.35) * step).exp();
        c.scale_y = (c.scale_y * sy_factor).clamp(settings.scale_min, settings.scale_max);
    } else {
        c.scale_y = c.scale;
    }

    if settings.evolve_rotation {
        let rot_span = 0.6 * step;
        c.rotation = (c.rotation + rng.gen_range(-rot_span..=rot_span)).rem_euclid(std::f32::consts::TAU);
    }

    if !settings.use_original_colors {
        let col_span = 0.15 * step;
        c.r = (c.r + rng.gen_range(-col_span..=col_span)).clamp(0.0, 1.0);
        c.g = (c.g + rng.gen_range(-col_span..=col_span)).clamp(0.0, 1.0);
        c.b = (c.b + rng.gen_range(-col_span..=col_span)).clamp(0.0, 1.0);
    } else {
        if settings.evolve_hue {
            c.hue_shift = (c.hue_shift + rng.gen_range(-0.12..=0.12) * step).rem_euclid(1.0);
        }
        if settings.evolve_saturation {
            c.saturation_scale =
                (c.saturation_scale + rng.gen_range(-0.25..=0.25) * step).clamp(0.0, 2.0);
        }
        if settings.evolve_brightness {
            c.brightness_scale =
                (c.brightness_scale + rng.gen_range(-0.25..=0.25) * step).clamp(0.1, 2.0);
        }
    }

    // Occasional brush swap (similar brush if available, else random brush).
    if num_shapes > 1 && rng.gen::<f32>() < 0.15 * step {
        if let Some(similar) = helpers
            .similar
            .as_ref()
            .and_then(|s| s.get(c.shape_index as usize))
            .filter(|list| !list.is_empty())
        {
            c.shape_index = similar[rng.gen_range(0..similar.len())];
        } else {
            c.shape_index = rng.gen_range(0..num_shapes);
        }
        // A two-tone parent's dyes do not fit another mob; recoloring picks its own.
        c.use_original_color = if settings.use_original_colors { 1.0 } else { 0.0 };
        c.pattern_color = 0;
    }
    settings.keep_proportions(&mut c);

    c
}

/// Pixels the search samples per large candidate box on each frame. Brushes in original
/// colors carry pixel texture that sparser samples misjudge.
const SEARCH_SAMPLE_PIXELS: u32 = 256;
const SEARCH_SAMPLE_PIXELS_TEXTURED: u32 = 512;
/// The search scores every this many frames; finalists are rescored on all of them.
const SEARCH_FRAME_STRIDE: u32 = 2;
/// One in this many of the last population is rescored exactly before one is placed.
const FINALIST_SHARE: usize = 8;

/// Cached evolutionary population so unchanged survivors are never re-evaluated on GPU.
struct CachedPopulation {
    candidates: Vec<CandidateParams>,
    scores: Vec<Option<f32>>,
    /// Frame each candidate's colors were picked for; children inherit it.
    frames: Vec<usize>,
}

impl CachedPopulation {
    fn new(candidates: Vec<CandidateParams>, frames: Vec<usize>) -> Self {
        let n = candidates.len();
        Self {
            candidates,
            scores: vec![None; n],
            frames,
        }
    }

    fn evaluate(
        &mut self,
        gpu: &GpuContext,
        static_gpu: &StaticGpuContext,
        levels: &[f32],
        switch_cost: f32,
        sample_target: u32,
    ) -> Option<Vec<f32>> {
        let mut missing_idx = Vec::new();
        let mut fresh = Vec::new();
        for (i, s) in self.scores.iter().enumerate() {
            if s.is_none() {
                missing_idx.push(i);
                fresh.push(self.candidates[i]);
            }
        }
        if !fresh.is_empty() {
            // Each scored frame stands for SEARCH_FRAME_STRIDE frames; switches count as they are.
            let weight = SEARCH_FRAME_STRIDE as f32;
            let new_scores = static_gpu.score_timelines_strided(
                gpu,
                &fresh,
                sample_target,
                SEARCH_FRAME_STRIDE,
                levels.len() as u32,
                switch_cost / weight,
            );
            if new_scores.is_empty() {
                return None;
            }
            for (slot, score) in missing_idx.into_iter().zip(new_scores) {
                self.scores[slot] = Some(score * weight);
            }
        }
        Some(self.scores.iter().map(|s| s.unwrap_or(0.0)).collect())
    }
}

/// Placed shapes between backfit sweeps when `static_backfit` is on.
const BACKFIT_EVERY: usize = 10;

/// Re-solve each placed shape's timeline, bottom to top, against all the others as they
/// stand, then drop shapes left with no visible frame. Canvases are left stale.
fn backfit_timelines(
    gpu: &GpuContext,
    static_gpu: &StaticGpuContext,
    shapes: &mut Vec<StaticShape>,
    levels: &[f32],
    switch_cost: f32,
) {
    let params: Vec<CandidateParams> = shapes.iter().map(|s| s.params).collect();
    let alphas: Vec<f32> = shapes.iter().flat_map(|s| s.alphas.iter().copied()).collect();
    static_gpu.upload_placed(gpu, &params, &alphas);

    for k in 0..shapes.len() {
        let ab = static_gpu.backfit_ab(gpu, shapes.len(), k, &shapes[k].params);
        if ab.is_empty() {
            break;
        }
        let shape = &mut shapes[k];
        let current = shape
            .alphas
            .iter()
            .zip(&ab)
            .map(|(&a, &[qa, qb])| a * a * qa - 2.0 * a * qb)
            .sum::<f32>()
            + shape.switches as f32 * switch_cost;
        let (score, alphas, switches) = solve_timeline_viterbi(&ab, levels, switch_cost);
        if score + 1e-4 < current {
            static_gpu.set_placed_alphas(gpu, k, &alphas);
            shape.alphas = alphas;
            shape.switches = switches;
        }
    }

    shapes.retain(|s| s.alphas.iter().any(|&a| a > 0.0));
}

/// Optimize one video chunk into up to `settings.max_shapes` stationary shapes.
///
/// Calls `on_progress` with the shapes placed so far after each placement/rejection so
/// the UI can loop live preview, update progress indicators and export a partial result.
#[allow(clippy::too_many_arguments)]
pub fn optimize_chunk<F>(
    gpu: &GpuContext,
    static_gpu: &StaticGpuContext,
    targets: &[Vec<u8>],
    settings: &Settings,
    helpers: &StaticBrushHelpers,
    first_shape_id: u64,
    mut on_progress: F,
) -> Result<StaticChunkResult, AppError>
where
    F: FnMut(StaticProgress, &[StaticShape]),
{
    let nf = targets.len();
    let levels = opacity_levels(settings);
    let switch_cost = switch_cost_units(settings);
    let sample_pixels = if settings.use_original_colors {
        SEARCH_SAMPLE_PIXELS_TEXTURED
    } else {
        SEARCH_SAMPLE_PIXELS
    };
    let mut rng = SmallRng::from_entropy();

    let mut placed_shapes: Vec<StaticShape> = Vec::new();
    let mut shape_penalties = vec![0.0f32; gpu.num_shapes as usize];
    let mut consecutive_rejections = 0u32;
    let mut total_switches = 0u64;
    let mut preview_frame = 0u32;

    let mut frame_errors = static_gpu.compute_frame_errors(gpu);
    let mut worst_spatial = (Vec::new(), 0u32, 0u32);
    let mut spatial_refresh_due = true;

    while (placed_shapes.len() as u32) < settings.max_shapes
        && consecutive_rejections < settings.max_rejections
    {
        if !gpu.control.checkpoint() {
            break;
        }

        // Compute frame CDF + identify highest-error frame for spatial hotspot seeding.
        let mut worst_frame = 0usize;
        let mut worst_err = -1.0f32;
        let mut frame_cdf = Vec::with_capacity(nf);
        let mut err_sum = 0.0f32;
        for (t, &e) in frame_errors.iter().enumerate() {
            let pos_e = e.max(0.0);
            err_sum += pos_e;
            frame_cdf.push(err_sum);
            if pos_e > worst_err {
                worst_err = pos_e;
                worst_frame = t;
            }
        }
        if err_sum <= 1e-4 {
            // Chunk is essentially solved with zero error!
            break;
        }

        if spatial_refresh_due {
            let worst_canvas = static_gpu.read_frame_rgba(gpu, worst_frame as u32);
            worst_spatial =
                build_spatial_error_cdf(&targets[worst_frame], &worst_canvas, gpu.canvas_size);
            spatial_refresh_due = false;
        }

        let (initial, initial_frames) = generate_initial_population(
            &mut rng,
            settings,
            targets,
            &frame_cdf,
            worst_frame,
            &worst_spatial,
            gpu.canvas_size,
            gpu.num_shapes,
            helpers,
        );
        if initial.is_empty() {
            break;
        }

        let mut population = CachedPopulation::new(initial, initial_frames);
        gpu.control.begin_search(settings.num_generations);
        let mut best_penalized = f32::INFINITY;
        let mut best_raw = f32::INFINITY;
        let mut finalists: Vec<CandidateParams> = Vec::new();

        let total_passes = settings.num_generations + 1;
        for pass in 0..total_passes {
            if !gpu.control.checkpoint() {
                break;
            }
            gpu.control.generations.fetch_add(1, Ordering::Relaxed);
            let Some(scores) = population.evaluate(
                gpu,
                static_gpu,
                &levels,
                switch_cost,
                sample_pixels,
            ) else {
                break;
            };

            let mut indexed: Vec<(usize, f32, f32)> = scores
                .iter()
                .enumerate()
                .map(|(i, &raw)| {
                    let pen = if settings.diversity_mode {
                        raw + shape_penalties
                            .get(population.candidates[i].shape_index as usize)
                            .copied()
                            .unwrap_or(0.0)
                    } else {
                        raw
                    };
                    (i, pen, raw)
                })
                .collect();

            indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
            if let Some(&(_, pen, raw)) = indexed.first() {
                if pen < best_penalized {
                    best_penalized = pen;
                    best_raw = raw;
                }
            }
            // Survivors carry over, so the last pass ranks the best of the whole search.
            finalists = indexed
                .iter()
                .take((indexed.len() / FINALIST_SHARE).max(1))
                .map(|&(i, _, _)| population.candidates[i])
                .collect();
            gpu.control.searched(best_raw);

            // Last pass only evaluates the final offspring. A partial export request
            // cuts the search short so the shapes placed so far reach it quickly.
            if pass + 1 >= total_passes
                || gpu.control.partial_video_requested.load(Ordering::Relaxed)
            {
                break;
            }

            let n_surv = ((population.candidates.len() as f32 * settings.survival_rate) as usize)
                .max(1)
                .min(population.candidates.len());
            let step = 0.15f32.powf(pass as f32 / settings.num_generations.max(1) as f32);
            let children_per_parent = settings.children_per_parent as usize;

            let mut next_candidates =
                Vec::with_capacity(n_surv * (children_per_parent + 1));
            let mut next_scores = Vec::with_capacity(n_surv * (children_per_parent + 1));
            let mut next_frames = Vec::with_capacity(n_surv * (children_per_parent + 1));

            for &(idx, _, raw) in &indexed[..n_surv] {
                let parent = population.candidates[idx];
                let frame = population.frames[idx];
                next_candidates.push(parent);
                next_scores.push(Some(raw));
                next_frames.push(frame);
                for _ in 0..children_per_parent {
                    next_frames.push(frame);
                    let child = mutate_candidate(
                        &parent,
                        step,
                        settings,
                        gpu.canvas_size,
                        gpu.num_shapes,
                        helpers,
                        &mut rng,
                    );
                    next_candidates.push(child);
                    next_scores.push(None);
                }
            }

            if let Some(variants) = &helpers.variants {
                next_candidates
                    .par_iter_mut()
                    .zip(&next_scores)
                    .zip(&next_frames)
                    .filter(|((_, score), _)| score.is_none())
                    .for_each(|((child, _), &frame)| {
                        let target = crate::algorithm::brush_variants::Target {
                            pixels: &targets[frame],
                            size: gpu.canvas_size,
                            shape_resolution: settings.shape_resolution,
                        };
                        *child = variants.recolor(*child, true, &target);
                        settings.keep_proportions(child);
                    });
            }

            population = CachedPopulation {
                candidates: next_candidates,
                scores: next_scores,
                frames: next_frames,
            };
        }

        if !gpu.control.checkpoint() {
            break;
        }

        if finalists.is_empty() {
            consecutive_rejections += 1;
            gpu.control
                .rejections
                .store(consecutive_rejections as u64, Ordering::Relaxed);
            continue;
        }

        // The search scores sampled pixels; the finalists are rescored on every pixel.
        let ab = static_gpu.evaluate_ab(gpu, &finalists, 0);
        if ab.is_empty() {
            break;
        }
        let best = ab
            .chunks_exact(nf)
            .zip(&finalists)
            .map(|(slice, c)| {
                let penalty = if settings.diversity_mode {
                    shape_penalties.get(c.shape_index as usize).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                score_timeline_viterbi(slice, &levels, switch_cost) + penalty
            })
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(i, _)| i);
        let mut winner = finalists[best];
        let (mut final_score, mut alphas, mut switches) =
            solve_timeline_viterbi(&ab[best * nf..(best + 1) * nf], &levels, switch_cost);

        // The search ran on sampled pixels and every other frame: nudge the winner's
        // geometry on exact scores, shrinking the moves whenever none of them helps.
        if final_score < 0.0 {
            let res = settings.shape_resolution as f32;
            let (w, h) = (gpu.canvas_size.0 as f32, gpu.canvas_size.1 as f32);
            let mut f = 1.0f32;
            for _ in 0..3 {
                let size = winner.scale.max(winner.scale_y) * res;
                let dpos = (0.05 * size).clamp(1.0, 4.0) * f;
                let probes: Vec<CandidateParams> = (0..32)
                    .map(|_| {
                        let mut c = winner;
                        c.x = (c.x + rng.gen_range(-dpos..=dpos)).clamp(0.0, w - 1.0);
                        c.y = (c.y + rng.gen_range(-dpos..=dpos)).clamp(0.0, h - 1.0);
                        if settings.evolve_rotation {
                            c.rotation = (c.rotation + rng.gen_range(-0.05..=0.05) * f)
                                .rem_euclid(std::f32::consts::TAU);
                        }
                        c.scale = (c.scale * (rng.gen_range(-0.05f32..=0.05) * f).exp())
                            .clamp(settings.scale_min, settings.scale_max);
                        c.scale_y = if settings.evolve_non_uniform_scale {
                            (c.scale_y * (rng.gen_range(-0.05f32..=0.05) * f).exp())
                                .clamp(settings.scale_min, settings.scale_max)
                        } else {
                            c.scale
                        };
                        settings.keep_proportions(&mut c);
                        c
                    })
                    .collect();
                let ab = static_gpu.evaluate_ab(gpu, &probes, 0);
                if ab.is_empty() {
                    break;
                }
                let (best, best_score) = ab
                    .chunks_exact(nf)
                    .map(|slice| score_timeline_viterbi(slice, &levels, switch_cost))
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                if best_score + 1e-4 < final_score {
                    winner = probes[best];
                    (final_score, alphas, switches) =
                        solve_timeline_viterbi(&ab[best * nf..(best + 1) * nf], &levels, switch_cost);
                } else {
                    f *= 0.5;
                }
            }
        }

        // Analytical constant-RGB refinement across active frames (up to 2 alternating passes).
        if settings.static_color_refine && !settings.use_original_colors && final_score < 0.0 {
            for _ in 0..2 {
                let Some(rgb) = static_gpu.solve_tint(gpu, &winner, &alphas) else {
                    break;
                };
                let refined = CandidateParams {
                    r: rgb[0],
                    g: rgb[1],
                    b: rgb[2],
                    ..winner
                };
                let ab_ref = static_gpu.evaluate_ab(gpu, &[refined], 0);
                if ab_ref.is_empty() {
                    break;
                }
                let (ref_score, ref_alphas, ref_switches) =
                    solve_timeline_viterbi(&ab_ref, &levels, switch_cost);
                if ref_score + 1e-4 < final_score {
                    winner = refined;
                    final_score = ref_score;
                    alphas = ref_alphas;
                    switches = ref_switches;
                } else {
                    break;
                }
            }
            // Least squares is exact for RGB and BT.709: any quadratic color metric
            // cancels out of its normal equations. OKLab is not quadratic, so search
            // around that color with the OKLab score itself.
            if settings.oklab_scoring && final_score < 0.0 {
                let mut step = 0.06f32;
                for _ in 0..5 {
                    let probes: Vec<CandidateParams> = (0..27)
                        .map(|i| {
                            let d = [i % 3, i / 3 % 3, i / 9].map(|k| (k as f32 - 1.0) * step);
                            CandidateParams {
                                r: (winner.r + d[0]).clamp(0.0, 1.0),
                                g: (winner.g + d[1]).clamp(0.0, 1.0),
                                b: (winner.b + d[2]).clamp(0.0, 1.0),
                                ..winner
                            }
                        })
                        .collect();
                    let ab = static_gpu.evaluate_ab(gpu, &probes, 0);
                    if ab.is_empty() {
                        break;
                    }
                    let (best, best_score) = ab
                        .chunks_exact(nf)
                        .map(|slice| score_timeline_viterbi(slice, &levels, switch_cost))
                        .enumerate()
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap();
                    if best_score + 1e-4 < final_score {
                        winner = probes[best];
                        (final_score, alphas, switches) =
                            solve_timeline_viterbi(&ab[best * nf..(best + 1) * nf], &levels, switch_cost);
                    } else {
                        step *= 0.5;
                    }
                }
            }
        }

        let any_active = alphas.iter().any(|&a| a > 0.0);
        let threshold = if settings.use_min_improvement && !settings.diversity_mode {
            settings.min_improvement
        } else {
            0.0
        };
        let accepted = any_active && final_score < 0.0 && final_score <= threshold;

        if accepted {
            static_gpu.composite_shape(gpu, &winner, &alphas);
            total_switches += u64::from(switches);
            let id = first_shape_id + placed_shapes.len() as u64;
            placed_shapes.push(StaticShape {
                id,
                params: winner,
                alphas,
                switches,
            });
            consecutive_rejections = 0;

            if settings.diversity_mode {
                let chosen = winner.shape_index as usize;
                if let Some(p) = shape_penalties.get_mut(chosen) {
                    *p += settings.diversity_penalty_increment;
                }
                if settings.diversity_decay_enabled {
                    for (i, p) in shape_penalties.iter_mut().enumerate() {
                        if i != chosen {
                            *p = (*p - settings.diversity_decay_amount).max(0.0);
                        }
                    }
                }
            }

            if settings.static_backfit
                && placed_shapes.len() % BACKFIT_EVERY == 0
                && placed_shapes.len() <= static_gpu.backfit_capacity()
            {
                backfit_timelines(gpu, static_gpu, &mut placed_shapes, &levels, switch_cost);
                static_gpu.reset_canvases(gpu);
                for (i, shape) in placed_shapes.iter_mut().enumerate() {
                    shape.id = first_shape_id + i as u64;
                    static_gpu.composite_shape(gpu, &shape.params, &shape.alphas);
                }
                total_switches = placed_shapes.iter().map(|s| u64::from(s.switches)).sum();
            }
            frame_errors = static_gpu.compute_frame_errors(gpu);
            spatial_refresh_due = true;
        } else {
            consecutive_rejections += 1;
        }

        gpu.control
            .placed
            .store(placed_shapes.len() as u64, Ordering::Relaxed);
        gpu.control
            .rejections
            .store(consecutive_rejections as u64, Ordering::Relaxed);

        // Advance live looping preview across the chunk.
        static_gpu.copy_frame_to_preview(gpu, preview_frame);
        let mean_err = frame_errors.iter().sum::<f32>() / (nf.max(1) as f32);
        on_progress(
            StaticProgress {
                placed_shapes: placed_shapes.len() as u32,
                total_switches,
                mean_frame_error: mean_err,
                preview_frame,
                chunk_frames: nf as u32,
            },
            &placed_shapes,
        );
        preview_frame = (preview_frame + 1) % (nf.max(1) as u32);
    }

    let final_mean_error = frame_errors.iter().sum::<f32>() / (nf.max(1) as f32);
    Ok(StaticChunkResult {
        shapes: placed_shapes,
        total_switches,
        final_mean_error,
    })
}

/// Estimate VRAM usage (in MiB) and chunk count for a video in StaticScreen mode (for UI display).
pub fn estimate_vram_summary(
    canvas_size: (u32, u32),
    total_frames: Option<u32>,
    settings: &Settings,
    max_storage_binding: u32,
    max_workgroups_per_dim: u32,
) -> (u64, usize) {
    let per_frame = static_pipeline::bytes_per_frame(canvas_size, settings.importance_map);
    let max_frames = static_pipeline::max_chunk_frames(
        canvas_size,
        settings.vram_budget_mb,
        max_storage_binding,
        max_workgroups_per_dim,
        settings.importance_map,
    );
    let chunk_frames = match settings.static_chunk_mode {
        StaticChunkMode::FixedWindow => (settings.static_chunk_frames as usize).min(max_frames),
        StaticChunkMode::WholeVideo | StaticChunkMode::SceneCuts => {
            total_frames.map_or(max_frames, |t| (t as usize).min(max_frames))
        }
    }
    .max(1);
    let est_mb = (per_frame.saturating_mul(chunk_frames as u64)).div_ceil(1024 * 1024);
    (est_mb, max_frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force optimal schedule for tiny `T` to verify the O(T * L) Viterbi DP is 100% exact.
    fn brute_force(ab: &[[f32; 2]], levels: &[f32], switch_cost: f32) -> f32 {
        fn rec(
            t: usize,
            prev: Option<usize>,
            ab: &[[f32; 2]],
            levels: &[f32],
            switch_cost: f32,
        ) -> f32 {
            if t == ab.len() {
                return 0.0;
            }
            let [a, b] = ab[t];
            let mut best = f32::INFINITY;
            for (l, &alpha) in levels.iter().enumerate() {
                let sw = if prev.is_some_and(|p| p != l) {
                    switch_cost
                } else {
                    0.0
                };
                let delta = if l == 0 {
                    0.0
                } else {
                    alpha * alpha * a - 2.0 * alpha * b
                };
                let total = sw + delta + rec(t + 1, Some(l), ab, levels, switch_cost);
                if total < best {
                    best = total;
                }
            }
            best
        }
        rec(0, None, ab, levels, switch_cost)
    }

    #[test]
    fn viterbi_matches_bruteforce_binary_and_multilevel() {
        let ab = [
            [10.0, 9.0],  // strong benefit around alpha=0.9
            [10.0, 1.0],  // tiny benefit -> might stay on if switch_cost high
            [10.0, -4.0], // harmful -> should turn off
            [10.0, 5.0],  // best at alpha=0.5
            [10.0, 8.0],  // best at alpha=0.8
            [10.0, 0.2],  // negligible
        ];
        for levels in [vec![0.0, 1.0], vec![0.0, 0.25, 0.5, 0.75, 1.0]] {
            for &cost in &[0.0, 1.5, 6.0, 25.0] {
                let expected = brute_force(&ab, &levels, cost);
                let fast = score_timeline_viterbi(&ab, &levels, cost);
                let (full, alphas, switches) = solve_timeline_viterbi(&ab, &levels, cost);
                assert!(
                    (fast - expected).abs() < 1e-4,
                    "fast={fast} expected={expected} cost={cost} levels={levels:?}"
                );
                assert!(
                    (full - expected).abs() < 1e-4,
                    "full={full} expected={expected} cost={cost}"
                );
                // Recompute cost from returned alphas + switches to ensure consistency.
                let mut recomputed = switches as f32 * cost;
                for (&[a, b], &alpha) in ab.iter().zip(&alphas) {
                    recomputed += alpha * alpha * a - 2.0 * alpha * b;
                }
                assert!(
                    (recomputed - full).abs() < 1e-4,
                    "recomputed={recomputed} full={full}"
                );
            }
        }
    }

    #[test]
    fn switch_penalty_suppresses_one_frame_flicker() {
        // 5 frames: beneficial on frames 0,1,3,4; slightly harmful (-1) on frame 2.
        let ab = [
            [10.0, 10.0], // delta(1) = -10
            [10.0, 10.0], // delta(1) = -10
            [10.0, 4.5],  // delta(1) = +1 (tiny error)
            [10.0, 10.0], // delta(1) = -10
            [10.0, 10.0], // delta(1) = -10
        ];
        let levels = [0.0, 1.0];
        let (_, no_pen, sw0) = solve_timeline_viterbi(&ab, &levels, 0.0);
        assert_eq!(no_pen, vec![1.0, 1.0, 0.0, 1.0, 1.0]);
        assert_eq!(sw0, 2);

        // Switching off and back on costs 2 * 3.0 = 6.0 > 1.0, so stay ON!
        let (_, with_pen, sw1) = solve_timeline_viterbi(&ab, &levels, 3.0);
        assert_eq!(with_pen, vec![1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(sw1, 0);
    }

    #[test]
    fn chunk_reader_respects_fixed_window_and_vram_cap() {
        let mut settings = Settings::default();
        settings.static_chunk_mode = StaticChunkMode::FixedWindow;
        settings.static_chunk_frames = 4;
        let frames: Vec<Vec<u8>> = (0..10).map(|i| vec![i as u8; 16 * 16 * 4]).collect();
        let mut iter = frames.into_iter();
        let first = iter.next().unwrap();
        let mut reader = ChunkReader::new(first, (16, 16), &settings, 3); // VRAM cap 3 < 4
        let c1 = reader.next_chunk(|| iter.next());
        let c2 = reader.next_chunk(|| iter.next());
        let c3 = reader.next_chunk(|| iter.next());
        let c4 = reader.next_chunk(|| iter.next());
        let c5 = reader.next_chunk(|| iter.next());
        assert_eq!((c1.len(), c2.len(), c3.len(), c4.len(), c5.len()), (3, 3, 3, 1, 0));
    }

    #[test]
    fn gpu_static_screen_reconstructs_blinking_blocks_and_refines_color() {
        use crate::types::ShapeLayer;

        let (w, h) = (32u32, 32u32);
        let shape_res = 16u32;
        // Solid white square brush (RGBA = 255).
        let brush = ShapeLayer {
            pixels: vec![255u8; (shape_res * shape_res * 4) as usize],
        };

        // 6-frame video:
        // Frames 0..3: bright red square in top-left (0..16, 0..16)
        // Frames 3..6: bright cyan square in bottom-right (16..32, 16..32)
        let mut targets = Vec::new();
        for t in 0..6 {
            let mut frame = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    frame[i + 3] = 255;
                    if t < 3 && x < 16 && y < 16 {
                        frame[i] = 240;
                        frame[i + 1] = 40;
                        frame[i + 2] = 40;
                    } else if t >= 3 && x >= 16 && y >= 16 {
                        frame[i] = 30;
                        frame[i + 1] = 220;
                        frame[i + 2] = 230;
                    }
                }
            }
            targets.push(frame);
        }

        let mut settings = Settings::default();
        settings.video_mode = crate::settings::VideoMode::StaticScreen;
        settings.shape_resolution = shape_res;
        settings.max_shapes = 6;
        settings.batch_size = 200;
        settings.num_generations = 4;
        settings.survival_rate = 0.1;
        settings.children_per_parent = 9;
        settings.scale_min = 0.5;
        settings.scale_max = 1.5;
        settings.evolve_rotation = false;
        settings.evolve_opacity = false;
        settings.static_switch_penalty = 1.0;
        settings.static_color_refine = true;

        let Ok(gpu) = GpuContext::new(&targets[0], (w, h), &[brush], &settings) else {
            // Headless environment without a GPU adapter: skip GPU test gracefully.
            return;
        };
        let static_gpu = StaticGpuContext::new(&gpu, &targets, None, &settings)
            .expect("StaticGpuContext::new");

        let init_errors = static_gpu.compute_frame_errors(&gpu);
        let init_mean = init_errors.iter().sum::<f32>() / init_errors.len() as f32;
        assert!(init_mean > 100.0, "expected substantial initial error, got {init_mean}");

        let helpers = StaticBrushHelpers {
            variants: None,
            similar: None,
        };
        let mut progress_calls = 0usize;
        let res = optimize_chunk(&gpu, &static_gpu, &targets, &settings, &helpers, 0, |_, _| {
            progress_calls += 1;
        })
        .expect("optimize_chunk");

        assert!(!res.shapes.is_empty(), "should place at least one shape");
        assert!(progress_calls > 0);
        assert!(
            res.shapes.iter().any(|s| s.switches > 0),
            "at least one shape should switch between the first and second half"
        );
        assert!(
            res.final_mean_error < init_mean * 0.2,
            "error should drop >80%: init={init_mean}, final={}",
            res.final_mean_error
        );

        // Verify preview blit + frame readback both succeed cleanly.
        static_gpu.copy_frame_to_preview(&gpu, 0);
        let f0 = static_gpu.read_frame_rgba(&gpu, 0);
        let f5 = static_gpu.read_frame_rgba(&gpu, 5);
        assert_eq!(f0.len(), (w * h * 4) as usize);
        assert_eq!(f5.len(), (w * h * 4) as usize);
        // Frame 0 top-left pixel (8, 8) should now be reddish; frame 5 bottom-right (24, 24) cyanish.
        let p0 = ((8 * w + 8) * 4) as usize;
        assert!(f0[p0] > 150 && f0[p0 + 1] < 100, "f0(8,8)={:?}", &f0[p0..p0 + 4]);
        let p5 = ((24 * w + 24) * 4) as usize;
        assert!(f5[p5 + 1] > 140 && f5[p5 + 2] > 140, "f5(24,24)={:?}", &f5[p5..p5 + 4]);
    }

    #[test]
    fn gpu_timeline_scores_match_cpu_viterbi() {
        use crate::types::ShapeLayer;

        let (w, h) = (32u32, 32u32);
        let shape_res = 16u32;
        let brush = ShapeLayer {
            pixels: vec![255u8; (shape_res * shape_res * 4) as usize],
        };
        let mut rng = SmallRng::seed_from_u64(7);
        let targets: Vec<Vec<u8>> = (0..9)
            .map(|_| (0..w * h * 4).map(|_| rng.gen::<u8>()).collect())
            .collect();

        let mut settings = Settings::default();
        settings.video_mode = crate::settings::VideoMode::StaticScreen;
        settings.shape_resolution = shape_res;
        let Ok(gpu) = GpuContext::new(&targets[0], (w, h), &[brush], &settings) else {
            return;
        };
        let static_gpu = StaticGpuContext::new(&gpu, &targets, None, &settings)
            .expect("StaticGpuContext::new");

        let candidates: Vec<CandidateParams> = (0..70)
            .map(|_| CandidateParams {
                shape_index: 0,
                x: rng.gen_range(0.0..w as f32),
                y: rng.gen_range(0.0..h as f32),
                rotation: rng.gen_range(0.0..std::f32::consts::TAU),
                scale: rng.gen_range(0.3..1.5),
                scale_y: rng.gen_range(0.3..1.5),
                r: rng.gen(),
                g: rng.gen(),
                b: rng.gen(),
                alpha: 1.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                pattern_color: 0x00F9_FFFE,
                ..bytemuck::Zeroable::zeroed()
            })
            .collect();
        let ab = static_gpu.evaluate_ab(&gpu, &candidates, 0);
        let nf = targets.len();

        for stride in [1u32, 2] {
            for n_levels in [2usize, 5] {
                let levels: Vec<f32> =
                    (0..n_levels).map(|i| i as f32 / (n_levels - 1) as f32).collect();
                let cost = 40.0;
                let gpu_scores = static_gpu.score_timelines_strided(
                    &gpu,
                    &candidates,
                    0,
                    stride,
                    n_levels as u32,
                    cost,
                );
                assert_eq!(gpu_scores.len(), candidates.len());
                for (c, &got) in gpu_scores.iter().enumerate() {
                    let slice: Vec<[f32; 2]> =
                        ab[c * nf..(c + 1) * nf].iter().step_by(stride as usize).copied().collect();
                    let want = score_timeline_viterbi(&slice, &levels, cost);
                    assert!(
                        (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                        "stride {stride}, levels {n_levels}, candidate {c}: gpu {got} vs cpu {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_backfit_coefficients_match_recomposited_errors() {
        use crate::types::ShapeLayer;

        let (w, h) = (32u32, 32u32);
        let shape_res = 16u32;
        // Alpha ramps across the brush so partial coverage is exercised too.
        let mut pixels = Vec::new();
        for _y in 0..shape_res {
            for x in 0..shape_res {
                pixels.extend_from_slice(&[255, 255, 255, (64 + x * 12) as u8]);
            }
        }
        let brush = ShapeLayer { pixels };
        let mut rng = SmallRng::seed_from_u64(11);
        let nf = 5usize;
        let targets: Vec<Vec<u8>> = (0..nf)
            .map(|_| (0..w * h * 4).map(|_| rng.gen::<u8>()).collect())
            .collect();

        let mut settings = Settings::default();
        settings.video_mode = crate::settings::VideoMode::StaticScreen;
        settings.shape_resolution = shape_res;
        settings.static_backfit = true;
        settings.max_shapes = 8;
        let Ok(gpu) = GpuContext::new(&targets[0], (w, h), &[brush], &settings) else {
            return;
        };
        let static_gpu = StaticGpuContext::new(&gpu, &targets, None, &settings)
            .expect("StaticGpuContext::new");

        let shapes: Vec<(CandidateParams, Vec<f32>)> = (0..4)
            .map(|_| {
                let c = CandidateParams {
                    x: rng.gen_range(8.0..24.0),
                    y: rng.gen_range(8.0..24.0),
                    rotation: rng.gen_range(0.0..std::f32::consts::TAU),
                    scale: rng.gen_range(0.8..1.6),
                    scale_y: rng.gen_range(0.8..1.6),
                    r: rng.gen(),
                    g: rng.gen(),
                    b: rng.gen(),
                    alpha: 1.0,
                    saturation_scale: 1.0,
                    brightness_scale: 1.0,
                    pattern_color: 0x00F9_FFFE,
                    ..bytemuck::Zeroable::zeroed()
                };
                let alphas = (0..nf).map(|_| [0.0, 0.5, 1.0][rng.gen_range(0..3)]).collect();
                (c, alphas)
            })
            .collect();
        let params: Vec<CandidateParams> = shapes.iter().map(|s| s.0).collect();
        let flat: Vec<f32> = shapes.iter().flat_map(|s| s.1.iter().copied()).collect();
        static_gpu.upload_placed(&gpu, &params, &flat);

        let errors_with = |k: usize, alpha: f32| {
            static_gpu.reset_canvases(&gpu);
            for (j, (c, alphas)) in shapes.iter().enumerate() {
                let a = if j == k { vec![alpha; nf] } else { alphas.clone() };
                static_gpu.composite_shape(&gpu, c, &a);
            }
            static_gpu.compute_frame_errors(&gpu)
        };
        for k in 0..shapes.len() {
            let ab = static_gpu.backfit_ab(&gpu, shapes.len(), k, &shapes[k].0);
            assert_eq!(ab.len(), nf);
            let off = errors_with(k, 0.0);
            for alpha in [0.5f32, 1.0] {
                let on = errors_with(k, alpha);
                for t in 0..nf {
                    let [a, b] = ab[t];
                    let want = on[t] - off[t];
                    let got = alpha * alpha * a - 2.0 * alpha * b;
                    assert!(
                        (got - want).abs() <= 0.01 * off[t] + 1.0,
                        "shape {k}, alpha {alpha}, frame {t}: model {got} vs recomposited {want} (base {})",
                        off[t]
                    );
                }
            }
        }
    }
}
