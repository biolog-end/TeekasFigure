// Video temporal coherence pipeline.
//
// Core idea: shapes are a living ecosystem that adapts to changing frames.
// - Shapes inherit from the previous frame (no fresh random restart per frame)
// - Shapes are ALWAYS processed in chronological (placement) order, bottom to
//   top. The first shape ever placed (often a huge one that paints the
//   background) sits at the bottom and is composited first, so every later
//   shape is evaluated against the same underlying context it had when placed.
//   Reordering would make lower shapes see a wrong background and die en masse.
// - Each shape mutates locally (small position/rotation/scale changes) and may
//   recolor in place to match the new frame's colors. Movement is penalised.
// - A shape DIES only when, even at its best low-movement position, it would
//   make its own region noticeably worse per pixel — i.e. the target pixels
//   under it changed drastically (a real scene change). Redundant shapes
//   (delta ≈ 0) and contributing shapes (delta < 0) always survive, which
//   preserves density and coherence.
//
// Linear interpolation between keyframes is implemented in this module too,
// so callers can request N intermediate frames generated purely from
// shape parameter lerp — no evolution, no GPU eval, just composition.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use super::grid_search::{GridConfig, GridSearch};
use super::motion::Motion;
use super::hill_climber::evolve_candidates;
use super::scene_cut::{lost_share, Luma};
use super::CandidateGenerator;
use crate::gpu::GpuContext;
use crate::settings::Settings;
use crate::types::CandidateParams;

/// A shape living on the canvas with memory of its previous keyframe state
/// and a stable id used to match shapes across keyframes for interpolation.
#[derive(Clone, Copy, Debug)]
pub struct PlacedShapeRecord {
    /// Stable id assigned when the shape was first placed.
    pub id: u64,
    /// Current parameters of this shape (latest keyframe).
    pub params: CandidateParams,
    /// Parameters from the PREVIOUS keyframe (for movement penalty and interpolation).
    pub prev_params: CandidateParams,
    /// `true` if this shape was created on the current keyframe — used to fade-in
    /// during interpolation instead of popping.
    pub just_born: bool,
    /// Score the shape had when it was placed (negative = improvement);
    /// `None` until its first adaptation for shapes placed without one.
    pub birth_score: Option<f32>,
}

/// Snapshot of a shape that died on the current keyframe — kept for one
/// transition so it can fade out during interpolation.
#[derive(Clone, Copy, Debug)]
struct DyingShape {
    id: u64,
    /// Parameters at the previous keyframe (where it last lived).
    params: CandidateParams,
}

/// Share of the previous frame that must be gone for the new frame to count
/// as another shot.
pub(super) const SCENE_CUT_LOST_SHARE: f32 = 0.7;

/// Search rounds per shape per keyframe; each looks closer around the best
/// fit so far.
const ADAPT_ROUNDS: u32 = 5;

/// A shape scoring less than this share of its score at birth is replaced.
const WORN_OUT_SHARE: f32 = 0.5;

/// Shapes one search may place: its winner and runners-up that cannot overlap.
const SHAPES_PER_SEARCH: usize = 2;

/// A runner-up is placed only if it scores at least this share of the winner.
const RUNNER_UP_SHARE: f32 = 0.5;

/// True when a shape no longer earns its slot. Scores are error deltas:
/// negative = improvement.
fn worn_out(birth_score: f32, score: f32) -> bool {
    birth_score < 0.0 && score > WORN_OUT_SHARE * birth_score
}

/// Video pipeline: manages the ecosystem of shapes across frames.
pub struct VideoPipeline {
    /// Ordered list of all alive shapes on the canvas (bottom to top).
    pub shapes: Vec<PlacedShapeRecord>,
    /// Shapes that died on the latest keyframe transition. Used only by
    /// `render_interpolated_frame` to fade them out smoothly. Cleared
    /// after the next keyframe transition is processed.
    dying: Vec<DyingShape>,
    /// Current keyframe index (0 for first frame).
    pub frame_index: u32,
    /// Counter for stable shape ids.
    next_id: u64,
    /// RNG for mutations.
    rng: SmallRng,
    /// Target of the latest keyframe, to match the next one against.
    previous_target: Option<Luma>,
    /// Growth already ran out of accepted shapes on the current keyframe.
    growth_converged: bool,
    /// New shapes come from grid search instead of the evolution.
    pub use_grid: bool,
    /// Shapes first ride along with the motion under them, then adapt.
    pub use_flow: bool,
    /// Scores of the current canvas; laid out by the first search after the
    /// canvas changed outside of it.
    grid: Option<GridSearch>,
    /// Overrides the scene-cut detector for the next keyframe.
    #[cfg(test)]
    pub cut_override: Option<bool>,
    /// Detector reading of the latest keyframe.
    #[cfg(test)]
    pub lost_share: f32,
}

impl VideoPipeline {
    pub fn new() -> Self {
        Self {
            shapes: Vec::new(),
            dying: Vec::new(),
            frame_index: 0,
            next_id: 0,
            rng: SmallRng::from_entropy(),
            previous_target: None,
            growth_converged: false,
            use_grid: false,
            use_flow: false,
            grid: None,
            #[cfg(test)]
            cut_override: None,
            #[cfg(test)]
            lost_share: 0.0,
        }
    }

    /// Record a shape placed by the hill climber during keyframe generation.
    pub fn record_placed_shape(&mut self, params: CandidateParams) {
        let id = self.next_id;
        self.next_id += 1;
        self.shapes.push(PlacedShapeRecord {
            id,
            params,
            prev_params: params,             // First keyframe: prev = current
            just_born: self.frame_index > 0, // newborn on subsequent keyframes → fade in
            birth_score: None,
        });
    }

    /// Adapt all shapes to a new target frame.
    ///
    /// Shapes are processed in CHRONOLOGICAL (placement) order, bottom to top.
    /// The canvas is cleared once, then for each shape, in order:
    ///   1. The canvas currently holds every shape BELOW this one (already
    ///      adapted this frame), exactly the context this shape had when first
    ///      placed. We never reorder, so an early huge "background" shape is
    ///      always laid down first and the shapes above it keep their footing.
    ///   2. We try the unchanged shape and `mutations_per_shape` small local
    ///      mutations (tiny position/rotation/scale shift), then `ADAPT_ROUNDS`
    ///      - 1 more rounds of ever smaller mutations of the best one. By default the
    ///      shape's COLOR is preserved — only geometry adapts. If the
    ///      `video_recolor` setting is on, we also add a recolor-in-place
    ///      candidate and let mutations resample the new frame's colors.
    ///      Every candidate is scored only on the pixels the shapes above it
    ///      leave visible (where they stood on the previous keyframe), so a
    ///      shape is judged by what it adds to the final picture.
    ///   3. Movement is chosen by minimising (raw GPU delta + movement penalty),
    ///      with the penalty measured from the shape's CURRENT position this
    ///      keyframe (with `use_flow`, from where the motion under it carries
    ///      it), so the shape drifts to its best nearby fit without jumping
    ///      and following the picture costs nothing.
    ///   4. LIFE/DEATH is decided on the chosen candidate's per-pixel delta
    ///      (raw delta / footprint area). Improving (<0) and redundant (≈0)
    ///      shapes always live; a shape dies only when even its best low-
    ///      movement spot worsens its own region beyond `scene_change_tolerance`
    ///      (the target under it changed drastically — a real scene change),
    ///      or, unless `fewer_replacements` is on, when it is `worn_out`: it kept
    ///      less than `WORN_OUT_SHARE` of the improvement it was placed for.
    ///   5. On death the shape is REBORN: a brand-new shape is created through
    ///      the FULL evolutionary cycle (batch_size random population →
    ///      num_generations × keep top survival_rate + breed children_per_parent),
    ///      identical to first-frame placement. It is injected to keep
    ///      population/density constant, fading in over interpolation. If even
    ///      the best evolved shape can't meet the tolerance, the gap is left.
    ///   6. Living/reborn shapes are composited immediately so the next (higher)
    ///      shape is evaluated against the up-to-date canvas.
    ///
    /// A scene cut skips all of this: every shape fades out and the canvas is
    /// left empty for `grow_population`.
    ///
    /// Returns the number of shapes that died without an immediate replacement.
    pub fn adapt_to_new_frame(
        &mut self,
        gpu: &GpuContext,
        generator: &mut CandidateGenerator,
        settings: &Settings,
        masks: &[super::visibility::AlphaMask],
    ) -> u32 {
        self.frame_index += 1;
        // The previous keyframe's "dying" set is no longer needed — those
        // shapes already faded out during the last interpolation segment.
        self.dying.clear();
        // Newborn flags from the previous keyframe are now stale.
        for s in self.shapes.iter_mut() {
            s.just_born = false;
        }

        self.growth_converged = false;
        self.grid = None;
        let target = Luma::from_rgba(generator.target_pixels(), gpu.canvas_size);
        let lost = self
            .previous_target
            .as_ref()
            .map_or(0.0, |previous| lost_share(previous, &target));
        let motion = match &self.previous_target {
            Some(previous) if self.use_flow && lost <= SCENE_CUT_LOST_SHARE => {
                Some(Motion::between(previous, &target))
            }
            _ => None,
        };
        self.previous_target = Some(target);
        let scene_cut = lost > SCENE_CUT_LOST_SHARE;
        #[cfg(test)]
        let scene_cut = {
            self.lost_share = lost;
            self.cut_override.unwrap_or(scene_cut)
        };
        if scene_cut {
            // Another shot: nothing on the canvas is worth adapting. Every
            // shape fades out and `grow_population` solves the frame afresh.
            log::info!("Scene cut ({:.0}% of the previous frame is gone)", lost * 100.0);
            gpu.clear_canvas();
            self.dying = self
                .shapes
                .drain(..)
                .map(|shape| DyingShape {
                    id: shape.id,
                    params: shape.params,
                })
                .collect();
            gpu.control
                .placed
                .store(0, std::sync::atomic::Ordering::Relaxed);
            return self.dying.len() as u32;
        }

        let mutations_per_shape = settings.mutations_per_shape;

        // Where each shape lands riding along with the motion under it. Shapes
        // above are expected there too, so the cover map follows them.
        let anchors: Vec<CandidateParams> = self
            .shapes
            .iter()
            .map(|s| {
                let current = s.params;
                motion
                    .as_ref()
                    .and_then(|m| m.under(&current, masks.get(current.shape_index as usize)?))
                    .map_or(current, |[dx, dy]| CandidateParams {
                        x: (current.x + dx).clamp(0.0, gpu.canvas_size.0 as f32 - 1.0),
                        y: (current.y + dy).clamp(0.0, gpu.canvas_size.1 as f32 - 1.0),
                        ..current
                    })
            })
            .collect();
        gpu.upload_cover(&super::visibility::cover_map(gpu.canvas_size, masks, &anchors));
        // Copies that the evaluation scores as `layer` of the cover map.
        let on_layer = |candidates: &[CandidateParams], layer: f32| -> Vec<CandidateParams> {
            candidates
                .iter()
                .map(|c| {
                    let mut c = *c;
                    c.cover_layer = layer;
                    c
                })
                .collect()
        };

        // Clear the canvas once. We rebuild it in chronological order as we
        // decide each shape's fate, so each shape's GPU delta is measured
        // against the correct underlying layers (those placed before it).
        gpu.clear_canvas();

        // IMPORTANT: iterate in placement (chronological) order. `old_shapes`
        // preserves that order; we never sort. Survivors keep their relative
        // order so the stacking (and thus the background built by early big
        // shapes) stays intact across frames.
        let old_shapes = std::mem::take(&mut self.shapes);
        let mut survivors: Vec<PlacedShapeRecord> = Vec::with_capacity(old_shapes.len());
        let mut dead_count: u32 = 0;

        for (index, record) in old_shapes.into_iter().enumerate() {
            if !gpu.control.checkpoint() {
                return 0;
            }
            let current = record.params;
            let anchor = anchors[index];
            let layer = (index + 1) as f32;

            // Build the adaptation candidate set:
            //   [0] (only when `video_recolor` is on) recolor-in-place: same
            //       transform, color resampled from the NEW frame, zero movement
            //       penalty — lets a shape refresh its colour for free.
            //   the shape at its anchor (zero movement penalty), and where it
            //       stood if the motion moved the anchor away.
            //   N small local mutations around the anchor (tiny
            //       move/rotate/scale; color is kept unless `video_recolor` is on).
            //
            // By default a shape KEEPS its original colour for the whole video
            // and only its geometry adapts — auto recolouring tends to wash detail out.
            let mut candidates: Vec<CandidateParams> =
                Vec::with_capacity(mutations_per_shape as usize + 2);
            if settings.video_recolor && !two_tone(&current) {
                candidates.push(recolor_in_place(&anchor, generator));
            }
            candidates.push(anchor);
            if anchor.x != current.x || anchor.y != current.y {
                candidates.push(current);
            }
            for _ in 0..mutations_per_shape {
                candidates.push(self.create_local_mutation(
                    &anchor,
                    gpu.canvas_size,
                    generator,
                    settings,
                    1.0,
                ));
            }

            // Evaluate all candidates on the GPU against the current canvas
            // (which holds all shapes below this one), on the pixels no shape
            // above covers. `scores[i]` is the delta
            // error of adding candidate i: negative = improves, ~0 = redundant,
            // positive = worsens — all measured in the correct chronological
            // context.
            let scores = gpu.evaluate_candidates(&on_layer(&candidates, layer));
            if !gpu.control.checkpoint() {
                return 0;
            }

            // Choose MOVEMENT by (delta + movement penalty). The penalty is
            // measured from the anchor — where the shape stands, or where the
            // motion under it carries it — so following the picture (and
            // recolour-in-place) costs nothing and only a real payoff makes a
            // shape drift. `prev_params` would charge a shape again for motion
            // it already made on the previous keyframe.
            let mut best_idx = 0usize;
            let mut best_penalized = f32::MAX;
            for (i, &score) in scores.iter().enumerate().take(candidates.len()) {
                let penalty = self.movement_penalty(&anchor, &candidates[i], settings);
                let penalized = score + penalty;
                if penalized < best_penalized {
                    best_penalized = penalized;
                    best_idx = i;
                }
            }

            let mut chosen = candidates[best_idx];
            let mut chosen_raw = scores.get(best_idx).copied().unwrap_or(f32::INFINITY);

            // Further rounds search ever closer around the best fit so far.
            for round in 1..ADAPT_ROUNDS {
                let reach = 0.5f32.powi(round as i32);
                let mut refined = vec![chosen];
                for _ in 0..mutations_per_shape {
                    refined.push(self.create_local_mutation(
                        &chosen,
                        gpu.canvas_size,
                        generator,
                        settings,
                        reach,
                    ));
                }
                let scores = gpu.evaluate_candidates(&on_layer(&refined, layer));
                if !gpu.control.checkpoint() {
                    return 0;
                }
                for (candidate, &score) in refined.iter().zip(&scores) {
                    let penalized = score + self.movement_penalty(&anchor, candidate, settings);
                    if penalized < best_penalized {
                        best_penalized = penalized;
                        chosen = *candidate;
                        chosen_raw = score;
                    }
                }
            }

            // LIFE/DEATH — density-preserving.
            //
            // Normalise the chosen candidate's raw delta by its footprint area
            // to get a mean per-pixel delta comparable across huge background
            // shapes and tiny detail shapes:
            //
            //   mean_delta < 0   → shape still improves the frame  → LIVE
            //   mean_delta ≈ 0   → redundant but harmless          → LIVE
            //   mean_delta > tol → even its best spot now worsens  → DIE → REBIRTH
            //
            // The last case is a real scene change: the target pixels under the
            // shape changed so much that not even a recolour or a small move can
            // make it fit. Plain deletion would slowly thin the canvas out and
            // wash later frames to the background, so the shape dies AND a fresh
            // shape is born in its place to fill the gap, keeping population/density
            // constant. The newcomer then adapts over the following frames.
            let area = footprint_area(&chosen, gpu.canvas_size, gpu.shape_resolution).max(1);
            let mean_delta = chosen_raw / area as f32;
            // A shape that lost most of what it was placed for gives its slot
            // to a fresh one, even if it does no harm.
            let birth_score = record.birth_score.unwrap_or(chosen_raw);
            let scene_changed = mean_delta > settings.scene_change_tolerance
                || (!settings.fewer_replacements && worn_out(birth_score, chosen_raw));

            if !scene_changed {
                // Shape lives — composite immediately so the next (higher)
                // shape is evaluated against the up-to-date canvas.
                gpu.composite_shape(&chosen);

                survivors.push(PlacedShapeRecord {
                    id: record.id,
                    params: chosen,
                    prev_params: current, // remember where we were last keyframe
                    just_born: false,
                    birth_score: Some(birth_score),
                });
            } else {
                // Scene changed under this shape — it can no longer match the
                // target here. It fades out during interpolation and a freshly
                // EVOLVED shape is born to replace it in pass 2 below (so we
                // keep evaluating remaining shapes against a stable canvas
                // first, then refill all gaps against the finished survivor
                // canvas).
                self.dying.push(DyingShape {
                    id: record.id,
                    params: current,
                });
                dead_count += 1;
            }
        }

        self.shapes = survivors;

        // REBIRTH (pass 2) — replace every dead shape with a brand-new shape
        // that goes through the FULL evolutionary cycle, exactly like a shape
        // placed on the first frame: a `batch_size` random population, then
        // `num_generations` rounds of (keep top `survival_rate` → breed
        // `children_per_parent` mutated children). The evolution naturally
        // gravitates to the highest-error regions — i.e. the gaps the dead
        // shapes left — so density/detail is rebuilt instead of decaying.
        //
        // Each winner is composited immediately so the next rebirth sees an
        // up-to-date canvas and targets the next-worst gap.
        let mut found: Vec<(CandidateParams, f32)> = Vec::new();
        for placed in 0..dead_count {
            if !gpu.control.checkpoint() {
                return dead_count;
            }
            if found.is_empty() {
                found = self.search(gpu, generator, settings, dead_count - placed);
                found.reverse();
            }
            let Some((reborn, score)) = found.pop() else {
                break;
            };

            // Accept the newcomer on the same per-pixel basis as the life test:
            // it must bring its region within `scene_change_tolerance`. (With a
            // negative tolerance this means it must strictly improve.) If even
            // the best evolved shape can't clear the bar, the canvas is already
            // good everywhere and further attempts won't help — stop early.
            let area = footprint_area(&reborn, gpu.canvas_size, gpu.shape_resolution).max(1);
            let mean_delta = score / area as f32;
            if mean_delta <= settings.scene_change_tolerance {
                self.place_new(gpu, &reborn);
                let id = self.next_id;
                self.next_id += 1;
                self.shapes.push(PlacedShapeRecord {
                    id,
                    params: reborn,
                    prev_params: reborn, // newborn: no motion, fade-in only
                    just_born: true,
                    birth_score: Some(score),
                });
            } else {
                break;
            }
        }

        gpu.control.placed.store(
            self.shapes.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        dead_count
    }

    /// Grow the population toward `max_shapes` by evolving brand-new shapes,
    /// exactly the way the hill climber fills the canvas on the first frame.
    ///
    /// Without this, a frame that started nearly empty (e.g. a black opening
    /// frame where the climber placed a single shape and then converged) would
    /// keep that tiny population *forever*: `adapt_to_new_frame` only nudges the
    /// existing shapes and replaces the ones that die, it never adds NET-new
    /// detail. So as soon as real content appears later in the clip there are
    /// no shapes available to represent it. This pass closes that gap.
    ///
    /// Each newcomer goes through the FULL evolutionary cycle
    /// (`evolve_best_candidate`) and is accepted on the SAME criterion the hill
    /// climber uses:
    ///   * if `use_min_improvement` is on, only a shape whose best score beats
    ///     `min_improvement` (i.e. it improves the frame enough) is kept;
    ///   * otherwise every evolved shape is added until the population reaches
    ///     `max_shapes`.
    /// A run of `max_rejections` consecutive non-improving candidates stops the
    /// growth early for this frame, mirroring the climber's convergence test —
    /// so an still-mostly-empty frame adds little or nothing, and a busy frame
    /// fills right up to `max_shapes`.
    ///
    /// New shapes are flagged `just_born` so they fade in over interpolation,
    /// and each is composited immediately so the next evolution targets the
    /// next-worst remaining gap. Returns the number of shapes added.
    pub fn grow_population(
        &mut self,
        gpu: &GpuContext,
        generator: &mut CandidateGenerator,
        settings: &Settings,
    ) -> u32 {
        let mut added: u32 = 0;
        let mut consecutive_rejections: u32 = 0;

        // Pruning hidden shapes leaves the picture as it was, so a frame that
        // already rejected `max_rejections` shapes in a row would do so again.
        while (self.shapes.len() as u32) < settings.max_shapes && !self.growth_converged {
            if !gpu.control.checkpoint() {
                break;
            }
            // Converged for this frame: too many candidates in a row failed to
            // improve it enough, so further attempts won't help.
            if consecutive_rejections >= settings.max_rejections {
                self.growth_converged = true;
                break;
            }

            // Full evolution against the up-to-date canvas.
            let vacant = settings.max_shapes - self.shapes.len() as u32;
            let found = self.search(gpu, generator, settings, vacant);
            if found.is_empty() {
                break;
            }

            // Accept on the climber's criterion: when min-improvement gating is
            // on, the candidate must actually improve the frame; otherwise we
            // keep filling toward max_shapes unconditionally.
            let before = added;
            for (candidate, score) in found {
                if settings.use_min_improvement && score >= settings.min_improvement {
                    break;
                }
                self.place_new(gpu, &candidate);
                let id = self.next_id;
                self.next_id += 1;
                self.shapes.push(PlacedShapeRecord {
                    id,
                    params: candidate,
                    prev_params: candidate, // newborn: no motion, fade-in only
                    just_born: true,
                    birth_score: Some(score),
                });
                added += 1;
            }
            if added > before {
                gpu.control.placed.store(
                    self.shapes.len() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                consecutive_rejections = 0;
            } else {
                consecutive_rejections += 1;
            }
            gpu.control.rejections.store(
                u64::from(consecutive_rejections),
                std::sync::atomic::Ordering::Relaxed,
            );
        }

        added
    }

    /// Counts this population's recolored mobs against `max_dyed_share`.
    pub fn limit_dyed(&self, generator: &mut CandidateGenerator) {
        generator.limit_dyed(self.shapes.iter().map(|s| &s.params));
    }

    /// One search against the current canvas for up to `wanted` shapes, best
    /// first.
    fn search(
        &mut self,
        gpu: &GpuContext,
        generator: &mut CandidateGenerator,
        settings: &Settings,
        wanted: u32,
    ) -> Vec<(CandidateParams, f32)> {
        if !self.use_grid {
            return self.evolve_shapes(gpu, generator, settings, wanted);
        }
        let config = GridConfig::default();
        let grid = self
            .grid
            .get_or_insert_with(|| GridSearch::new(gpu, settings, &config));
        grid.best(gpu, settings, &config).into_iter().collect()
    }

    /// Composite a newly found shape; the grid rescores what it touched.
    fn place_new(&mut self, gpu: &GpuContext, shape: &CandidateParams) {
        match &mut self.grid {
            Some(grid) => {
                grid.place(gpu, shape);
            }
            None => gpu.composite_shape(shape),
        }
    }

    /// The winner of one evolution and the runners-up worth placing next to it.
    fn evolve_shapes(
        &mut self,
        gpu: &GpuContext,
        generator: &mut CandidateGenerator,
        settings: &Settings,
        wanted: u32,
    ) -> Vec<(CandidateParams, f32)> {
        let limit = SHAPES_PER_SEARCH.min(wanted as usize);
        self.limit_dyed(generator);
        let mut found = evolve_candidates(gpu, generator, settings, &mut self.rng, limit);
        if let Some(best) = found.first().map(|winner| winner.1) {
            found.retain(|(_, score)| *score == best || *score <= RUNNER_UP_SHARE * best);
        }
        generator.keep_dyed_within_limit(&mut found);
        found
    }

    /// Drop shapes whose visible footprint is empty — fully covered by later
    /// shapes — and evolve replacements into the freed slots, repeating until
    /// nothing is hidden or we hit `max_passes`. Called after each completed
    /// keyframe when `efficient_figure_usage` is on. For Minecraft/scene
    /// export a hidden mob is pure overhead at playback time.
    ///
    /// Returns the total number of hidden shapes removed across all passes.
    pub fn prune_hidden_and_regrow(
        &mut self,
        gpu: &GpuContext,
        generator: &mut CandidateGenerator,
        settings: &Settings,
        masks: &[super::visibility::AlphaMask],
        max_passes: u32,
    ) -> u32 {
        let mut total_removed: u32 = 0;
        for _ in 0..max_passes {
            if !gpu.control.checkpoint() {
                break;
            }
            // Scan at a coarse resolution: for the "is this shape visible at
            // all?" test this is plenty, and the scan runs ~16× faster.
            let params: Vec<CandidateParams> =
                self.shapes.iter().map(|s| s.params).collect();
            let hidden = super::visibility::find_hidden_shapes(
                gpu.canvas_size,
                masks,
                &params,
                4,
            );
            if hidden.is_empty() {
                break;
            }
            // `hidden` is top-to-bottom (descending indices), so removing in
            // that order never shifts earlier indices.
            for &i in &hidden {
                self.shapes.remove(i);
            }
            self.grid = None;
            total_removed = total_removed.saturating_add(hidden.len() as u32);

            // Rebuild the canvas without the dead shapes before regrowth so
            // the climber evaluates replacements against the correct context.
            self.rebuild_canvas(gpu);
            gpu.control.placed.store(
                self.shapes.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );

            // Fill freed slots with freshly evolved shapes, exactly the way
            // keyframe rebirth does.
            let added = self.grow_population(gpu, generator, settings);
            if added == 0 {
                // Nothing new can be placed — further passes won't help.
                break;
            }
        }
        total_removed
    }

    /// Rebuild the canvas from scratch using the current ordered shape list.
    /// Useful before the hill climber starts filling vacancies, so that it
    /// evaluates new candidates against the up-to-date canvas state.
    pub fn rebuild_canvas(&self, gpu: &GpuContext) {
        gpu.clear_canvas();
        for record in &self.shapes {
            if !gpu.control.checkpoint() {
                return;
            }
            gpu.composite_shape(&record.params);
        }
    }

    /// Render an intermediate frame by linearly interpolating each shape's
    /// parameters between the previous keyframe (`prev_params`) and the
    /// current keyframe (`params`). Newborn shapes fade in (alpha 0→full),
    /// dying shapes fade out (alpha full→0). No GPU evaluation, no evolution.
    ///
    /// `t` ∈ (0, 1): 0.0 ≈ previous keyframe, 1.0 ≈ current keyframe.
    pub fn render_interpolated_frame(&self, gpu: &GpuContext, t: f32) {
        gpu.clear_canvas();
        for (_, params) in self.interpolated_shapes(t) {
            if !gpu.control.checkpoint() {
                return;
            }
            gpu.composite_shape(&params);
        }
    }

    /// Use precisely the same parameters/order for scene export and rendering.
    /// Dying shapes retain their IDs for the last interpolated transition.
    pub fn interpolated_shapes(&self, t: f32) -> impl Iterator<Item = (u64, CandidateParams)> + '_ {
        let t = t.clamp(0.0, 1.0);
        let dying = self.dying.iter().filter_map(move |d| {
            let mut p = d.params;
            p.alpha = (p.alpha * (1.0 - t)).max(0.0);
            (p.alpha > 0.001).then_some((d.id, p))
        });
        let alive = self.shapes.iter().filter_map(move |s| {
            let mut p = lerp_params(&s.prev_params, &s.params, t);
            if s.just_born {
                p.alpha = (p.alpha * t).max(0.0);
                if p.alpha < 0.001 {
                    return None;
                }
            }
            Some((s.id, p))
        });
        dying.chain(alive)
    }

    /// Create a small local mutation of a shape.
    /// Changes are intentionally small to maintain temporal coherence.
    fn create_local_mutation(
        &mut self,
        parent: &CandidateParams,
        canvas_size: (u32, u32),
        generator: &mut CandidateGenerator,
        settings: &Settings,
        reach: f32,
    ) -> CandidateParams {
        let (cw, ch) = canvas_size;

        // Position: very small shift (±3% of canvas — keeps shapes local)
        let dx = self.rng.gen_range(-(cw as f32 * 0.03)..=(cw as f32 * 0.03)) * reach;
        let dy = self.rng.gen_range(-(ch as f32 * 0.03)..=(ch as f32 * 0.03)) * reach;
        let new_x = (parent.x + dx).clamp(0.0, (cw - 1) as f32);
        let new_y = (parent.y + dy).clamp(0.0, (ch - 1) as f32);

        // Rotation: tiny change (±0.15 radians ≈ ±8.5 degrees)
        let new_rotation = if settings.evolve_rotation {
            let dr = self.rng.gen_range(-0.15_f32..=0.15) * reach;
            (parent.rotation + dr).rem_euclid(std::f32::consts::TAU)
        } else {
            0.0
        };

        // Scale: very small change (±10%) on the X axis.
        let scale_factor = 1.0 + self.rng.gen_range(-0.1_f32..=0.1) * reach;
        let new_scale = (parent.scale * scale_factor).clamp(settings.scale_min, settings.scale_max);
        // Y axis: mutated independently when non-uniform scaling is enabled so a
        // shape can gently stretch/squash across frames; otherwise it tracks X.
        let new_scale_y = if settings.evolve_non_uniform_scale {
            let scale_factor_y = self.rng.gen_range(0.9_f32..=1.1);
            (parent.scale_y * scale_factor_y).clamp(settings.scale_min, settings.scale_max)
        } else {
            new_scale
        };

        // Alpha: tiny change (±0.05) or fixed if evolve_opacity is off
        let new_alpha = if settings.evolve_opacity {
            let da = self.rng.gen_range(-0.05_f32..=0.05);
            (parent.alpha + da).clamp(0.1, 1.0)
        } else {
            1.0
        };

        // Color: by default a shape KEEPS its original color across the whole
        // video — only its geometry (position/rotation/scale) adapts. Auto
        // recoloring to the new frame is opt-in via `video_recolor`, since it
        // tends to wash detail out to flat colours.
        let (r, g, b) = if settings.video_recolor && !two_tone(parent) {
            generator.sample_color_at(new_x as u32, new_y as u32)
        } else {
            (parent.r, parent.g, parent.b)
        };

        // Hue/saturation: tiny nudges in real-color mode with the matching
        // toggle on, so the palette can drift to track the new frame; otherwise
        // the parent's neutral value is preserved.
        let new_hue_shift = if settings.evolve_hue {
            let dh = self.rng.gen_range(-0.02_f32..=0.02);
            (parent.hue_shift + dh).rem_euclid(1.0)
        } else {
            parent.hue_shift
        };
        let new_saturation_scale = if settings.evolve_saturation {
            let sf = self.rng.gen_range(0.95_f32..=1.05);
            (parent.saturation_scale * sf).clamp(0.0, 2.0)
        } else {
            parent.saturation_scale
        };

        let new_brightness_scale = if settings.evolve_brightness {
            let bf = self.rng.gen_range(0.95_f32..=1.05);
            (parent.brightness_scale * bf).clamp(0.2, 2.0)
        } else {
            parent.brightness_scale
        };

        CandidateParams {
            shape_index: parent.shape_index,
            x: new_x,
            y: new_y,
            rotation: new_rotation,
            scale: new_scale,
            r,
            g,
            b,
            alpha: new_alpha,
            scale_y: new_scale_y,
            use_original_color: parent.use_original_color,
            hue_shift: new_hue_shift,
            saturation_scale: new_saturation_scale,
            brightness_scale: new_brightness_scale,
            cover_layer: 0.0,
            pattern_color: parent.pattern_color,
        }
    }

    /// Calculate movement penalty based on how far a shape moved from its previous position.
    /// Uses both position distance AND scale/rotation change.
    /// Higher penalty = shape moved too much = discouraged.
    fn movement_penalty(
        &self,
        prev: &CandidateParams,
        current: &CandidateParams,
        settings: &Settings,
    ) -> f32 {
        // Position distance (in pixels).
        let dx = current.x - prev.x;
        let dy = current.y - prev.y;
        let pos_dist = (dx * dx + dy * dy).sqrt();

        // Scale change (ratio).
        let scale_ratio = if prev.scale > 0.001 {
            (current.scale / prev.scale - 1.0).abs()
        } else {
            0.0
        };

        // Rotation change (in radians, wrapped to [0, π]).
        let rot_diff = (current.rotation - prev.rotation).abs();
        let rot_diff = rot_diff.min(std::f32::consts::TAU - rot_diff);

        // Combined penalty: position is most important, scale and rotation less so.
        let penalty = pos_dist + scale_ratio * 50.0 + rot_diff * 10.0;

        settings.displacement_weight * penalty
    }
}

/// Two-tone brushes carry vanilla dyes in their tint, kept for the shape's life.
fn two_tone(shape: &CandidateParams) -> bool {
    shape.use_original_color > 1.5
}

/// Produce a copy of a shape with identical geometry but its colour resampled
/// from the (new) target frame at its current centre. This lets a stationary
/// shape refresh its colour for free (no movement penalty) as the video's
/// content shifts, which is what prevents slow colour drift / wash-out in
/// regions that barely move between frames.
pub fn recolor_in_place(
    shape: &CandidateParams,
    generator: &CandidateGenerator,
) -> CandidateParams {
    let (r, g, b) = generator.sample_color_at(shape.x as u32, shape.y as u32);
    CandidateParams { r, g, b, ..*shape }
}

/// Estimate the on-canvas footprint of a shape in pixels: the area of the
/// shape's bounding square (scale × shape_resolution)², clipped to the canvas.
///
/// This matches the region the GPU MSE evaluator iterates over (a conservative
/// box around the rotated shape), so dividing the raw delta by this area yields
/// a mean per-pixel delta that is comparable across shapes of any size. The
/// rotation-AABB inflation cancels out when we use the same measure for the
/// life/death threshold, so a simple side² estimate is sufficient and stable.
pub fn footprint_area(
    shape: &CandidateParams,
    canvas_size: (u32, u32),
    shape_resolution: u32,
) -> u32 {
    // Use both axes so stretched/squashed shapes (non-uniform scaling) report a
    // realistic footprint; for uniform shapes scale_y == scale so this reduces
    // to a plain side² estimate.
    let side_x = (shape.scale * shape_resolution as f32).abs();
    let side_y = (shape.scale_y * shape_resolution as f32).abs();
    let area = (side_x * side_y).round();
    let canvas_area = (canvas_size.0 as f32) * (canvas_size.1 as f32);
    // Clamp into [1, canvas_area] and convert safely to u32.
    area.clamp(1.0, canvas_area.max(1.0)) as u32
}

/// Linearly interpolate every numeric field of two candidate params.
/// `shape_index` is taken from `b` (the current keyframe) since shapes keep
/// their texture and tint across frames anyway. `cover_layer` stays zero.
pub fn lerp_params(a: &CandidateParams, b: &CandidateParams, t: f32) -> CandidateParams {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;

    // Rotation needs special care so we take the shortest arc instead of
    // spinning the long way round when `b.rotation` wraps past 2π.
    let mut da = b.rotation - a.rotation;
    let tau = std::f32::consts::TAU;
    if da > std::f32::consts::PI {
        da -= tau;
    } else if da < -std::f32::consts::PI {
        da += tau;
    }
    let rot = (a.rotation + da * t).rem_euclid(tau);

    CandidateParams {
        shape_index: b.shape_index,
        x: a.x * inv + b.x * t,
        y: a.y * inv + b.y * t,
        rotation: rot,
        scale: a.scale * inv + b.scale * t,
        r: a.r * inv + b.r * t,
        g: a.g * inv + b.g * t,
        b: a.b * inv + b.b * t,
        alpha: a.alpha * inv + b.alpha * t,
        scale_y: a.scale_y * inv + b.scale_y * t,
        use_original_color: b.use_original_color,
        hue_shift: a.hue_shift * inv + b.hue_shift * t,
        saturation_scale: a.saturation_scale * inv + b.saturation_scale * t,
        brightness_scale: a.brightness_scale * inv + b.brightness_scale * t,
        cover_layer: 0.0,
        pattern_color: b.pattern_color,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires GPU; with flow, shapes follow a panning picture"]
    fn shapes_ride_along_with_a_pan() {
        let (w, h) = (96u32, 64u32);
        let frame = |shift: f32| -> Vec<u8> {
            (0..w * h)
                .flat_map(|p| {
                    let (x, y) = ((p % w) as f32 - shift, (p / w) as f32);
                    let v = (128.0 + 100.0 * (x / 7.0).sin() * (y / 9.0).cos()) as u8;
                    [v, 255 - v, 128, 255]
                })
                .collect()
        };
        let settings = Settings {
            shape_resolution: 16,
            max_texture_size: w,
            scale_min: 0.5,
            scale_max: 1.5,
            max_shapes: 20,
            evolve_rotation: false,
            use_min_improvement: false,
            ..Settings::default()
        };
        let square = crate::types::ShapeLayer { pixels: vec![255; 16 * 16 * 4] };
        let masks = super::super::visibility::build_masks(std::slice::from_ref(&square), 16);
        let gpu = GpuContext::new(&frame(0.0), (w, h), &[square], &settings).unwrap();
        let mut generator = CandidateGenerator::new(settings.clone(), frame(0.0), (w, h));
        let mut climber = super::super::HillClimber::new();
        let mut pipeline = VideoPipeline::new();
        pipeline.use_flow = true;
        while let crate::types::StepResult::Accepted(shape) =
            climber.step(&gpu, &mut generator, &settings)
        {
            pipeline.record_placed_shape(shape);
        }
        // The first keyframe only records the target the next one moves from.
        pipeline.adapt_to_new_frame(&gpu, &mut generator, &settings, &masks);

        let next = frame(8.0);
        gpu.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &gpu.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &next,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let mut generator = CandidateGenerator::new(settings.clone(), next, (w, h));
        pipeline.adapt_to_new_frame(&gpu, &mut generator, &settings, &masks);
        let moves: Vec<f32> = pipeline
            .shapes
            .iter()
            .filter(|s| !s.just_born && s.params.x > 12.0 && s.params.x < w as f32 - 12.0)
            .map(|s| s.params.x - s.prev_params.x)
            .collect();
        assert!(moves.len() >= 5, "{} shapes survived inside", moves.len());
        let mean = moves.iter().sum::<f32>() / moves.len() as f32;
        assert!((mean - 8.0).abs() < 3.0, "shapes moved {mean} px on average: {moves:?}");
    }

    #[test]
    #[ignore = "requires GPU; grid births keep the grid's scores in step with the canvas"]
    fn grid_births_keep_scores_current() {
        let side = 48u32;
        let mut settings = Settings {
            shape_resolution: 16,
            max_texture_size: side,
            scale_min: 0.5,
            scale_max: 3.0,
            max_shapes: 8,
            use_min_improvement: false,
            ..Settings::default()
        };
        let frame = |shift: u32| -> Vec<u8> {
            (0..side * side)
                .flat_map(|p| [((p % side + shift) * 5) as u8, (p / side * 5) as u8, 128, 255])
                .collect()
        };
        let triangle = crate::types::ShapeLayer {
            pixels: (0..16 * 16)
                .flat_map(|p| [255, 255, 255, if p % 16 >= p / 16 { 255 } else { 0 }])
                .collect(),
        };
        let masks = super::super::visibility::build_masks(std::slice::from_ref(&triangle), 16);
        let mut gpu = GpuContext::new(&frame(0), (side, side), &[triangle], &settings).unwrap();
        gpu.solve_colors = true;

        let mut generator = CandidateGenerator::new(settings.clone(), frame(0), (side, side));
        let mut climber = super::super::HillClimber::new();
        climber.use_grid = true;
        let mut pipeline = VideoPipeline::new();
        pipeline.use_grid = true;
        while let crate::types::StepResult::Accepted(shape) =
            climber.step(&gpu, &mut generator, &settings)
        {
            pipeline.record_placed_shape(shape);
        }
        assert_eq!(pipeline.shapes.len(), 8);

        // The next keyframe moves the picture and has room for more shapes.
        settings.max_shapes = 16;
        let next = frame(3);
        gpu.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &gpu.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &next,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * side),
                rows_per_image: Some(side),
            },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        );
        let mut generator = CandidateGenerator::new(settings.clone(), next, (side, side));
        pipeline.adapt_to_new_frame(&gpu, &mut generator, &settings, &masks);
        assert!(pipeline.grow_population(&gpu, &mut generator, &settings) > 0);
        assert_eq!(pipeline.shapes.len(), 16);

        let config = GridConfig::default();
        let cached = pipeline.grid.as_ref().expect("births laid out a grid").scores().to_vec();
        let fresh = GridSearch::new(&gpu, &settings, &config);
        for (index, (&cached, &now)) in cached.iter().zip(fresh.scores()).enumerate() {
            assert!(
                (cached - now).abs() <= 1e-3 * now.abs().max(1.0),
                "point {index}: cached {cached}, now {now}"
            );
        }
    }

    fn p(x: f32, y: f32, rot: f32, scale: f32, alpha: f32) -> CandidateParams {
        CandidateParams {
            shape_index: 0,
            x,
            y,
            rotation: rot,
            scale,
            r: 0.0,
            g: 0.0,
            b: 0.0,
            alpha,
            scale_y: scale,
            use_original_color: 0.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        }
    }

    #[test]
    fn lerp_endpoints() {
        let a = p(0.0, 0.0, 0.0, 1.0, 1.0);
        let b = p(10.0, 20.0, 1.0, 2.0, 0.5);
        let r0 = lerp_params(&a, &b, 0.0);
        assert!((r0.x - a.x).abs() < 1e-5);
        assert!((r0.y - a.y).abs() < 1e-5);
        let r1 = lerp_params(&a, &b, 1.0);
        assert!((r1.x - b.x).abs() < 1e-5);
        assert!((r1.scale - b.scale).abs() < 1e-5);
    }

    #[test]
    fn lerp_midpoint_position() {
        let a = p(0.0, 0.0, 0.0, 1.0, 1.0);
        let b = p(10.0, 20.0, 0.0, 1.0, 1.0);
        let r = lerp_params(&a, &b, 0.5);
        assert!((r.x - 5.0).abs() < 1e-5);
        assert!((r.y - 10.0).abs() < 1e-5);
    }

    #[test]
    fn lerp_rotation_short_arc() {
        // From 0.1 rad to (TAU - 0.1) rad — short arc goes the "negative"
        // direction (~0.2 rad), not ~6.08 rad.
        let a = p(0.0, 0.0, 0.1, 1.0, 1.0);
        let b_rot = std::f32::consts::TAU - 0.1;
        let b = p(0.0, 0.0, b_rot, 1.0, 1.0);
        let r = lerp_params(&a, &b, 0.5);
        // Expected midpoint along short arc ≈ 0.0 (or TAU, both equivalent
        // mod TAU). Distance from 0.0 along the circle should be tiny.
        let tau = std::f32::consts::TAU;
        let dist = r.rotation.min(tau - r.rotation);
        assert!(
            dist < 0.05,
            "midpoint rotation took the long way: {}",
            r.rotation
        );
    }

    #[test]
    fn lerp_clamps_t() {
        let a = p(0.0, 0.0, 0.0, 1.0, 1.0);
        let b = p(10.0, 0.0, 0.0, 1.0, 1.0);
        let r_neg = lerp_params(&a, &b, -1.0);
        let r_big = lerp_params(&a, &b, 5.0);
        assert!((r_neg.x - a.x).abs() < 1e-5);
        assert!((r_big.x - b.x).abs() < 1e-5);
    }

    #[test]
    fn record_assigns_unique_ids() {
        let mut vp = VideoPipeline::new();
        vp.record_placed_shape(p(0.0, 0.0, 0.0, 1.0, 1.0));
        vp.record_placed_shape(p(1.0, 0.0, 0.0, 1.0, 1.0));
        vp.record_placed_shape(p(2.0, 0.0, 0.0, 1.0, 1.0));
        let ids: Vec<u64> = vp.shapes.iter().map(|s| s.id).collect();
        assert_eq!(ids, vec![0, 1, 2]);
    }

    #[test]
    fn export_interpolation_keeps_dying_ids_births_and_render_order() {
        let mut pipeline = VideoPipeline::new();
        pipeline.dying.push(DyingShape {
            id: 8,
            params: p(1.0, 2.0, 0.0, 1.0, 0.8),
        });
        pipeline.record_placed_shape(p(3.0, 4.0, 0.0, 1.0, 1.0));
        pipeline.shapes[0].prev_params.x = 1.0;
        pipeline.frame_index = 1;
        pipeline.record_placed_shape(p(5.0, 6.0, 0.0, 1.0, 1.0));
        let records: Vec<_> = pipeline.interpolated_shapes(0.25).collect();
        assert_eq!(records.iter().map(|s| s.0).collect::<Vec<_>>(), [8, 0, 1]);
        assert!((records[0].1.alpha - 0.6).abs() < 1e-6);
        assert_eq!(records[1].1.x, 1.5);
        assert_eq!(records[2].1.alpha, 0.25);
        assert_eq!(
            pipeline
                .interpolated_shapes(1.0)
                .map(|s| s.0)
                .collect::<Vec<_>>(),
            [0, 1]
        );
    }

    #[test]
    fn rotation_lock_applies_to_video_adaptation_mutations() {
        let settings = Settings {
            evolve_rotation: false,
            ..Settings::default()
        };
        let mut generator =
            CandidateGenerator::new(settings.clone(), vec![180; 64 * 64 * 4], (64, 64));
        let mut parent = p(20.0, 20.0, 1.5, 1.0, 1.0);
        let mut pipeline = VideoPipeline::new();
        for _ in 0..300 {
            parent =
                pipeline.create_local_mutation(&parent, (64, 64), &mut generator, &settings, 1.0);
            assert_eq!(parent.rotation, 0.0);
        }
    }

    #[test]
    fn shape_is_worn_out_below_half_of_its_birth_improvement() {
        assert!(!worn_out(-40.0, -40.0));
        assert!(!worn_out(-40.0, -21.0));
        assert!(worn_out(-40.0, -19.0));
        assert!(worn_out(-40.0, 3.0));
        // A shape placed without improving anything has nothing to lose.
        assert!(!worn_out(0.5, 0.4));
    }

    #[test]
    fn footprint_area_scales_with_size() {
        // scale 1.0 × resolution 128 → side 128 → area 16384.
        let big = p(50.0, 50.0, 0.0, 1.0, 1.0);
        let small = p(50.0, 50.0, 0.0, 0.1, 1.0);
        let a_big = footprint_area(&big, (1000, 1000), 128);
        let a_small = footprint_area(&small, (1000, 1000), 128);
        assert_eq!(a_big, 16384);
        assert!(a_small < a_big);
        assert!(a_small >= 1);
    }

    #[test]
    fn footprint_area_clamped_to_canvas() {
        // A huge shape cannot exceed the canvas area.
        let huge = p(50.0, 50.0, 0.0, 50.0, 1.0);
        let a = footprint_area(&huge, (100, 100), 128);
        assert_eq!(a, 100 * 100);
    }

    #[test]
    fn footprint_area_never_zero() {
        let tiny = p(0.0, 0.0, 0.0, 0.0001, 1.0);
        assert!(footprint_area(&tiny, (640, 480), 128) >= 1);
    }

    #[test]
    fn recolor_in_place_keeps_geometry_changes_color() {
        // 4×4 solid red target: any sampled colour must be (1, 0, 0).
        let mut px = Vec::new();
        for _ in 0..(4 * 4) {
            px.extend_from_slice(&[255, 0, 0, 255]);
        }
        let gen = CandidateGenerator::new(Settings::default(), px, (4, 4));

        // A shape sitting on the target with a stale (blue) colour.
        let mut shape = p(2.0, 2.0, 0.7, 1.5, 0.8);
        shape.shape_index = 3;
        shape.r = 0.0;
        shape.g = 0.0;
        shape.b = 1.0;

        let recolored = recolor_in_place(&shape, &gen);

        // Geometry / identity untouched.
        assert_eq!(recolored.shape_index, shape.shape_index);
        assert!((recolored.x - shape.x).abs() < 1e-6);
        assert!((recolored.y - shape.y).abs() < 1e-6);
        assert!((recolored.rotation - shape.rotation).abs() < 1e-6);
        assert!((recolored.scale - shape.scale).abs() < 1e-6);
        assert!((recolored.alpha - shape.alpha).abs() < 1e-6);

        // Colour refreshed to the target's red.
        assert!((recolored.r - 1.0).abs() < 1e-6);
        assert!(recolored.g.abs() < 1e-6);
        assert!(recolored.b.abs() < 1e-6);
    }
}
