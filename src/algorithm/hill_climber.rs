// Evolutionary algorithm: tournament selection, mutation, multi-generation refinement

use std::collections::VecDeque;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::gpu::GpuContext;
use crate::settings::Settings;
use crate::types::{CandidateParams, GenerationState, StepResult};

use super::grid_search::{GridConfig, GridSearch};
use super::neural_proposal::{NeuralProposalConfig, NeuralProposalModel};
use super::CandidateGenerator;

/// Evolutionary shape placer that uses tournament selection and mutation.
///
/// Algorithm per step:
/// 1. Generate initial population of random candidates (or MobPainter neural seeds)
/// 2. Evaluate fitness (delta error) on GPU
/// 3. Select top survivors (survival_rate from settings)
/// 4. Create mutated children from survivors
/// 5. Repeat for num_generations
/// 6. Place the single best candidate if it improves the canvas enough
pub struct HillClimber {
    /// Current mean squared error (tracked for overlay display)
    pub current_mse: f32,
    /// Number of shapes successfully placed on the canvas
    pub placed_shapes: u32,
    /// Current state of the generation process
    pub state: GenerationState,
    /// RNG for mutations
    rng: SmallRng,
    /// Count of consecutive rejections (used for stopping criterion)
    consecutive_rejections: u32,
    /// Per-shape-texture penalty for diversity mode (indexed by shape_index)
    pub shape_penalties: Vec<f32>,
    /// Place shapes by grid search instead of the evolution.
    pub use_grid: bool,
    /// Laid out against the canvas on the first grid step.
    grid: Option<GridSearch>,
    /// Optional MobPainter neural proposal engine seeding the search.
    neural: Option<NeuralProposalModel>,
    /// Runners-up of the last neural search, scored on the canvas it saw. They
    /// keep clear of its winner and of each other, so placing them in turn
    /// never changes another's score. Nothing else may draw meanwhile.
    pending: VecDeque<CandidateParams>,
}

impl HillClimber {
    pub fn new() -> Self {
        Self {
            current_mse: f32::INFINITY,
            placed_shapes: 0,
            state: GenerationState::Running,
            rng: SmallRng::from_entropy(),
            consecutive_rejections: 0,
            shape_penalties: Vec::new(),
            use_grid: false,
            grid: None,
            neural: None,
            pending: VecDeque::new(),
        }
    }

    /// Attach or detach a loaded MobPainter neural proposal engine.
    pub fn set_neural(&mut self, neural: Option<NeuralProposalModel>) {
        self.neural = neural;
    }

    /// Take ownership of the loaded MobPainter engine (e.g. to hand it off to
    /// `VideoPipeline` after frame 0 without duplicating DirectML memory).
    pub fn take_neural(&mut self) -> Option<NeuralProposalModel> {
        self.neural.take()
    }

    /// Borrow the loaded MobPainter engine mutably (e.g. for image pruning regrowth).
    pub fn neural_mut(&mut self) -> Option<&mut NeuralProposalModel> {
        self.neural.as_mut()
    }

    /// Runners-up of the last MobPainter search still waiting to be placed.
    #[cfg(test)]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Execute one evolutionary cycle to find and place the best shape.
    ///
    /// Returns Accepted if a shape was placed, Rejected if no improvement found,
    /// or Completed if the stopping criterion is met.
    pub fn step(
        &mut self,
        gpu: &GpuContext,
        generator: &mut CandidateGenerator,
        settings: &Settings,
    ) -> StepResult {
        if self.placed_shapes == 0 && generator.empty_canvas_is_solution() {
            gpu.clear_canvas();
            self.current_mse = 0.0;
            self.state = GenerationState::Completed;
            return StepResult::Completed;
        }
        // Stopping criterion: if we've had too many consecutive rejections,
        // the image is converged enough
        if self.consecutive_rejections >= settings.max_rejections {
            self.state = GenerationState::Completed;
            return StepResult::Completed;
        }

        // Also stop at max_shapes as a hard limit
        if self.placed_shapes >= settings.max_shapes {
            self.state = GenerationState::Completed;
            return StepResult::Completed;
        }
        if self.use_grid {
            return self.grid_step(gpu, settings);
        }

        // Initialize shape penalties if needed (diversity mode)
        if settings.diversity_mode && self.shape_penalties.len() < gpu.num_shapes as usize {
            self.shape_penalties.resize(gpu.num_shapes as usize, 0.0);
        }
        if let Some(shape) = self.pending.pop_front() {
            gpu.composite_shape(&shape);
            return self.accept(gpu, settings, shape);
        }
        if self.neural.is_some() {
            return self.neural_step(gpu, generator, settings);
        }

        // Generate initial population
        aim_at_error(gpu, generator);
        let population =
            generator.generate_batch(settings.batch_size, gpu.canvas_size, gpu.num_shapes);

        if population.is_empty() {
            return StepResult::Rejected;
        }

        let mut population = CachedPopulation::new(population);
        // The canvas and target stay fixed throughout this search. Keep raw
        // scores for unchanged survivors and evaluate only their new children.
        gpu.control.begin_search(settings.num_generations);
        let mut best_candidate: Option<CandidateParams> = None;
        let mut best_score = f32::MAX;

        for generation in 0..settings.num_generations {
            if !gpu.control.checkpoint() {
                return StepResult::Completed;
            }
            gpu.control
                .generations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(scores) = population.evaluate_with(|fresh| gpu.evaluate_and_solve(fresh))
            else {
                return StepResult::Completed;
            };
            if !gpu.control.checkpoint() {
                return StepResult::Completed;
            }

            // Find the best in this generation (with diversity penalty if enabled)
            for (i, &score) in scores.iter().enumerate() {
                let penalized = if settings.diversity_mode {
                    let shape_idx = population.candidates[i].shape_index as usize;
                    score + self.shape_penalties.get(shape_idx).copied().unwrap_or(0.0)
                } else {
                    score
                };
                if penalized < best_score {
                    best_score = penalized;
                    best_candidate = Some(population.candidates[i]);
                }
            }

            gpu.control.searched(best_score);
            // Select top survivors by fitness (with diversity penalty)
            let penalized_scores: Vec<f32> = if settings.diversity_mode {
                scores
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| {
                        let idx = population.candidates[i].shape_index as usize;
                        s + self.shape_penalties.get(idx).copied().unwrap_or(0.0)
                    })
                    .collect()
            } else {
                scores.clone()
            };

            let num_survivors =
                ((population.candidates.len() as f32 * settings.survival_rate) as usize).max(1);
            let survivors = top_indices_by_score(&penalized_scores, num_survivors);
            population = population.breed(
                &survivors,
                gpu.canvas_size,
                generator,
                settings,
                &mut self.rng,
                generation,
            );
        }

        // Final evaluation of the last generation
        let Some(scores) = population.evaluate_with(|fresh| gpu.evaluate_and_solve(fresh)) else {
            return StepResult::Completed;
        };
        if !gpu.control.checkpoint() {
            return StepResult::Completed;
        }

        for (i, &score) in scores.iter().enumerate() {
            let penalized = if settings.diversity_mode {
                let shape_idx = population.candidates[i].shape_index as usize;
                score + self.shape_penalties.get(shape_idx).copied().unwrap_or(0.0)
            } else {
                score
            };
            if penalized < best_score {
                best_score = penalized;
                best_candidate = Some(population.candidates[i]);
            }
        }

        gpu.control.searched(best_score);
        // Accept if the best candidate improves the canvas enough
        match best_candidate {
            Some(winner)
                if !settings.use_min_improvement || best_score < settings.min_improvement =>
            {
                gpu.composite_shape(&winner);
                self.accept(gpu, settings, winner)
            }
            _ => self.reject(gpu, 1),
        }
    }

    /// Bookkeeping for a shape just composited onto the canvas.
    fn accept(&mut self, gpu: &GpuContext, settings: &Settings, winner: CandidateParams) -> StepResult {
        self.placed_shapes += 1;
        gpu.control.placed.store(
            u64::from(self.placed_shapes),
            std::sync::atomic::Ordering::Relaxed,
        );
        gpu.control
            .rejections
            .store(0, std::sync::atomic::Ordering::Relaxed);
        self.consecutive_rejections = 0;

        // Update diversity penalties
        if settings.diversity_mode {
            let chosen_idx = winner.shape_index as usize;
            // Increase penalty for the chosen shape
            if chosen_idx < self.shape_penalties.len() {
                self.shape_penalties[chosen_idx] += settings.diversity_penalty_increment;
            }
            // Decay penalties for all OTHER shapes (if enabled)
            if settings.diversity_decay_enabled {
                for (idx, penalty) in self.shape_penalties.iter_mut().enumerate() {
                    if idx != chosen_idx {
                        *penalty = (*penalty - settings.diversity_decay_amount).max(0.0);
                    }
                }
            }
        }

        StepResult::Accepted(winner)
    }

    fn reject(&mut self, gpu: &GpuContext, attempts: u32) -> StepResult {
        self.consecutive_rejections += attempts;
        gpu.control.rejections.store(
            u64::from(self.consecutive_rejections),
            std::sync::atomic::Ordering::Relaxed,
        );
        StepResult::Rejected
    }

    /// One MobPainter search: places its winner and queues every runner-up
    /// that improves the canvas too. Holding weaker ones back measured no
    /// better and only cost more searches.
    fn neural_step(
        &mut self,
        gpu: &GpuContext,
        generator: &mut CandidateGenerator,
        settings: &Settings,
    ) -> StepResult {
        let Some(neural) = self.neural.as_mut() else {
            return StepResult::Rejected;
        };
        let cfg = neural.config();
        let room = settings.max_shapes.saturating_sub(self.placed_shapes) as usize;
        let found = evolve_neural_candidates(
            gpu,
            generator,
            settings,
            &mut self.rng,
            neural,
            cfg.max_strokes.min(room).max(1),
            &self.shape_penalties,
        );
        if !gpu.control.checkpoint() {
            return StepResult::Completed;
        }
        // Every island's winner is a candidate of its own.
        let attempts = found.len().max(1) as u32;
        let accepted: Vec<CandidateParams> = {
            let penalty = |shape: &CandidateParams| {
                if settings.diversity_mode {
                    self.shape_penalties.get(shape.shape_index as usize).copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            };
            let gate = if settings.use_min_improvement {
                settings.min_improvement
            } else {
                f32::INFINITY
            };
            // Placement may be forced, but a runner-up must still improve the canvas.
            let mut found: Vec<_> = found
                .into_iter()
                .enumerate()
                .filter(|(i, (shape, score))| {
                    score + penalty(shape) < if *i == 0 { gate } else { gate.min(0.0) }
                })
                .map(|(_, entry)| entry)
                .collect();
            generator.keep_dyed_within_limit(&mut found);
            found.into_iter().map(|(shape, _)| shape).collect()
        };
        let mut accepted = accepted.into_iter();
        let Some(winner) = accepted.next() else {
            return self.reject(gpu, attempts);
        };
        self.pending.extend(accepted);
        gpu.composite_shape(&winner);
        self.accept(gpu, settings, winner)
    }

    /// The grid already weighs every option, so its first miss ends the run.
    fn grid_step(&mut self, gpu: &GpuContext, settings: &Settings) -> StepResult {
        let config = GridConfig::default();
        let grid = self
            .grid
            .get_or_insert_with(|| GridSearch::new(gpu, settings, &config));
        match grid.step(gpu, settings, &config) {
            StepResult::Accepted(shape) => {
                self.placed_shapes += 1;
                gpu.control.placed.store(
                    u64::from(self.placed_shapes),
                    std::sync::atomic::Ordering::Relaxed,
                );
                StepResult::Accepted(shape)
            }
            _ => {
                self.state = GenerationState::Completed;
                StepResult::Completed
            }
        }
    }
}

/// Scores live only for one placement/rebirth search, never across canvas edits.
struct CachedPopulation {
    candidates: Vec<CandidateParams>,
    scores: Vec<Option<f32>>,
}
impl CachedPopulation {
    fn new(candidates: Vec<CandidateParams>) -> Self {
        Self {
            scores: vec![None; candidates.len()],
            candidates,
        }
    }

    /// `evaluate` may rewrite the candidates it scores (solved colors); the
    /// population keeps what it wrote.
    fn evaluate_with(
        &mut self,
        evaluate: impl FnOnce(&mut [CandidateParams]) -> Vec<f32>,
    ) -> Option<Vec<f32>> {
        evaluate_all(std::slice::from_mut(self), evaluate).map(|mut all| all.pop().unwrap())
    }

    /// The members at `indices`, with their scores.
    fn subset(&self, indices: &[usize]) -> Self {
        Self {
            candidates: indices.iter().map(|&i| self.candidates[i]).collect(),
            scores: indices.iter().map(|&i| self.scores[i]).collect(),
        }
    }

    fn breed(
        &self,
        survivors: &[usize],
        canvas_size: (u32, u32),
        generator: &CandidateGenerator,
        settings: &Settings,
        rng: &mut SmallRng,
        generation: u32,
    ) -> Self {
        self.breed_scaled(
            survivors,
            canvas_size,
            generator,
            settings,
            rng,
            generation,
            settings.num_generations,
            1.0,
            settings.children_per_parent,
        )
    }

    /// `breed` with the mutation reach scaled by `step_scale` and annealed
    /// over `total_generations`.
    #[allow(clippy::too_many_arguments)]
    fn breed_scaled(
        &self,
        survivors: &[usize],
        canvas_size: (u32, u32),
        generator: &CandidateGenerator,
        settings: &Settings,
        rng: &mut SmallRng,
        generation: u32,
        total_generations: u32,
        step_scale: f32,
        children_per_parent: u32,
    ) -> Self {
        let capacity = survivors.len() * (1 + children_per_parent as usize);
        let mut candidates = Vec::with_capacity(capacity);
        let mut scores = Vec::with_capacity(capacity);
        let step = mutation_step(generation, total_generations) * step_scale;
        for &index in survivors {
            let parent = self.candidates[index];
            candidates.push(parent);
            scores.push(self.scores[index]);
            for _ in 0..children_per_parent {
                candidates.push(mutate_candidate(
                    &parent,
                    canvas_size,
                    generator,
                    settings,
                    rng,
                    step,
                ));
                scores.push(None);
            }
        }
        generator.recolor_all(
            candidates
                .par_iter_mut()
                .zip(&scores)
                .filter(|(_, score)| score.is_none())
                .map(|(child, _)| child),
        );
        Self { candidates, scores }
    }
}

/// Scores the unscored members of every population in one `evaluate` call.
/// `evaluate` may rewrite the candidates it scores (solved colors); the
/// populations keep what it wrote.
fn evaluate_all(
    populations: &mut [CachedPopulation],
    evaluate: impl FnOnce(&mut [CandidateParams]) -> Vec<f32>,
) -> Option<Vec<Vec<f32>>> {
    let mut fresh: Vec<CandidateParams> = populations
        .iter()
        .flat_map(|p| {
            p.candidates
                .iter()
                .zip(&p.scores)
                .filter_map(|(candidate, score)| score.is_none().then_some(*candidate))
        })
        .collect();
    if !fresh.is_empty() {
        let scores = evaluate(&mut fresh);
        // Cancellation can return an incomplete evaluation. Never cache it.
        if scores.len() != fresh.len() {
            return None;
        }
        let mut scores = scores.into_iter();
        let mut fresh = fresh.into_iter();
        for population in populations.iter_mut() {
            for (score, candidate) in population.scores.iter_mut().zip(&mut population.candidates) {
                if score.is_none() {
                    *score = scores.next();
                    *candidate = fresh.next().unwrap();
                }
            }
        }
    }
    populations
        .iter()
        .map(|p| p.scores.iter().copied().collect())
        .collect()
}

/// Mutate a candidate: small random changes to position, rotation, scale, alpha.
/// Color is re-sampled from target at the new position; mob colors are left
/// to `CandidateGenerator::recolor_all`.
///
/// Free function (takes an explicit `rng`) so the initial hill-climbing
/// placement and video rebirth share the exact same mutation behaviour.
pub fn mutate_candidate(
    parent: &CandidateParams,
    canvas_size: (u32, u32),
    generator: &CandidateGenerator,
    settings: &Settings,
    rng: &mut SmallRng,
    step: f32,
) -> CandidateParams {
    let (cw, ch) = canvas_size;

    // Position: ±10% of canvas size at a full step
    let reach_x = cw as f32 * 0.1 * step;
    let reach_y = ch as f32 * 0.1 * step;
    let dx = rng.gen_range(-reach_x..=reach_x);
    let dy = rng.gen_range(-reach_y..=reach_y);
    let new_x = (parent.x + dx).clamp(0.0, (cw - 1) as f32);
    let new_y = (parent.y + dy).clamp(0.0, (ch - 1) as f32);

    // Rotation: ±0.5 radians at a full step
    let new_rotation = if settings.evolve_rotation {
        let dr = rng.gen_range(-0.5_f32..=0.5) * step;
        (parent.rotation + dr).rem_euclid(std::f32::consts::TAU)
    } else {
        0.0
    };

    // Scale: ±30% (multiplicative) on the X axis at a full step.
    let scale_factor = 1.0 + rng.gen_range(-0.3_f32..=0.3) * step;
    let new_scale = (parent.scale * scale_factor).clamp(settings.scale_min, settings.scale_max);
    // Y axis: mutated independently when non-uniform scaling is on (lets the
    // shape stretch/squash); otherwise it follows the X scale (uniform).
    let new_scale_y = if settings.evolve_non_uniform_scale {
        let scale_factor_y = 1.0 + rng.gen_range(-0.3_f32..=0.3) * step;
        (parent.scale_y * scale_factor_y).clamp(settings.scale_min, settings.scale_max)
    } else {
        new_scale
    };

    // Alpha: ±0.2 (or fixed at 1.0 if opacity evolution is disabled)
    let new_alpha = if settings.evolve_opacity {
        let da = rng.gen_range(-0.2_f32..=0.2) * step;
        (parent.alpha + da).clamp(0.1, 1.0)
    } else {
        1.0
    };

    // Color: re-sample from target at new position (ignored at render time when
    // the shape uses its original colors).
    let (r, g, b) = generator.sample_color_at(new_x as u32, new_y as u32);

    // Hue/saturation: only nudged in real-color mode with the matching toggle on;
    // otherwise the parent's neutral value is kept verbatim.
    let new_hue_shift = if settings.evolve_hue {
        let dh = rng.gen_range(-0.05_f32..=0.05) * step;
        (parent.hue_shift + dh).rem_euclid(1.0)
    } else {
        parent.hue_shift
    };
    let new_saturation_scale = if settings.evolve_saturation {
        let sf = 1.0 + rng.gen_range(-0.1_f32..=0.1) * step;
        (parent.saturation_scale * sf).clamp(0.0, 2.0)
    } else {
        parent.saturation_scale
    };

    let new_brightness_scale = if settings.evolve_brightness {
        let bf = 1.0 + rng.gen_range(-0.1_f32..=0.1) * step;
        (parent.brightness_scale * bf).clamp(0.2, 2.0)
    } else {
        parent.brightness_scale
    };

    let mut child = CandidateParams {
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
    };
    if let Some(similar) = generator.similar_shape(parent.shape_index, step, rng) {
        // A two-tone parent's dyes do not fit another mob; recoloring picks its own.
        child.shape_index = similar;
        child.use_original_color = if settings.use_original_colors { 1.0 } else { 0.0 };
        child.pattern_color = 0;
    }
    settings.keep_proportions(&mut child);
    child
}

/// Fraction of the full mutation ranges a child of `generation` may use:
/// wide moves while the search is still exploring, fine adjustment at the end.
fn mutation_step(generation: u32, total: u32) -> f32 {
    0.15_f32.powf(generation as f32 / total.max(1) as f32)
}

/// Read the canvas back so the generator aims new candidates at what it
/// still gets wrong. A failed readback just keeps the previous aim.
fn aim_at_error(gpu: &GpuContext, generator: &mut CandidateGenerator) {
    if let Ok(canvas) = crate::io::output::read_canvas_image(gpu) {
        generator.set_canvas(canvas.as_raw());
    }
}

/// Select the top `n` candidates by fitness (lowest score = best).
fn top_indices_by_score(scores: &[f32], n: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.iter().take(n).map(|(i, _)| *i).collect()
}

/// Best-so-far score after each generation of every search (profiling aid).
#[cfg(test)]
pub static SEARCH_TRACE: std::sync::Mutex<Vec<Vec<f32>>> = std::sync::Mutex::new(Vec::new());

/// Run ONE full evolutionary search against the current canvas and return the
/// best candidate found plus its fitness (delta error; negative = improves the
/// canvas). This is the same cycle a hill-climbing `step` uses - generate a
/// `batch_size` random population, then repeat `num_generations` times: keep the
/// top `survival_rate` fraction and breed `children_per_parent` mutated children
/// from each.
///
/// Unlike `HillClimber::step` it does NOT composite the winner, does NOT apply
/// the `min_improvement` acceptance gate, and ignores diversity penalties - the
/// caller decides whether to place the result. Used by video rebirth so a shape
/// born to replace a dead one evolves exactly like an originally-placed shape.
///
/// Returns the winner followed by up to `limit - 1` runners-up, best first.
/// None of them can overlap another, so every score stays valid after the
/// better ones are composited. Empty when the search was cancelled.
pub fn evolve_candidates(
    gpu: &GpuContext,
    generator: &mut CandidateGenerator,
    settings: &Settings,
    rng: &mut SmallRng,
    limit: usize,
) -> Vec<(CandidateParams, f32)> {
    let mut found = Vec::new();
    if evolve_into(gpu, generator, settings, rng, limit, Vec::new(), &mut found).is_none() {
        found.clear();
    }
    found
}

/// Like `evolve_candidates`, but generation 0 is MobPainter's proposals plus a
/// small random tail, and up to `limit` regions are refined at once (see
/// `evolve_islands`). Falls back to `evolve_candidates` if canvas readback or
/// inference fails.
pub fn evolve_neural_candidates(
    gpu: &GpuContext,
    generator: &mut CandidateGenerator,
    settings: &Settings,
    rng: &mut SmallRng,
    neural: &mut NeuralProposalModel,
    limit: usize,
    penalties: &[f32],
) -> Vec<(CandidateParams, f32)> {
    let canvas = match crate::io::output::read_canvas_image(gpu) {
        Ok(c) => c,
        Err(_) => return evolve_candidates(gpu, generator, settings, rng, limit),
    };
    generator.set_canvas(canvas.as_raw());
    let mut seeds = match neural.propose(canvas.as_raw(), generator, settings, penalties) {
        Ok(s) if !s.is_empty() => s,
        Ok(_) => return evolve_candidates(gpu, generator, settings, rng, limit),
        Err(err) => {
            log::warn!("MobPainter proposal failed, falling back to evolution: {err}");
            return evolve_candidates(gpu, generator, settings, rng, limit);
        }
    };
    let cfg = neural.config();
    let random_tail = cfg.random_tail.min(settings.batch_size);
    seeds.extend(generator.generate_batch(random_tail, gpu.canvas_size, gpu.num_shapes));
    evolve_islands(gpu, generator, settings, rng, seeds, limit, penalties, &cfg).unwrap_or_default()
}

/// How many of an island's best candidates compete for the final picks.
const REMEMBERED_PER_ISLAND: usize = 8;

/// Generations every island gets before those far behind the leader are
/// dropped. Generation 0 alone ranks regions poorly on a nearly finished
/// canvas, where most seeds still worsen it until refined.
const RACE_GENERATIONS: u32 = 3;

/// Scores `seeds` once, then refines up to `limit` regions together: the best
/// seeds that keep clear of each other found islands, every other seed joins
/// the first island it overlaps, and each island evolves on its own while all
/// of them share every generation's GPU submission. After `RACE_GENERATIONS`
/// only islands within `island_share` of the leader go on. Returns the
/// islands' best that keep clear of every better one, best first. None when
/// cancelled.
#[allow(clippy::too_many_arguments)]
fn evolve_islands(
    gpu: &GpuContext,
    generator: &CandidateGenerator,
    settings: &Settings,
    rng: &mut SmallRng,
    seeds: Vec<CandidateParams>,
    limit: usize,
    penalties: &[f32],
    cfg: &NeuralProposalConfig,
) -> Option<Vec<(CandidateParams, f32)>> {
    let generations = settings.num_generations.min(cfg.refine_generations);
    let survivors = cfg.refine_survivors.max(1);
    let resolution = gpu.shape_resolution;
    let penalized = |population: &CachedPopulation, scores: &[f32]| -> Vec<f32> {
        scores
            .iter()
            .zip(&population.candidates)
            .map(|(&score, shape)| {
                if settings.diversity_mode {
                    score + penalties.get(shape.shape_index as usize).copied().unwrap_or(0.0)
                } else {
                    score
                }
            })
            .collect()
    };

    gpu.control.begin_search(generations);
    let mut seeds = CachedPopulation::new(seeds);
    let scores = seeds.evaluate_with(|fresh| gpu.evaluate_and_solve(fresh))?;
    if !gpu.control.checkpoint() {
        return None;
    }
    let ranking = penalized(&seeds, &scores);
    let ranked = top_indices_by_score(&ranking, ranking.len());
    let best = ranking[*ranked.first()?];
    gpu.control.searched(best);

    let mut founders: Vec<usize> = Vec::new();
    for &i in &ranked {
        if founders.len() == limit {
            break;
        }
        if founders.iter().all(|&f| apart(&seeds.candidates[f], &seeds.candidates[i], resolution)) {
            founders.push(i);
        }
    }
    let mut members = vec![Vec::new(); founders.len()];
    for &i in &ranked {
        let joined = founders
            .iter()
            .position(|&f| !apart(&seeds.candidates[f], &seeds.candidates[i], resolution));
        if let Some(island) = joined {
            if members[island].len() < survivors {
                members[island].push(i);
            }
        }
    }
    let mut islands: Vec<CachedPopulation> = members.iter().map(|m| seeds.subset(m)).collect();

    let race_end = RACE_GENERATIONS.min(generations);
    let mut all_scores = Vec::new();
    for generation in 0..generations {
        if !gpu.control.checkpoint() {
            return None;
        }
        gpu.control
            .generations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        islands = islands
            .iter()
            .map(|island| {
                let scores: Vec<f32> = island.scores.iter().map(|s| s.unwrap_or(f32::MAX)).collect();
                let parents = top_indices_by_score(&penalized(island, &scores), survivors);
                island.breed_scaled(
                    &parents,
                    gpu.canvas_size,
                    generator,
                    settings,
                    rng,
                    generation,
                    generations,
                    cfg.refine_step_scale,
                    cfg.refine_children_per_parent,
                )
            })
            .collect();
        all_scores = evaluate_all(&mut islands, |fresh| gpu.evaluate_and_solve(fresh))?;
        if !gpu.control.checkpoint() {
            return None;
        }
        let island_best: Vec<f32> = islands
            .iter()
            .zip(&all_scores)
            .map(|(island, scores)| penalized(island, scores).into_iter().fold(f32::MAX, f32::min))
            .collect();
        let leader = island_best.iter().copied().fold(best, f32::min);
        gpu.control.searched(leader);
        if generation + 1 == race_end && leader < 0.0 {
            (islands, all_scores) = islands
                .into_iter()
                .zip(all_scores)
                .zip(island_best)
                .filter(|(_, island_best)| *island_best <= cfg.island_share * leader)
                .map(|(island, _)| island)
                .unzip();
        }
    }
    if all_scores.is_empty() {
        all_scores = evaluate_all(&mut islands, |fresh| gpu.evaluate_and_solve(fresh))?;
    }

    let mut pool: Vec<(CandidateParams, f32, f32)> = Vec::new();
    for (island, scores) in islands.iter().zip(&all_scores) {
        let ranking = penalized(island, scores);
        for i in top_indices_by_score(&ranking, REMEMBERED_PER_ISLAND) {
            pool.push((island.candidates[i], scores[i], ranking[i]));
        }
    }
    pool.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut found: Vec<(CandidateParams, f32)> = Vec::new();
    for (shape, score, _) in pool {
        if found.len() == limit {
            break;
        }
        if found.iter().all(|kept| apart(&kept.0, &shape, resolution)) {
            found.push((shape, score));
        }
    }
    Some(found)
}

/// `evolve_candidates` whose first population starts with `seeds`; random
/// candidates fill the rest of the batch.
pub fn evolve_seeded(
    gpu: &GpuContext,
    generator: &mut CandidateGenerator,
    settings: &Settings,
    rng: &mut SmallRng,
    seeds: Vec<CandidateParams>,
) -> Option<(CandidateParams, f32)> {
    let mut found = Vec::new();
    evolve_into(gpu, generator, settings, rng, 1, seeds, &mut found)?;
    found.into_iter().next()
}

/// The winner of `evolve_candidates` alone.
pub fn evolve_best_candidate(
    gpu: &GpuContext,
    generator: &mut CandidateGenerator,
    settings: &Settings,
    rng: &mut SmallRng,
) -> Option<(CandidateParams, f32)> {
    evolve_candidates(gpu, generator, settings, rng, 1)
        .into_iter()
        .next()
}

/// True when the two sprites cannot share a pixel (bounding circles apart).
fn apart(a: &CandidateParams, b: &CandidateParams, shape_resolution: u32) -> bool {
    let radius = |c: &CandidateParams| {
        0.5 * shape_resolution as f32 * (c.scale * c.scale + c.scale_y * c.scale_y).sqrt()
    };
    let (dx, dy) = (a.x - b.x, a.y - b.y);
    (dx * dx + dy * dy).sqrt() > radius(a) + radius(b) + 1.0
}

/// How many of a generation's best candidates may enter `found`.
const REMEMBERED_PER_GENERATION: usize = 64;

/// Merge a generation into `found`: the best `limit` candidates seen so far
/// that keep clear of every better one. `ranked` lists the generation's
/// candidates best first.
fn remember_best(
    found: &mut Vec<(CandidateParams, f32)>,
    candidates: &[CandidateParams],
    scores: &[f32],
    ranked: &[usize],
    limit: usize,
    shape_resolution: u32,
) {
    let mut pool = std::mem::take(found);
    pool.extend(
        ranked
            .iter()
            .take(REMEMBERED_PER_GENERATION)
            .map(|&i| (candidates[i], scores[i])),
    );
    pool.sort_by(|a, b| a.1.total_cmp(&b.1));
    for entry in pool {
        if found.len() == limit {
            break;
        }
        if found
            .iter()
            .all(|kept| apart(&kept.0, &entry.0, shape_resolution))
        {
            found.push(entry);
        }
    }
}

fn evolve_into(
    gpu: &GpuContext,
    generator: &mut CandidateGenerator,
    settings: &Settings,
    rng: &mut SmallRng,
    limit: usize,
    mut population: Vec<CandidateParams>,
    found: &mut Vec<(CandidateParams, f32)>,
) -> Option<()> {
    aim_at_error(gpu, generator);
    let random = settings.batch_size.saturating_sub(population.len() as u32);
    population.extend(generator.generate_batch(random, gpu.canvas_size, gpu.num_shapes));
    if population.is_empty() {
        return None;
    }

    let mut population = CachedPopulation::new(population);
    let mut best_candidate: Option<CandidateParams> = None;
    let mut best_score = f32::MAX;
    gpu.control.begin_search(settings.num_generations);
    #[cfg(test)]
    let mut trace: Vec<f32> = Vec::new();

    for generation in 0..settings.num_generations {
        if !gpu.control.checkpoint() {
            return None;
        }
        gpu.control
            .generations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let scores = population.evaluate_with(|fresh| gpu.evaluate_and_solve(fresh))?;
        if !gpu.control.checkpoint() {
            return None;
        }

        for (i, &score) in scores.iter().enumerate() {
            if score < best_score {
                best_score = score;
                best_candidate = Some(population.candidates[i]);
            }
        }

        gpu.control.searched(best_score);
        #[cfg(test)]
        trace.push(best_score);
        let num_survivors =
            ((population.candidates.len() as f32 * settings.survival_rate) as usize).max(1);
        let survivors = top_indices_by_score(&scores, num_survivors);
        remember_best(
            found,
            &population.candidates,
            &scores,
            &survivors,
            limit,
            gpu.shape_resolution,
        );
        population =
            population.breed(&survivors, gpu.canvas_size, generator, settings, rng, generation);
    }

    // Final evaluation of the last generation.
    let scores = population.evaluate_with(|fresh| gpu.evaluate_and_solve(fresh))?;
    if !gpu.control.checkpoint() {
        return None;
    }
    for (i, &score) in scores.iter().enumerate() {
        if score < best_score {
            best_score = score;
            best_candidate = Some(population.candidates[i]);
        }
    }

    let ranked = top_indices_by_score(&scores, REMEMBERED_PER_GENERATION);
    remember_best(
        found,
        &population.candidates,
        &scores,
        &ranked,
        limit,
        gpu.shape_resolution,
    );

    gpu.control.searched(best_score);
    #[cfg(test)]
    {
        trace.push(best_score);
        SEARCH_TRACE.lock().unwrap().push(trace);
    }
    Some(())
}

/// Select the candidate with the lowest fitness score.
pub fn select_best(scores: &[f32]) -> Option<(usize, f32)> {
    if scores.is_empty() {
        return None;
    }

    let mut best_idx = 0;
    let mut best_score = scores[0];

    for (i, &score) in scores.iter().enumerate().skip(1) {
        if score < best_score {
            best_score = score;
            best_idx = i;
        }
    }

    Some((best_idx, best_score))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_lock_applies_to_evolution_children() {
        let settings = Settings {
            evolve_rotation: false,
            ..Settings::default()
        };
        let mut generator =
            CandidateGenerator::new(settings.clone(), vec![180; 64 * 64 * 4], (64, 64));
        let mut parent = generator.generate_batch(1, (64, 64), 1)[0];
        parent.rotation = 1.5;
        let mut rng = SmallRng::seed_from_u64(42);
        for _ in 0..300 {
            parent =
                mutate_candidate(&parent, (64, 64), &generator, &settings, &mut rng, 1.0);
            assert_eq!(parent.rotation, 0.0);
        }
    }

    #[test]
    fn cached_survivors_match_full_evaluation_without_changing_selection() {
        for children in [0, 9] {
            let settings = Settings {
                batch_size: 100,
                survival_rate: 0.1,
                children_per_parent: children,
                num_generations: 4,
                ..Settings::default()
            };
            let mut generator =
                CandidateGenerator::new(settings.clone(), vec![180; 64 * 64 * 4], (64, 64));
            let mut reference = generator.generate_batch(100, (64, 64), 3);
            let mut cached = CachedPopulation::new(reference.clone());
            let mut reference_rng = SmallRng::seed_from_u64(42);
            let mut cached_rng = reference_rng.clone();
            let score =
                |p: &CandidateParams| (p.x - 20.0).powi(2) + (p.y - 30.0).powi(2) + p.rotation;
            let mut full_count = 0;
            let mut cached_count = 0;
            for pass in 0..=settings.num_generations {
                let raw: Vec<_> = reference.iter().map(score).collect();
                full_count += raw.len();
                let scores = cached
                    .evaluate_with(|fresh| {
                        cached_count += fresh.len();
                        fresh.iter().map(score).collect()
                    })
                    .unwrap();
                assert_eq!(scores, raw);
                assert_eq!(
                    bytemuck::cast_slice::<CandidateParams, u8>(&cached.candidates),
                    bytemuck::cast_slice::<CandidateParams, u8>(&reference)
                );
                // Select using diversity penalties, but cache only raw scores.
                let ranked: Vec<_> = raw
                    .iter()
                    .zip(&reference)
                    .map(|(s, p)| s + p.shape_index as f32 * 100.0)
                    .collect();
                let survivors = top_indices_by_score(
                    &ranked,
                    ((reference.len() as f32 * settings.survival_rate) as usize).max(1),
                );
                if pass < settings.num_generations {
                    let mut next = Vec::new();
                    for &index in &survivors {
                        let parent = reference[index];
                        next.push(parent);
                        for _ in 0..children {
                            let step = mutation_step(pass, settings.num_generations);
                            next.push(mutate_candidate(
                                &parent,
                                (64, 64),
                                &generator,
                                &settings,
                                &mut reference_rng,
                                step,
                            ));
                        }
                    }
                    reference = next;
                    cached = cached.breed(
                        &survivors,
                        (64, 64),
                        &generator,
                        &settings,
                        &mut cached_rng,
                        pass,
                    );
                }
            }
            assert!(cached_count < full_count);
            if children == 9 {
                assert_eq!(cached_count, 460);
                assert_eq!(full_count, 500);
            } else {
                assert_eq!(cached_count, 100);
            }
        }
        let settings = Settings::default();
        let mut generator = CandidateGenerator::new(settings, vec![255; 4], (1, 1));
        let mut cancelled = CachedPopulation::new(generator.generate_batch(2, (1, 1), 1));
        assert!(cancelled.evaluate_with(|_| Vec::new()).is_none());
        assert!(cancelled.scores.iter().all(Option::is_none));
    }

    #[test]
    #[ignore = "requires GPU; verifies actual evaluation count and cache invalidation between placements"]
    fn placement_and_video_rebirth_only_evaluate_new_children() {
        use std::sync::atomic::Ordering;
        let settings = Settings {
            batch_size: 100,
            shape_resolution: 16,
            max_texture_size: 32,
            num_generations: 10,
            survival_rate: 0.1,
            children_per_parent: 9,
            use_min_improvement: false,
            ..Settings::default()
        };
        let gpu = GpuContext::new(
            &vec![255; 32 * 32 * 4],
            (32, 32),
            &[crate::types::ShapeLayer {
                pixels: vec![255; 16 * 16 * 4],
            }],
            &settings,
        )
        .unwrap();
        let mut generator =
            CandidateGenerator::new(settings.clone(), vec![255; 32 * 32 * 4], (32, 32));
        let mut climber = HillClimber::new();
        for placement in 1..=2 {
            assert!(matches!(
                climber.step(&gpu, &mut generator, &settings),
                StepResult::Accepted(_)
            ));
            assert_eq!(
                gpu.control.evaluated.load(Ordering::Relaxed),
                placement * 1000
            );
            assert_eq!(gpu.control.search_generation.load(Ordering::Relaxed), 11);
        }
        assert_eq!(
            evolve_candidates(
                &gpu,
                &mut generator,
                &settings,
                &mut SmallRng::seed_from_u64(1),
                1
            )
            .len(),
            1
        );
        assert_eq!(gpu.control.evaluated.load(Ordering::Relaxed), 3000);
    }

    #[test]
    #[ignore = "requires GPU; the grid mode places shapes and ends the run on its first miss"]
    fn grid_mode_places_shapes_until_none_helps() {
        use std::sync::atomic::Ordering;
        let side = 48u32;
        let settings = Settings {
            shape_resolution: 16,
            max_texture_size: side,
            scale_min: 0.5,
            scale_max: 3.0,
            max_shapes: 40,
            use_min_improvement: false,
            ..Settings::default()
        };
        let target: Vec<u8> = (0..side * side)
            .flat_map(|p| [(p % side * 5) as u8, (p / side * 5) as u8, 128, 255])
            .collect();
        let triangle = crate::types::ShapeLayer {
            pixels: (0..16 * 16)
                .flat_map(|p| [255, 255, 255, if p % 16 >= p / 16 { 255 } else { 0 }])
                .collect(),
        };
        let mut gpu = GpuContext::new(&target, (side, side), &[triangle], &settings).unwrap();
        gpu.solve_colors = true;
        let error = |gpu: &GpuContext| -> f64 {
            let canvas = crate::io::output::read_canvas_image(gpu).unwrap();
            canvas
                .as_raw()
                .iter()
                .zip(&target)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum()
        };
        let blank = error(&gpu);
        let mut generator = CandidateGenerator::new(settings.clone(), target.clone(), (side, side));
        let mut climber = HillClimber::new();
        climber.use_grid = true;
        let mut placed = 0;
        loop {
            match climber.step(&gpu, &mut generator, &settings) {
                StepResult::Accepted(_) => placed += 1,
                StepResult::Completed => break,
                StepResult::Rejected | StepResult::Error(_) => panic!("the grid never rejects"),
            }
        }
        assert!(placed > 0);
        assert_eq!(climber.placed_shapes, placed);
        assert_eq!(gpu.control.placed.load(Ordering::Relaxed), u64::from(placed));
        assert_eq!(climber.state, GenerationState::Completed);
        assert_eq!(
            gpu.control.search_generation.load(Ordering::Relaxed),
            u64::from(GridConfig::default().generations) + 1
        );
        assert!(error(&gpu) < blank * 0.5, "{} vs {blank}", error(&gpu));
    }

    #[test]
    fn remembered_candidates_are_the_best_that_keep_apart() {
        let at = |x: f32| CandidateParams {
            x,
            y: 50.0,
            scale: 0.1,
            scale_y: 0.1,
            ..bytemuck::Zeroable::zeroed()
        };
        // Sprites of 12.8 px: 0 and 5 overlap, 60 and 200 are clear of both.
        let candidates = [at(0.0), at(5.0), at(60.0), at(200.0)];
        let scores = [-10.0, -9.0, -4.0, -6.0];
        let ranked = [0, 1, 3, 2];
        let mut found = Vec::new();
        remember_best(&mut found, &candidates, &scores, &ranked, 2, 128);
        let kept: Vec<f32> = found.iter().map(|entry| entry.0.x).collect();
        assert_eq!(kept, [0.0, 200.0]);

        // A later, better candidate replaces what it overlaps.
        remember_best(&mut found, &[at(195.0)], &[-20.0], &[0], 2, 128);
        let kept: Vec<(f32, f32)> = found.iter().map(|entry| (entry.0.x, entry.1)).collect();
        assert_eq!(kept, [(195.0, -20.0), (0.0, -10.0)]);
    }

    #[test]
    fn test_select_best_empty_slice() {
        let scores: &[f32] = &[];
        assert_eq!(select_best(scores), None);
    }

    #[test]
    fn test_select_best_single_element() {
        let scores = &[0.5];
        assert_eq!(select_best(scores), Some((0, 0.5)));
    }

    #[test]
    fn test_select_best_distinct_values() {
        let scores = &[0.8, 0.3, 0.6, 0.1, 0.9];
        assert_eq!(select_best(scores), Some((3, 0.1)));
    }

    #[test]
    fn test_select_best_tie_breaking_lowest_index() {
        let scores = &[0.5, 0.2, 0.7, 0.2, 0.2];
        assert_eq!(select_best(scores), Some((1, 0.2)));
    }

    #[test]
    fn test_select_best_negative_values() {
        let scores = &[0.5, -0.1, 0.3, -0.5, 0.2];
        assert_eq!(select_best(scores), Some((3, -0.5)));
    }
}
