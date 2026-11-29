//! Exhaustive placement search. Every brush, at a ladder of
//! scales and rotations, is scored at every point of a grid whose step follows
//! the brush size. A score stays valid until a placement overlaps its
//! footprint, so after each placement only the grid points near it are scored
//! again. The best points then seed a short local search over continuous
//! position, scale and rotation.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::gpu::GpuContext;
use crate::settings::Settings;
use crate::types::{CandidateParams, StepResult};

/// Grid points per block. Blocks never span two layouts, and seeds come from
/// different blocks, which keeps them from crowding into one spot.
const BLOCK: usize = 256;

/// Points scored per GPU round trip batch, to bound host memory.
const RESCORE_SLICE: usize = 1 << 20;

/// Every placement rescores the nearby points of every brush, so with more
/// brushes than this the evolution with strong selection is as fast and finer.
pub const MAX_BRUSHES: usize = 4;

pub struct GridConfig {
    /// Scale rungs from `scale_min` to `scale_max`, evenly spaced in log scale.
    pub scales: u32,
    /// Rotation rungs over a full turn; one when rotation does not evolve.
    pub rotations: u32,
    /// Grid points along one brush side.
    pub points_per_side: f32,
    /// Local search seeds taken from every scale rung. Coarse grids of big
    /// brushes score worse before polishing, so a global top list would
    /// starve them.
    pub seeds_per_scale: usize,
    pub generations: u32,
    pub children: u32,
}

impl Default for GridConfig {
    fn default() -> Self {
        Self {
            scales: 7,
            rotations: 4,
            points_per_side: 4.0,
            seeds_per_scale: 3,
            generations: 6,
            children: 16,
        }
    }
}

/// One brush at one scale and rotation, with its own grid.
struct Layout {
    template: CandidateParams,
    columns: u32,
    rows: u32,
    first: usize,
    first_block: usize,
    /// Bounding radius of the brush footprint.
    radius: f32,
}

struct Block {
    start: usize,
    end: usize,
    rung: u32,
}

pub struct GridSearch {
    layouts: Vec<Layout>,
    canvas: (f32, f32),
    scores: Vec<f32>,
    blocks: Vec<Block>,
    /// Best score of each block and the point holding it.
    block_best: Vec<(f32, usize)>,
    rungs: u32,
    scale_ratio: f32,
    rotation_step: f32,
    shape_resolution: f32,
    rng: SmallRng,
    pub placed: u32,
}

impl GridSearch {
    /// Lays out the grids and scores every point against the current canvas.
    pub fn new(gpu: &GpuContext, settings: &Settings, config: &GridConfig) -> Self {
        let res = gpu.shape_resolution as f32;
        let canvas = (gpu.canvas_size.0 as f32, gpu.canvas_size.1 as f32);
        let rungs = config.scales.max(1);
        let scale_ratio = if rungs > 1 {
            (settings.scale_max / settings.scale_min).powf(1.0 / (rungs - 1) as f32)
        } else {
            1.0
        };
        let rotations = if settings.evolve_rotation {
            config.rotations.max(1)
        } else {
            1
        };
        let mut layouts = Vec::new();
        let mut blocks = Vec::new();
        let mut total = 0;
        for shape_index in 0..gpu.num_shapes {
            for rung in 0..rungs {
                let scale = settings.scale_min * scale_ratio.powi(rung as i32);
                let size = scale * res;
                let step = (size / config.points_per_side).max(1.0);
                for turn in 0..rotations {
                    let columns = (canvas.0 / step).ceil().max(1.0) as u32;
                    let rows = (canvas.1 / step).ceil().max(1.0) as u32;
                    layouts.push(Layout {
                        template: CandidateParams {
                            shape_index,
                            x: 0.0,
                            y: 0.0,
                            rotation: turn as f32 * std::f32::consts::TAU / rotations as f32,
                            scale,
                            r: 0.5,
                            g: 0.5,
                            b: 0.5,
                            alpha: 1.0,
                            scale_y: scale,
                            use_original_color: if settings.use_original_colors { 1.0 } else { 0.0 },
                            hue_shift: 0.0,
                            saturation_scale: 1.0,
                            brightness_scale: 1.0,
                            cover_layer: 0.0,
                            pattern_color: 0,
                        },
                        columns,
                        rows,
                        first: total,
                        first_block: blocks.len(),
                        radius: footprint_radius(scale, res),
                    });
                    let end = total + columns as usize * rows as usize;
                    for start in (total..end).step_by(BLOCK) {
                        blocks.push(Block { start, end: (start + BLOCK).min(end), rung });
                    }
                    total = end;
                }
            }
        }
        let mut search = Self {
            layouts,
            canvas,
            scores: vec![f32::MAX; total],
            block_best: vec![(f32::MAX, 0); blocks.len()],
            blocks,
            rungs,
            scale_ratio,
            rotation_step: std::f32::consts::TAU / rotations as f32,
            shape_resolution: res,
            rng: SmallRng::from_entropy(),
            placed: 0,
        };
        search.rescore(gpu, (0..total).collect());
        search
    }

    pub fn len(&self) -> usize {
        self.scores.len()
    }

    /// Place the best shape the grid and the local search can find.
    pub fn step(&mut self, gpu: &GpuContext, settings: &Settings, config: &GridConfig) -> StepResult {
        if self.placed >= settings.max_shapes {
            return StepResult::Completed;
        }
        let Some((best, score)) = self.best(gpu, settings, config) else {
            return StepResult::Completed;
        };
        // The grid already holds every option, so a miss means it is done.
        if score >= 0.0 || (settings.use_min_improvement && score >= settings.min_improvement) {
            return StepResult::Completed;
        }
        if self.place(gpu, &best).is_none() {
            return StepResult::Completed;
        }
        StepResult::Accepted(best)
    }

    /// Best point of each of the `count` best blocks, as starting candidates
    /// for another search.
    pub fn seed_points(&self, count: usize) -> Vec<CandidateParams> {
        let mut blocks: Vec<usize> = (0..self.blocks.len()).collect();
        let count = count.min(blocks.len());
        if count == 0 {
            return Vec::new();
        }
        if count < blocks.len() {
            blocks.select_nth_unstable_by(count - 1, |a, b| {
                self.block_best[*a].0.total_cmp(&self.block_best[*b].0)
            });
            blocks.truncate(count);
        }
        blocks.iter().map(|&b| self.point(self.block_best[b].1)).collect()
    }

    /// Composite `shape` and rescore the grid points it touched.
    pub fn place(&mut self, gpu: &GpuContext, shape: &CandidateParams) -> Option<()> {
        gpu.composite_shape(shape);
        self.placed += 1;
        let dirty = self.overlapping(shape);
        self.rescore(gpu, dirty)
    }

    /// The best shape for the current canvas and its score, without placing it.
    pub fn best(
        &mut self,
        gpu: &GpuContext,
        settings: &Settings,
        config: &GridConfig,
    ) -> Option<(CandidateParams, f32)> {
        gpu.control.begin_search(config.generations);
        let seeds = self.seeds(config.seeds_per_scale);
        self.polish(gpu, settings, config, &seeds)
    }

    /// Cached score of every grid point (diagnostics).
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    /// Best score among the grid points themselves.
    pub fn best_point_score(&self) -> f32 {
        self.block_best.iter().map(|b| b.0).fold(f32::MAX, f32::min)
    }

    fn layout_of(&self, index: usize) -> &Layout {
        &self.layouts[self.layouts.partition_point(|l| l.first <= index) - 1]
    }

    fn spacing(&self, layout: &Layout) -> (f32, f32) {
        (
            self.canvas.0 / layout.columns as f32,
            self.canvas.1 / layout.rows as f32,
        )
    }

    fn point(&self, index: usize) -> CandidateParams {
        let layout = self.layout_of(index);
        let local = (index - layout.first) as u32;
        let (sx, sy) = self.spacing(layout);
        CandidateParams {
            x: ((local % layout.columns) as f32 + 0.5) * sx,
            y: ((local / layout.columns) as f32 + 0.5) * sy,
            ..layout.template
        }
    }

    /// Score `indices` (ascending) again. None when the GPU work was cancelled.
    fn rescore(&mut self, gpu: &GpuContext, indices: Vec<usize>) -> Option<()> {
        for part in indices.chunks(RESCORE_SLICE) {
            let mut candidates: Vec<_> = part.par_iter().map(|&i| self.point(i)).collect();
            let scores = gpu.evaluate_and_solve(&mut candidates);
            if scores.len() != part.len() {
                return None;
            }
            for (&index, score) in part.iter().zip(scores) {
                self.scores[index] = score;
            }
        }
        let mut blocks: Vec<usize> = indices
            .par_iter()
            .map(|&i| {
                let layout = self.layout_of(i);
                layout.first_block + (i - layout.first) / BLOCK
            })
            .collect();
        blocks.dedup();
        let scores = &self.scores;
        let refreshed: Vec<(usize, (f32, usize))> = blocks
            .into_par_iter()
            .map(|block| {
                let Block { start, end, .. } = self.blocks[block];
                let best = (start..end)
                    .map(|i| (scores[i], i))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap();
                (block, best)
            })
            .collect();
        for (block, best) in refreshed {
            self.block_best[block] = best;
        }
        Some(())
    }

    /// Best point of each of the `per_rung` best blocks of every scale rung.
    fn seeds(&self, per_rung: usize) -> Vec<usize> {
        let by_score = |a: &usize, b: &usize| self.block_best[*a].0.total_cmp(&self.block_best[*b].0);
        let mut seeds = Vec::new();
        for rung in 0..self.rungs {
            let mut blocks: Vec<usize> =
                (0..self.blocks.len()).filter(|&b| self.blocks[b].rung == rung).collect();
            let count = per_rung.min(blocks.len());
            if count == 0 {
                continue;
            }
            if count < blocks.len() {
                blocks.select_nth_unstable_by(count - 1, by_score);
                blocks.truncate(count);
            }
            seeds.extend(blocks.iter().map(|&b| self.block_best[b].1));
        }
        seeds
    }

    /// Short local search from every seed on its own, so no seed is dropped
    /// before it is polished; the best shape and its score.
    fn polish(
        &mut self,
        gpu: &GpuContext,
        settings: &Settings,
        config: &GridConfig,
        seeds: &[usize],
    ) -> Option<(CandidateParams, f32)> {
        let mut best: Vec<CandidateParams> = seeds.iter().map(|&i| self.point(i)).collect();
        let steps: Vec<(f32, f32)> = seeds.iter().map(|&i| self.spacing(self.layout_of(i))).collect();
        let mut best_scores = gpu.evaluate_and_solve(&mut best);
        if best_scores.len() != best.len() {
            return None;
        }
        let lowest = |scores: &[f32]| scores.iter().copied().fold(f32::MAX, f32::min);
        gpu.control.searched(lowest(&best_scores));
        let children_per_seed = config.children.max(1) as usize;
        for generation in 0..config.generations {
            let reach = 0.5_f32.powi(generation as i32);
            let mut children = Vec::with_capacity(best.len() * children_per_seed);
            for (parent, &step) in best.iter().zip(&steps) {
                for _ in 0..children_per_seed {
                    children.push(self.nudge(parent, step, reach, settings));
                }
            }
            let scores = gpu.evaluate_and_solve(&mut children);
            if scores.len() != children.len() {
                return None;
            }
            for (lineage, (family, family_scores)) in children
                .chunks(children_per_seed)
                .zip(scores.chunks(children_per_seed))
                .enumerate()
            {
                for (child, &score) in family.iter().zip(family_scores) {
                    if score < best_scores[lineage] {
                        best[lineage] = *child;
                        best_scores[lineage] = score;
                    }
                }
            }
            gpu.control.searched(lowest(&best_scores));
        }
        best.into_iter()
            .zip(best_scores)
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// A random neighbour within `reach` grid steps and scale/rotation rungs.
    fn nudge(
        &mut self,
        parent: &CandidateParams,
        step: (f32, f32),
        reach: f32,
        settings: &Settings,
    ) -> CandidateParams {
        let rng = &mut self.rng;
        let x = parent.x + rng.gen_range(-1.0..=1.0_f32) * step.0 * reach;
        let y = parent.y + rng.gen_range(-1.0..=1.0_f32) * step.1 * reach;
        let scale = (parent.scale * self.scale_ratio.powf(rng.gen_range(-0.5..=0.5_f32) * reach))
            .clamp(settings.scale_min, settings.scale_max);
        let rotation = if settings.evolve_rotation {
            (parent.rotation + rng.gen_range(-0.5..=0.5_f32) * self.rotation_step * reach)
                .rem_euclid(std::f32::consts::TAU)
        } else {
            parent.rotation
        };
        CandidateParams {
            x: x.clamp(0.0, self.canvas.0 - 1.0),
            y: y.clamp(0.0, self.canvas.1 - 1.0),
            scale,
            scale_y: scale,
            rotation,
            ..*parent
        }
    }

    /// Grid points whose footprint may share a pixel with `shape`, ascending.
    fn overlapping(&self, shape: &CandidateParams) -> Vec<usize> {
        let radius = footprint_radius(shape.scale.max(shape.scale_y), self.shape_resolution);
        let mut dirty = Vec::new();
        for layout in &self.layouts {
            let reach = radius + layout.radius;
            let (sx, sy) = self.spacing(layout);
            let range = |center: f32, step: f32, count: u32| {
                let low = ((center - reach) / step - 0.5).ceil().max(0.0) as u32;
                let high = ((center + reach) / step - 0.5).floor().min(count as f32 - 1.0);
                (low, high)
            };
            let (c0, c1) = range(shape.x, sx, layout.columns);
            let (r0, r1) = range(shape.y, sy, layout.rows);
            if c1 < 0.0 || r1 < 0.0 {
                continue;
            }
            for row in r0..=r1 as u32 {
                let dy = (row as f32 + 0.5) * sy - shape.y;
                for column in c0..=c1 as u32 {
                    let dx = (column as f32 + 0.5) * sx - shape.x;
                    if dx * dx + dy * dy <= reach * reach {
                        dirty.push(layout.first + (row * layout.columns + column) as usize);
                    }
                }
            }
        }
        dirty
    }
}

/// Radius of the circle around a rotated square brush, plus a margin for the
/// filtered compositing touching a pixel more than scoring does.
fn footprint_radius(scale: f32, shape_resolution: f32) -> f32 {
    0.5 * scale * shape_resolution * std::f32::consts::SQRT_2 + 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ShapeLayer;

    #[test]
    #[ignore = "requires GPU; checks that cached grid scores match a full rescore after placements"]
    fn cached_scores_match_fresh_scores_after_placements() {
        for use_original_colors in [false, true] {
            let side = 96u32;
            let res = 16u32;
            let settings = Settings {
                shape_resolution: res,
                max_texture_size: side,
                scale_min: 0.5,
                scale_max: 4.0,
                evolve_rotation: true,
                evolve_opacity: !use_original_colors,
                use_original_colors,
                use_min_improvement: false,
                ..Settings::default()
            };
            let target: Vec<u8> = (0..side * side)
                .flat_map(|p| {
                    let (x, y) = (p % side, p / side);
                    [(x * 2) as u8, (y * 2) as u8, ((x * y) % 251) as u8, 255]
                })
                .collect();
            let shapes: Vec<ShapeLayer> = (0..2u32)
                .map(|kind| ShapeLayer {
                    pixels: (0..res * res)
                        .flat_map(|p| {
                            let (x, y) = (p % res, p / res);
                            let inside = if kind == 0 { x >= y } else { (x as i32 - 8).abs() + (y as i32 - 8).abs() < 7 };
                            [200, (x * 15) as u8, 90, if inside { 255 } else { 0 }]
                        })
                        .collect(),
                })
                .collect();
            let mut gpu = GpuContext::new(&target, (side, side), &shapes, &settings).unwrap();
            gpu.solve_colors = !use_original_colors;
            let config = GridConfig {
                scales: 4,
                rotations: 3,
                points_per_side: 3.0,
                seeds_per_scale: 2,
                generations: 2,
                children: 4,
            };
            let mut search = GridSearch::new(&gpu, &settings, &config);
            let mut placed = 0;
            for _ in 0..6 {
                if let StepResult::Accepted(_) = search.step(&gpu, &settings, &config) {
                    placed += 1;
                }
            }
            assert!(placed > 0);
            let mut all: Vec<_> = (0..search.len()).map(|i| search.point(i)).collect();
            let fresh = gpu.evaluate_and_solve(&mut all);
            for (index, (&cached, &now)) in search.scores.iter().zip(&fresh).enumerate() {
                assert!(
                    (cached - now).abs() <= 1e-3 * now.abs().max(1.0),
                    "point {index} {:?}: cached {cached}, now {now}",
                    search.point(index)
                );
            }
            for (block, &(best, index)) in search.block_best.iter().enumerate() {
                let Block { start, end, .. } = search.blocks[block];
                let min = fresh[start..end].iter().copied().fold(f32::MAX, f32::min);
                assert!((best - min).abs() <= 1e-3 * min.abs().max(1.0));
                assert!((start..end).contains(&index));
            }
        }
    }
}
