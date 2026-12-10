// Candidate generation: error-guided positions, log-uniform scale, color heuristic sampling

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::settings::Settings;
use super::brush_variants::{BrushVariants, Target};
use crate::types::CandidateParams;

/// Side of one error-map cell in pixels.
const ERROR_CELL: u32 = 4;

/// Share of random candidates placed by the error map; the rest stay uniform
/// so regions the map underrates are still explored.
const GUIDED_SHARE: f32 = 0.85;

/// Share of children that try a similar brush at a full mutation step.
const SWAP_SHARE: f32 = 0.15;

/// Generates batches of randomized candidate shape placements.
///
/// Uses a fast PRNG (SmallRng) and samples color from the target image
/// with a 3×3 neighborhood average plus random deviation.
pub struct CandidateGenerator {
    rng: SmallRng,
    settings: Settings,
    /// RGBA8 target image pixel data (row-major, 4 bytes per pixel)
    target_pixels: Vec<u8>,
    target_width: u32,
    target_height: u32,
    black_target: bool,
    /// Running sum of per-cell canvas-vs-target error, row-major over
    /// `ERROR_CELL`-sized cells. Empty until `set_canvas` is called.
    error_cdf: Vec<f32>,
    /// When set, a candidate picks a mob uniformly, then the colors that fit
    /// the target under it.
    variants: Option<std::sync::Arc<BrushVariants>>,
    /// Recolored shapes that may still be placed.
    dyed_room: u32,
    /// When set, brushes are picked by how well their color fits the target
    /// under the candidate rather than uniformly.
    color_prior: Option<(std::sync::Arc<super::color_prior::ColorPrior>, super::color_prior::TargetMeans)>,
    /// Similar brushes per brush that a child may swap to.
    similar: Option<std::sync::Arc<Vec<Vec<u32>>>>,
    /// Per target pixel, how much its error counts.
    importance: Option<std::sync::Arc<Vec<f32>>>,
}

impl CandidateGenerator {
    /// Create a new CandidateGenerator.
    ///
    /// # Arguments
    /// * `settings` - Application settings containing scale/color parameters
    /// * `target_pixels` - RGBA8 pixel data of the target image
    /// * `target_size` - (width, height) of the target image
    pub fn new(settings: Settings, target_pixels: Vec<u8>, target_size: (u32, u32)) -> Self {
        let black_target = target_pixels
            .chunks_exact(4)
            .all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0);
        Self {
            error_cdf: Vec::new(),
            black_target,
            rng: SmallRng::from_entropy(),
            settings,
            target_pixels,
            target_width: target_size.0,
            target_height: target_size.1,
            variants: None,
            dyed_room: u32::MAX,
            color_prior: None,
            similar: None,
            importance: None,
        }
    }

    pub fn set_color_prior(&mut self, prior: Option<std::sync::Arc<super::color_prior::ColorPrior>>) {
        self.color_prior = prior.map(|prior| {
            let size = (self.target_width, self.target_height);
            (prior, super::color_prior::TargetMeans::new(&self.target_pixels, size))
        });
    }

    /// Aim candidates at the error that counts, the way the GPU weighs it.
    pub fn set_importance(&mut self, importance: Option<std::sync::Arc<Vec<f32>>>) {
        self.importance = importance;
    }

    /// Pixel importance weight at canvas coordinate `(x, y)` (defaults to `1.0`).
    pub fn importance_at(&self, x: u32, y: u32) -> f32 {
        let Some(imp) = &self.importance else {
            return 1.0;
        };
        let (w, h) = (self.target_width, self.target_height);
        if w == 0 || h == 0 {
            return 1.0;
        }
        let cx = x.min(w - 1) as usize;
        let cy = y.min(h - 1) as usize;
        imp.get(cy * w as usize + cx).copied().unwrap_or(1.0)
    }

    pub fn set_similar(&mut self, similar: Option<std::sync::Arc<Vec<Vec<u32>>>>) {
        self.similar = similar;
    }

    /// A similar brush for a child, for `SWAP_SHARE` of children at a full
    /// mutation `step`.
    pub fn similar_shape(&self, shape_index: u32, step: f32, rng: &mut impl Rng) -> Option<u32> {
        let similar = self.similar.as_ref()?.get(shape_index as usize)?;
        if similar.is_empty() || rng.gen::<f32>() >= SWAP_SHARE * step {
            return None;
        }
        Some(similar[rng.gen_range(0..similar.len())])
    }

    pub fn set_variants(&mut self, variants: Option<std::sync::Arc<BrushVariants>>) {
        self.variants = variants;
    }

    /// Lets the next search recolor mobs only while fewer than
    /// `max_dyed_share` of `max_shapes` of the `placed` shapes are recolored.
    pub fn limit_dyed<'a>(&mut self, placed: impl IntoIterator<Item = &'a CandidateParams>) {
        self.dyed_room = if self.settings.max_dyed_share >= 1.0 {
            u32::MAX
        } else {
            let limit = (self.settings.max_dyed_share * self.settings.max_shapes as f32).round() as u32;
            let dyed = placed.into_iter().filter(|p| self.is_dyed(p)).count() as u32;
            limit.saturating_sub(dyed)
        };
    }

    /// Drops the recolored shapes that do not fit the room `limit_dyed` left,
    /// keeping the order of the rest.
    pub fn keep_dyed_within_limit(&self, shapes: &mut Vec<(CandidateParams, f32)>) {
        let mut room = self.dyed_room;
        shapes.retain(|(shape, _)| {
            let fits = !self.is_dyed(shape) || room > 0;
            if fits && self.is_dyed(shape) {
                room -= 1;
            }
            fits
        });
    }

    pub fn is_dyed(&self, shape: &CandidateParams) -> bool {
        self.variants.as_ref().is_some_and(|v| v.is_dyed(shape))
    }

    fn pick_shape(&mut self, num_shapes: u32) -> u32 {
        match &self.variants {
            Some(variants) => {
                let group = self.rng.gen_range(0..variants.group_count());
                variants.random_member(group, &mut self.rng)
            }
            None => self.rng.gen_range(0..num_shapes),
        }
    }

    /// The shape in the colors of its mob that fit the target under it best.
    pub fn recolor(&self, shape: CandidateParams) -> CandidateParams {
        let Some(variants) = &self.variants else {
            return shape;
        };
        let target = Target {
            pixels: &self.target_pixels,
            size: (self.target_width, self.target_height),
            shape_resolution: self.settings.shape_resolution,
        };
        variants.recolor(shape, self.dyed_room > 0, &target)
    }

    /// `recolor` for each candidate, spread over all cores.
    pub fn recolor_all<'a>(&self, candidates: impl IntoParallelIterator<Item = &'a mut CandidateParams>) {
        if self.variants.is_some() {
            candidates.into_par_iter().for_each(|c| *c = self.recolor(*c));
        }
    }

    /// Exact black is already optimal on an empty canvas. Forced placement must
    /// still run when the user disables the improvement threshold.
    pub fn empty_canvas_is_solution(&self) -> bool {
        self.black_target
            && self.settings.use_min_improvement
            && self.settings.min_improvement <= 0.0
    }

    /// Rebuild the error map from the current canvas (RGBA8, target-sized), so
    /// random candidates can be aimed at the places that still differ.
    pub fn set_canvas(&mut self, canvas: &[u8]) {
        let cells_x = self.target_width.div_ceil(ERROR_CELL) as usize;
        let cells_y = self.target_height.div_ceil(ERROR_CELL) as usize;
        let mut cells = vec![0.0f32; cells_x * cells_y];
        for y in 0..self.target_height as usize {
            let row = y * self.target_width as usize * 4;
            let cell_row = (y / ERROR_CELL as usize) * cells_x;
            for x in 0..self.target_width as usize {
                let i = row + x * 4;
                let mut error = 0.0f32;
                for channel in 0..3 {
                    let d = f32::from(canvas[i + channel]) - f32::from(self.target_pixels[i + channel]);
                    error += d * d;
                }
                if let Some(importance) = &self.importance {
                    error *= importance[i / 4];
                }
                cells[cell_row + x / ERROR_CELL as usize] += error;
            }
        }
        let mut sum = 0.0f32;
        for cell in &mut cells {
            sum += *cell;
            *cell = sum;
        }
        self.error_cdf = cells;
    }

    /// Random position, weighted by the error map when one is set.
    fn sample_position(&mut self, canvas_width: u32, canvas_height: u32) -> (f32, f32) {
        let total = self.error_cdf.last().copied().unwrap_or(0.0);
        if total > 0.0 && self.rng.gen::<f32>() < GUIDED_SHARE {
            let pick = self.rng.gen::<f32>() * total;
            let cell = self.error_cdf.partition_point(|&v| v < pick).min(self.error_cdf.len() - 1);
            let cells_x = canvas_width.div_ceil(ERROR_CELL) as usize;
            let x = (cell % cells_x) as f32 * ERROR_CELL as f32 + self.rng.gen::<f32>() * ERROR_CELL as f32;
            let y = (cell / cells_x) as f32 * ERROR_CELL as f32 + self.rng.gen::<f32>() * ERROR_CELL as f32;
            return (
                x.min((canvas_width - 1) as f32).floor(),
                y.min((canvas_height - 1) as f32).floor(),
            );
        }
        (
            self.rng.gen_range(0..canvas_width) as f32,
            self.rng.gen_range(0..canvas_height) as f32,
        )
    }

    /// RGBA8 pixels of the target frame.
    pub fn target_pixels(&self) -> &[u8] {
        &self.target_pixels
    }

    /// Per-brush allowance mask reflecting variant toggles and `max_dyed_share` room.
    pub fn allowed_brush_mask(&self, num_shapes: usize) -> Vec<bool> {
        match &self.variants {
            Some(variants) => variants.allowed_mask(self.dyed_room > 0, num_shapes),
            None => vec![true; num_shapes],
        }
    }

    /// Generate a batch of candidate shape placements.
    ///
    /// Produces exactly `batch_size` candidates with randomized parameters:
    /// - shape_index: uniform [0, num_shapes - 1]
    /// - x, y: mostly where the canvas differs from the target (see `set_canvas`)
    /// - rotation: uniform [0, 2π)
    /// - scale: log-uniform [scale_min, scale_max]
    /// - color: sampled from target 3×3 neighborhood + random deviation
    /// - alpha: uniform [0.1, 1.0]
    ///
    /// # Arguments
    /// * `batch_size` - Number of candidates to generate
    /// * `canvas_size` - (width, height) of the canvas
    /// * `num_shapes` - Number of available shape textures
    pub fn generate_batch(
        &mut self,
        batch_size: u32,
        canvas_size: (u32, u32),
        num_shapes: u32,
    ) -> Vec<CandidateParams> {
        let (canvas_width, canvas_height) = canvas_size;

        let mut candidates = Vec::with_capacity(batch_size as usize);

        for _ in 0..batch_size {
            let mut shape_index = self.pick_shape(num_shapes);
            let (x, y) = self.sample_position(canvas_width, canvas_height);
            let (r, g, b) = self.sample_color_at(x as u32, y as u32);
            let rotation = if self.settings.evolve_rotation {
                self.rng.gen_range(0.0..std::f32::consts::TAU)
            } else {
                0.0
            };
            let scale = self.sample_scale();
            if let Some((prior, means)) = &self.color_prior {
                let size = scale * self.settings.shape_resolution as f32;
                shape_index = prior.pick(means.mean(x, y, prior.half_window(size)), &mut self.rng);
            }
            // Per-axis (Y) scale. With non-uniform scaling enabled it is sampled
            // independently so shapes can start stretched/squashed; otherwise it
            // mirrors `scale` for classic uniform sizing.
            let scale_y = if self.settings.evolve_non_uniform_scale {
                self.sample_scale()
            } else {
                scale
            };
            let alpha = if self.settings.evolve_opacity {
                self.rng.gen_range(0.1..=1.0_f32)
            } else {
                1.0
            };

            let (hue_shift, saturation_scale, brightness_scale) =
                if self.settings.use_original_colors {
                    let hue_shift = if self.settings.evolve_hue {
                        self.rng.gen_range(0.0..1.0_f32)
                    } else {
                        0.0
                    };
                    let saturation_scale = if self.settings.evolve_saturation {
                        self.rng.gen_range(0.0..=2.0_f32)
                    } else {
                        1.0
                    };
                    let brightness_scale = if self.settings.evolve_brightness {
                        self.rng.gen_range(0.2..=2.0_f32)
                    } else {
                        1.0
                    };
                    (hue_shift, saturation_scale, brightness_scale)
                } else {
                    (0.0, 1.0, 1.0)
                };

            let mut candidate = CandidateParams {
                shape_index,
                x,
                y,
                rotation,
                scale,
                r,
                g,
                b,
                alpha,
                scale_y,
                use_original_color: if self.settings.use_original_colors {
                    1.0
                } else {
                    0.0
                },
                hue_shift,
                saturation_scale,
                brightness_scale,
                cover_layer: 0.0,
                pattern_color: 0,
            };
            self.settings.keep_proportions(&mut candidate);
            candidates.push(candidate);
        }
        self.recolor_all(&mut candidates);

        candidates
    }

    /// Starting scale of one random candidate. Log-uniform, so every size
    /// class from specks to background fills gets a similar share of tries.
    fn sample_scale(&mut self) -> f32 {
        let min = self.settings.scale_min;
        let max = self.settings.scale_max.max(min);
        min * (max / min).powf(self.rng.gen::<f32>())
    }

    /// Sample color from the target image at (x, y) using a 3×3 neighborhood average.
    /// Returns normalized (r, g, b) values in [0.0, 1.0] without random deviation.
    /// Used by the evolutionary algorithm to assign colors based on position.
    pub fn sample_color_at(&self, x: u32, y: u32) -> (f32, f32, f32) {
        let (avg_r, avg_g, avg_b) = self.sample_3x3_average(x, y);
        (
            avg_r as f32 / 255.0,
            avg_g as f32 / 255.0,
            avg_b as f32 / 255.0,
        )
    }

    /// Sample the average RGB values from a 3×3 neighborhood centered at (x, y).
    ///
    /// Coordinates are clamped to valid texture bounds [0, width-1] × [0, height-1].
    /// Returns average (r, g, b) as u8 values.
    fn sample_3x3_average(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let mut sum_r: u32 = 0;
        let mut sum_g: u32 = 0;
        let mut sum_b: u32 = 0;

        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                // Clamp sampling coordinates to valid texture bounds
                let sx = (x as i32 + dx).clamp(0, self.target_width as i32 - 1) as u32;
                let sy = (y as i32 + dy).clamp(0, self.target_height as i32 - 1) as u32;

                let idx = ((sy * self.target_width + sx) * 4) as usize;
                sum_r += self.target_pixels[idx] as u32;
                sum_g += self.target_pixels[idx + 1] as u32;
                sum_b += self.target_pixels[idx + 2] as u32;
            }
        }

        ((sum_r / 9) as u8, (sum_g / 9) as u8, (sum_b / 9) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_settings() -> Settings {
        Settings::default()
    }

    /// Create a simple 4×4 RGBA target image filled with a solid color.
    fn solid_target(r: u8, g: u8, b: u8, width: u32, height: u32) -> Vec<u8> {
        let pixel_count = (width * height) as usize;
        let mut pixels = Vec::with_capacity(pixel_count * 4);
        for _ in 0..pixel_count {
            pixels.push(r);
            pixels.push(g);
            pixels.push(b);
            pixels.push(255); // alpha
        }
        pixels
    }

    #[test]
    fn recolored_shapes_stay_within_their_share_of_max_shapes() {
        let settings = Settings {
            use_original_colors: true,
            max_shapes: 10,
            max_dyed_share: 0.2,
            ..default_settings()
        };
        let layer = |rgb: [u8; 3]| crate::types::ShapeLayer {
            pixels: [rgb[0], rgb[1], rgb[2], 255].repeat(16 * 16),
        };
        let names = ["sheep.png".into(), "sheep__dye_red.png".into()];
        let variants = BrushVariants::load(&names, &[layer([230, 230, 230]), layer([132, 34, 28])], &settings);
        let mut generator = CandidateGenerator::new(settings, solid_target(150, 30, 30, 32, 32), (32, 32));
        generator.set_variants(variants);
        let base = generator.generate_batch(1, (32, 32), 2)[0];
        let sheep = |shape_index| CandidateParams {
            shape_index,
            x: 16.0,
            y: 16.0,
            scale: 0.1,
            scale_y: 0.1,
            ..base
        };
        let (plain, red) = (sheep(0), sheep(1));

        generator.limit_dyed([&red]);
        assert_eq!(generator.recolor(plain).shape_index, 1);
        let mut found = vec![(red, -3.0), (plain, -2.0), (red, -1.0)];
        generator.keep_dyed_within_limit(&mut found);
        assert_eq!(found.iter().map(|(s, _)| s.shape_index).collect::<Vec<_>>(), [1, 0]);

        generator.limit_dyed([&red, &red, &plain]);
        assert_eq!(generator.recolor(red).shape_index, 0);
    }

    #[test]
    fn test_generate_batch_produces_exact_count() {
        let settings = default_settings();
        let target = solid_target(128, 64, 200, 64, 64);
        let mut gen = CandidateGenerator::new(settings, target, (64, 64));

        let batch = gen.generate_batch(100, (64, 64), 4);
        assert_eq!(batch.len(), 100);
    }

    #[test]
    fn rotation_lock_applies_to_initial_population() {
        let settings = Settings {
            evolve_rotation: false,
            ..Settings::default()
        };
        let mut generator =
            CandidateGenerator::new(settings, solid_target(128, 64, 200, 64, 64), (64, 64));
        assert!(generator
            .generate_batch(300, (64, 64), 4)
            .iter()
            .all(|p| p.rotation == 0.0));
    }

    #[test]
    fn test_candidate_params_within_bounds() {
        let settings = default_settings();
        let target = solid_target(100, 150, 200, 128, 128);
        let mut gen = CandidateGenerator::new(settings.clone(), target, (128, 128));

        let batch = gen.generate_batch(500, (128, 128), 8);

        for candidate in &batch {
            assert!(candidate.shape_index < 8, "shape_index out of bounds");
            assert!(
                candidate.x >= 0.0 && candidate.x < 128.0,
                "x out of bounds: {}",
                candidate.x
            );
            assert!(
                candidate.y >= 0.0 && candidate.y < 128.0,
                "y out of bounds: {}",
                candidate.y
            );
            assert!(
                candidate.rotation >= 0.0 && candidate.rotation < std::f32::consts::TAU,
                "rotation out of bounds: {}",
                candidate.rotation
            );
            assert!(
                candidate.scale >= settings.scale_min && candidate.scale <= settings.scale_max,
                "scale out of bounds: {}",
                candidate.scale
            );
            assert!(
                candidate.r >= 0.0 && candidate.r <= 1.0,
                "r out of bounds: {}",
                candidate.r
            );
            assert!(
                candidate.g >= 0.0 && candidate.g <= 1.0,
                "g out of bounds: {}",
                candidate.g
            );
            assert!(
                candidate.b >= 0.0 && candidate.b <= 1.0,
                "b out of bounds: {}",
                candidate.b
            );
            assert!(
                candidate.alpha >= 0.1 && candidate.alpha <= 1.0,
                "alpha out of bounds: {}",
                candidate.alpha
            );
        }
    }

    #[test]
    fn test_color_sampling_solid_target() {
        let settings = default_settings();
        let target = solid_target(100, 150, 200, 16, 16);
        let mut gen = CandidateGenerator::new(settings.clone(), target, (16, 16));

        // For a solid color target, the 3×3 average should be the same color
        let (avg_r, avg_g, avg_b) = gen.sample_3x3_average(8, 8);
        assert_eq!(avg_r, 100);
        assert_eq!(avg_g, 150);
        assert_eq!(avg_b, 200);
    }

    #[test]
    fn test_color_sampling_clamped_at_corner() {
        let settings = default_settings();
        let target = solid_target(50, 100, 150, 4, 4);
        let mut gen = CandidateGenerator::new(settings, target, (4, 4));

        // Sampling at (0, 0) should clamp negative offsets to (0, 0)
        let (avg_r, avg_g, avg_b) = gen.sample_3x3_average(0, 0);
        // For a solid target, clamping doesn't change the result
        assert_eq!(avg_r, 50);
        assert_eq!(avg_g, 100);
        assert_eq!(avg_b, 150);
    }

    #[test]
    fn test_batch_size_zero() {
        let settings = default_settings();
        let target = solid_target(0, 0, 0, 4, 4);
        let mut gen = CandidateGenerator::new(settings, target, (4, 4));

        let batch = gen.generate_batch(0, (4, 4), 4);
        assert!(batch.is_empty());
    }

    #[test]
    fn test_padding_is_zero() {
        let settings = default_settings();
        let target = solid_target(128, 128, 128, 32, 32);
        let mut gen = CandidateGenerator::new(settings, target, (32, 32));

        let batch = gen.generate_batch(10, (32, 32), 2);
        for candidate in &batch {
            assert_eq!((candidate.cover_layer, candidate.pattern_color), (0.0, 0));
        }
    }

    #[test]
    fn test_uniform_scale_sets_scale_y_equal() {
        let settings = default_settings(); // evolve_non_uniform_scale = false
        let target = solid_target(128, 128, 128, 32, 32);
        let mut gen = CandidateGenerator::new(settings, target, (32, 32));

        let batch = gen.generate_batch(50, (32, 32), 2);
        for candidate in &batch {
            assert_eq!(
                candidate.scale, candidate.scale_y,
                "uniform scaling must keep scale_y == scale"
            );
            assert_eq!(candidate.use_original_color, 0.0);
        }
    }

    #[test]
    fn test_non_uniform_scale_allows_different_axes() {
        let mut settings = default_settings();
        settings.evolve_non_uniform_scale = true;
        let target = solid_target(128, 128, 128, 32, 32);
        let mut gen = CandidateGenerator::new(settings.clone(), target, (32, 32));

        let batch = gen.generate_batch(200, (32, 32), 2);
        // At least one candidate should have differing axes (probabilistically certain).
        let any_different = batch
            .iter()
            .any(|c| (c.scale - c.scale_y).abs() > f32::EPSILON);
        assert!(
            any_different,
            "non-uniform scaling should produce differing axis scales"
        );
        for candidate in &batch {
            assert!(
                candidate.scale_y >= settings.scale_min && candidate.scale_y <= settings.scale_max,
                "scale_y out of bounds: {}",
                candidate.scale_y
            );
        }
    }

    #[test]
    fn test_original_colors_flag_set() {
        let mut settings = default_settings();
        settings.use_original_colors = true;
        let target = solid_target(128, 128, 128, 32, 32);
        let mut gen = CandidateGenerator::new(settings, target, (32, 32));

        let batch = gen.generate_batch(10, (32, 32), 2);
        for candidate in &batch {
            assert_eq!(candidate.use_original_color, 1.0);
        }
    }

    #[test]
    fn test_hue_saturation_neutral_when_disabled() {
        // Real-color mode but hue/saturation/brightness evolution OFF → neutral values.
        let mut settings = default_settings();
        settings.use_original_colors = true;
        settings.evolve_hue = false;
        settings.evolve_saturation = false;
        settings.evolve_brightness = false;
        let target = solid_target(128, 128, 128, 32, 32);
        let mut gen = CandidateGenerator::new(settings, target, (32, 32));

        let batch = gen.generate_batch(50, (32, 32), 2);
        for candidate in &batch {
            assert_eq!(candidate.hue_shift, 0.0);
            assert_eq!(candidate.saturation_scale, 1.0);
            assert_eq!(candidate.brightness_scale, 1.0);
        }
    }

    #[test]
    fn test_hue_saturation_evolve_only_in_real_color_mode() {
        // Toggles on but classic (tint) mode → still neutral, never applied.
        let mut settings = default_settings();
        settings.use_original_colors = false;
        settings.evolve_hue = true;
        settings.evolve_saturation = true;
        settings.evolve_brightness = true;
        let target = solid_target(128, 128, 128, 32, 32);
        let mut gen = CandidateGenerator::new(settings, target, (32, 32));

        let batch = gen.generate_batch(50, (32, 32), 2);
        for candidate in &batch {
            assert_eq!(candidate.hue_shift, 0.0);
            assert_eq!(candidate.saturation_scale, 1.0);
            assert_eq!(candidate.brightness_scale, 1.0);
        }
    }

    #[test]
    fn test_hue_saturation_randomized_in_real_color_mode() {
        let mut settings = default_settings();
        settings.use_original_colors = true;
        settings.evolve_hue = true;
        settings.evolve_saturation = true;
        settings.evolve_brightness = true;
        let target = solid_target(128, 128, 128, 32, 32);
        let mut gen = CandidateGenerator::new(settings, target, (32, 32));

        let batch = gen.generate_batch(200, (32, 32), 2);
        // Values stay within their valid ranges.
        for candidate in &batch {
            assert!(
                candidate.hue_shift >= 0.0 && candidate.hue_shift < 1.0,
                "hue_shift out of range: {}",
                candidate.hue_shift
            );
            assert!(
                candidate.saturation_scale >= 0.0 && candidate.saturation_scale <= 2.0,
                "saturation_scale out of range: {}",
                candidate.saturation_scale
            );
            assert!(
                candidate.brightness_scale >= 0.2 && candidate.brightness_scale <= 2.0,
                "brightness_scale out of range: {}",
                candidate.brightness_scale
            );
        }
        // Probabilistically certain to differ from neutral somewhere.
        assert!(batch.iter().any(|c| c.hue_shift != 0.0));
        assert!(batch
            .iter()
            .any(|c| (c.saturation_scale - 1.0).abs() > f32::EPSILON));
        assert!(batch
            .iter()
            .any(|c| (c.brightness_scale - 1.0).abs() > f32::EPSILON));
    }
}
