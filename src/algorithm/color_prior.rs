//! Picks brushes painted in their own colors by how well their mean color
//! matches the target under their footprint, so a search tries the blue fish
//! on blue patches more often than the creeper. The search still scores every
//! candidate exactly; this only decides which brushes get tried.

use rand::Rng;

use super::brush_variants::{mean_opaque_color, perceptual};
use crate::types::ShapeLayer;

/// Color distance at which a brush is tried e^-1 times as often. Sharper
/// values starve brushes that win by shape rather than color.
pub const TAU: f32 = 0.02;

/// Share of picks that ignore color, so brushes that win by shape still get
/// tried.
pub const FLOOR: f32 = 0.25;

/// Levels per RGB channel of the table of pick weights.
const LEVELS: usize = 16;

/// Pick weights depend only on the mean target color, so they are tabulated
/// once per brush set; `TargetMeans` gives that mean for any frame.
pub struct ColorPrior {
    /// Cumulative pick weights of all brushes, for every quantized mean color.
    cdfs: Vec<f32>,
    count: usize,
    /// Half side of the opaque part of an average brush, as a share of its
    /// size. One window for all brushes keeps a pick to one table lookup.
    reach: f32,
    floor: f32,
}

impl ColorPrior {
    pub fn new(layers: &[ShapeLayer], luma_weight: f32, tau: f32, floor: f32) -> Self {
        let colors: Vec<[f32; 3]> = layers
            .iter()
            .map(|l| perceptual(mean_opaque_color(&l.pixels), luma_weight))
            .collect();
        let count = colors.len();
        let mut cdfs = Vec::with_capacity(LEVELS.pow(3) * count);
        for cell in 0..LEVELS.pow(3) {
            let rgb = [cell / (LEVELS * LEVELS), cell / LEVELS % LEVELS, cell % LEVELS]
                .map(|level| (level as f32 + 0.5) / LEVELS as f32);
            let mean = perceptual(rgb, luma_weight);
            let mut total = 0.0;
            for c in &colors {
                let d = [c[0] - mean[0], c[1] - mean[1], c[2] - mean[2]];
                total += (-(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / tau).exp();
                cdfs.push(total);
            }
        }
        let reach = layers
            .iter()
            .map(|l| {
                let opaque = l.pixels.chunks_exact(4).filter(|p| p[3] >= 128).count();
                0.5 * (opaque as f32 / (l.pixels.len() / 4) as f32).sqrt()
            })
            .sum::<f32>()
            / count.max(1) as f32;
        Self { cdfs, count, reach, floor }
    }

    /// Half side of the window a brush of `size` pixels is matched over.
    pub fn half_window(&self, size: f32) -> f32 {
        (self.reach * size).max(0.5)
    }

    /// A brush for a candidate whose footprint averages `mean` (RGB, 0–1).
    pub fn pick(&self, mean: [f32; 3], rng: &mut impl Rng) -> u32 {
        if rng.gen::<f32>() < self.floor {
            return rng.gen_range(0..self.count) as u32;
        }
        let level = |v: f32| ((v * LEVELS as f32) as usize).min(LEVELS - 1);
        let cell = (level(mean[0]) * LEVELS + level(mean[1])) * LEVELS + level(mean[2]);
        let cdf = &self.cdfs[cell * self.count..(cell + 1) * self.count];
        let total = cdf[self.count - 1];
        if !(total > 0.0) {
            return rng.gen_range(0..self.count) as u32;
        }
        let x = rng.gen::<f32>() * total;
        cdf.partition_point(|&c| c < x).min(self.count - 1) as u32
    }
}

/// Mean RGB of any box of a frame in four reads: a summed-area table.
pub struct TargetMeans {
    /// (width + 1) × (height + 1) running sums of RGB in 0–1.
    table: Vec<[f64; 3]>,
    width: usize,
    height: usize,
}

impl TargetMeans {
    pub fn new(target: &[u8], size: (u32, u32)) -> Self {
        let (width, height) = (size.0 as usize, size.1 as usize);
        let mut table = vec![[0.0f64; 3]; (width + 1) * (height + 1)];
        for y in 0..height {
            let mut row = [0.0f64; 3];
            for x in 0..width {
                let p = &target[(y * width + x) * 4..][..3];
                for k in 0..3 {
                    row[k] += f64::from(p[k]) / 255.0;
                    table[(y + 1) * (width + 1) + x + 1][k] = table[y * (width + 1) + x + 1][k] + row[k];
                }
            }
        }
        Self { table, width, height }
    }

    /// Mean color over the box of half side `half` around (x, y).
    pub fn mean(&self, x: f32, y: f32, half: f32) -> [f32; 3] {
        let clamp = |v: f32, max: usize| (v.round().max(0.0) as usize).min(max);
        let (x0, x1) = (clamp(x - half, self.width - 1), clamp(x + half, self.width - 1) + 1);
        let (y0, y1) = (clamp(y - half, self.height - 1), clamp(y + half, self.height - 1) + 1);
        let at = |x: usize, y: usize| self.table[y * (self.width + 1) + x];
        let area = ((x1 - x0) * (y1 - y0)) as f64;
        std::array::from_fn(|k| ((at(x1, y1)[k] - at(x0, y1)[k] - at(x1, y0)[k] + at(x0, y0)[k]) / area) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn flat(rgb: [u8; 3]) -> ShapeLayer {
        ShapeLayer {
            pixels: (0..16 * 16).flat_map(|_| [rgb[0], rgb[1], rgb[2], 255]).collect(),
        }
    }

    #[test]
    fn brushes_matching_the_target_color_are_picked_most() {
        // Left half blue, right half yellow.
        let (w, h) = (64u32, 32u32);
        let target: Vec<u8> = (0..w * h)
            .flat_map(|p| if p % w < w / 2 { [20, 40, 220, 255] } else { [240, 220, 30, 255] })
            .collect();
        let brushes = [flat([30, 50, 200]), flat([230, 210, 40]), flat([200, 30, 30])];
        let prior = ColorPrior::new(&brushes, 1.0, TAU, FLOOR);
        let means = TargetMeans::new(&target, (w, h));
        let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
        for (x, expected) in [(10.0, 0), (54.0, 1)] {
            let mean = means.mean(x, 16.0, prior.half_window(12.0));
            let mut counts = [0u32; 3];
            for _ in 0..3000 {
                counts[prior.pick(mean, &mut rng) as usize] += 1;
            }
            assert!(counts[expected] > 2000, "{counts:?}");
            // The floor still tries every brush.
            assert!(counts.iter().all(|&c| c > 150), "{counts:?}");
        }
        let mean = means.mean(10.0, 16.0, 4.0);
        let blue = [20.0 / 255.0, 40.0 / 255.0, 220.0 / 255.0];
        assert!((0..3).all(|k| (mean[k] - blue[k]).abs() < 1e-4), "{mean:?} vs {blue:?}");
    }
}
