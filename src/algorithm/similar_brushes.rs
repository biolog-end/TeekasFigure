//! Brushes that look alike. Mutation never changes the brush on its own, so
//! without this a search keeps whichever brushes its first random batch drew.

use super::brush_variants::{mean_opaque_color, perceptual};
use crate::types::ShapeLayer;

/// Look-alikes kept per brush.
pub const COUNT: usize = 8;

/// Cells per side of the silhouette a tinted brush is compared by.
const SILHOUETTE_CELLS: usize = 8;

/// For every brush, up to `count` most similar brushes of other groups: by mean
/// color for brushes painted in their own colors, by silhouette for tinted
/// ones. `group` maps a brush to its mob, so another dye of the same mob,
/// which recoloring reaches anyway, is not offered.
pub fn similar_brushes(
    layers: &[ShapeLayer],
    own_colors: bool,
    luma_weight: f32,
    count: usize,
    group: impl Fn(usize) -> usize,
) -> Vec<Vec<u32>> {
    let features: Vec<Vec<f32>> = layers
        .iter()
        .map(|layer| {
            if own_colors {
                perceptual(mean_opaque_color(&layer.pixels), luma_weight).to_vec()
            } else {
                silhouette(&layer.pixels)
            }
        })
        .collect();
    (0..layers.len())
        .map(|i| {
            let mut others: Vec<(f32, usize)> = (0..layers.len())
                .filter(|&j| group(j) != group(i))
                .map(|j| {
                    let d: f32 = features[i].iter().zip(&features[j]).map(|(a, b)| (a - b) * (a - b)).sum();
                    (d, j)
                })
                .collect();
            others.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut seen = Vec::new();
            others
                .into_iter()
                .filter(|&(_, j)| {
                    let fresh = !seen.contains(&group(j));
                    seen.push(group(j));
                    fresh
                })
                .take(count)
                .map(|(_, j)| j as u32)
                .collect()
        })
        .collect()
}

/// Opacity on a coarse grid over the square brush texture.
fn silhouette(pixels: &[u8]) -> Vec<f32> {
    let side = ((pixels.len() / 4) as f64).sqrt() as usize;
    let mut cells = vec![0.0f32; SILHOUETTE_CELLS * SILHOUETTE_CELLS];
    for y in 0..side {
        for x in 0..side {
            let cell = (y * SILHOUETTE_CELLS / side) * SILHOUETTE_CELLS + x * SILHOUETTE_CELLS / side;
            cells[cell] += f32::from(pixels[(y * side + x) * 4 + 3]) / 255.0;
        }
    }
    let per_cell = ((side * side) as f32 / cells.len() as f32).max(1.0);
    cells.iter_mut().for_each(|c| *c /= per_cell);
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brush(rgb: [u8; 3], opaque: impl Fn(usize, usize) -> bool) -> ShapeLayer {
        ShapeLayer {
            pixels: (0..16 * 16)
                .flat_map(|p| [rgb[0], rgb[1], rgb[2], if opaque(p % 16, p / 16) { 255 } else { 0 }])
                .collect(),
        }
    }

    #[test]
    fn neighbors_are_the_closest_brushes_of_other_groups() {
        let full = |_: usize, _: usize| true;
        let layers = [
            brush([20, 40, 220], full),
            brush([30, 50, 200], full),
            brush([25, 45, 210], full),
            brush([230, 210, 40], full),
        ];
        // Brushes 1 and 2 are one mob in two dyes.
        let group = |i: usize| [0, 1, 1, 2][i];
        let colors = similar_brushes(&layers, true, 1.0, 8, group);
        assert_eq!(colors[0], vec![2, 3], "one brush per group, closest color first");
        assert_eq!(colors[3], vec![1, 0]);

        let shapes = [
            brush([128; 3], |x, _| x < 8),
            brush([128; 3], |x, _| x < 9),
            brush([128; 3], |_, y| y < 8),
        ];
        let silhouettes = similar_brushes(&shapes, false, 1.0, 1, |i| i);
        // The top half shares more with the slightly wider left half.
        assert_eq!(silhouettes, vec![vec![1], vec![0], vec![1]]);
    }
}
