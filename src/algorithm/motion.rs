//! Motion between two keyframes, so a shape can ride along with what moved
//! under it instead of dying and being searched for anew.

use rayon::prelude::*;

use super::scene_cut::Luma;
use super::visibility::{for_each_opaque_pixel, AlphaMask};
use crate::types::CandidateParams;

/// Block side in half-resolution pixels; 16 canvas pixels.
const BLOCK: usize = 8;
const CANVAS_BLOCK: u32 = 2 * BLOCK as u32;

/// Search reach at quarter resolution, then around the doubled coarse match
/// at half resolution: up to ±34 canvas pixels in all.
const COARSE_REACH: i32 = 8;
const FINE_REACH: i32 = 1;

/// Blocks flatter than this (mean distance from their mean luma) cannot tell
/// where they moved.
const TEXTURE: f32 = 0.02;

/// A match whose mean difference exceeds this share of the block's contrast
/// is something that appeared or vanished, not motion.
const MISMATCH: f32 = 0.6;

/// Cell side of a dense flow, in canvas pixels.
const DENSE_CELL: u32 = 2;

pub struct Motion {
    /// Canvas pixels per cell side.
    cell: u32,
    cells_x: usize,
    cells_y: usize,
    /// Canvas-pixel motion of every cell; None where it is unknown.
    vectors: Vec<Option<[f32; 2]>>,
}

impl Motion {
    /// Dense forward flow (x plane, then y plane, canvas pixels per pixel)
    /// averaged over cells.
    pub fn dense(size: (u32, u32), flow: &[f32]) -> Self {
        let (w, h) = (size.0 as usize, size.1 as usize);
        let side = DENSE_CELL as usize;
        let (cells_x, cells_y) = (w / side, h / side);
        let vectors = (0..cells_x * cells_y)
            .into_par_iter()
            .map(|cell| {
                let (x0, y0) = (cell % cells_x * side, cell / cells_x * side);
                let mean = |plane: &[f32]| {
                    (0..side * side).map(|i| plane[(y0 + i / side) * w + x0 + i % side]).sum::<f32>()
                        / (side * side) as f32
                };
                Some([mean(&flow[..w * h]), mean(&flow[w * h..])])
            })
            .collect();
        Self { cell: DENSE_CELL, cells_x, cells_y, vectors }
    }

    pub fn between(previous: &Luma, next: &Luma) -> Self {
        let (blocks_x, blocks_y) = (previous.width / BLOCK, previous.height / BLOCK);
        let (coarse_previous, coarse_next) = (previous.halved(), next.halved());
        let vectors = (0..blocks_x * blocks_y)
            .into_par_iter()
            .map(|block| {
                let (x0, y0) = ((block % blocks_x * BLOCK) as i32, (block / blocks_x * BLOCK) as i32);
                let contrast = contrast(previous, x0, y0);
                if contrast < TEXTURE {
                    return None;
                }
                // The coarse block covers the same area at quarter resolution.
                let (cx, cy) = (x0 / 2, y0 / 2);
                let coarse = best_shift(&coarse_previous, &coarse_next, (cx, cy), BLOCK / 2, [0, 0], COARSE_REACH).0;
                let (shift, residual) =
                    best_shift(previous, next, (x0, y0), BLOCK, [coarse[0] * 2, coarse[1] * 2], FINE_REACH);
                (residual <= MISMATCH * contrast).then(|| [shift[0] as f32 * 2.0, shift[1] as f32 * 2.0])
            })
            .collect();
        Self { cell: CANVAS_BLOCK, cells_x: blocks_x, cells_y: blocks_y, vectors }
    }

    /// Median motion of the known cells under the shape's opaque pixels, or
    /// of the cell under its center when it covers no cell center.
    pub fn under(&self, shape: &CandidateParams, mask: &AlphaMask) -> Option<[f32; 2]> {
        let mut moves = Vec::new();
        for_each_opaque_pixel(shape, mask, self.cell, (self.cells_x as i32, self.cells_y as i32), |cell| {
            moves.extend(self.vectors[cell])
        });
        if moves.is_empty() {
            let cx = (shape.x / self.cell as f32) as usize;
            let cy = (shape.y / self.cell as f32) as usize;
            if cx < self.cells_x && cy < self.cells_y {
                moves.extend(self.vectors[cy * self.cells_x + cx]);
            }
        }
        if moves.is_empty() {
            return None;
        }
        let median = |axis: usize| {
            let mut values: Vec<f32> = moves.iter().map(|m| m[axis]).collect();
            values.sort_by(f32::total_cmp);
            values[values.len() / 2]
        };
        Some([median(0), median(1)])
    }
}

/// Mean distance of a block's pixels from their mean.
fn contrast(frame: &Luma, x0: i32, y0: i32) -> f32 {
    let pixels = || (0..BLOCK * BLOCK).map(|i| frame.at(x0 + (i % BLOCK) as i32, y0 + (i / BLOCK) as i32));
    let mean = pixels().sum::<f32>() / (BLOCK * BLOCK) as f32;
    pixels().map(|v| (v - mean).abs()).sum::<f32>() / (BLOCK * BLOCK) as f32
}

/// The shift within `reach` of `center` that best matches the `side` block at
/// `origin` of `previous` in `next`, and its mean absolute difference. Only
/// shifts that keep the block inside `next` count: past the edge, clamped
/// pixels match anything.
fn best_shift(
    previous: &Luma,
    next: &Luma,
    origin: (i32, i32),
    side: usize,
    center: [i32; 2],
    reach: i32,
) -> ([i32; 2], f32) {
    let mut best = ([0, 0], f32::INFINITY);
    let side_i = side as i32;
    let dys = (center[1] - reach).max(-origin.1)..=(center[1] + reach).min(next.height as i32 - side_i - origin.1);
    let dxs = (center[0] - reach).max(-origin.0)..=(center[0] + reach).min(next.width as i32 - side_i - origin.0);
    for dy in dys {
        for dx in dxs.clone() {
            let mut sum = 0.0;
            for i in 0..side * side {
                let (x, y) = (origin.0 + (i % side) as i32, origin.1 + (i / side) as i32);
                sum += (previous.at(x, y) - next.at(x + dx, y + dy)).abs();
            }
            // Prefer the smaller move on ties, so flat stretches do not drift.
            let cost = sum / (side * side) as f32 + 1e-4 * (dx.abs() + dy.abs()) as f32;
            if cost < best.1 {
                best = ([dx, dy], cost);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn frame(width: u32, height: u32, shift: (i32, i32), seed: u64) -> Vec<u8> {
        // Smooth random texture, so blocks have structure at every scale.
        let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
        let cells: Vec<f32> = (0..64 * 64).map(|_| rng.gen()).collect();
        let texture = |x: f32, y: f32| {
            let (cx, cy) = ((x / 12.0).rem_euclid(63.0), (y / 12.0).rem_euclid(63.0));
            let (ix, iy) = (cx as usize, cy as usize);
            let (fx, fy) = (cx - ix as f32, cy - iy as f32);
            let at = |i: usize, j: usize| cells[j * 64 + i];
            let top = at(ix, iy) * (1.0 - fx) + at(ix + 1, iy) * fx;
            let bottom = at(ix, iy + 1) * (1.0 - fx) + at(ix + 1, iy + 1) * fx;
            top * (1.0 - fy) + bottom * fy
        };
        (0..width * height)
            .flat_map(|p| {
                let (x, y) = ((p % width) as i32 - shift.0, (p / width) as i32 - shift.1);
                let v = (texture(x as f32, y as f32) * 255.0) as u8;
                [v, v, v, 255]
            })
            .collect()
    }

    #[test]
    fn shapes_follow_the_motion_under_them() {
        let size = (192u32, 128u32);
        let before = Luma::from_rgba(&frame(size.0, size.1, (0, 0), 7), size);
        let after = Luma::from_rgba(&frame(size.0, size.1, (10, -6), 7), size);
        let motion = Motion::between(&before, &after);
        let mask = AlphaMask { side: 16, alpha: vec![255; 16 * 16] };
        let shape = CandidateParams {
            x: 96.0,
            y: 64.0,
            scale: 3.0,
            scale_y: 3.0,
            ..bytemuck::Zeroable::zeroed()
        };
        let [dx, dy] = motion.under(&shape, &mask).expect("textured blocks move");
        assert!((dx - 10.0).abs() <= 2.0 && (dy + 6.0).abs() <= 2.0, "{dx}, {dy}");

        let flat = Luma::from_rgba(&vec![128; (size.0 * size.1 * 4) as usize], size);
        assert!(Motion::between(&flat, &flat).under(&shape, &mask).is_none());
    }

    #[test]
    fn dense_flow_moves_a_shape_by_the_median_under_its_opaque_pixels() {
        let (w, h) = (64usize, 48usize);
        // Most of the sprite's box moves the other way, but only under its
        // transparent left part.
        let mut flow = vec![0.0; 2 * w * h];
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = if x < 32 { (-9.0, 7.0) } else { (4.0, -2.0) };
                flow[y * w + x] = dx;
                flow[w * h + y * w + x] = dy;
            }
        }
        let motion = Motion::dense((w as u32, h as u32), &flow);
        assert_eq!(motion.vectors.len(), (w / 2) * (h / 2));
        let side = 16;
        let alpha = (0..side * side).map(|i| if i % side < 10 { 0 } else { 255 }).collect();
        let mask = AlphaMask { side: side as u32, alpha };
        let shape = CandidateParams {
            x: 30.0,
            y: 24.0,
            scale: 1.5,
            scale_y: 1.5,
            ..bytemuck::Zeroable::zeroed()
        };
        assert_eq!(motion.under(&shape, &mask), Some([4.0, -2.0]));
    }
}
