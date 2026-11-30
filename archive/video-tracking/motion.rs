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
#[cfg(test)]
const DENSE_CELL: u32 = 2;

/// Fewest samples, and their least RMS distance from their mean in canvas
/// pixels, that can tell a turn or a scale change from noise.
const FIT_SAMPLES: usize = 6;
const FIT_SPREAD: f32 = 4.0;

/// Largest scale change and turn one keyframe may carry a shape through.
const MAX_SCALE_STEP: f32 = 1.25;
const MAX_TURN: f32 = 0.35;

/// How a shape rides along with the motion under it: the shift of its center,
/// a scale factor and a turn in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Track {
    pub dx: f32,
    pub dy: f32,
    pub scale: f32,
    pub turn: f32,
}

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
    /// averaged over cells. With the backward flow, a pixel whose round trip
    /// does not come back is occluded or leaves the view, and stays unknown.
    #[cfg(test)]
    pub fn dense(size: (u32, u32), forward: &[f32], backward: Option<&[f32]>) -> Self {
        let (w, h) = (size.0 as usize, size.1 as usize);
        let n = w * h;
        let sample = |plane: &[f32], x: f32, y: f32| {
            let (x0, y0) = (x.floor() as usize, y.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
            let (fx, fy) = (x - x0 as f32, y - y0 as f32);
            let at = |xi: usize, yi: usize| plane[yi * w + xi];
            (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy
        };
        let known = |x: usize, y: usize| -> Option<[f32; 2]> {
            let f = [forward[y * w + x], forward[n + y * w + x]];
            let Some(backward) = backward else {
                return Some(f);
            };
            let (tx, ty) = (x as f32 + f[0], y as f32 + f[1]);
            if !(0.0..=(w - 1) as f32).contains(&tx) || !(0.0..=(h - 1) as f32).contains(&ty) {
                return None;
            }
            let b = [sample(&backward[..n], tx, ty), sample(&backward[n..], tx, ty)];
            let (sx, sy) = (f[0] + b[0], f[1] + b[1]);
            let lengths = f[0] * f[0] + f[1] * f[1] + b[0] * b[0] + b[1] * b[1];
            (sx * sx + sy * sy <= 0.01 * lengths + 0.5).then_some(f)
        };
        let side = DENSE_CELL as usize;
        let (cells_x, cells_y) = (w / side, h / side);
        let vectors = (0..cells_x * cells_y)
            .into_par_iter()
            .map(|cell| {
                let (x0, y0) = (cell % cells_x * side, cell / cells_x * side);
                let moves: Vec<[f32; 2]> =
                    (0..side * side).filter_map(|i| known(x0 + i % side, y0 + i / side)).collect();
                (2 * moves.len() >= side * side).then(|| {
                    let count = moves.len() as f32;
                    [moves.iter().map(|m| m[0]).sum::<f32>() / count, moves.iter().map(|m| m[1]).sum::<f32>() / count]
                })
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

    /// How the shape rides along with the known cells under its opaque pixels
    /// (or the cell under its center when it covers no cell center): their
    /// median shift, or with `affine` the similarity that best carries them
    /// when they span enough to tell one.
    pub fn under(&self, shape: &CandidateParams, mask: &AlphaMask, affine: bool) -> Option<Track> {
        let center = |cell: usize| {
            let side = self.cell as f32;
            [(cell % self.cells_x) as f32 * side + 0.5 * side, (cell / self.cells_x) as f32 * side + 0.5 * side]
        };
        let mut samples = Vec::new();
        for_each_opaque_pixel(shape, mask, self.cell, (self.cells_x as i32, self.cells_y as i32), |cell| {
            samples.extend(self.vectors[cell].map(|v| (center(cell), v)))
        });
        if samples.is_empty() {
            let cx = (shape.x / self.cell as f32) as usize;
            let cy = (shape.y / self.cell as f32) as usize;
            if cx < self.cells_x && cy < self.cells_y {
                let cell = cy * self.cells_x + cx;
                samples.extend(self.vectors[cell].map(|v| (center(cell), v)));
            }
        }
        if samples.is_empty() {
            return None;
        }
        let median = |axis: usize| {
            let mut values: Vec<f32> = samples.iter().map(|(_, v)| v[axis]).collect();
            values.sort_by(f32::total_cmp);
            values[values.len() / 2]
        };
        let shift = [median(0), median(1)];
        if affine {
            if let Some(track) = fit_similarity(&samples, [shape.x, shape.y], shift) {
                return Some(track);
            }
        }
        Some(Track { dx: shift[0], dy: shift[1], scale: 1.0, turn: 0.0 })
    }
}

/// A cell center and the canvas-pixel motion there.
type Sample = ([f32; 2], [f32; 2]);

/// Least-squares similarity about `center` that carries each sample's
/// position along its vector. Samples far off the median shift go first, as
/// mismatched blocks would drag the fit, then those the fit explains worst.
/// None when the samples are too few or too close together.
fn fit_similarity(samples: &[Sample], center: [f32; 2], median_shift: [f32; 2]) -> Option<Track> {
    let mut keep = vec![true; samples.len()];
    trim(samples, &mut keep, |(_, v)| (v[0] - median_shift[0]).hypot(v[1] - median_shift[1]));
    let mut track = None;
    for pass in 0..2 {
        let kept = || samples.iter().zip(&keep).filter(|(_, keep)| **keep).map(|(s, _)| s);
        let n = kept().count();
        if n < FIT_SAMPLES {
            break;
        }
        let from = |(p, _): &Sample| [p[0] - center[0], p[1] - center[1]];
        let to = |s: &Sample| {
            let u = from(s);
            [u[0] + s.1[0], u[1] + s.1[1]]
        };
        let mean = |f: &dyn Fn(&Sample) -> [f32; 2]| {
            let sum = kept().fold([0.0f32; 2], |acc, s| {
                let v = f(s);
                [acc[0] + v[0], acc[1] + v[1]]
            });
            [sum[0] / n as f32, sum[1] / n as f32]
        };
        let (u_mean, q_mean) = (mean(&from), mean(&to));
        let (mut spread, mut along, mut across) = (0.0f32, 0.0f32, 0.0f32);
        for s in kept() {
            let (u, q) = (from(s), to(s));
            let du = [u[0] - u_mean[0], u[1] - u_mean[1]];
            let dq = [q[0] - q_mean[0], q[1] - q_mean[1]];
            spread += du[0] * du[0] + du[1] * du[1];
            along += du[0] * dq[0] + du[1] * dq[1];
            across += du[0] * dq[1] - du[1] * dq[0];
        }
        if spread < FIT_SPREAD * FIT_SPREAD * n as f32 {
            break;
        }
        let (a, b) = (along / spread, across / spread);
        let shift = [
            q_mean[0] - (a * u_mean[0] - b * u_mean[1]),
            q_mean[1] - (b * u_mean[0] + a * u_mean[1]),
        ];
        track = Some(Track {
            dx: shift[0],
            dy: shift[1],
            scale: a.hypot(b).clamp(1.0 / MAX_SCALE_STEP, MAX_SCALE_STEP),
            turn: b.atan2(a).clamp(-MAX_TURN, MAX_TURN),
        });
        if pass == 0 {
            trim(samples, &mut keep, |s| {
                let (u, q) = (from(s), to(s));
                (a * u[0] - b * u[1] + shift[0] - q[0]).hypot(b * u[0] + a * u[1] + shift[1] - q[1])
            });
        }
    }
    track
}

/// Drops the kept samples that miss by more than 2.5 times their median miss,
/// and by more than a pixel.
fn trim(samples: &[Sample], keep: &mut [bool], miss: impl Fn(&Sample) -> f32) {
    let mut misses: Vec<f32> = samples.iter().zip(keep.iter()).filter(|(_, keep)| **keep).map(|(s, _)| miss(s)).collect();
    if misses.is_empty() {
        return;
    }
    misses.sort_by(f32::total_cmp);
    let limit = (2.5 * misses[misses.len() / 2]).max(1.0);
    for (s, keep) in samples.iter().zip(keep.iter_mut()) {
        *keep = *keep && miss(s) <= limit;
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
        for affine in [false, true] {
            let track = motion.under(&shape, &mask, affine).expect("textured blocks move");
            assert!((track.dx - 10.0).abs() <= 2.0 && (track.dy + 6.0).abs() <= 2.0, "{track:?}");
            assert!((track.scale - 1.0).abs() < 0.05 && track.turn.abs() < 0.05, "{track:?}");
        }

        let flat = Luma::from_rgba(&vec![128; (size.0 * size.1 * 4) as usize], size);
        assert!(Motion::between(&flat, &flat).under(&shape, &mask, false).is_none());
    }

    /// Forward flow of the similarity that turns by `turn`, scales by `scale`
    /// about `pivot` and then shifts by `shift`.
    fn similarity_flow(size: (u32, u32), pivot: [f32; 2], shift: [f32; 2], scale: f32, turn: f32) -> Vec<f32> {
        let (w, h) = (size.0 as usize, size.1 as usize);
        let (sin, cos) = turn.sin_cos();
        let mut planes = vec![0.0; 2 * w * h];
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f32 + 0.5 - pivot[0], y as f32 + 0.5 - pivot[1]);
                let (tx, ty) = (scale * (cos * u - sin * v) + shift[0], scale * (sin * u + cos * v) + shift[1]);
                planes[y * w + x] = tx - u;
                planes[w * h + y * w + x] = ty - v;
            }
        }
        planes
    }

    #[test]
    fn affine_track_carries_the_sprite_onto_the_moved_picture() {
        let size = (160u32, 120u32);
        let pivot = [70.0, 64.0];
        // An L, so a wrong turn direction cannot look right.
        let side = 16;
        let alpha = (0..side * side)
            .map(|i| if i % side < 5 || i / side >= side - 5 { 255 } else { 0 })
            .collect();
        let mask = AlphaMask { side: side as u32, alpha };
        let shape = CandidateParams {
            x: 76.0,
            y: 58.0,
            rotation: 0.4,
            scale: 2.0,
            scale_y: 2.0,
            ..bytemuck::Zeroable::zeroed()
        };
        let (shift, scale, turn) = ([5.0, -3.0], 1.12, 0.2);
        let motion = Motion::dense(size, &similarity_flow(size, pivot, shift, scale, turn), None);
        let track = motion.under(&shape, &mask, true).expect("dense flow under the shape");
        assert!((track.scale - scale).abs() < 0.02 && (track.turn - turn).abs() < 0.02, "{track:?}");

        let opaque = |s: &CandidateParams| {
            let mut pixels = std::collections::HashSet::new();
            for_each_opaque_pixel(s, &mask, 1, (size.0 as i32, size.1 as i32), |p| {
                pixels.insert(p);
            });
            pixels
        };
        let (before, after) = (
            opaque(&shape),
            opaque(&CandidateParams {
                x: shape.x + track.dx,
                y: shape.y + track.dy,
                rotation: shape.rotation + track.turn,
                scale: shape.scale * track.scale,
                scale_y: shape.scale_y * track.scale,
                ..shape
            }),
        );
        // Share of `pixels` that `map` lands inside `onto`.
        let landed = |pixels: &std::collections::HashSet<usize>,
                      onto: &std::collections::HashSet<usize>,
                      map: &dyn Fn(f32, f32) -> (f32, f32)| {
            let w = size.0 as usize;
            let hits = pixels
                .iter()
                .filter(|&&p| {
                    let (x, y) = map((p % w) as f32 + 0.5, (p / w) as f32 + 0.5);
                    onto.contains(&(y as usize * w + x as usize))
                })
                .count();
            hits as f32 / pixels.len() as f32
        };
        let (sin, cos) = turn.sin_cos();
        let forward = |x: f32, y: f32| {
            let (u, v) = (x - pivot[0], y - pivot[1]);
            (pivot[0] + scale * (cos * u - sin * v) + shift[0], pivot[1] + scale * (sin * u + cos * v) + shift[1])
        };
        let back = |x: f32, y: f32| {
            let (u, v) = ((x - pivot[0] - shift[0]) / scale, (y - pivot[1] - shift[1]) / scale);
            (pivot[0] + cos * u + sin * v, pivot[1] - sin * u + cos * v)
        };
        let (covered, inside) = (landed(&before, &after, &forward), landed(&after, &before, &back));
        assert!(covered > 0.9 && inside > 0.9, "{covered} {inside}");

        let shifted = Motion::dense(size, &similarity_flow(size, pivot, [4.0, 2.0], 1.0, 0.0), None);
        let track = shifted.under(&shape, &mask, false).unwrap();
        assert_eq!((track.dx, track.dy, track.scale, track.turn), (4.0, 2.0, 1.0, 0.0));
    }

    #[test]
    fn similarity_fit_ignores_a_few_wild_samples() {
        let (sin, cos) = 0.1f32.sin_cos();
        let mut samples: Vec<([f32; 2], [f32; 2])> = (0..64)
            .map(|i| {
                let p = [(i % 8) as f32 * 4.0 + 30.0, (i / 8) as f32 * 4.0 + 30.0];
                let (u, v) = (p[0] - 44.0, p[1] - 44.0);
                let to = [0.95 * (cos * u - sin * v) + 3.0, 0.95 * (sin * u + cos * v) - 2.0];
                (p, [to[0] - u, to[1] - v])
            })
            .collect();
        for sample in samples.iter_mut().step_by(9) {
            sample.1 = [40.0, -25.0];
        }
        let track = fit_similarity(&samples, [44.0, 44.0], [3.0, -2.0]).unwrap();
        assert!((track.dx - 3.0).abs() < 0.1 && (track.dy + 2.0).abs() < 0.1, "{track:?}");
        assert!((track.scale - 0.95).abs() < 0.01 && (track.turn - 0.1).abs() < 0.01, "{track:?}");

        let huddled: Vec<_> = samples.iter().map(|(p, v)| ([44.0 + (p[0] - 44.0) * 0.05, p[1]], *v)).take(5).collect();
        assert!(fit_similarity(&huddled, [44.0, 44.0], [3.0, -2.0]).is_none());
    }

    #[test]
    fn dense_motion_drops_pixels_whose_round_trip_fails() {
        let size = (40u32, 20u32);
        let n = 40 * 20;
        let forward: Vec<f32> = (0..2 * n).map(|i| if i < n { 3.0 } else { 0.0 }).collect();
        // Back from the right half the flow does not return: those pixels were
        // occluded on the way.
        let backward: Vec<f32> =
            (0..2 * n).map(|i| if i < n && i % 40 < 20 { -3.0 } else { 0.0 }).collect();
        let motion = Motion::dense(size, &forward, Some(&backward));
        let cell = |x: usize, y: usize| motion.vectors[y / 2 * motion.cells_x + x / 2];
        assert_eq!(cell(4, 10), Some([3.0, 0.0]));
        assert_eq!(cell(30, 10), None);
        // Carried out of view.
        assert_eq!(cell(38, 4), None);
        assert_eq!(Motion::dense(size, &forward, None).vectors.iter().flatten().count(), 20 * 10);
    }
}

