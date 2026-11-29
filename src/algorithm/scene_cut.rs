//! Scene-cut detection: how much of the previous target frame cannot be
//! found anywhere nearby in the new one.

/// Luma of a target frame at half resolution.
pub struct Luma {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<f32>,
}

/// Block side and search reach, in half-resolution pixels.
const BLOCK: usize = 8;
const REACH: i32 = 6;

/// A block darker than this in both frames (letterbox bars) says nothing.
const LIT: f32 = 0.03;

/// A block counts as lost when its best match is off by more than this share
/// of the frames' own contrast.
const LOST_RESIDUAL: f32 = 0.3;

impl Luma {
    pub fn from_rgba(rgba: &[u8], size: (u32, u32)) -> Self {
        let (full_width, width, height) =
            (size.0 as usize, size.0 as usize / 2, size.1 as usize / 2);
        let luma = |x: usize, y: usize| {
            let i = (y * full_width + x) * 4;
            (0.2126 * f32::from(rgba[i])
                + 0.7152 * f32::from(rgba[i + 1])
                + 0.0722 * f32::from(rgba[i + 2]))
                / 255.0
        };
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let (fx, fy) = (x * 2, y * 2);
                pixels.push(
                    (luma(fx, fy) + luma(fx + 1, fy) + luma(fx, fy + 1) + luma(fx + 1, fy + 1))
                        * 0.25,
                );
            }
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    /// The same frame at half this resolution.
    pub(super) fn halved(&self) -> Luma {
        let (width, height) = (self.width / 2, self.height / 2);
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let at = |dx: usize, dy: usize| self.pixels[(y * 2 + dy) * self.width + x * 2 + dx];
                pixels.push((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) * 0.25);
            }
        }
        Luma { width, height, pixels }
    }

    pub(super) fn at(&self, x: i32, y: i32) -> f32 {
        let x = x.clamp(0, self.width as i32 - 1) as usize;
        let y = y.clamp(0, self.height as i32 - 1) as usize;
        self.pixels[y * self.width + x]
    }

    /// Mean distance of the pixels of `lit` blocks from their common mean.
    fn contrast(&self, lit: &[bool], blocks_x: usize) -> f32 {
        let lit_pixels = || {
            lit.iter().enumerate().filter(|(_, lit)| **lit).flat_map(move |(block, _)| {
                let (bx, by) = (block % blocks_x * BLOCK, block / blocks_x * BLOCK);
                (0..BLOCK * BLOCK)
                    .map(move |i| self.pixels[(by + i / BLOCK) * self.width + bx + i % BLOCK])
            })
        };
        let count = lit_pixels().count().max(1) as f32;
        let mean = lit_pixels().sum::<f32>() / count;
        lit_pixels().map(|v| (v - mean).abs()).sum::<f32>() / count
    }
}

/// Share of the lit blocks of `previous` that match nothing within reach in
/// `current`. Motion keeps it low; another shot drives it towards 1.
pub fn lost_share(previous: &Luma, current: &Luma) -> f32 {
    let (blocks_x, blocks_y) = (previous.width / BLOCK, previous.height / BLOCK);
    let mut residuals = Vec::with_capacity(blocks_x * blocks_y);
    let mut lit = Vec::with_capacity(blocks_x * blocks_y);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let (x0, y0) = ((bx * BLOCK) as i32, (by * BLOCK) as i32);
            let block = move || {
                (0..(BLOCK * BLOCK) as i32).map(move |i| (x0 + i % BLOCK as i32, y0 + i / BLOCK as i32))
            };
            let mut best = f32::MAX;
            for dy in -REACH..=REACH {
                for dx in -REACH..=REACH {
                    let residual: f32 = block()
                        .map(|(x, y)| (previous.at(x, y) - current.at(x + dx, y + dy)).abs())
                        .sum();
                    best = best.min(residual / (BLOCK * BLOCK) as f32);
                }
            }
            let brightest =
                |frame: &Luma| block().map(|(x, y)| frame.at(x, y)).fold(0.0f32, f32::max);
            lit.push(brightest(previous) > LIT || brightest(current) > LIT);
            residuals.push(best);
        }
    }
    let contrast = 0.5 * (previous.contrast(&lit, blocks_x) + current.contrast(&lit, blocks_x));
    let lit_count = lit.iter().filter(|lit| **lit).count();
    let lost = residuals
        .iter()
        .zip(&lit)
        .filter(|(residual, lit)| **lit && **residual > LOST_RESIDUAL * contrast)
        .count();
    lost as f32 / lit_count.max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Textured frame whose content is displaced by (dx, dy) full-res pixels.
    fn frame(dx: i32, dy: i32, seed: u32) -> Luma {
        let (w, h) = (128i32, 96i32);
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = ((x - dx).div_euclid(4) as u32, (y - dy).div_euclid(4) as u32);
                let v = (sx.wrapping_mul(73) ^ sy.wrapping_mul(151) ^ seed.wrapping_mul(977)) % 200;
                out.extend_from_slice(&[v as u8 + 40, v as u8 + 40, v as u8 + 40, 255]);
            }
        }
        Luma::from_rgba(&out, (w as u32, h as u32))
    }

    #[test]
    fn shifted_scene_is_mostly_found() {
        // Only blocks whose content left through the frame edge may be lost.
        let lost = lost_share(&frame(0, 0, 1), &frame(6, -4, 1));
        assert!(lost < 0.3, "lost {lost}");
    }

    #[test]
    fn unrelated_frame_is_lost() {
        assert!(lost_share(&frame(0, 0, 1), &frame(3, 3, 9)) > 0.7);
    }

    #[test]
    fn black_frames_report_nothing_lost() {
        let black = Luma::from_rgba(&vec![0; 64 * 64 * 4], (64, 64));
        assert_eq!(lost_share(&black, &black), 0.0);
    }
}
