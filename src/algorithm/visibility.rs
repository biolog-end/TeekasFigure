//! CPU-side visibility scan used by `efficient_figure_usage`.
//!
//! For a stack of placed shapes (bottom-to-top), find those whose entire
//! textured footprint is covered by shapes above them. Those shapes contribute
//! nothing to the final frame — pruning them and evolving replacements into
//! the freed slots keeps every slot useful. In Minecraft playback especially,
//! a hidden mob still eats the per-frame budget and simulation cost.

use crate::types::{CandidateParams, ShapeLayer};

/// Alpha-only sprite mask at the brush resolution; one byte per pixel.
#[derive(Clone)]
pub struct AlphaMask {
    pub side: u32,
    pub alpha: Vec<u8>,
}

impl AlphaMask {
    pub fn from_layer(layer: &ShapeLayer, side: u32) -> Self {
        // ShapeLayer is RGBA8 side × side; keep only alpha.
        let pixels = side as usize * side as usize;
        debug_assert_eq!(layer.pixels.len(), pixels * 4);
        let mut alpha = Vec::with_capacity(pixels);
        for p in 0..pixels {
            alpha.push(layer.pixels[p * 4 + 3]);
        }
        Self { side, alpha }
    }
}

/// From the second prune pass on, regrowth stops once a regrown shape improves
/// the canvas by less than this share of its total error. Shapes that only
/// cover each other's edges would otherwise hide and regrow every pass.
pub const MIN_REGROWTH_GAIN: f64 = 0.0005;

/// Score a regrown shape must beat in a later prune pass; `None` when the
/// canvas cannot be read back.
pub fn regrowth_floor(gpu: &crate::gpu::GpuContext, target: &[u8], settings: &crate::settings::Settings) -> Option<f32> {
    let canvas = crate::io::output::read_canvas_image(gpu).ok()?;
    let total = super::canvas_error::total_error(
        canvas.as_raw(),
        target,
        settings.scoring_luma_weight(),
        settings.oklab_scoring,
    );
    Some(-(MIN_REGROWTH_GAIN * total) as f32)
}

/// Build the per-shape alpha masks the scan needs.
pub fn build_masks(layers: &[ShapeLayer], shape_resolution: u32) -> Vec<AlphaMask> {
    layers
        .iter()
        .map(|l| AlphaMask::from_layer(l, shape_resolution))
        .collect()
}

/// Return the indices (into `shapes`, which is bottom-to-top) of shapes whose
/// visible pixel footprint is empty — fully covered by later (higher) shapes.
///
/// `coverage_scale` downscales the canvas before scanning (4 is usually plenty
/// for a "is this shape visible at all?" check and keeps the scan ~16× faster
/// than full resolution). The coverage threshold treats shape alpha ≥ 128 as
/// opaque, matching the way sprite PNGs are composited in practice (the brush
/// stroke itself is either present or transparent in the Minecraft/mob case).
pub fn find_hidden_shapes(
    canvas_size: (u32, u32),
    masks: &[AlphaMask],
    shapes: &[CandidateParams],
    coverage_scale: u32,
) -> Vec<usize> {
    let scale = coverage_scale.max(1);
    let cw = (canvas_size.0 / scale).max(1) as i32;
    let ch = (canvas_size.1 / scale).max(1) as i32;
    let mut coverage = vec![false; (cw * ch) as usize];

    let mut hidden = Vec::new();

    // Walk TOP to BOTTOM (reverse of placement order).
    for (i, shape) in shapes.iter().enumerate().rev() {
        let Some(mask) = masks.get(shape.shape_index as usize) else {
            // No mask for this brush — conservatively assume it's visible.
            continue;
        };
        // No early-exit: a hidden shape may still never *paint* a new pixel,
        // but we must keep scanning so coverage accumulates for shapes below.
        let mut contributes = false;
        let scanned = for_each_opaque_pixel(shape, mask, scale, (cw, ch), |cover_idx| {
            if !coverage[cover_idx] {
                coverage[cover_idx] = true;
                contributes = true;
            }
        });
        if scanned && !contributes {
            hidden.push(i);
        }
    }

    // `hidden` was pushed top-to-bottom; return it that way so callers can
    // remove indices without shifting earlier ones.
    hidden
}

/// Opaque pixels of every shape in `shapes` (bottom-to-top) that nothing
/// above covers, on the canvas downscaled by `scale`, and that grid's size.
pub fn visible_pixels(
    canvas_size: (u32, u32),
    masks: &[AlphaMask],
    shapes: &[CandidateParams],
    scale: u32,
) -> (Vec<u32>, u64) {
    let scale = scale.max(1);
    let cw = (canvas_size.0 / scale).max(1) as i32;
    let ch = (canvas_size.1 / scale).max(1) as i32;
    let mut covered = vec![false; (cw * ch) as usize];
    let mut visible = vec![0u32; shapes.len()];
    for (i, shape) in shapes.iter().enumerate().rev() {
        if let Some(mask) = masks.get(shape.shape_index as usize) {
            for_each_opaque_pixel(shape, mask, scale, (cw, ch), |p| {
                if !covered[p] {
                    covered[p] = true;
                    visible[i] += 1;
                }
            });
        }
    }
    (visible, (cw * ch) as u64)
}

/// Per canvas pixel (row-major, full resolution): the 1-based index into
/// `shapes` (bottom-to-top) of the topmost shape covering it, 0 = none.
pub fn cover_map(
    canvas_size: (u32, u32),
    masks: &[AlphaMask],
    shapes: &[CandidateParams],
) -> Vec<u32> {
    let size = (canvas_size.0 as i32, canvas_size.1 as i32);
    let mut cover = vec![0u32; canvas_size.0 as usize * canvas_size.1 as usize];
    for (i, shape) in shapes.iter().enumerate().rev() {
        if let Some(mask) = masks.get(shape.shape_index as usize) {
            for_each_opaque_pixel(shape, mask, 1, size, |p| {
                if cover[p] == 0 {
                    cover[p] = i as u32 + 1;
                }
            });
        }
    }
    cover
}

/// Call `paint` with the index of every pixel of a `grid`-sized raster
/// (canvas downscaled by `scale`) where the sprite is opaque (alpha >= 128).
/// False when the sprite is degenerate or off the grid and nothing was scanned.
pub(super) fn for_each_opaque_pixel(
    shape: &CandidateParams,
    mask: &AlphaMask,
    scale: u32,
    grid: (i32, i32),
    mut paint: impl FnMut(usize),
) -> bool {
    let (cw, ch) = grid;
    let side = mask.side as f32;
    if side <= 0.0 {
        return false;
    }

    // Sprite footprint in canvas pixels: scale is multiplied by brush side
    // elsewhere in the pipeline, matching the GPU compositor.
    let sx = shape.scale.abs() * side;
    let sy = shape.scale_y.abs() * side;
    if sx < 0.5 || sy < 0.5 {
        return false;
    }

    // Bounding radius covers rotation; use the half-diagonal so a square
    // sprite's corners stay inside the scan rect.
    let half_diag = (sx * sx + sy * sy).sqrt() * 0.5;
    let cx = shape.x / scale as f32;
    let cy = shape.y / scale as f32;
    let r = half_diag / scale as f32;
    let x0 = ((cx - r).floor() as i32).max(0);
    let y0 = ((cy - r).floor() as i32).max(0);
    let x1 = ((cx + r).ceil() as i32).min(cw - 1);
    let y1 = ((cy + r).ceil() as i32).min(ch - 1);
    if x1 < x0 || y1 < y0 {
        return false;
    }

    let (sin_r, cos_r) = (-shape.rotation).sin_cos();
    let inv_sx = 1.0 / sx;
    let inv_sy = 1.0 / sy;

    for py in y0..=y1 {
        for px in x0..=x1 {
            // Canvas pixel center in canvas-space (upscaled).
            let dx = (px as f32 + 0.5) * scale as f32 - shape.x;
            let dy = (py as f32 + 0.5) * scale as f32 - shape.y;
            // Rotate backwards into the sprite's local frame.
            let lx = dx * cos_r - dy * sin_r;
            let ly = dx * sin_r + dy * cos_r;
            // Local → sprite UV in [0, side).
            let u = lx * inv_sx * side + side * 0.5;
            let v = ly * inv_sy * side + side * 0.5;
            if u < 0.0 || v < 0.0 || u >= side || v >= side {
                continue;
            }
            let ui = u as u32;
            let vi = v as u32;
            if mask.alpha[(vi * mask.side + ui) as usize] >= 128 {
                paint((py * cw + px) as usize);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_mask(side: u32) -> AlphaMask {
        AlphaMask {
            side,
            alpha: vec![255; (side * side) as usize],
        }
    }

    fn shape(x: f32, y: f32, scale: f32) -> CandidateParams {
        CandidateParams {
            shape_index: 0,
            x,
            y,
            rotation: 0.0,
            scale,
            scale_y: scale,
            r: 1.0,
            g: 1.0,
            b: 1.0,
            alpha: 1.0,
            use_original_color: 1.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        }
    }

    #[test]
    fn covered_shape_is_reported_hidden() {
        // Two identical shapes at the same spot — the lower one is covered.
        let masks = vec![solid_mask(16)];
        let shapes = vec![shape(50.0, 50.0, 2.0), shape(50.0, 50.0, 2.0)];
        let hidden = find_hidden_shapes((100, 100), &masks, &shapes, 1);
        assert_eq!(hidden, vec![0]);
    }

    #[test]
    fn larger_covering_shape_hides_smaller_one() {
        let masks = vec![solid_mask(16)];
        let shapes = vec![shape(50.0, 50.0, 1.0), shape(50.0, 50.0, 3.0)];
        let hidden = find_hidden_shapes((100, 100), &masks, &shapes, 1);
        assert_eq!(hidden, vec![0]);
    }

    #[test]
    fn disjoint_shapes_are_both_visible() {
        let masks = vec![solid_mask(16)];
        let shapes = vec![shape(20.0, 50.0, 1.0), shape(80.0, 50.0, 1.0)];
        let hidden = find_hidden_shapes((100, 100), &masks, &shapes, 1);
        assert!(hidden.is_empty());
    }

    #[test]
    fn overlapping_shape_adds_pixels_outside_the_cover() {
        // A shape that extends past its only overlapping neighbour is still
        // visible on its uncovered side.
        let masks = vec![solid_mask(16)];
        let shapes = vec![
            // Lower shape, slightly offset: half overlaps, half sticks out.
            shape(40.0, 50.0, 1.0),
            // Upper shape, covers only the left half of the lower.
            shape(32.0, 50.0, 1.0),
        ];
        let hidden = find_hidden_shapes((100, 100), &masks, &shapes, 1);
        assert!(hidden.is_empty(), "hidden={:?}", hidden);
    }

    #[test]
    fn cover_map_names_the_topmost_opaque_shape() {
        let masks = vec![solid_mask(16)];
        // 16 px squares: the lower one spans x 32..48, the upper one 40..56.
        let shapes = vec![shape(40.0, 50.0, 1.0), shape(48.0, 50.0, 1.0)];
        let cover = cover_map((100, 100), &masks, &shapes);
        let at = |x: usize| cover[50 * 100 + x];
        assert_eq!((at(30), at(35), at(45), at(55), at(60)), (0, 1, 2, 2, 0));
    }

    #[test]
    fn transparent_covering_sprite_does_not_hide_lower_shape() {
        // Upper sprite is a hole (alpha 0): it must not cover the lower shape.
        // It is itself trivially hidden (contributes nothing) so pruning
        // reports index 1 but index 0 (the solid lower shape) stays visible.
        let masks = vec![
            solid_mask(16),
            AlphaMask {
                side: 16,
                alpha: vec![0; 256],
            },
        ];
        let shapes = vec![
            shape(50.0, 50.0, 1.0),
            CandidateParams {
                shape_index: 1,
                ..shape(50.0, 50.0, 1.0)
            },
        ];
        let hidden = find_hidden_shapes((100, 100), &masks, &shapes, 1);
        assert_eq!(hidden, vec![1]);
    }
}
