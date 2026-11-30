//! Vanilla color variants of mob brushes: dyed copies of one mob (sheep wool,
//! shulker shells, llama carpets), its natural looks (horse coats, cat breeds) and
//! two-tone brushes whose body and pattern layers are each tinted by one dye
//! (tropical fish), the way Minecraft paints them.

use std::path::{Path, PathBuf};

use image::{Rgba, RgbaImage};
use rand::Rng;

use crate::settings::Settings;
use crate::types::{CandidateParams, ShapeLayer};

/// `<mob>__dye_<color>.png`: the mob in another vanilla color.
const DYE_MARK: &str = "__dye_";

/// `<mob>__pattern_<name>.png`: a two-tone brush; red holds the body shade,
/// green the pattern shade.
const PATTERN_MARK: &str = "__pattern_";

/// `<mob>__variant_<name>.png`: one of the mob's natural looks, which takes no dye.
const VARIANT_MARK: &str = "__variant_";

/// Folder next to `raw_shapes` with the captures that split two-tone brushes
/// into their layers.
pub const LAYER_FOLDER: &str = "variant_layers";

/// `DyeColor.getEntityColor()` of Minecraft 1.21.1, in `DyeColor` order.
const DYES: [u32; 16] = [
    0xF9FFFE, 0xF9801D, 0xC74EBD, 0x3AB3DA, 0xFED83D, 0x80C71F, 0xF38BAA, 0x474F52, 0x9D9D97,
    0x169C9C, 0x8932B8, 0x3C44AA, 0x835432, 0x5E7C16, 0xB02E26, 0x1D1D21,
];
const WHITE: usize = 0;

/// Cells per side of the grid a brush footprint is sampled on.
const GRID: usize = 8;

/// A part of the brush the target is sampled under.
#[derive(Clone, Copy, Default)]
struct Cell {
    /// Offset of the cell center from the brush center, in brush sizes.
    du: f32,
    dv: f32,
    /// Opaque share of the cell.
    cover: f32,
    /// Sum of shade and of squared shade of the body and pattern layers.
    body: [f32; 2],
    pattern: [f32; 2],
}

struct Group {
    members: Vec<u32>,
    /// The mob in its own colors.
    plain: u32,
    /// Members without a dye: the plain mob and its natural looks.
    natural: Vec<u32>,
    two_tone: bool,
    /// Its colors count toward `max_dyed_share`; llama carpets are worn, not dyed.
    counted: bool,
}

/// Brushes grouped by mob, with what is needed to pick their colors.
pub struct BrushVariants {
    groups: Vec<Group>,
    group_of: Vec<usize>,
    /// Mean opaque color of every brush, in the scoring's color space.
    colors: Vec<[f32; 3]>,
    cells: Vec<Vec<Cell>>,
    /// `DYES` in the scoring's color space, with their squared lengths.
    dyes: [([f32; 3], f32); 16],
    luma_weight: f32,
}

impl BrushVariants {
    /// None when no brush has variants or brushes are tinted rather than
    /// painted in their own colors.
    pub fn load(
        sources: &[PathBuf],
        layers: &[ShapeLayer],
        settings: &Settings,
    ) -> Option<std::sync::Arc<Self>> {
        if !settings.use_original_colors {
            return None;
        }
        let luma_weight = settings.scoring_luma_weight();
        let mut keys: Vec<String> = Vec::new();
        let mut groups: Vec<Group> = Vec::new();
        let mut group_of = Vec::with_capacity(layers.len());
        for (index, source) in sources.iter().take(layers.len()).enumerate() {
            let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
            let two_tone = stem.contains(PATTERN_MARK);
            let key = group_key(stem);
            let group = keys.iter().position(|k| k == key).unwrap_or_else(|| {
                keys.push(key.to_string());
                groups.push(Group {
                    members: Vec::new(),
                    plain: index as u32,
                    natural: Vec::new(),
                    two_tone,
                    counted: mob(key) != "llama",
                });
                groups.len() - 1
            });
            if stem == key {
                groups[group].plain = index as u32;
            }
            groups[group].members.push(index as u32);
            if !stem.contains(DYE_MARK) {
                groups[group].natural.push(index as u32);
            }
            group_of.push(group);
        }
        if groups.iter().all(|g| g.members.len() == 1 && !g.two_tone) {
            return None;
        }
        for (key, group) in keys.iter().zip(&mut groups) {
            if group.natural.is_empty() {
                group.natural.push(group.plain);
            }
            let allowed = match mob(key) {
                "llama" => settings.llama_carpet_colors,
                "shulker" => settings.shulker_colors,
                _ => true,
            };
            if !allowed {
                group.members = group.natural.clone();
            }
        }
        Some(std::sync::Arc::new(Self {
            groups,
            group_of,
            colors: layers
                .iter()
                .map(|l| perceptual(mean_opaque_color(&l.pixels), luma_weight))
                .collect(),
            cells: layers.iter().map(|l| grid_cells(&l.pixels)).collect(),
            dyes: DYES.map(|dye| {
                let d = perceptual(unpack(dye), luma_weight);
                (d, dot(d, d))
            }),
            luma_weight,
        }))
    }

    /// The mob a layer belongs to.
    pub fn group_of(&self, layer: u32) -> usize {
        self.group_of[layer as usize]
    }

    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    pub fn random_member(&self, group: usize, rng: &mut impl Rng) -> u32 {
        let members = &self.groups[group].members;
        members[rng.gen_range(0..members.len())]
    }

    /// Per-brush allowance mask respecting `llama_carpet_colors`, `shulker_colors`,
    /// and the current dyed-mob budget (`allow_dyed`).
    pub fn allowed_mask(&self, allow_dyed: bool, num_shapes: usize) -> Vec<bool> {
        let mut mask = vec![false; num_shapes];
        for group in &self.groups {
            let pool = if allow_dyed || !group.counted {
                &group.members
            } else {
                &group.natural
            };
            for &idx in pool {
                if let Some(slot) = mask.get_mut(idx as usize) {
                    *slot = true;
                }
            }
        }
        mask
    }

    /// True when the shape wears colors other than the mob's own.
    pub fn is_dyed(&self, shape: &CandidateParams) -> bool {
        let group = &self.groups[self.group_of[shape.shape_index as usize]];
        if !group.counted {
            false
        } else if group.two_tone {
            pack([shape.r, shape.g, shape.b]) != DYES[WHITE] || shape.pattern_color != DYES[WHITE]
        } else {
            !group.natural.contains(&shape.shape_index)
        }
    }

    /// The shape in the colors that fit the target under it best, or in the
    /// mob's own colors when `dye` is false.
    pub fn recolor(&self, mut shape: CandidateParams, dye: bool, target: &Target) -> CandidateParams {
        let group = &self.groups[self.group_of[shape.shape_index as usize]];
        let dye = dye || !group.counted;
        if !group.two_tone {
            let pool = if dye { &group.members } else { &group.natural };
            shape.shape_index = if pool.len() > 1 {
                let mean = self.target_mean(&shape, target).unwrap_or([shape.r, shape.g, shape.b]);
                let mean = perceptual(mean, self.luma_weight);
                let error = |member: u32| {
                    let c = self.colors[member as usize];
                    let d = [c[0] - mean[0], c[1] - mean[1], c[2] - mean[2]];
                    dot(d, d)
                };
                let mut best = (pool[0], f32::INFINITY);
                for &member in pool {
                    let e = error(member);
                    if e < best.1 {
                        best = (member, e);
                    }
                }
                best.0
            } else {
                pool[0]
            };
            return shape;
        }

        let (mut body, mut pattern) = (WHITE, WHITE);
        if dye {
            // Least squares per layer: the target under a layer ≈ shade × dye.
            let (mut body_sum, mut pattern_sum) = ([0.0f32; 3], [0.0f32; 3]);
            let (mut body_sq, mut pattern_sq) = (0.0f32, 0.0f32);
            target.under(&shape, &self.cells[shape.shape_index as usize], |cell, color| {
                for c in 0..3 {
                    body_sum[c] += cell.body[0] * color[c];
                    pattern_sum[c] += cell.pattern[0] * color[c];
                }
                body_sq += cell.body[1];
                pattern_sq += cell.pattern[1];
            });
            body = self.best_dye(body_sum.map(|s| s / 255.0), body_sq);
            pattern = self.best_dye(pattern_sum.map(|s| s / 255.0), pattern_sq);
        }
        [shape.r, shape.g, shape.b] = unpack(DYES[body]);
        shape.pattern_color = DYES[pattern];
        shape.use_original_color = 2.0;
        shape
    }

    fn target_mean(&self, shape: &CandidateParams, target: &Target) -> Option<[f32; 3]> {
        let mut sum = [0.0f32; 3];
        let mut weight = 0.0f32;
        target.under(shape, &self.cells[shape.shape_index as usize], |cell, color| {
            for c in 0..3 {
                sum[c] += cell.cover * color[c];
            }
            weight += cell.cover;
        });
        (weight > 0.0).then(|| sum.map(|s| s / (weight * 255.0)))
    }

    /// The dye `d` minimizing Σ |target − shade·d|² for a layer with
    /// Σ shade·target = `sum` and Σ shade² = `sq`.
    fn best_dye(&self, sum: [f32; 3], sq: f32) -> usize {
        if sq <= 0.0 {
            return WHITE;
        }
        let sum = perceptual(sum, self.luma_weight);
        let mut best = (WHITE, f32::INFINITY);
        for (index, (d, length)) in self.dyes.iter().enumerate() {
            let cost = sq * length - 2.0 * dot(*d, sum);
            if cost < best.1 {
                best = (index, cost);
            }
        }
        best.0
    }
}

/// The mob a group key names, without its namespace (`minecraft__llama` → `llama`).
fn mob(key: &str) -> &str {
    key.rsplit("__").next().unwrap_or(key)
}

/// A brush file stem without its color marks: one key for all colors of a mob.
fn group_key(stem: &str) -> &str {
    let key = stem.split(DYE_MARK).next().unwrap_or(stem);
    let key = key.split(PATTERN_MARK).next().unwrap_or(key);
    key.split(VARIANT_MARK).next().unwrap_or(key)
}

/// The brush's name in reports: the mob, with all its colors as one.
pub fn brush_name(source: &Path) -> String {
    let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
    mob(group_key(stem)).to_string()
}

/// The capture that splits a two-tone brush into its layers; None for other
/// brushes.
pub fn layer_capture(source: &Path) -> Option<PathBuf> {
    let stem = source.file_stem()?.to_str()?;
    if !stem.contains(PATTERN_MARK) {
        return None;
    }
    Some(source.parent()?.parent()?.join(LAYER_FOLDER).join(source.file_name()?))
}

/// A two-tone brush from a capture with both layers dyed white and one with
/// the pattern dyed black.
pub fn encode_two_tone(white: &RgbaImage, black: &RgbaImage) -> Option<RgbaImage> {
    if white.dimensions() != black.dimensions() {
        return None;
    }
    Some(RgbaImage::from_fn(white.width(), white.height(), |x, y| {
        // Green is the shade itself: white dyes keep it at full strength.
        let [_, shade, _, alpha] = white.get_pixel(x, y).0;
        let pattern = shade.saturating_sub(black.get_pixel(x, y).0[1]) > 8;
        Rgba(match (alpha, pattern) {
            (0, _) => [0, 0, 0, 0],
            (_, false) => [shade, 0, 0, alpha],
            (_, true) => [0, shade, 0, alpha],
        })
    }))
}

/// Minecraft `DyeColor` ids of a two-tone shape's body and pattern dyes.
pub fn dye_ids(shape: &CandidateParams) -> Option<[u8; 2]> {
    let id = |rgb: u32| DYES.iter().position(|&d| d == rgb).unwrap_or(WHITE) as u8;
    (shape.use_original_color > 1.5).then(|| [id(pack([shape.r, shape.g, shape.b])), id(shape.pattern_color)])
}

/// The target frame, as the generator holds it.
pub struct Target<'a> {
    pub pixels: &'a [u8],
    pub size: (u32, u32),
    pub shape_resolution: u32,
}

impl Target<'_> {
    /// Calls `visit` with every cell that lands on the canvas and the target
    /// color under its center (0–255), transformed the way `mse_eval.wgsl`
    /// places it.
    fn under(&self, shape: &CandidateParams, cells: &[Cell], mut visit: impl FnMut(&Cell, [f32; 3])) {
        let size_x = shape.scale * self.shape_resolution as f32;
        let size_y = shape.scale_y * self.shape_resolution as f32;
        let (sin, cos) = shape.rotation.sin_cos();
        // Rotation and scale folded into one matrix.
        let (ax, bx, ay, by) = (size_x * cos, -size_y * sin, size_x * sin, size_y * cos);
        let (width, height) = (self.size.0 as f32, self.size.1 as f32);
        for cell in cells {
            let x = shape.x + cell.du * ax + cell.dv * bx;
            let y = shape.y + cell.du * ay + cell.dv * by;
            if x < 0.0 || y < 0.0 || x >= width || y >= height {
                continue;
            }
            let i = (y as u32 as usize * self.size.0 as usize + x as u32 as usize) * 4;
            let p = &self.pixels[i..i + 3];
            visit(cell, [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]);
        }
    }
}

fn grid_cells(rgba: &[u8]) -> Vec<Cell> {
    let side = ((rgba.len() / 4) as f64).sqrt() as usize;
    let step = side.div_ceil(GRID).max(1);
    let mut cells = Vec::new();
    for cy in (0..side).step_by(step) {
        for cx in (0..side).step_by(step) {
            let mut cell = Cell::default();
            let mut count = 0.0f32;
            for y in cy..(cy + step).min(side) {
                for x in cx..(cx + step).min(side) {
                    let p = &rgba[(y * side + x) * 4..][..4];
                    count += 1.0;
                    if p[3] < 128 {
                        continue;
                    }
                    let (body, pattern) = (f32::from(p[0]) / 255.0, f32::from(p[1]) / 255.0);
                    cell.cover += 1.0;
                    cell.body[0] += body;
                    cell.body[1] += body * body;
                    cell.pattern[0] += pattern;
                    cell.pattern[1] += pattern * pattern;
                }
            }
            if cell.cover > 0.0 {
                let side_cells = side as f32;
                cell.du = (cx as f32 + (step as f32).min(side_cells - cx as f32) * 0.5) / side_cells - 0.5;
                cell.dv = (cy as f32 + (step as f32).min(side_cells - cy as f32) * 0.5) / side_cells - 0.5;
                cell.cover /= count;
                cells.push(cell);
            }
        }
    }
    cells
}

/// Linear map under which squared distance equals `color_error` in
/// `mse_eval.wgsl`.
pub(crate) fn perceptual(c: [f32; 3], luma_weight: f32) -> [f32; 3] {
    if luma_weight <= 0.0 {
        return c;
    }
    let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    [luma_weight.sqrt() * y, (c[2] - y) / 1.8556, (c[0] - y) / 1.5748]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn mean_opaque_color(rgba: &[u8]) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut count = 0.0f32;
    for p in rgba.chunks_exact(4).filter(|p| p[3] >= 128) {
        for c in 0..3 {
            sum[c] += f32::from(p[c]) / 255.0;
        }
        count += 1.0;
    }
    sum.map(|s| s / count.max(1.0))
}

/// 0xRRGGBB to normalized RGB.
fn unpack(rgb: u32) -> [f32; 3] {
    [(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255].map(|v| v as f32 / 255.0)
}

fn pack(c: [f32; 3]) -> u32 {
    let [r, g, b] = c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u32);
    r << 16 | g << 8 | b
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 16;

    fn layer(pixel: impl Fn(usize) -> [u8; 4]) -> ShapeLayer {
        ShapeLayer {
            pixels: (0..SIDE * SIDE).flat_map(pixel).collect(),
        }
    }

    fn shape(shape_index: u32) -> CandidateParams {
        CandidateParams {
            shape_index,
            x: 8.0,
            y: 8.0,
            rotation: 0.0,
            scale: 1.0,
            r: 0.0,
            g: 0.0,
            b: 0.0,
            alpha: 1.0,
            scale_y: 1.0,
            use_original_color: 1.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        }
    }

    fn settings() -> Settings {
        Settings {
            use_original_colors: true,
            perceptual_scoring: true,
            luma_weight: 6.0,
            ..Settings::default()
        }
    }

    fn paths(names: &[&str]) -> Vec<PathBuf> {
        names.iter().map(Into::into).collect()
    }

    /// Left half one color, right half another.
    fn halves(left: [u8; 3], right: [u8; 3]) -> Vec<u8> {
        (0..SIDE * SIDE)
            .flat_map(|i| {
                let c = if i % SIDE < SIDE / 2 { left } else { right };
                [c[0], c[1], c[2], 255]
            })
            .collect()
    }

    fn target(pixels: &[u8]) -> Target<'_> {
        Target {
            pixels,
            size: (SIDE as u32, SIDE as u32),
            shape_resolution: SIDE as u32,
        }
    }

    #[test]
    fn dyed_variant_follows_the_target_unless_dyeing_is_used_up() {
        let names = paths(&["sheep.png", "sheep__dye_red.png", "pig.png"]);
        let layers = [
            layer(|_| [230, 230, 230, 255]),
            layer(|_| [132, 34, 28, 255]),
            layer(|_| [240, 160, 160, 255]),
        ];
        let variants = BrushVariants::load(&names, &layers, &settings()).expect("sheep has a variant");
        let red = [150, 30, 30].repeat(SIDE * SIDE).chunks(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect::<Vec<_>>();
        let target = target(&red);
        assert_eq!(variants.recolor(shape(0), true, &target).shape_index, 1);
        assert_eq!(variants.recolor(shape(1), false, &target).shape_index, 0);
        assert_eq!(variants.recolor(shape(2), true, &target).shape_index, 2);
        assert!(variants.is_dyed(&shape(1)) && !variants.is_dyed(&shape(0)));
        assert!(BrushVariants::load(&names[2..], &layers[2..], &settings()).is_none());
    }

    #[test]
    fn llama_carpets_ignore_the_dyed_limit_and_toggles_keep_mobs_plain() {
        let names = paths(&[
            "minecraft__llama.png",
            "minecraft__llama__dye_red.png",
            "minecraft__shulker.png",
            "minecraft__shulker__dye_red.png",
        ]);
        let layers = [
            layer(|_| [200, 180, 140, 255]),
            layer(|_| [150, 30, 30, 255]),
            layer(|_| [150, 100, 150, 255]),
            layer(|_| [150, 30, 30, 255]),
        ];
        let red = [150, 30, 30].repeat(SIDE * SIDE).chunks(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect::<Vec<_>>();
        let target = target(&red);

        let variants = BrushVariants::load(&names, &layers, &settings()).unwrap();
        assert_eq!(variants.recolor(shape(0), false, &target).shape_index, 1);
        assert!(!variants.is_dyed(&shape(1)));
        assert_eq!(variants.recolor(shape(2), true, &target).shape_index, 3);
        assert!(variants.is_dyed(&shape(3)));

        let plain = Settings {
            llama_carpet_colors: false,
            shulker_colors: false,
            ..settings()
        };
        let variants = BrushVariants::load(&names, &layers, &plain).unwrap();
        let mut rng = rand::thread_rng();
        assert!((0..50).all(|_| [0, 2].contains(&variants.random_member(rng.gen_range(0..2), &mut rng))));
        assert_eq!(variants.recolor(shape(0), true, &target).shape_index, 0);
        assert_eq!(variants.recolor(shape(2), true, &target).shape_index, 2);
    }

    #[test]
    fn natural_looks_are_never_dyed_and_stay_with_toggled_off_carpets() {
        let names = paths(&[
            "minecraft__llama.png",
            "minecraft__llama__dye_red.png",
            "minecraft__llama__variant_gray.png",
            "minecraft__llama__variant_gray__dye_red.png",
            "minecraft__horse.png",
            "minecraft__horse__variant_black.png",
        ]);
        let layers = [
            layer(|_| [200, 180, 140, 255]),
            layer(|_| [150, 30, 30, 255]),
            layer(|_| [120, 120, 120, 255]),
            layer(|_| [140, 40, 40, 255]),
            layer(|_| [230, 230, 230, 255]),
            layer(|_| [30, 30, 30, 255]),
        ];
        let dark = [25, 25, 25].repeat(SIDE * SIDE).chunks(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect::<Vec<_>>();
        let gray = [120, 120, 120].repeat(SIDE * SIDE).chunks(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect::<Vec<_>>();
        let (target, gray) = (target(&dark), target(&gray));

        let variants = BrushVariants::load(&names, &layers, &settings()).unwrap();
        assert_eq!(variants.group_count(), 2);
        // With dyeing used up, the natural looks are still there to choose from.
        assert_eq!(variants.recolor(shape(4), false, &target).shape_index, 5);
        assert!(!variants.is_dyed(&shape(5)));
        assert_eq!(variants.recolor(shape(0), false, &gray).shape_index, 2);
        assert!((0..4).all(|i| !variants.is_dyed(&shape(i))));
        assert_eq!(brush_name(Path::new("minecraft__llama__variant_gray__dye_red.png")), "llama");

        let plain = Settings {
            llama_carpet_colors: false,
            ..settings()
        };
        let variants = BrushVariants::load(&names, &layers, &plain).unwrap();
        let mut rng = rand::thread_rng();
        assert!((0..50).all(|_| [0, 2].contains(&variants.random_member(0, &mut rng))));
    }

    #[test]
    fn two_tone_layers_take_the_dye_under_each() {
        // Body (red channel) on the left, pattern (green channel) on the right.
        let fish = layer(|i| if i % SIDE < SIDE / 2 { [255, 0, 0, 255] } else { [0, 255, 0, 255] });
        let variants = BrushVariants::load(&paths(&["fish__pattern_kob.png"]), &[fish], &settings()).unwrap();
        let orange_blue = halves([249, 128, 29], [60, 68, 170]);
        let target = target(&orange_blue);

        let dyed = variants.recolor(shape(0), true, &target);
        assert_eq!(dyed.use_original_color, 2.0);
        assert_eq!(pack([dyed.r, dyed.g, dyed.b]), 0xF9801D);
        assert_eq!(dyed.pattern_color, 0x3C44AA);
        assert!(variants.is_dyed(&dyed));

        let plain = variants.recolor(shape(0), false, &target);
        assert_eq!((pack([plain.r, plain.g, plain.b]), plain.pattern_color), (DYES[WHITE], DYES[WHITE]));
        assert!(!variants.is_dyed(&plain));
    }

    #[test]
    fn two_tone_brush_splits_where_the_black_pattern_darkens() {
        let white = RgbaImage::from_fn(3, 1, |x, _| Rgba([200, [180, 120, 90][x as usize], 200, if x == 2 { 0 } else { 255 }]));
        let black = RgbaImage::from_fn(3, 1, |x, _| Rgba([200, [178, 20, 90][x as usize], 200, 255]));
        let encoded = encode_two_tone(&white, &black).unwrap();
        assert_eq!(encoded.get_pixel(0, 0).0, [180, 0, 0, 255]);
        assert_eq!(encoded.get_pixel(1, 0).0, [0, 120, 0, 255]);
        assert_eq!(encoded.get_pixel(2, 0).0, [0, 0, 0, 0]);
        assert!(encode_two_tone(&white, &RgbaImage::new(1, 1)).is_none());
        assert_eq!(
            layer_capture(Path::new("set/raw_shapes/fish__pattern_kob.png")),
            Some(PathBuf::from("set").join(LAYER_FOLDER).join("fish__pattern_kob.png"))
        );
        assert_eq!(layer_capture(Path::new("set/raw_shapes/sheep__dye_red.png")), None);
    }

    #[test]
    fn scene_dyes_are_minecraft_dye_ids() {
        let mut fish = shape(0);
        [fish.r, fish.g, fish.b] = unpack(0xF9801D);
        fish.pattern_color = 0x3C44AA;
        assert_eq!(dye_ids(&fish), None);
        fish.use_original_color = 2.0;
        assert_eq!(dye_ids(&fish), Some([1, 11]));
    }

    #[test]
    fn dye_table_matches_minecraft() {
        // DyeColor.getEntityColor() values read from the 1.21.1 client.
        let entity = [
            16383998, 16351261, 13061821, 3847130, 16701501, 8439583, 15961002, 4673362, 10329495,
            1481884, 8991416, 3949738, 8606770, 6192150, 11546150, 1908001,
        ];
        assert_eq!(DYES, entity);
    }
}
