//! Happy Wheels level export: brushes of a set with `happy_wheels.json` become text boxes
//! or the game's own shapes.
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::types::CandidateParams;

pub const MAPPING_FILE: &str = "happy_wheels.json";
pub const LEVEL_FILE: &str = "happy_wheels_level.xml";
/// Font sizes a text box accepts.
pub const FONT_SIZES: [f32; 2] = [10.0, 100.0];
/// Sides a shape accepts; a triangle needs a height of at least `TRIANGLE_MIN_HEIGHT`.
pub const SHAPE_SIDES: [f32; 2] = [5.0, 5000.0];
const TRIANGLE_MIN_HEIGHT: f32 = 15.0;
/// Non-interactive shapes a level may hold before the game refuses to play it.
pub const ART_LIMIT: usize = 10_000;
/// The picture fits the in-game view (900 × 500 above the site's bottom bar), in level units.
const PICTURE_MAX: [f32; 2] = [880.0, 480.0];
/// Seconds from the character touching the start trigger to the video starting,
/// so it doesn't play before the level is on screen.
const START_DELAY: f32 = 1.0;
/// Character spawn, clear of the level's left wall at x = 0.
const SPAWN: [f32; 2] = [1000.0, 5100.0];
/// Inside of the capsule that holds Segway Guy without his vehicle still,
/// relative to the spawn: left, right, top, bottom. Measured in the game.
const CAPSULE: [f32; 4] = [-12.0, 25.0, -30.0, 102.0];
/// Center of the view above the site's bottom bar relative to the character's
/// body, measured in the game: the camera looks right of and above him.
const PICTURE_CENTER: [f32; 2] = [
    SPAWN[0] + (CAPSULE[0] + CAPSULE[1]) / 2.0 + 92.0,
    SPAWN[1] + (CAPSULE[2] + CAPSULE[3]) / 2.0 - 81.0,
];

#[derive(Debug, Clone, Deserialize)]
pub struct Glyph {
    pub source_name: String,
    /// Text box font number, 1–5.
    pub font: u8,
    pub text: String,
    /// Brush square center relative to the text box's top-left corner, per unit of font size.
    pub center_em: [f32; 2],
    /// Ink center, like `center_em`; the brush square is centered on the pen and
    /// baseline as well as the ink, so the two differ for glyphs like • or ˙.
    #[serde(skip)]
    pub ink_em: [f32; 2],
    /// Turn in degrees that maps the ink onto itself about `ink_em`: 0 for any
    /// turn, 360 for none. Measured on the brush by `letters`.
    #[serde(skip, default = "no_symmetry")]
    pub symmetry: f32,
}

fn no_symmetry() -> f32 {
    360.0
}

/// A shape of the game's editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShapeKind {
    Rect,
    Circle,
    /// Isosceles, apex up.
    Triangle,
}

/// A brush that stands for a game shape filling the brush square.
#[derive(Debug, Clone, Deserialize)]
pub struct NativeShape {
    pub source_name: String,
    pub shape: ShapeKind,
    /// Hole of a circle in percent of its radius.
    #[serde(default)]
    pub cutout: u8,
}

#[derive(Debug, Deserialize)]
struct Mapping {
    schema_version: u32,
    kind: String,
    /// Brush square side per unit of font size, for text.
    #[serde(default)]
    side_em: f32,
    #[serde(default)]
    glyphs: Vec<Glyph>,
    #[serde(default)]
    shapes: Vec<NativeShape>,
}

/// The text box glyph of every brush, in brush order.
#[derive(Debug, Clone)]
pub struct Letters {
    pub side_em: f32,
    pub glyphs: Vec<Glyph>,
}

/// What the brushes of a Happy Wheels set become in the level.
#[derive(Debug, Clone)]
pub enum Brushes {
    Letters(Letters),
    Shapes(Vec<NativeShape>),
}

/// A Happy Wheels set as the settings screen needs it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetInfo {
    /// Brush square sides in level units the game can draw.
    pub sides: [f32; 2],
    /// Brushes are game shapes, which can't slide in the level.
    pub shapes: bool,
}

#[derive(Debug)]
pub struct Level {
    pub xml: String,
    pub frames: usize,
    /// Text boxes and shapes the brushes became.
    pub letters: usize,
    /// Non-interactive shapes, which count toward `ART_LIMIT`.
    pub art: usize,
    /// Letters whose font size had to be clamped into `FONT_SIZES`.
    pub resized: usize,
}

fn read_mapping(root: &Path) -> Option<Mapping> {
    let mapping: Mapping = serde_json::from_slice(&std::fs::read(root.join(MAPPING_FILE)).ok()?).ok()?;
    let valid = mapping.schema_version == 1
        && match mapping.kind.as_str() {
            "text" => {
                mapping.side_em.is_finite()
                    && mapping.side_em > 0.0
                    && mapping.glyphs.iter().all(|g| {
                        (1..=5).contains(&g.font)
                            && !g.text.is_empty()
                            && !g.text.contains("]]>")
                            && g.center_em.iter().all(|v| v.is_finite())
                    })
            }
            "shapes" => mapping.shapes.iter().all(|s| s.cutout <= 100),
            _ => false,
        };
    valid.then_some(mapping)
}

/// The set whose root holds `happy_wheels.json`.
pub fn set_info(root: &Path) -> Option<SetInfo> {
    let mapping = read_mapping(root)?;
    Some(if mapping.kind == "shapes" {
        // A shape wider than the picture adds nothing.
        SetInfo { sides: [SHAPE_SIDES[0], PICTURE_MAX[0]], shapes: true }
    } else {
        SetInfo { sides: FONT_SIZES.map(|size| size * mapping.side_em), shapes: false }
    })
}

/// The mapping entry of every brush, in brush order; `None` unless all brushes
/// come from the one set.
fn resolve<'m, T>(
    sources: &[PathBuf],
    root: &Path,
    entries: &'m [T],
    name_of: impl Fn(&T) -> &str,
) -> Option<Vec<&'m T>> {
    let by_name: HashMap<&str, &T> = entries.iter().map(|e| (name_of(e), e)).collect();
    sources
        .iter()
        .map(|source| {
            if source.parent()?.parent()? != root {
                return None;
            }
            let name = source.file_name()?.to_str()?;
            // Prepared brushes are named after their originals with `.png` appended.
            by_name.get(name).or_else(|| name.strip_suffix(".png").and_then(|n| by_name.get(n))).copied()
        })
        .collect()
}

/// `Some` only when every brush is a Happy Wheels letter or shape of the same set.
pub fn brushes(sources: &[PathBuf]) -> Option<Brushes> {
    let root = sources.first()?.parent()?.parent()?;
    let mapping = read_mapping(root)?;
    if mapping.kind == "shapes" {
        let shapes = resolve(sources, root, &mapping.shapes, |s| &s.source_name)?;
        return Some(Brushes::Shapes(shapes.into_iter().cloned().collect()));
    }
    let glyphs = resolve(sources, root, &mapping.glyphs, |g| &g.source_name)?;
    let glyphs = sources
        .iter()
        .zip(glyphs)
        .map(|(source, glyph)| {
            let mut glyph = glyph.clone();
            glyph.ink_em = glyph.center_em;
            if SYMMETRY_CANDIDATES.contains(&glyph.text.as_str()) {
                if let Some(([fx, fy], symmetry)) = ink_symmetry(source) {
                    let [cx, cy] = glyph.center_em;
                    glyph.ink_em = [cx + (fx - 0.5) * mapping.side_em, cy + (fy - 0.5) * mapping.side_em];
                    glyph.symmetry = symmetry;
                }
            }
            glyph
        })
        .collect();
    Some(Brushes::Letters(Letters { side_em: mapping.side_em, glyphs }))
}

/// Per brush, true when it may only scale uniformly; empty unless the brushes
/// are Happy Wheels shapes.
pub fn uniform_brushes(sources: &[PathBuf]) -> Vec<bool> {
    match brushes(sources) {
        Some(Brushes::Shapes(shapes)) => shapes.iter().map(|s| s.shape == ShapeKind::Circle).collect(),
        _ => Vec::new(),
    }
}

/// Glyphs that may map onto themselves when turned in some font; `ink_symmetry`
/// decides on the brush itself.
const SYMMETRY_CANDIDATES: [&str; 18] =
    ["•", "+", "˙", "O", "o", "0", "I", "l", "|", "H", "N", "X", "Z", "-", "–", "—", "=", "◊"];

/// Ink center of a brush as a fraction of its side, and the smallest turn (0 for
/// any, 90, 180, else 360) that maps the ink onto itself about that center no
/// worse than a `REUSE_TURN` turn changes it.
fn ink_symmetry(path: &Path) -> Option<([f32; 2], f32)> {
    const SIDE: u32 = 128;
    let mut image = image::open(path).ok()?.to_rgba8();
    if image.width() > SIDE {
        image = image::imageops::resize(&image, SIDE, SIDE, image::imageops::FilterType::Triangle);
    }
    let (w, h) = image.dimensions();
    let alpha: Vec<f32> = image.pixels().map(|p| p[3] as f32 / 255.0).collect();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (i, _) in alpha.iter().enumerate().filter(|(_, &a)| a > 0.5) {
        let (x, y) = (i as u32 % w, i as u32 / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    if x0 > x1 {
        return None;
    }
    let [cx, cy] = [(x0 + x1 + 1) as f32 / 2.0, (y0 + y1 + 1) as f32 / 2.0];
    let total: f32 = alpha.iter().sum();
    let texel = |x: i64, y: i64| {
        if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 { 0.0 } else { alpha[(y * w as i64 + x) as usize] }
    };
    let sample = |x: f32, y: f32| {
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (ix, iy) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - ix, fy - iy);
        let (ix, iy) = (ix as i64, iy as i64);
        let top = texel(ix, iy) * (1.0 - tx) + texel(ix + 1, iy) * tx;
        let bottom = texel(ix, iy + 1) * (1.0 - tx) + texel(ix + 1, iy + 1) * tx;
        top * (1.0 - ty) + bottom * ty
    };
    let error = |degrees: f32| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let mut sum = 0.0;
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                sum += (alpha[(y * w + x) as usize] - sample(cx + dx * cos - dy * sin, cy + dx * sin + dy * cos)).abs();
            }
        }
        sum / total
    };
    // Round ink barely changes at a small turn, so resampling noise needs a floor.
    let tolerance = error(REUSE_TURN).max(0.03);
    let symmetry = [(0.0, &[45.0, 90.0, 180.0][..]), (90.0, &[90.0, 180.0][..]), (180.0, &[180.0][..])]
        .into_iter()
        .find(|(_, turns)| turns.iter().all(|&t| error(t) <= tolerance))
        .map_or(360.0, |(symmetry, _)| symmetry);
    Some(([cx / w as f32, cy / h as f32], symmetry))
}

/// Level units per canvas pixel.
fn level_scale(canvas: [u32; 2]) -> f32 {
    (PICTURE_MAX[0] / canvas[0].max(1) as f32).min(PICTURE_MAX[1] / canvas[1].max(1) as f32)
}

/// Format a delay in seconds with up to 4 decimals, stripping trailing zeros.
fn fmt_delay(v: f64) -> String {
    let rounded = (v * 10_000.0).round() / 10_000.0;
    let clean = if rounded == 0.0 { 0.0 } else { rounded };
    let s = format!("{clean:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Brush scale range that keeps brush squares within `sides` level units on a
/// canvas of exact `canvas` pixel dimensions.
pub fn scale_range_for_canvas(sides: [f32; 2], canvas: [u32; 2], resolution: u32) -> [f32; 2] {
    let k = level_scale(canvas);
    sides.map(|side| side / k / resolution as f32)
}

/// Brush scale range that keeps brush squares within `sides` level units on a
/// landscape canvas whose long side is `long_side` pixels.
pub fn scale_range(sides: [f32; 2], long_side: u32, resolution: u32) -> [f32; 2] {
    scale_range_for_canvas(sides, [long_side, long_side * 9 / 16], resolution)
}

fn rgb(params: &CandidateParams) -> u32 {
    if params.use_original_color > 0.5 {
        return 0xFF_FF_FF;
    }
    let channel = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    channel(params.r) << 16 | channel(params.g) << 8 | channel(params.b)
}

/// Fixed invisible box from spawn-relative edges.
fn capsule_part(left: f32, right: f32, top: f32, bottom: f32) -> String {
    format!(
        r#"<sh t="0" p0="{}" p1="{}" p2="{}" p3="{}" p4="0" p5="t" p6="f" p7="1" p8="0" p9="-1" p10="0" p11="1"/>"#,
        SPAWN[0] + (left + right) / 2.0,
        SPAWN[1] + (top + bottom) / 2.0,
        right - left,
        bottom - top,
    )
}

/// Level units per canvas pixel, the picture size and its top-left corner.
fn picture(canvas: [u32; 2]) -> (f32, [f32; 2], [f32; 2]) {
    let k = level_scale(canvas);
    let size = [canvas[0] as f32 * k, canvas[1] as f32 * k];
    (k, size, [PICTURE_CENTER[0] - size[0] / 2.0, PICTURE_CENTER[1] - size[1] / 2.0])
}

/// A shape as a text box in the level.
#[derive(Clone, Copy)]
struct TextBox<'a> {
    glyph: &'a Glyph,
    x: f32,
    y: f32,
    degrees: f32,
    color: u32,
    font_size: f32,
    opacity: f32,
    /// The font size had to be clamped into `FONT_SIZES`.
    resized: bool,
}

impl TextBox<'_> {
    fn new<'a>(letters: &'a Letters, shape: &CandidateParams, canvas: [u32; 2], resolution: u32) -> Option<TextBox<'a>> {
        let glyph = letters.glyphs.get(shape.shape_index as usize)?;
        let (k, _, origin) = picture(canvas);
        let side = (shape.scale + shape.scale_y) / 2.0 * resolution as f32 * k;
        let wanted = side / letters.side_em;
        let font_size = wanted.round().clamp(FONT_SIZES[0], FONT_SIZES[1]);
        // The text box rotates clockwise about its top-left corner, like our brushes.
        let (sin, cos) = shape.rotation.sin_cos();
        let [cx, cy] = glyph.center_em.map(|v| v * font_size);
        Some(TextBox {
            glyph,
            x: origin[0] + shape.x * k - (cx * cos - cy * sin),
            y: origin[1] + shape.y * k - (cx * sin + cy * cos),
            degrees: (shape.rotation.to_degrees() + 180.0).rem_euclid(360.0) - 180.0,
            color: rgb(shape),
            font_size,
            opacity: (shape.alpha.clamp(0.0, 1.0) * 100.0).round(),
            resized: (font_size - wanted).abs() > 0.5,
        })
    }

    /// Rotation 0, black, left align and opacity 100 are the game's defaults and
    /// are left out (verified in game). The CDATA wrapper is required.
    fn xml(&self, opacity: f32) -> String {
        let deg = {
            let s = format!("{:.1}", if self.degrees.abs() < 0.05 { 0.0 } else { self.degrees });
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        };
        let mut xml = format!(r#"<sp t="16" p0="{:.0}" p1="{:.0}""#, self.x, self.y);
        if deg != "0" {
            let _ = write!(xml, r#" p2="{deg}""#);
        }
        if self.color != 0 {
            let _ = write!(xml, r#" p3="{}""#, self.color);
        }
        let _ = write!(xml, r#" p4="{}" p5="{}""#, self.glyph.font, self.font_size);
        if opacity != 100.0 {
            let _ = write!(xml, r#" p8="{opacity}""#);
        }
        let _ = write!(xml, r#"><p7><![CDATA[{}]]></p7></sp>"#, self.glyph.text);
        xml
    }

    /// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]` in level units
    /// for exact Z-order overlap checks when merging static groups.
    fn bbox(&self, side_em: f32) -> [f32; 4] {
        let side = self.font_size * side_em;
        let (sin, cos) = self.degrees.to_radians().sin_cos();
        let [cx, cy] = self.glyph.center_em.map(|v| v * self.font_size);
        let world_cx = self.x + (cx * cos - cy * sin);
        let world_cy = self.y + (cx * sin + cy * cos);
        let half = side * 0.5 * (cos.abs() + sin.abs());
        [world_cx - half, world_cy - half, world_cx + half, world_cy + half]
    }

    /// Everything but the position and opacity, as the level writes it.
    fn look(&self) -> String {
        format!("{:.1} {} {} {} {}", self.degrees, self.color, self.glyph.font, self.font_size, self.glyph.text)
    }

    /// The position as the level writes it.
    fn position(&self) -> [i64; 2] {
        [self.x.round() as i64, self.y.round() as i64]
    }
}

impl<'a> TextBox<'a> {
    /// The same letter over the same ink center, turned to `degrees` at `font_size`.
    fn turned(&self, degrees: f32, font_size: f32) -> TextBox<'a> {
        let corner = |degrees: f32, font_size: f32| {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let [cx, cy] = self.glyph.ink_em.map(|v| v * font_size);
            [cx * cos - cy * sin, cx * sin + cy * cos]
        };
        let [ax, ay] = corner(self.degrees, self.font_size);
        let [bx, by] = corner(degrees, font_size);
        TextBox { x: self.x + ax - bx, y: self.y + ay - by, degrees, font_size, ..*self }
    }
}

/// Degrees in (-180, 180] with at most one decimal, empty for 0.
fn fmt_degrees(degrees: f32) -> String {
    let s = format!("{:.1}", if degrees.abs() < 0.05 { 0.0 } else { degrees });
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "0" { String::new() } else { s.to_string() }
}

/// A level length with at most one decimal.
fn fmt_units(v: f32) -> String {
    let s = format!("{v:.1}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// A brush as a game shape in the level.
#[derive(Clone, Copy)]
struct ShapeBox {
    kind: ShapeKind,
    cutout: u8,
    /// Center of the brush square in level units.
    center: [f32; 2],
    size: [f32; 2],
    degrees: f32,
    color: u32,
    opacity: f32,
    /// A side had to be clamped into what the game accepts.
    resized: bool,
}

impl ShapeBox {
    fn new(native: &NativeShape, shape: &CandidateParams, canvas: [u32; 2], resolution: u32) -> ShapeBox {
        let (k, _, origin) = picture(canvas);
        let unit = resolution as f32 * k;
        let wanted = match native.shape {
            ShapeKind::Circle => [(shape.scale + shape.scale_y) / 2.0 * unit; 2],
            _ => [shape.scale * unit, shape.scale_y * unit],
        };
        let min_height = if native.shape == ShapeKind::Triangle { TRIANGLE_MIN_HEIGHT } else { SHAPE_SIDES[0] };
        let size = [
            wanted[0].clamp(SHAPE_SIDES[0], SHAPE_SIDES[1]),
            wanted[1].clamp(min_height, SHAPE_SIDES[1]),
        ];
        ShapeBox {
            kind: native.shape,
            cutout: native.cutout,
            center: [origin[0] + shape.x * k, origin[1] + shape.y * k],
            size,
            degrees: (shape.rotation.to_degrees() + 180.0).rem_euclid(360.0) - 180.0,
            color: rgb(shape),
            opacity: (shape.alpha.clamp(0.0, 1.0) * 100.0).round(),
            resized: (size[0] - wanted[0]).abs() > 0.5 || (size[1] - wanted[1]).abs() > 0.5,
        }
    }

    /// A rectangle or circle sits at its center; a triangle at its centroid, a
    /// sixth of its height below the center, and the game turns it about that point.
    fn xml(&self, opacity: f32) -> String {
        let (t, [x, y]) = match self.kind {
            ShapeKind::Rect => (0, self.center),
            ShapeKind::Circle => (1, self.center),
            ShapeKind::Triangle => {
                let (sin, cos) = self.degrees.to_radians().sin_cos();
                let down = self.size[1] / 6.0;
                (2, [self.center[0] - down * sin, self.center[1] + down * cos])
            }
        };
        let degrees = fmt_degrees(self.degrees);
        let mut xml = format!(
            r#"<sh t="{t}" i="f" p0="{}" p1="{}" p2="{}" p3="{}" p4="{}" p5="t" p6="f" p7="1" p8="{}" p9="-1" p10="{opacity}" p11="3""#,
            fmt_units(x),
            fmt_units(y),
            fmt_units(self.size[0]),
            fmt_units(self.size[1]),
            if degrees.is_empty() { "0" } else { &degrees },
            self.color,
        );
        if self.cutout > 0 {
            let _ = write!(xml, r#" p12="{}""#, self.cutout);
        }
        xml.push_str("/>");
        xml
    }

    fn bbox(&self) -> [f32; 4] {
        let (sin, cos) = self.degrees.to_radians().sin_cos();
        let [w, h] = self.size;
        let half = [(w * cos.abs() + h * sin.abs()) / 2.0, (w * sin.abs() + h * cos.abs()) / 2.0];
        let [x, y] = self.center;
        [x - half[0], y - half[1], x + half[0], y + half[1]]
    }
}

/// A brush as the level draws it.
enum Piece<'a> {
    Text(TextBox<'a>, f32),
    Shape(ShapeBox),
}

impl<'a> Piece<'a> {
    fn new(brushes: &'a Brushes, shape: &CandidateParams, canvas: [u32; 2], resolution: u32) -> Option<Piece<'a>> {
        match brushes {
            Brushes::Letters(letters) => TextBox::new(letters, shape, canvas, resolution)
                .map(|text_box| Piece::Text(text_box, letters.side_em)),
            Brushes::Shapes(shapes) => shapes
                .get(shape.shape_index as usize)
                .map(|native| Piece::Shape(ShapeBox::new(native, shape, canvas, resolution))),
        }
    }

    fn xml(&self, opacity: f32) -> String {
        match self {
            Piece::Text(text_box, _) => text_box.xml(opacity),
            Piece::Shape(shape_box) => shape_box.xml(opacity),
        }
    }

    /// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]` in level units.
    fn bbox(&self) -> [f32; 4] {
        match self {
            Piece::Text(text_box, side_em) => text_box.bbox(*side_em),
            Piece::Shape(shape_box) => shape_box.bbox(),
        }
    }

    fn opacity(&self) -> f32 {
        match self {
            Piece::Text(text_box, _) => text_box.opacity,
            Piece::Shape(shape_box) => shape_box.opacity,
        }
    }

    fn resized(&self) -> bool {
        match self {
            Piece::Text(text_box, _) => text_box.resized,
            Piece::Shape(shape_box) => shape_box.resized,
        }
    }

    fn is_shape(&self) -> bool {
        matches!(self, Piece::Shape(_))
    }
}

/// Turn and font size gaps a faded-out text box may have and still stand in for a new one.
const REUSE_TURN: f32 = 2.0;
const REUSE_SIZE: f32 = 1.0;

fn turn_gap(a: f32, b: f32, symmetry: f32) -> f32 {
    if symmetry == 0.0 {
        return 0.0;
    }
    let gap = (a - b).rem_euclid(symmetry);
    gap.min(symmetry - gap)
}

/// Opening tag of a foreground group over the picture, drawn over Segway Guy,
/// who stands without his vehicle in an invisible capsule behind it, so the
/// camera stays still. Its first child is a black backdrop: the canvas starts black.
fn picture_group(size: [f32; 2], opacity: u32) -> String {
    let [px, py] = PICTURE_CENTER;
    format!(
        concat!(
            r#"<g x="{px}" y="{py}" r="0" ox="{nx}" oy="{ny}" s="f" f="t" o="{o}" im="t" fr="f">"#,
            r#"<sh t="0" i="f" p0="{px}" p1="{py}" p2="{w:.2}" p3="{h:.2}" p4="0" p5="t" p6="f" p7="1" p8="0" p9="-1" p10="100" p11="3"/>"#,
        ),
        px = px,
        py = py,
        nx = -px,
        ny = -py,
        o = opacity,
        w = size[0],
        h = size[1],
    )
}

fn level(groups: &str, triggers: &str) -> String {
    let [left, right, top, bottom] = CAPSULE;
    let capsule = [
        capsule_part(left - 20.0, left, top - 20.0, bottom + 20.0),
        capsule_part(right, right + 20.0, top - 20.0, bottom + 20.0),
        capsule_part(left - 20.0, right + 20.0, top - 20.0, top),
        capsule_part(left - 20.0, right + 20.0, bottom, bottom + 20.0),
        // A block through the torso keeps the ragdoll from folding up.
        capsule_part(0.0, 10.0, 30.0, 40.0),
    ]
    .concat();
    format!(
        r#"<levelXML><info v="1.95" x="{}" y="{}" c="2" f="t" h="t" bg="0" bgc="16777215" e="1"/><shapes>{capsule}</shapes><groups>{groups}</groups>{triggers}</levelXML>"#,
        SPAWN[0], SPAWN[1],
    )
}

/// Trigger 0 fires when the character in the capsule touches it, a moment after
/// the level appears, and starts every timed trigger: each waits its delay, then
/// acts on its targets. Separate delays from one start, unlike a chain, don't add
/// up rounding to the game's 1/30 s ticks.
fn timed_triggers(timed: &[(f64, String)]) -> String {
    if timed.is_empty() {
        return String::new();
    }
    let [left, right, top, bottom] = CAPSULE;
    let mut start = String::new();
    let mut rest = String::new();
    for (n, (delay, targets)) in timed.iter().enumerate() {
        let _ = write!(start, r#"<t i="{}"><a i="0"/></t>"#, n + 1);
        let _ = write!(
            rest,
            r#"<t x="0" y="0" w="5" h="5" a="0" b="5" t="1" r="1" sd="f" d="{}">{targets}</t>"#,
            fmt_delay(*delay),
        );
    }
    format!(
        r#"<triggers><t x="{}" y="{}" w="{}" h="{}" a="0" b="1" t="1" r="1" sd="f" d="{START_DELAY}">{start}</t>{rest}</triggers>"#,
        SPAWN[0] + (left + right) / 2.0,
        SPAWN[1] + (top + bottom) / 2.0,
        right - left + 40.0,
        bottom - top + 40.0,
    )
}

/// One text box per shape, bottom to top, over a black backdrop of the canvas
/// size, one picture group per frame. Only the first frame starts visible;
/// hidden frames cost no drawing. Timed triggers show every next frame above
/// the current one. A frame is deleted one frame later, under the next one:
/// deleting it as the next one shows leaves a gap of a game tick, and the
/// level flickers.
pub fn level_xml(
    brushes: &Brushes,
    canvas: [u32; 2],
    frames: impl IntoIterator<Item = Vec<(u64, CandidateParams)>>,
    resolution: u32,
    fps: f64,
) -> Level {
    let (_, size, _) = picture(canvas);
    let mut groups = String::new();
    let mut timed = Vec::new();
    let mut frame_count = 0;
    let mut letter_count = 0;
    let mut art = 0;
    let mut resized = 0;
    for shapes in frames {
        groups.push_str(&picture_group(size, if frame_count == 0 { 100 } else { 0 }));
        art += 1;
        for (_, shape) in &shapes {
            let Some(piece) = Piece::new(brushes, shape, canvas, resolution) else {
                continue;
            };
            groups.push_str(&piece.xml(piece.opacity()));
            resized += usize::from(piece.resized());
            art += usize::from(piece.is_shape());
            letter_count += 1;
        }
        groups.push_str("</g>");
        let n = frame_count;
        if n > 0 {
            let mut targets = format!(r#"<g i="{n}"><a i="1" p0="100" p1="0"/></g>"#);
            if n > 1 {
                let _ = write!(targets, r#"<g i="{}"><a i="6"/></g>"#, n - 2);
            }
            timed.push((n as f64 / fps, targets));
        }
        frame_count += 1;
    }
    let xml = level(&groups, &timed_triggers(&timed));
    Level { xml, frames: frame_count, letters: letter_count, art, resized }
}

/// A text box on screen and what the level last set it to.
struct Live<'a> {
    index: usize,
    /// The look of the shape it shows, which may differ from the box's own
    /// within `REUSE_TURN` and `REUSE_SIZE`.
    look: String,
    glyph: &'a Glyph,
    color: u32,
    degrees: f32,
    font_size: f32,
    position: [i64; 2],
    opacity: f32,
}

/// A faded-out text box and the frame it faded out towards.
struct Dark {
    index: usize,
    degrees: f32,
    font_size: f32,
    position: [i64; 2],
    frame: usize,
}

/// One text box per shape for as long as it keeps its look, in one picture group;
/// timed triggers slide the boxes between frames and fade them in and out.
/// Changes towards frame `n` start at frame `n - 1` and take whole game ticks
/// within a frame, so the boxes arrive in time and one slide never overlaps the
/// next. A shape that changes its look is replaced by a box on top. A new shape
/// takes over a faded-out box of nearly its look when there is one: the box
/// slides over while dark, a frame after it has faded out. New shapes draw on
/// top, so a taken-over box must lie above every box of another color it ever
/// overlaps; boxes of one color look the same in any order.
pub fn motion_level_xml<'a>(
    letters: &'a Letters,
    canvas: [u32; 2],
    frames: impl IntoIterator<Item = Vec<(u64, CandidateParams)>>,
    resolution: u32,
    fps: f64,
) -> Level {
    let (_, size, _) = picture(canvas);
    let frames: Vec<Vec<(u64, CandidateParams)>> = frames.into_iter().collect();
    // Every shape's footprint over its whole life.
    let mut reach: HashMap<u64, [f32; 4]> = HashMap::new();
    for (id, shape) in frames.iter().flatten() {
        if let Some(text_box) = TextBox::new(letters, shape, canvas, resolution) {
            let b = text_box.bbox(letters.side_em);
            let r = reach.entry(*id).or_insert(b);
            *r = [r[0].min(b[0]), r[1].min(b[1]), r[2].max(b[2]), r[3].max(b[3])];
        }
    }
    let overlap = |a: [f32; 4], b: [f32; 4]| a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
    let step = (30.0 / fps).floor() / 30.0;
    let mut boxes = String::new();
    let mut box_count = 0;
    let mut live: HashMap<u64, Live<'a>> = HashMap::new();
    let mut dark: HashMap<(u8, u32, &'a str), Vec<Dark>> = HashMap::new();
    // Trigger targets towards every frame.
    let mut changes: Vec<String> = Vec::new();
    let mut resized = 0;
    let fade = |targets: &mut String, index: usize, opacity: f32| {
        let _ = write!(targets, r#"<sp i="{index}"><a i="0" p0="{opacity}" p1="{step:.3}"/></sp>"#);
    };
    let slide = |targets: &mut String, index: usize, [x, y]: [i64; 2]| {
        let _ = write!(targets, r#"<sp i="{index}"><a i="1" p0="{step:.3}" p1="{x}" p2="{y}"/></sp>"#);
    };
    for shapes in &frames {
        let n = changes.len();
        let mut targets = String::new();
        let retire = |dark: &mut HashMap<(u8, u32, &'a str), Vec<Dark>>, targets: &mut String, state: Live<'a>| {
            fade(targets, state.index, 0.0);
            dark.entry((state.glyph.font, state.color, state.glyph.text.as_str())).or_default().push(Dark {
                index: state.index,
                degrees: state.degrees,
                font_size: state.font_size,
                position: state.position,
                frame: n,
            });
        };
        let mut seen = std::collections::HashSet::new();
        for (id, shape) in shapes {
            let Some(text_box) = TextBox::new(letters, shape, canvas, resolution) else {
                continue;
            };
            seen.insert(*id);
            let look = text_box.look();
            if let Some(state) = live.get_mut(id).filter(|state| state.look == look) {
                let position = text_box.turned(state.degrees, state.font_size).position();
                let mut actions = String::new();
                if state.position != position {
                    let _ = write!(actions, r#"<a i="1" p0="{step:.3}" p1="{}" p2="{}"/>"#, position[0], position[1]);
                    state.position = position;
                }
                if state.opacity != text_box.opacity {
                    let _ = write!(actions, r#"<a i="0" p0="{}" p1="{step:.3}"/>"#, text_box.opacity);
                    state.opacity = text_box.opacity;
                }
                if !actions.is_empty() {
                    let _ = write!(targets, r#"<sp i="{}">{actions}</sp>"#, state.index);
                }
                continue;
            }
            if let Some(state) = live.remove(id) {
                retire(&mut dark, &mut targets, state);
            }
            resized += usize::from(text_box.resized);
            let glyph = text_box.glyph;
            let symmetry = glyph.symmetry;
            let floor = live
                .iter()
                .filter(|(other, state)| state.color != text_box.color && overlap(reach[other], reach[id]))
                .map(|(_, state)| state.index)
                .max();
            let reuse = (n > 0)
                .then(|| dark.get_mut(&(glyph.font, text_box.color, glyph.text.as_str())))
                .flatten()
                .and_then(|candidates| {
                    let size_gap = |d: &Dark| (d.font_size - text_box.font_size).abs();
                    let gap = |d: &Dark| turn_gap(d.degrees, text_box.degrees, symmetry);
                    let best = candidates
                        .iter()
                        .enumerate()
                        .filter(|(_, d)| {
                            d.frame + 2 <= n
                                && floor.is_none_or(|floor| d.index > floor)
                                && size_gap(d) <= REUSE_SIZE
                                && gap(d) <= REUSE_TURN
                        })
                        .min_by(|(_, a), (_, b)| {
                            size_gap(a)
                                .total_cmp(&size_gap(b))
                                .then_with(|| gap(a).total_cmp(&gap(b)))
                        })?
                        .0;
                    Some(candidates.swap_remove(best))
                });
            let (shown, index) = match reuse {
                Some(d) => {
                    let shown = text_box.turned(d.degrees, d.font_size);
                    if shown.position() != d.position {
                        slide(&mut changes[n - 1], d.index, shown.position());
                    }
                    (shown, d.index)
                }
                None => {
                    boxes.push_str(&text_box.xml(if n == 0 { text_box.opacity } else { 0.0 }));
                    box_count += 1;
                    (text_box, box_count - 1)
                }
            };
            if n > 0 {
                fade(&mut targets, index, text_box.opacity);
            }
            live.insert(
                *id,
                Live {
                    index,
                    look,
                    glyph,
                    color: shown.color,
                    degrees: shown.degrees,
                    font_size: shown.font_size,
                    position: shown.position(),
                    opacity: text_box.opacity,
                },
            );
        }
        let gone: Vec<u64> = live.keys().filter(|id| !seen.contains(id)).copied().collect();
        for id in gone {
            let state = live.remove(&id).unwrap();
            retire(&mut dark, &mut targets, state);
        }
        changes.push(targets);
    }
    let frame_count = changes.len();
    let timed: Vec<(f64, String)> = changes
        .into_iter()
        .enumerate()
        .skip(1)
        .filter(|(_, targets)| !targets.is_empty())
        .map(|(n, targets)| ((n - 1) as f64 / fps, targets))
        .collect();
    let groups = format!("{}{boxes}</g>", picture_group(size, 100));
    let xml = level(&groups, &timed_triggers(&timed));
    Level { xml, frames: frame_count, letters: box_count, art: 1, resized }
}

/// Static Screen video export: foreground groups in exact bottom-to-top layer order
/// (over a permanent black backdrop group 0). Non-overlapping or adjacent shapes that
/// share the exact same opacity timeline are merged into one foreground group to cut
/// both `<g>` wrappers and duplicate trigger actions without changing a single pixel.
/// Timed triggers only fire on frames where a group's opacity changes, and delete a
/// group once it is never visible again.
pub fn static_level_xml(
    brushes: &Brushes,
    canvas: [u32; 2],
    frames: impl IntoIterator<Item = Vec<(u64, CandidateParams)>>,
    resolution: u32,
    fps: f64,
) -> Level {
    struct StaticEntry {
        box_xml: String,
        bbox: [f32; 4],
        resized: bool,
        shape: bool,
        /// Sparse `(frame_index, opacity_0_100)` pairs for frames where opacity > 0.
        opacities: Vec<(usize, u32)>,
    }

    struct MergedGroup {
        boxes_xml: String,
        bboxes: Vec<[f32; 4]>,
        opacities: Vec<(usize, u32)>,
    }

    fn overlaps(a: [f32; 4], b: [f32; 4]) -> bool {
        a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
    }

    let (_, size, _) = picture(canvas);
    let mut by_id: HashMap<u64, StaticEntry> = HashMap::new();
    let mut frame_count = 0usize;

    for shapes in frames {
        for (id, shape) in &shapes {
            let Some(piece) = Piece::new(brushes, shape, canvas, resolution) else {
                continue;
            };
            let op = piece.opacity().round().clamp(0.0, 100.0) as u32;
            if op == 0 {
                continue;
            }
            let entry = by_id.entry(*id).or_insert_with(|| StaticEntry {
                box_xml: piece.xml(100.0),
                bbox: piece.bbox(),
                resized: piece.resized(),
                shape: piece.is_shape(),
                opacities: Vec::new(),
            });
            if entry.opacities.last().is_some_and(|&(f, _)| f == frame_count) {
                entry.opacities.last_mut().unwrap().1 = op;
            } else {
                entry.opacities.push((frame_count, op));
            }
        }
        frame_count += 1;
    }

    // Preserve exact bottom-to-top Z-order by ascending stable shape ID.
    let mut entries: Vec<(u64, StaticEntry)> = by_id.into_iter().collect();
    entries.sort_by_key(|(id, _)| *id);

    let mut resized = 0usize;
    let letter_count = entries.len();
    // The backdrop and every shape piece.
    let art = 1 + entries.iter().filter(|(_, entry)| entry.shape).count();

    // Merge shapes with identical opacity timelines when no intervening group overlaps.
    let mut merged: Vec<MergedGroup> = Vec::new();
    for (_, entry) in entries {
        resized += usize::from(entry.resized);
        let mut target_group = None;
        for g_idx in (0..merged.len()).rev() {
            if merged[g_idx].opacities == entry.opacities {
                target_group = Some(g_idx);
                break;
            }
            if merged[g_idx].bboxes.iter().any(|&b| overlaps(b, entry.bbox)) {
                // Moving `entry` below this overlapping group would change Z-order.
                break;
            }
        }
        if let Some(g_idx) = target_group {
            merged[g_idx].boxes_xml.push_str(&entry.box_xml);
            merged[g_idx].bboxes.push(entry.bbox);
        } else {
            merged.push(MergedGroup {
                boxes_xml: entry.box_xml,
                bboxes: vec![entry.bbox],
                opacities: entry.opacities,
            });
        }
    }

    // Group 0: permanent black backdrop over Segway Guy's capsule.
    let mut groups = format!("{}</g>", picture_group(size, 100));
    let mut frame_targets: Vec<String> = vec![String::new(); frame_count];

    for (idx, group) in merged.into_iter().enumerate() {
        let group_idx = idx + 1;
        let init_op = group
            .opacities
            .first()
            .filter(|&&(f, _)| f == 0)
            .map_or(0, |&(_, op)| op);
        let _ = write!(
            groups,
            // Children keep world coordinates with the group at the origin.
            r#"<g x="0" y="0" r="0" ox="0" oy="0" s="f" f="t" o="{init_op}" im="t" fr="f">{}</g>"#,
            group.boxes_xml,
        );

        let Some(&(last_frame, _)) = group.opacities.last() else {
            continue;
        };
        let mut cur_op = init_op;
        let mut prev_active_frame = if init_op > 0 { Some(0usize) } else { None };

        for &(f, op) in &group.opacities {
            if f == 0 {
                continue;
            }
            if let Some(pf) = prev_active_frame {
                if f > pf + 1 && cur_op != 0 {
                    let off_frame = pf + 1;
                    let _ = write!(
                        frame_targets[off_frame],
                        r#"<g i="{group_idx}"><a i="1" p0="0" p1="0"/></g>"#
                    );
                    cur_op = 0;
                }
            }
            if op != cur_op {
                let _ = write!(
                    frame_targets[f],
                    r#"<g i="{group_idx}"><a i="1" p0="{op}" p1="0"/></g>"#
                );
                cur_op = op;
            }
            prev_active_frame = Some(f);
        }

        if cur_op != 0 && last_frame + 1 < frame_count {
            let _ = write!(
                frame_targets[last_frame + 1],
                r#"<g i="{group_idx}"><a i="6"/></g>"#
            );
        }
    }

    let mut timed = Vec::new();
    for (n, targets) in frame_targets.into_iter().enumerate().skip(1) {
        if !targets.is_empty() {
            timed.push((n as f64 / fps, targets));
        }
    }

    let xml = level(&groups, &timed_triggers(&timed));
    Level {
        xml,
        frames: frame_count,
        letters: letter_count,
        art,
        resized,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(index: u32, x: f32, y: f32, scale: f32, rotation: f32) -> (u64, CandidateParams) {
        let mut params: CandidateParams = bytemuck::Zeroable::zeroed();
        params.shape_index = index;
        params.x = x;
        params.y = y;
        params.scale = scale;
        params.scale_y = scale;
        params.rotation = rotation;
        params.r = 1.0;
        params.alpha = 0.5;
        (1, params)
    }

    fn one_letter() -> Letters {
        Letters {
            side_em: 1.0,
            glyphs: vec![Glyph {
                source_name: "f1_072.png".into(),
                font: 1,
                text: "H".into(),
                center_em: [0.36, 0.6],
                ink_em: [0.36, 0.6],
                symmetry: 180.0,
            }],
        }
    }

    fn attr(xml: &str, name: &str) -> f32 {
        let start = xml.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
        xml[start..start + xml[start..].find('"').unwrap()].parse().unwrap()
    }

    #[test]
    fn letter_center_lands_on_the_brush_center_at_any_rotation() {
        // 880 px canvas: one level unit per pixel; the brush sits at the picture center.
        for rotation in [0.0f32, 0.7, -2.0] {
            let level = level_xml(&Brushes::Letters(one_letter()), [880, 480], [vec![shape(0, 440.0, 240.0, 0.5, rotation)]], 100, 30.0);
            let sp = &level.xml[level.xml.find("<sp").unwrap()..];
            assert_eq!(attr(sp, "p5"), 50.0);
            let (x, y) = (attr(sp, "p0"), attr(sp, "p1"));
            let (sin, cos) = rotation.sin_cos();
            let (cx, cy) = (0.36 * 50.0, 0.6 * 50.0);
            // Positions are whole level units, turns tenths of a degree.
            assert!((x + cx * cos - cy * sin - PICTURE_CENTER[0]).abs() <= 0.5);
            assert!((y + cx * sin + cy * cos - PICTURE_CENTER[1]).abs() <= 0.5);
            let tag = &sp[..sp.find('>').unwrap()];
            let degrees = if tag.contains(" p2=") { attr(tag, "p2") } else { 0.0 };
            assert!((degrees - rotation.to_degrees()).abs() <= 0.05);
            assert_eq!(attr(sp, "p3"), 0xFF0000 as f32);
            assert_eq!(attr(sp, "p8"), 50.0);
        }
    }

    #[test]
    fn font_sizes_outside_the_game_range_are_clamped_and_counted() {
        let shapes = [shape(0, 10.0, 10.0, 0.05, 0.0), shape(0, 10.0, 10.0, 2.0, 0.0)];
        let level = level_xml(&Brushes::Letters(one_letter()), [880, 480], [shapes.to_vec()], 100, 30.0);
        assert_eq!(level.resized, 2);
        assert!(level.xml.contains(r#" p5="10" "#) && level.xml.contains(r#" p5="100" "#));
    }

    #[test]
    fn text_box_leaves_out_game_defaults() {
        let letters = one_letter();
        let mut black = shape(0, 440.0, 240.0, 0.5, 0.0).1;
        black.r = 0.0;
        black.alpha = 1.0;
        let xml = TextBox::new(&letters, &black, [880, 480], 100).unwrap().xml(100.0);
        assert!(xml.starts_with(r#"<sp t="16" p0=""#), "{xml}");
        for absent in [" p2=", " p3=", " p6=", " p8="] {
            assert!(!xml.contains(absent), "{absent} in {xml}");
        }
        assert!(xml.ends_with(r#" p4="1" p5="50"><p7><![CDATA[H]]></p7></sp>"#), "{xml}");
    }

    #[test]
    fn video_frames_take_turns_by_timed_triggers() {
        let frame = vec![shape(0, 440.0, 240.0, 0.5, 0.0)];
        let level = level_xml(&Brushes::Letters(one_letter()), [880, 480], vec![frame; 3], 100, 25.0);
        assert_eq!((level.frames, level.letters), (3, 3));
        let (groups, triggers) = level.xml.split_once("<triggers>").unwrap();
        let opacities: Vec<f32> = groups.match_indices("<g ").map(|(i, _)| attr(&groups[i..], "o")).collect();
        assert_eq!(opacities, [100.0, 0.0, 0.0]);
        let triggers: Vec<&str> = triggers.split("<t x=").skip(1).collect();
        assert_eq!(triggers.len(), 3);
        assert!(triggers[0].contains(r#"<t i="1"><a i="0"/></t><t i="2"><a i="0"/></t>"#));
        assert_eq!(attr(triggers[2], "d"), 0.08);
        assert!(triggers[1].ends_with(r#"<g i="1"><a i="1" p0="100" p1="0"/></g></t>"#));
        assert!(triggers[2].contains(r#"<g i="2"><a i="1" p0="100" p1="0"/></g><g i="0"><a i="6"/></g>"#));
        let still = level_xml(&Brushes::Letters(one_letter()), [880, 480], [vec![]], 100, 25.0);
        assert!(!still.xml.contains("<triggers>"));
    }

    #[test]
    fn motion_level_slides_fades_and_replaces_letters() {
        let a = shape(0, 100.0, 100.0, 0.5, 0.0);
        let moved = CandidateParams { x: 120.0, ..a.1 };
        let turned = CandidateParams { rotation: 1.0, ..a.1 };
        let frames = vec![
            vec![(1, a.1), (2, a.1)],
            vec![(1, moved), (2, a.1), (3, a.1)],
            vec![(1, moved), (3, turned)],
        ];
        let level = motion_level_xml(&one_letter(), [880, 480], frames, 100, 12.0);
        assert_eq!((level.frames, level.letters), (3, 4));
        let (groups, triggers) = level.xml.split_once("<triggers>").unwrap();
        let opacities: Vec<f32> = groups.match_indices("<sp ").map(|(i, _)| attr(&groups[i..], "p8")).collect();
        assert_eq!(opacities, [50.0, 50.0, 0.0, 0.0]);
        let triggers: Vec<&str> = triggers.split("<t x=").skip(1).collect();
        assert_eq!(triggers.len(), 3);
        // Frame 1: box 0 slides 20 units right, box 2 fades in, during frame 0.
        assert_eq!(attr(triggers[1], "d"), 0.0);
        let slide = &triggers[1][triggers[1].find(r#"<sp i="0"><a i="1""#).unwrap()..];
        assert_eq!(attr(slide, "p0"), 0.067);
        assert!((attr(slide, "p1") - attr(&groups[groups.find("<sp ").unwrap()..], "p0") - 20.0).abs() <= 1.0);
        assert!(triggers[1].contains(r#"<sp i="2"><a i="0" p0="50" p1="0.067"/></sp>"#));
        // Frame 2: box 1 is gone, box 2 turned into box 3.
        assert_eq!(attr(triggers[2], "d"), 0.0833);
        assert!(triggers[2].contains(r#"<sp i="2"><a i="0" p0="0" p1="0.067"/></sp>"#));
        assert!(triggers[2].contains(r#"<sp i="3"><a i="0" p0="50" p1="0.067"/></sp>"#));
        assert!(triggers[2].contains(r#"<sp i="1"><a i="0" p0="0" p1="0.067"/></sp>"#));
        assert!(!triggers[2].contains(r#"<sp i="0">"#));
    }

    #[test]
    fn motion_level_reuses_a_dark_box_of_nearly_the_same_look() {
        let a = shape(0, 100.0, 100.0, 0.5, 0.0).1;
        // "H" looks the same turned half a turn; one more degree is within reach.
        let b = CandidateParams { x: 300.0, y: 200.0, rotation: std::f32::consts::PI + 1f32.to_radians(), ..a };
        let c = CandidateParams { rotation: 10f32.to_radians(), ..b };
        let level = motion_level_xml(&one_letter(), [880, 480], vec![vec![(1, a)], vec![], vec![], vec![(2, b)]], 100, 12.0);
        assert_eq!(level.letters, 1);
        let triggers: Vec<&str> = level.xml.split("<t x=").skip(1).collect();
        // Box 0 fades out towards frame 1, slides while dark towards frame 2, shows towards frame 3.
        assert!(triggers[1].contains(r#"<sp i="0"><a i="0" p0="0" p1="0.067"/></sp>"#));
        let letters = one_letter();
        let target = TextBox::new(&letters, &b, [880, 480], 100).unwrap().turned(0.0, 50.0).position();
        let slide = format!(r#"<sp i="0"><a i="1" p0="0.067" p1="{}" p2="{}"/></sp>"#, target[0], target[1]);
        assert!(triggers[2].ends_with(&format!("{slide}</t>")));
        assert!(triggers[3].contains(r#"<sp i="0"><a i="0" p0="50" p1="0.067"/></sp>"#));
        // A box that faded out a frame ago may still show; a turned look needs its own box.
        let soon = motion_level_xml(&one_letter(), [880, 480], vec![vec![(1, a)], vec![], vec![(2, b)]], 100, 12.0);
        let turned = motion_level_xml(&one_letter(), [880, 480], vec![vec![(1, a)], vec![], vec![], vec![(2, c)]], 100, 12.0);
        assert_eq!((soon.letters, turned.letters), (2, 2));
        // Reusing a dark box at the exact same position skips the redundant slide action.
        let same_pos = motion_level_xml(&one_letter(), [880, 480], vec![vec![(1, a)], vec![], vec![], vec![(2, a)]], 100, 12.0);
        assert_eq!(same_pos.letters, 1);
        assert!(!same_pos.xml.contains(r#"<a i="1""#));
    }

    #[test]
    fn a_turned_reuse_keeps_ink_that_sits_off_the_square_center_in_place() {
        // A dot above the square center, like • in the brushes, read as any-turn symmetric.
        let mut letters = one_letter();
        letters.glyphs[0].text = "•".into();
        letters.glyphs[0].ink_em = [0.36, 0.5];
        letters.glyphs[0].symmetry = 0.0;
        let a = shape(0, 100.0, 100.0, 0.5, 0.0).1;
        let b = CandidateParams { x: 300.0, y: 200.0, rotation: 2.5, ..a };
        let level = motion_level_xml(&letters, [880, 480], vec![vec![(1, a)], vec![], vec![], vec![(2, b)]], 100, 12.0);
        assert_eq!(level.letters, 1);
        let slide = &level.xml[level.xml.find(r#"<sp i="0"><a i="1""#).unwrap()..];
        let ink = |x: f32, y: f32, degrees: f32| {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let [ix, iy] = [0.36 * 50.0, 0.5 * 50.0];
            [x + ix * cos - iy * sin, y + ix * sin + iy * cos]
        };
        let shown = TextBox::new(&letters, &b, [880, 480], 100).unwrap();
        let wanted = ink(shown.x, shown.y, shown.degrees);
        let got = ink(attr(slide, "p1"), attr(slide, "p2"), 0.0);
        assert!((wanted[0] - got[0]).abs() <= 0.5 && (wanted[1] - got[1]).abs() <= 0.5);
    }

    #[test]
    fn a_reused_box_never_draws_under_a_box_of_another_color_it_overlaps() {
        let red = shape(0, 100.0, 100.0, 0.5, 0.0).1;
        let blue = CandidateParams { r: 0.0, b: 1.0, ..red };
        let far_blue = CandidateParams { x: 700.0, y: 400.0, ..blue };
        let red_again = CandidateParams { x: 110.0, ..red };
        let run = |other: CandidateParams| {
            let frames = vec![vec![(1, red), (2, other)], vec![(2, other)], vec![(2, other)], vec![(2, other), (3, red_again)]];
            motion_level_xml(&one_letter(), [880, 480], frames, 100, 12.0).letters
        };
        // Box 0 lies under the blue box 1, so the new red shape needs a box on top.
        assert_eq!(run(blue), 3);
        assert_eq!(run(far_blue), 2);
        // Letters of one color look the same in either order.
        assert_eq!(run(red), 2);
    }

    #[test]
    fn ink_symmetry_is_measured_about_the_ink_center() {
        let dir = std::env::temp_dir().join(format!("hw_ink_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let draw = |name: &str, coverage: &dyn Fn(f32, f32) -> f32| {
            let path = dir.join(name);
            image::RgbaImage::from_fn(64, 64, |x, y| {
                image::Rgba([255, 255, 255, (coverage(x as f32 + 0.5, y as f32 + 0.5) * 255.0).round() as u8])
            })
            .save(&path)
            .unwrap();
            ink_symmetry(&path).unwrap()
        };
        // Anti-aliased and about as large as • on a 128 px brush.
        let (center, dot) = draw("dot.png", &|x, y| (20.0 - (x - 32.0).hypot(y - 24.0)).clamp(0.0, 1.0));
        assert!((center[0] - 0.5).abs() < 0.01 && (center[1] - 24.0 / 64.0).abs() < 0.01);
        assert_eq!(dot, 0.0);
        let (_, dash) = draw("dash.png", &|x, y| f32::from((16.0..48.0).contains(&x) && (14.0..22.0).contains(&y)));
        assert_eq!(dash, 180.0);
        let (_, corner) = draw("corner.png", &|x, y| {
            f32::from((16.0..48.0).contains(&x) && (16.0..24.0).contains(&y) || (16.0..24.0).contains(&x) && (16.0..48.0).contains(&y))
        });
        assert_eq!(corner, 360.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[ignore = "measures motion_level_xml on an existing scene folder (set HW_SCENE_DIR)"]
    fn bench_motion_level_on_scene() {
        let dir = PathBuf::from(std::env::var("HW_SCENE_DIR").expect("set HW_SCENE_DIR"));
        let (manifest, mut reader) = crate::io::scene::SceneReader::open(&dir).unwrap();
        let brush_dir = manifest.brush_folder.as_ref().expect("scene has brush_folder");
        let sources: Vec<PathBuf> = manifest
            .brushes
            .iter()
            .map(|b| brush_dir.join(&b.source_name))
            .collect();
        let Some(Brushes::Letters(letters)) = brushes(&sources) else {
            panic!("scene uses Happy Wheels letters")
        };
        let frames: Vec<_> = std::iter::from_fn(|| reader.next_frame())
            .map(|r| r.unwrap())
            .collect();
        let level = motion_level_xml(
            &letters,
            manifest.canvas_px,
            frames,
            manifest.brush_resolution,
            manifest.fps,
        );
        let old_bytes = std::fs::metadata(dir.join(LEVEL_FILE)).map(|m| m.len()).ok();
        let groups_end = level.xml.find("</groups>").unwrap();
        let boxes_bytes = groups_end - level.xml.find("<groups>").unwrap();
        let triggers_bytes = level.xml.len() - groups_end;
        eprintln!(
            "frames={} letters={} resized={} total={} bytes ({:.2} MB) [groups={:.2} MB, triggers={:.2} MB] old={:?}",
            level.frames,
            level.letters,
            level.resized,
            level.xml.len(),
            level.xml.len() as f64 / (1024.0 * 1024.0),
            boxes_bytes as f64 / (1024.0 * 1024.0),
            triggers_bytes as f64 / (1024.0 * 1024.0),
            old_bytes.map(|b| format!("{b} bytes ({:.2} MB)", b as f64 / (1024.0 * 1024.0))),
        );
    }

    #[test]
    fn scale_range_maps_to_the_font_size_range() {
        let [low, high] = scale_range(FONT_SIZES, 880, 100);
        let k = level_scale([880, 495]);
        assert!((low * 100.0 * k - 10.0).abs() < 1e-3 && (high * 100.0 * k - 100.0).abs() < 1e-3);
    }

    #[test]
    fn letters_resolve_raw_and_prepared_brushes_of_one_set_only() {
        let dir = std::env::temp_dir().join(format!("hw_letters_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("input_shapes")).unwrap();
        std::fs::write(
            dir.join(MAPPING_FILE),
            r#"{"schema_version":1,"kind":"text","side_em":1.04,"glyphs":[{"source_name":"f1_072.png","font":1,"text":"H","center_em":[0.36,0.59]}]}"#,
        )
        .unwrap();
        let raw = dir.join("raw_shapes").join("f1_072.png");
        let prepared = dir.join("input_shapes").join("f1_072.png.png");
        let letters = |sources: &[PathBuf]| match brushes(sources) {
            Some(Brushes::Letters(letters)) => Some(letters),
            _ => None,
        };
        assert_eq!(letters(&[raw]).unwrap().glyphs[0].text, "H");
        assert_eq!(letters(&[prepared.clone()]).unwrap().side_em, 1.04);
        assert!(letters(&[prepared, dir.join("input_shapes").join("other.png")]).is_none());
        assert_eq!(set_info(&dir).map(|info| (info.sides, info.shapes)), Some((FONT_SIZES.map(|size| size * 1.04), false)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn game_shapes() -> Brushes {
        let native = |shape, cutout| NativeShape { source_name: String::new(), shape, cutout };
        Brushes::Shapes(vec![
            native(ShapeKind::Rect, 0),
            native(ShapeKind::Circle, 50),
            native(ShapeKind::Triangle, 0),
        ])
    }

    fn shape_tags(xml: &str) -> Vec<&str> {
        let groups = &xml[xml.find("<groups>").unwrap()..];
        groups.match_indices("<sh ").map(|(i, _)| &groups[i..i + groups[i..].find("/>").unwrap()]).skip(1).collect()
    }

    #[test]
    fn game_shapes_fill_the_brush_square() {
        // 880 px canvas: one level unit per pixel.
        let mut rect = shape(0, 100.0, 50.0, 0.5, 0.0).1;
        rect.scale_y = 0.25;
        let ring = CandidateParams { shape_index: 1, x: 200.0, ..shape(1, 0.0, 0.0, 0.3, 0.0).1 };
        let turned = std::f32::consts::FRAC_PI_2;
        let mut triangle = shape(2, 300.0, 200.0, 0.6, turned).1;
        triangle.scale_y = 0.3;
        let frames = [vec![(1, rect), (2, ring), (3, triangle)]];
        let level = level_xml(&game_shapes(), [880, 480], frames, 100, 30.0);
        assert_eq!((level.letters, level.art, level.resized), (3, 4, 0));
        let tags = shape_tags(&level.xml);
        let [left, top] = picture([880, 480]).2;
        assert!(tags[0].starts_with(r#"<sh t="0" i="f""#), "{}", tags[0]);
        assert_eq!([attr(tags[0], "p0"), attr(tags[0], "p1")], [left + 100.0, top + 50.0]);
        assert_eq!([attr(tags[0], "p2"), attr(tags[0], "p3"), attr(tags[0], "p8")], [50.0, 25.0, 0xFF0000 as f32]);
        assert!(tags[1].starts_with(r#"<sh t="1""#) && tags[1].ends_with(r#" p12="50""#), "{}", tags[1]);
        assert_eq!([attr(tags[1], "p2"), attr(tags[1], "p3")], [30.0, 30.0]);
        // Turned a quarter clockwise, the centroid lies a sixth of the height left of the center.
        assert!(tags[2].starts_with(r#"<sh t="2""#), "{}", tags[2]);
        assert_eq!([attr(tags[2], "p2"), attr(tags[2], "p3"), attr(tags[2], "p4")], [60.0, 30.0, 90.0]);
        assert!((attr(tags[2], "p0") - (left + 300.0 - 5.0)).abs() <= 0.05);
        assert!((attr(tags[2], "p1") - (top + 200.0)).abs() <= 0.05);
    }

    #[test]
    fn game_shapes_keep_the_sides_the_editor_accepts() {
        let tiny = shape(0, 100.0, 100.0, 0.01, 0.0).1;
        let flat = CandidateParams { scale_y: 0.1, ..shape(2, 100.0, 100.0, 0.5, 0.0).1 };
        let level = level_xml(&game_shapes(), [880, 480], [vec![(1, tiny), (2, flat)]], 100, 30.0);
        assert_eq!(level.resized, 2);
        let tags = shape_tags(&level.xml);
        assert_eq!([attr(tags[0], "p2"), attr(tags[0], "p3")], [5.0, 5.0]);
        assert_eq!([attr(tags[1], "p2"), attr(tags[1], "p3")], [50.0, 15.0]);
    }

    #[test]
    fn static_level_counts_game_shapes_as_art() {
        let rect = shape(0, 100.0, 100.0, 0.5, 0.0).1;
        let frames = vec![vec![(1, rect)], vec![(1, rect), (2, rect)], vec![]];
        let level = static_level_xml(&game_shapes(), [880, 480], frames, 100, 10.0);
        assert_eq!((level.letters, level.art), (2, 3));
        assert_eq!(shape_tags(&level.xml).len(), 2);
    }

    #[test]
    fn shape_sets_resolve_and_mark_circles_uniform() {
        let dir = std::env::temp_dir().join(format!("hw_shapes_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("input_shapes")).unwrap();
        std::fs::write(
            dir.join(MAPPING_FILE),
            r#"{"schema_version":1,"kind":"shapes","shapes":[{"source_name":"rect.png","shape":"rect"},{"source_name":"ring_30.png","shape":"circle","cutout":30}]}"#,
        )
        .unwrap();
        let sources = ["ring_30.png.png", "rect.png.png"].map(|n| dir.join("input_shapes").join(n));
        let Some(Brushes::Shapes(shapes)) = brushes(&sources) else { panic!("not a shape set") };
        assert_eq!((shapes[0].shape, shapes[0].cutout, shapes[1].shape), (ShapeKind::Circle, 30, ShapeKind::Rect));
        assert_eq!(uniform_brushes(&sources), [true, false]);
        let info = set_info(&dir).unwrap();
        assert!(info.shapes && info.sides[0] == SHAPE_SIDES[0]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn static_level_xml_emits_groups_once_toggles_diffs_and_deletes_after_last_use() {
        let mut s0 = shape(0, 100.0, 100.0, 0.5, 0.0).1;
        s0.alpha = 1.0;
        let mut s1 = shape(0, 200.0, 100.0, 0.5, 0.0).1;
        s1.alpha = 0.5;
        let s0_half = CandidateParams { alpha: 0.5, ..s0 };
        // Frame 0: id 10 ON (50%)
        // Frame 1: id 5 ON (100%), id 10 ON (50%)
        // Frame 2: id 5 OFF, id 10 OFF (never returns -> deleted at frame 2!)
        // Frame 3: id 5 ON (50%)
        // Frame 4: id 5 OFF (never returns -> deleted at frame 4!)
        let frames = vec![
            vec![(10, s1)],
            vec![(5, s0), (10, s1)],
            vec![],
            vec![(5, s0_half)],
            vec![],
        ];
        let level = static_level_xml(&Brushes::Letters(one_letter()), [880, 480], frames, 100, 10.0);
        assert_eq!((level.frames, level.letters), (5, 2));
        let (groups, triggers) = level.xml.split_once("<triggers>").unwrap();
        // Group 0 = backdrop (100), Group 1 = id 5 (init 0), Group 2 = id 10 (init 50).
        let opacities: Vec<f32> = groups
            .match_indices("<g ")
            .map(|(i, _)| attr(&groups[i..], "o"))
            .collect();
        assert_eq!(opacities, [100.0, 0.0, 50.0]);
        // Frame 1 (d=0.1): group 1 turns ON (100), group 2 unchanged.
        assert!(triggers.contains(r#"d="0.1"><g i="1"><a i="1" p0="100" p1="0"/></g></t>"#));
        // Frame 2 (d=0.2): group 1 turns OFF (0, returns at frame 3), group 2 deletes self (a=6).
        assert!(triggers.contains(r#"<g i="1"><a i="1" p0="0" p1="0"/></g>"#));
        assert!(triggers.contains(r#"<g i="2"><a i="6"/></g>"#));
        // Frame 3 (d=0.3): group 1 turns ON (50).
        assert!(triggers.contains(r#"d="0.3"><g i="1"><a i="1" p0="50" p1="0"/></g></t>"#));
        // Frame 4 (d=0.4): group 1 deletes self (a=6).
        assert!(triggers.contains(r#"d="0.4"><g i="1"><a i="6"/></g></t>"#));
    }
}
