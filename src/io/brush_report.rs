//! What a result is made of: shapes per brush, a mob with all its colors
//! counting as one, and the share of the picture each brush shows once
//! overlaps are taken out.

use std::path::{Path, PathBuf};

use crate::algorithm::visibility::{visible_pixels, AlphaMask};
use crate::types::CandidateParams;
use crate::ui::Language;

/// Canvas downscale for the visibility scan; shares need no full resolution.
const SCAN_SCALE: u32 = 4;

#[derive(Clone, Debug, PartialEq)]
pub struct BrushRow {
    pub name: String,
    /// Shapes per frame.
    pub shapes: f64,
    /// Share of the canvas the brush shows, 0..1.
    pub share: f64,
}

/// Shapes and visible pixels per brush name, summed over frames.
#[derive(Clone)]
pub struct BrushTally {
    names: Vec<String>,
    /// Index into `names` of every brush.
    name_of: Vec<usize>,
    shapes: Vec<u64>,
    visible: Vec<u64>,
    canvas: u64,
    frames: u64,
}

impl BrushTally {
    pub fn new(sources: &[PathBuf]) -> Self {
        let mut names: Vec<String> = Vec::new();
        let name_of = sources
            .iter()
            .map(|source| {
                let name = crate::algorithm::brush_variants::brush_name(source);
                names.iter().position(|n| *n == name).unwrap_or_else(|| {
                    names.push(name);
                    names.len() - 1
                })
            })
            .collect();
        let count = names.len();
        Self {
            names,
            name_of,
            shapes: vec![0; count],
            visible: vec![0; count],
            canvas: 0,
            frames: 0,
        }
    }

    /// Distinct brush names.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    pub fn clear(&mut self) {
        self.shapes.fill(0);
        self.visible.fill(0);
        self.canvas = 0;
        self.frames = 0;
    }

    /// Adds one frame of shapes, bottom-to-top.
    pub fn add_frame(&mut self, canvas_size: (u32, u32), masks: &[AlphaMask], shapes: &[CandidateParams]) {
        let (visible, canvas) = visible_pixels(canvas_size, masks, shapes, SCAN_SCALE);
        for (shape, pixels) in shapes.iter().zip(visible) {
            if let Some(&name) = self.name_of.get(shape.shape_index as usize) {
                self.shapes[name] += 1;
                self.visible[name] += u64::from(pixels);
            }
        }
        self.canvas += canvas;
        self.frames += 1;
    }

    /// Brushes in use, the largest visible share first.
    pub fn rows(&self) -> Vec<BrushRow> {
        let frames = self.frames.max(1) as f64;
        let canvas = self.canvas.max(1) as f64;
        let mut rows: Vec<BrushRow> = (0..self.names.len())
            .filter(|&i| self.shapes[i] > 0)
            .map(|i| BrushRow {
                name: self.names[i].clone(),
                shapes: self.shapes[i] as f64 / frames,
                share: self.visible[i] as f64 / canvas,
            })
            .collect();
        rows.sort_by(|a, b| b.share.total_cmp(&a.share).then(b.shapes.total_cmp(&a.shapes)));
        rows
    }

    /// The report as a text table, with the canvas no brush covers last.
    pub fn text(&self, source: &str, language: Language, video: bool) -> String {
        let rows = self.rows();
        let uncovered = 1.0 - rows.iter().fold(0.0, |s, r| s + r.share);
        let shapes = rows.iter().fold(0.0, |s, r| s + r.shapes);
        let mut lines = vec![
            format!("{}: {source}", language.t("Brushes", "Кисти")),
            if video {
                format!(
                    "{}: {}. {}",
                    language.t("Keyframes", "Ключевых кадров"),
                    self.frames,
                    language.t(
                        "Shapes are per keyframe on average, shares are of all keyframes.",
                        "Фигур — в среднем на кадр, доля — от всех кадров."
                    )
                )
            } else {
                format!("{}: {shapes:.0}", language.t("Shapes", "Фигур"))
            },
            String::new(),
        ];
        let header = (language.t("Brush", "Кисть"), language.t("Shapes", "Фигур"), language.t("Visible", "Видно"));
        let uncovered_name = language.t("(not covered)", "(не закрыто)");
        let width = rows
            .iter()
            .map(|r| r.name.chars().count())
            .chain([header.0.chars().count(), uncovered_name.chars().count()])
            .max()
            .unwrap_or(0);
        let pad = |text: &str| format!("{text}{}", " ".repeat(width - text.chars().count()));
        lines.push(format!("{}  {:>8}  {:>7}", pad(header.0), header.1, header.2));
        for row in &rows {
            let shapes = if video { format!("{:.1}", row.shapes) } else { format!("{:.0}", row.shapes) };
            lines.push(format!("{}  {shapes:>8}  {:>6.1}%", pad(&row.name), row.share * 100.0));
        }
        lines.push(format!("{}  {:>8}  {:>6.1}%", pad(uncovered_name), "", uncovered.max(0.0) * 100.0));
        lines.join("\n") + "\n"
    }

    pub fn save(&self, path: &Path, source: &str, language: Language, video: bool) -> std::io::Result<()> {
        std::fs::write(path, self.text(source, language, video))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(shape_index: u32, x: f32) -> CandidateParams {
        CandidateParams {
            shape_index,
            x,
            y: 8.0,
            rotation: 0.0,
            scale: 1.0,
            scale_y: 1.0,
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
    fn colors_of_a_mob_add_up_and_covered_parts_do_not_count() {
        let sources: Vec<PathBuf> = ["minecraft__sheep.png", "minecraft__sheep__dye_red.png", "minecraft__cow.png"]
            .iter()
            .map(Into::into)
            .collect();
        let mask = AlphaMask { side: 8, alpha: vec![255; 64] };
        let masks = vec![mask.clone(), mask.clone(), mask];
        let mut tally = BrushTally::new(&sources);
        assert_eq!(tally.len(), 2);
        // A 32×16 canvas: two sheep side by side, a cow over half of the right one.
        tally.add_frame((32, 16), &masks, &[shape(0, 4.0), shape(1, 12.0), shape(2, 16.0)]);
        let rows = tally.rows();
        assert_eq!(rows[0].name, "sheep");
        assert_eq!(rows[0].shapes, 2.0);
        assert!((rows[0].share - 96.0 / 512.0).abs() < 1e-9, "{rows:?}");
        assert_eq!(rows[1].name, "cow");
        assert!((rows[1].share - 64.0 / 512.0).abs() < 1e-9, "{rows:?}");

        // A second frame without sheep halves their per-frame count and share.
        tally.add_frame((32, 16), &masks, &[shape(2, 16.0)]);
        let rows = tally.rows();
        let sheep = rows.iter().find(|r| r.name == "sheep").unwrap();
        assert_eq!(sheep.shapes, 1.0);
        let text = tally.text("clip.mp4", Language::English, true);
        assert!(text.contains("Keyframes: 2"), "{text}");
        assert!(text.contains("(not covered)"), "{text}");
    }
}
