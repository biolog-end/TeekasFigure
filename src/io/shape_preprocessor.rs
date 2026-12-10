use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use log::warn;

use crate::algorithm::brush_variants as variants;
use crate::error::AppError;
use crate::types::ShapeLayer;

/// Maximum number of shape files that can be loaded.
///
/// Each shape becomes one layer of a GPU 2D texture array, so this is also
/// bounded by the device's `max_texture_array_layers`. We request the adapter's
/// full limits at device creation (see `gpu::context`), so on typical desktop
/// GPUs up to 2048 layers are available; `begin_generation` additionally clamps
/// the loaded shape count to the device's real limit at runtime.
const MAX_SHAPES: usize = 2048;

/// Load shape image files from a folder, resize them to the given resolution,
/// and convert to grayscale with preserved alpha (or keep original colors).
///
/// Accepts any image format supported by the `image` crate (PNG, JPG/JPEG,
/// WebP, BMP, GIF, TIFF, TGA, ICO, QOI, PNM, …) — see
/// [`crate::io::media_loader::SUPPORTED_IMAGE_EXTENSIONS`].
///
/// When `preserve_color` is false (default behaviour) each shape is converted
/// to a grayscale brush with its alpha preserved — the algorithm later tints it.
/// When `preserve_color` is true the shapes keep their original RGB **and**
/// alpha (for the `use_original_colors` mode): images with a real alpha channel
/// keep their transparency, while fully-opaque photos (JPEG/BMP) stay opaque.
///
/// Returns up to `MAX_SHAPES` shape layers sorted alphabetically by filename.
/// Skips undecodable files with a warning. Returns an error if no valid shapes
/// are found.
pub fn load_and_preprocess(
    folder: &Path,
    shape_resolution: u32,
    preserve_color: bool,
) -> Result<Vec<ShapeLayer>, AppError> {
    load_and_preprocess_limited(folder, shape_resolution, preserve_color, MAX_SHAPES)
}

pub fn load_and_preprocess_limited(
    folder: &Path,
    shape_resolution: u32,
    preserve_color: bool,
    max_shapes: usize,
) -> Result<Vec<ShapeLayer>, AppError> {
    load_with_sources(folder, shape_resolution, preserve_color, max_shapes)
        .map(|(layers, _)| layers)
}

/// Source names are collected only after decoding succeeds, keeping indices
/// identical to the GPU texture array even when damaged files are skipped.
pub fn load_with_sources(
    folder: &Path,
    shape_resolution: u32,
    preserve_color: bool,
    max_shapes: usize,
) -> Result<(Vec<ShapeLayer>, Vec<PathBuf>), AppError> {
    // Collect supported image file paths sorted alphabetically.
    let mut shape_paths: Vec<std::path::PathBuf> = std::fs::read_dir(folder)
        .map_err(|_| AppError::NoShapes {
            path: folder.to_path_buf(),
        })?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(crate::io::media_loader::is_supported_image_extension)
                    .unwrap_or(false)
        })
        .collect();

    shape_paths.sort();

    if shape_paths.is_empty() {
        return Err(AppError::NoShapes {
            path: folder.to_path_buf(),
        });
    }

    if shape_paths.len() > max_shapes {
        warn!(
            "Found {} shape images in '{}', loading only the first {} (alphabetical order)",
            shape_paths.len(),
            folder.display(),
            max_shapes
        );
        shape_paths.truncate(max_shapes);
    }

    let mut layers = Vec::new();
    let mut sources = Vec::new();

    for path in &shape_paths {
        match open_brush(path, preserve_color) {
            Ok(img) => {
                layers.push(brush_layer(&img, shape_resolution, preserve_color));
                sources.push(path.clone());
            }
            Err(e) => {
                warn!("Skipping undecodable image '{}': {}", path.display(), e);
            }
        }
    }

    if layers.is_empty() {
        return Err(AppError::NoShapes {
            path: folder.to_path_buf(),
        });
    }

    Ok((layers, sources))
}

/// The brush image at its own size; a two-tone brush comes encoded with its layers.
pub fn open_brush(path: &Path, preserve_color: bool) -> Result<image::DynamicImage, String> {
    let budget = crate::monitor::available_memory() / 3;
    match variants::layer_capture(path).filter(|_| preserve_color) {
        Some(layer) => open_two_tone(path, &layer, budget),
        None => super::shape_conversion::open_bounded(path, budget).map_err(|e| e.to_string()),
    }
}

/// Resize an RGBA8 image using premultiplied alpha so transparent black margins
/// never bleed into opaque/antialiased edges and create dark outlines.
fn resize_premultiplied(img: &image::DynamicImage, resolution: u32) -> image::RgbaImage {
    let src = img.to_rgba8();
    if src.width() == resolution && src.height() == resolution {
        return src;
    }
    let (w, h) = src.dimensions();
    let mut premul = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::new(w, h);
    for (dst, px) in premul.pixels_mut().zip(src.pixels()) {
        let [r, g, b, a] = px.0;
        let a16 = u16::from(a);
        *dst = image::Rgba([
            u16::from(r) * a16,
            u16::from(g) * a16,
            u16::from(b) * a16,
            a16 * 255,
        ]);
    }
    let resized = image::imageops::resize(&premul, resolution, resolution, FilterType::Triangle);
    let mut out = image::RgbaImage::new(resolution, resolution);
    for (dst, px) in out.pixels_mut().zip(resized.pixels()) {
        let [rp, gp, bp, ap] = px.0;
        let a_out = ((u32::from(ap) + 127) / 255).min(255) as u8;
        if ap == 0 || a_out == 0 {
            *dst = image::Rgba([0, 0, 0, 0]);
        } else {
            let ap32 = u32::from(ap);
            let half = ap32 / 2;
            let unpremul = |c: u16| ((u32::from(c) * 255 + half) / ap32).min(255) as u8;
            *dst = image::Rgba([unpremul(rp), unpremul(gp), unpremul(bp), a_out]);
        }
    }
    out
}

/// The brush as a square layer of `resolution` texels.
pub fn brush_layer(img: &image::DynamicImage, resolution: u32, preserve_color: bool) -> ShapeLayer {
    let rgba = resize_premultiplied(img, resolution);
    let pixels = if preserve_color {
        convert_to_color_alpha(&rgba, resolution)
    } else {
        convert_to_grayscale_alpha(&rgba, resolution)
    };
    ShapeLayer { pixels }
}

/// A two-tone brush from its capture and the one that splits it into layers.
fn open_two_tone(path: &Path, layer: &Path, budget: u64) -> Result<image::DynamicImage, String> {
    let open = |path: &Path| {
        super::shape_conversion::open_bounded(path, budget / 2)
            .map(|img| img.to_rgba8())
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    variants::encode_two_tone(&open(path)?, &open(layer)?)
        .map(image::DynamicImage::ImageRgba8)
        .ok_or_else(|| "its layer capture has another size".into())
}

/// Check if the texture array fits within the VRAM budget.
/// Returns Ok(()) if within budget, or AppError::VramBudget if exceeded.
pub fn check_vram_budget(
    shape_resolution: u32,
    num_layers: u32,
    vram_budget_mb: u32,
) -> Result<(), AppError> {
    let total_bytes = u64::from(shape_resolution)
        .saturating_pow(2)
        .saturating_mul(4)
        .saturating_mul(u64::from(num_layers));
    let budget_bytes = (vram_budget_mb as u64) * 1024 * 1024;
    if total_bytes > budget_bytes {
        let required_mb = total_bytes.div_ceil(1024 * 1024).min(u32::MAX as u64) as u32;
        return Err(AppError::VramBudget {
            required_mb,
            budget_mb: vram_budget_mb,
        });
    }
    Ok(())
}

/// Convert an RGBA8 image to grayscale with preserved alpha.
/// Luminance = round(0.2126 × R + 0.7152 × G + 0.0722 × B)
/// Output pixel: [luminance, luminance, luminance, original_alpha]
fn convert_to_grayscale_alpha(img: &image::RgbaImage, shape_resolution: u32) -> Vec<u8> {
    let pixel_count = (shape_resolution * shape_resolution) as usize;
    let mut output = Vec::with_capacity(pixel_count * 4);

    for pixel in img.pixels() {
        let [r, g, b, a] = pixel.0;
        let luminance = (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64).round() as u8;
        output.push(luminance);
        output.push(luminance);
        output.push(luminance);
        output.push(a);
    }

    output
}

/// Keep an RGBA8 image's ORIGINAL colors and alpha.
///
/// The image's own alpha channel is preserved verbatim: a PNG/WebP with real
/// transparency keeps it, and a fully-opaque photo (JPEG/BMP, or any image
/// whose every pixel is opaque) stays fully opaque. This means photographic
/// shapes in `use_original_colors` mode are placed as solid rectangles rather
/// than being faded by their brightness.
fn convert_to_color_alpha(img: &image::RgbaImage, shape_resolution: u32) -> Vec<u8> {
    let pixel_count = (shape_resolution * shape_resolution) as usize;
    let mut output = Vec::with_capacity(pixel_count * 4);

    for pixel in img.pixels() {
        let [r, g, b, a] = pixel.0;
        output.push(r);
        output.push(g);
        output.push(b);
        output.push(a);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_indices_match_successfully_decoded_layers() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("a.png"), b"damaged").unwrap();
        for (name, red) in [("b.png", 31), ("в.png", 73)] {
            image::RgbaImage::from_pixel(16, 16, image::Rgba([red, 0, 0, 255]))
                .save(folder.path().join(name))
                .unwrap();
        }
        std::fs::create_dir(folder.path().join("directory.png")).unwrap();
        let (layers, sources) = load_with_sources(folder.path(), 16, true, 4).unwrap();
        assert_eq!(layers.len(), 2);
        assert_eq!(sources[0].file_name().unwrap(), "b.png");
        assert_eq!(sources[1].file_name().unwrap(), "в.png");
        assert_eq!(layers[0].pixels[0], 31);
        assert_eq!(layers[1].pixels[0], 73);
    }

    #[test]
    fn two_tone_brushes_load_split_into_layers_and_need_their_layer_capture() {
        let set = tempfile::tempdir().unwrap();
        let raw = set.path().join("raw_shapes");
        let layers = set.path().join(variants::LAYER_FOLDER);
        std::fs::create_dir_all(&raw).unwrap();
        std::fs::create_dir_all(&layers).unwrap();
        let white = image::RgbaImage::from_pixel(4, 4, image::Rgba([250, 200, 250, 255]));
        let mut black = white.clone();
        black.put_pixel(0, 0, image::Rgba([250, 10, 250, 255]));
        for name in ["fish__pattern_kob.png", "fish__pattern_sunstreak.png"] {
            white.save(raw.join(name)).unwrap();
        }
        black.save(layers.join("fish__pattern_kob.png")).unwrap();

        let (shapes, sources) = load_with_sources(&raw, 4, true, 8).unwrap();
        assert_eq!(sources, [raw.join("fish__pattern_kob.png")]);
        assert_eq!(shapes[0].pixels[..8], [0, 200, 0, 255, 200, 0, 0, 255]);
        // Tinted brushes use the capture as it is.
        let (_, sources) = load_with_sources(&raw, 4, false, 8).unwrap();
        assert_eq!(sources.len(), 2);
    }

    #[test]
    fn test_check_vram_budget_within_budget() {
        // 128² × 4 × 256 = 16 MB, budget = 2048 MB → OK
        assert!(check_vram_budget(128, 256, 2048).is_ok());
    }

    #[test]
    fn test_check_vram_budget_exactly_at_limit() {
        // 512² × 4 × 1 = 1 MB, budget = 1 MB → OK (equal is within budget)
        assert!(check_vram_budget(512, 1, 1).is_ok());
    }

    #[test]
    fn test_check_vram_budget_exceeds_budget() {
        // 1024² × 4 × 256 = 1024 MB, budget = 128 MB → Error
        let result = check_vram_budget(1024, 256, 128);
        assert!(result.is_err());
        match result.unwrap_err() {
            AppError::VramBudget {
                required_mb,
                budget_mb,
            } => {
                assert_eq!(required_mb, 1024);
                assert_eq!(budget_mb, 128);
            }
            _ => panic!("Expected VramBudget error"),
        }
    }

    #[test]
    fn test_check_vram_budget_minimal_values() {
        // 16² × 4 × 1 = 1024 bytes, budget = 128 MB → OK
        assert!(check_vram_budget(16, 1, 128).is_ok());
    }

    #[test]
    fn test_check_vram_budget_just_over_limit() {
        // 512² × 4 × 2 = 2 MB, budget = 1 MB → Error
        let result = check_vram_budget(512, 2, 1);
        assert!(result.is_err());
        match result.unwrap_err() {
            AppError::VramBudget {
                required_mb,
                budget_mb,
            } => {
                assert_eq!(required_mb, 2);
                assert_eq!(budget_mb, 1);
            }
            _ => panic!("Expected VramBudget error"),
        }
    }

    #[test]
    fn test_check_vram_budget_large_resolution_overflow_safe() {
        // 1024² × 4 × 256 = 1,073,741,824 bytes = 1024 MB
        // budget = 4096 MB → OK (tests that u64 arithmetic doesn't overflow)
        assert!(check_vram_budget(1024, 256, 4096).is_ok());
    }

    #[test]
    fn test_check_vram_budget_required_mb_rounds_up() {
        // 513² × 4 × 1 = 1,052,676 bytes = 1.004 MB → required_mb should be 2 (rounded up)
        // budget = 1 MB → Error
        let result = check_vram_budget(513, 1, 1);
        assert!(result.is_err());
        match result.unwrap_err() {
            AppError::VramBudget {
                required_mb,
                budget_mb,
            } => {
                // 513² × 4 = 1,052,676 bytes, ceil(1,052,676 / 1,048,576) = 2
                assert_eq!(required_mb, 2);
                assert_eq!(budget_mb, 1);
            }
            _ => panic!("Expected VramBudget error"),
        }
    }

    #[test]
    fn resizing_brush_preserves_white_edges_without_dark_halo() {
        // White circle on transparent-black margin, downscaled 128 -> 64.
        let mut src = image::RgbaImage::from_pixel(128, 128, image::Rgba([0, 0, 0, 0]));
        for y in 0..128 {
            for x in 0..128 {
                let dx = x as f32 - 63.5;
                let dy = y as f32 - 63.5;
                if dx * dx + dy * dy <= 48.0 * 48.0 {
                    src.put_pixel(x, y, image::Rgba([255, 255, 255, 255]));
                }
            }
        }
        let layer = brush_layer(&image::DynamicImage::ImageRgba8(src), 64, false);
        let mut partial_alpha = 0usize;
        for px in layer.pixels.chunks_exact(4) {
            if px[3] > 0 {
                assert_eq!(px[0], 255, "dark halo detected on antialiased edge: {px:?}");
                if px[3] < 255 {
                    partial_alpha += 1;
                }
            }
        }
        assert!(partial_alpha > 0, "expected antialiased edge texels");
    }
}
