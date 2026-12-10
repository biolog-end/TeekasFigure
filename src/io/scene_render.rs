//! Renders a scene folder into an MP4 at any height, from the brushes' originals.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use super::scene::{Manifest, SceneReader};
use crate::error::AppError;
use crate::gpu::GpuContext;
use crate::settings::Settings;
use crate::types::ShapeLayer;

#[derive(Default)]
pub struct RenderControl {
    pub cancelled: AtomicBool,
    pub done: AtomicU64,
    pub total: AtomicU64,
}

/// Largest brush texture side the render uploads.
const MAX_BRUSH_RESOLUTION: u32 = 2048;

fn failure(error: impl std::fmt::Display) -> AppError {
    AppError::SaveFailed {
        reason: format!("Scene render: {error}"),
    }
}

/// Where brush `index` is loaded from: the folder it was loaded from in the
/// run, the scene's brush set in this app, then the scene's own copy.
pub fn brush_source(base_dir: &Path, folder: &Path, manifest: &Manifest, index: usize) -> PathBuf {
    let brush = &manifest.brushes[index];
    let set_folder = super::library::shape_dir(
        base_dir,
        manifest.settings.shape_set.as_deref(),
        manifest.settings.use_original_colors,
    );
    let candidates = manifest.brush_folder.iter().chain([&set_folder]);
    let found = candidates.map(|dir| dir.join(&brush.source_name)).find(|p| p.is_file());
    found.unwrap_or_else(|| folder.join(&brush.texture))
}

/// `pixels` (a square RGBA brush) and its halvings down to 1×1. Colors are
/// averaged by coverage and spread into transparent texels, so filtering
/// never darkens a brush's edge.
pub fn mip_chain(pixels: Vec<u8>, resolution: u32) -> Vec<Vec<u8>> {
    let mut levels = vec![bleed(pixels, resolution)];
    let mut size = resolution;
    while size > 1 {
        let half = (size / 2).max(1);
        let src = levels.last().unwrap();
        let mut out = vec![0u8; (half * half * 4) as usize];
        for y in 0..half {
            for x in 0..half {
                let (mut rgb, mut a) = ([0u32; 3], 0u32);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let i = (((y * 2 + dy).min(size - 1) * size + (x * 2 + dx).min(size - 1)) * 4) as usize;
                    let alpha = src[i + 3] as u32;
                    for c in 0..3 {
                        rgb[c] += src[i + c] as u32 * alpha;
                    }
                    a += alpha;
                }
                let o = ((y * half + x) * 4) as usize;
                if a > 0 {
                    for c in 0..3 {
                        out[o + c] = ((rgb[c] + a / 2) / a) as u8;
                    }
                }
                out[o + 3] = ((a + 2) / 4) as u8;
            }
        }
        levels.push(bleed(out, half));
        size = half;
    }
    levels
}

/// Fully transparent texels take the mean color of their visible neighbours.
fn bleed(mut pixels: Vec<u8>, size: u32) -> Vec<u8> {
    let size = size as i64;
    for _ in 0..2 {
        let src = pixels.clone();
        for y in 0..size {
            for x in 0..size {
                let i = ((y * size + x) * 4) as usize;
                if src[i + 3] != 0 {
                    continue;
                }
                let (mut sum, mut n) = ([0u32; 3], 0u32);
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= size || ny >= size {
                        continue;
                    }
                    let j = ((ny * size + nx) * 4) as usize;
                    if src[j + 3] != 0 || src[j..j + 3] != [0, 0, 0] {
                        for c in 0..3 {
                            sum[c] += src[j + c] as u32;
                        }
                        n += 1;
                    }
                }
                if n > 0 {
                    for c in 0..3 {
                        pixels[i + c] = (sum[c] / n) as u8;
                    }
                }
            }
        }
    }
    pixels
}

/// Output width and height for `height`, keeping the canvas aspect, both even.
pub fn output_size(canvas: [u32; 2], height: u32) -> (u32, u32) {
    let even = |v: f64| ((v / 2.0).round() as u32).max(1) * 2;
    let h = even(height as f64);
    (even(canvas[0] as f64 * h as f64 / canvas[1] as f64), h)
}

pub fn render_scene(
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    base_dir: &Path,
    folder: &Path,
    out_height: u32,
    control: &RenderControl,
) -> Result<PathBuf, AppError> {
    let (manifest, mut reader) = SceneReader::open(folder)?;
    if manifest.frame_count == 0 {
        return Err(failure("the scene has no frames"));
    }
    control.total.store(manifest.frame_count, Ordering::Relaxed);
    let (width, height) = output_size(manifest.canvas_px, out_height);
    let limits = device.limits();
    if width > limits.max_texture_dimension_2d || height > limits.max_texture_dimension_2d {
        return Err(failure(format!("{width}×{height} exceeds this GPU's texture limit")));
    }
    let color = manifest.settings.use_original_colors;
    let images: Vec<image::DynamicImage> = (0..manifest.brushes.len())
        .into_par_iter()
        .map(|i| {
            let path = brush_source(base_dir, folder, &manifest, i);
            super::shape_preprocessor::open_brush(&path, color)
                .map_err(|e| failure(format!("{}: {e}", path.display())))
        })
        .collect::<Result<_, _>>()?;
    let from_scene = (0..manifest.brushes.len())
        .filter(|&i| brush_source(base_dir, folder, &manifest, i).starts_with(folder))
        .count();
    if from_scene > 0 {
        log::warn!("{from_scene} of {} brushes not found in their folder; using the scene's small copies", manifest.brushes.len());
    }
    let native = images.iter().map(|im| im.width().max(im.height())).max().unwrap_or(1);
    let per_brush_budget = u64::from(manifest.settings.vram_budget_mb) * 1024 * 1024 * 3
        / (4 * 4 * images.len() as u64);
    let mut resolution = native
        .next_power_of_two()
        .min(MAX_BRUSH_RESOLUTION)
        .min(limits.max_texture_dimension_2d);
    while resolution > 16 && u64::from(resolution).pow(2) > per_brush_budget {
        resolution /= 2;
    }
    let mut levels: Vec<Vec<Vec<u8>>> = Vec::new();
    for (i, chain) in images
        .par_iter()
        .map(|im| mip_chain(super::shape_preprocessor::brush_layer(im, resolution, color).pixels, resolution))
        .collect::<Vec<_>>()
        .into_iter()
        .enumerate()
    {
        for (level, pixels) in chain.into_iter().enumerate() {
            if levels.len() <= level {
                levels.push(Vec::with_capacity(images.len()));
            }
            debug_assert_eq!(levels[level].len(), i);
            levels[level].push(pixels);
        }
    }
    drop(images);
    log::info!("Rendering {} at {width}×{height}, brushes {resolution}px", folder.display());

    let settings = Settings {
        shape_resolution: 1,
        batch_size: 1,
        oklab_scoring: false,
        max_texture_size: width.max(height),
        ..manifest.settings.clone()
    };
    let dummy = vec![ShapeLayer { pixels: vec![0; 4] }; manifest.brushes.len()];
    let mut gpu = GpuContext::new_from_device(
        device,
        queue,
        wgpu::TextureFormat::Rgba8Unorm,
        &vec![0; width as usize * height as usize * 4],
        (width, height),
        &dummy,
        &settings,
    )?;
    gpu.set_mipmapped_brushes(&levels, resolution);
    drop(levels);

    let name = folder.file_name().unwrap_or_default().to_string_lossy();
    let output_dir = base_dir.join("output");
    std::fs::create_dir_all(&output_dir).map_err(failure)?;
    let output = output_dir.join(format!("{name}_{height}p.mp4"));
    let mut command = Command::new("ffmpeg");
    command.args([
        "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
        "-s", &format!("{width}x{height}"), "-r", &format!("{}", manifest.fps), "-i", "-",
    ]);
    let audio = manifest
        .source_path
        .as_ref()
        .filter(|p| manifest.settings.preserve_audio && manifest.is_video && p.is_file());
    if let Some(source) = audio {
        if manifest.start_seconds > 0.0 {
            command.args(["-ss", &format!("{:.6}", manifest.start_seconds)]);
        }
        command.arg("-i").arg(source);
        command.args(["-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"]);
    }
    command
        .args(["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p"])
        .arg(&output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut ffmpeg = command
        .spawn()
        .map_err(|e| AppError::Ffmpeg(format!("Failed to start FFmpeg (is it installed?): {e}")))?;
    let mut stdin = ffmpeg.stdin.take().unwrap();

    let (kx, ky) = (
        width as f32 / manifest.canvas_px[0] as f32,
        height as f32 / manifest.canvas_px[1] as f32,
    );
    reader.resolution = resolution;
    let mut written = Ok(());
    while let Some(frame) = reader.next_frame() {
        if control.cancelled.load(Ordering::Relaxed) {
            written = Err(failure("cancelled"));
            break;
        }
        let shapes = match frame {
            Ok(shapes) => shapes,
            Err(e) => {
                written = Err(e);
                break;
            }
        };
        gpu.clear_canvas();
        for (_, mut p) in shapes {
            p.x *= kx;
            p.y *= ky;
            p.scale *= ky;
            p.scale_y *= ky;
            gpu.composite_shape(&p);
        }
        let canvas = super::output::read_canvas_image(&gpu)?;
        if let Err(e) = stdin.write_all(canvas.as_raw()) {
            written = Err(AppError::Ffmpeg(format!("FFmpeg stopped reading frames: {e}")));
            break;
        }
        control.done.fetch_add(1, Ordering::Relaxed);
    }
    drop(stdin);
    let result = ffmpeg.wait_with_output().map_err(failure)?;
    if let Err(e) = written {
        let _ = std::fs::remove_file(&output);
        return Err(e);
    }
    if !result.status.success() {
        let _ = std::fs::remove_file(&output);
        return Err(AppError::Ffmpeg(String::from_utf8_lossy(&result.stderr).trim().to_string()));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_size_keeps_aspect_and_is_even() {
        assert_eq!(output_size([480, 360], 1080), (1440, 1080));
        assert_eq!(output_size([462, 260], 2160), (3838, 2160));
        assert_eq!(output_size([100, 80], 721), (902, 722));
    }

    #[test]
    fn mip_chain_keeps_colors_and_bleeds_into_transparency() {
        // Left half opaque red, right half transparent black.
        let pixels: Vec<u8> = (0..8 * 8)
            .flat_map(|i| if i % 8 < 4 { [200, 10, 10, 255] } else { [0, 0, 0, 0] })
            .collect();
        let chain = mip_chain(pixels, 8);
        assert_eq!(chain.iter().map(Vec::len).collect::<Vec<_>>(), [256, 64, 16, 4]);
        // The transparent texel next to the edge now carries red.
        assert_eq!(&chain[0][4 * 4..4 * 4 + 4], &[200, 10, 10, 0]);
        // The 1×1 level: red at half coverage, never darkened.
        assert_eq!(&chain[3][..3], &[200, 10, 10]);
        assert!((chain[3][3] as i32 - 128).abs() <= 1);
    }

    #[test]
    fn brush_lookup_prefers_the_run_folder_then_the_scene_copy() {
        let tmp = tempfile::tempdir().unwrap();
        let run = tmp.path().join("run_brushes");
        let scene = tmp.path().join("scene");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::create_dir_all(scene.join("brushes")).unwrap();
        std::fs::write(run.join("cow.png"), b"x").unwrap();
        let mut manifest: Manifest = serde_json::from_value(serde_json::json!({
            "schema_version": 2, "source_name": "a.mp4", "canvas_px": [64, 48],
            "brush_resolution": 16, "fps": 24.0, "is_video": true, "complete": true,
            "frame_count": 1, "coordinates": "", "layer_order": "",
            "brushes": [
                {"index": 0, "source_name": "cow.png", "texture": "brushes/0000.png"},
                {"index": 1, "source_name": "pig.png", "texture": "brushes/0001.png"}],
            "settings": Settings::default(),
        }))
        .unwrap();
        manifest.brush_folder = Some(run.clone());
        assert_eq!(brush_source(tmp.path(), &scene, &manifest, 0), run.join("cow.png"));
        assert_eq!(brush_source(tmp.path(), &scene, &manifest, 1), scene.join("brushes/0001.png"));
        // The app's own set folder comes second.
        std::fs::create_dir_all(tmp.path().join("raw_shapes")).unwrap();
        std::fs::write(tmp.path().join("raw_shapes/pig.png"), b"x").unwrap();
        manifest.settings.use_original_colors = true;
        manifest.settings.shape_set = None;
        assert_eq!(brush_source(tmp.path(), &scene, &manifest, 1), tmp.path().join("raw_shapes/pig.png"));
    }

    #[test]
    #[ignore = "requires a GPU and FFmpeg"]
    fn renders_an_incomplete_scene_at_two_sizes() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path();
        let settings = Settings { shape_resolution: 16, use_original_colors: true, export_scene: true, ..Settings::default() };
        let solid = |c: [u8; 3]| ShapeLayer { pixels: [c[0], c[1], c[2], 255].repeat(256) };
        let brush_dir = base.join("brushes_src");
        std::fs::create_dir_all(&brush_dir).unwrap();
        for (name, c) in [("red.png", [220u8, 30, 30]), ("blue.png", [30, 40, 220])] {
            image::RgbaImage::from_pixel(64, 64, image::Rgba([c[0], c[1], c[2], 255])).save(brush_dir.join(name)).unwrap();
        }
        let mut writer = crate::io::scene::SceneWriter::new(
            &base.join("output"), Path::new("clip.mp4"), (64, 48), 10.0, true, &settings,
            &[solid([220, 30, 30]), solid([30, 40, 220])],
            &[brush_dir.join("red.png"), brush_dir.join("blue.png")],
            &crate::io::scene::SceneMeta { brush_folder: brush_dir.clone(), ..Default::default() },
        )
        .unwrap();
        let p = crate::types::CandidateParams {
            shape_index: 0, x: 20.0, y: 20.0, rotation: 0.3, scale: 1.5, scale_y: 1.5, r: 0.0, g: 0.0, b: 0.0,
            alpha: 1.0, use_original_color: 1.0, hue_shift: 0.0, saturation_scale: 1.0, brightness_scale: 1.0,
            cover_layer: 0.0, pattern_color: 0,
        };
        for i in 0..3 {
            writer.write_frame([(1, p), (2, crate::types::CandidateParams { shape_index: 1, x: 40.0 + i as f32, ..p })]).unwrap();
        }
        let folder = writer.folder().to_path_buf();
        drop(writer);
        // Bytes past the manifest's frame count are ignored.
        let mut f = std::fs::OpenOptions::new().append(true).open(folder.join("frames.bin")).unwrap();
        f.write_all(&[9, 0, 0, 0, 1, 2, 3]).unwrap();
        drop(f);

        let gpu = GpuContext::new(&[0; 4 * 4 * 4], (4, 4), &[solid([0, 0, 0])], &settings).unwrap();
        let control = RenderControl::default();
        let small = render_scene(gpu.device.clone(), gpu.queue.clone(), base, &folder, 48, &control).unwrap();
        assert_eq!(control.done.load(Ordering::Relaxed), 3);
        let big = render_scene(gpu.device.clone(), gpu.queue.clone(), base, &folder, 96, &RenderControl::default()).unwrap();
        let first_frame = |path: &Path, w: u32, h: u32| {
            let out = Command::new("ffmpeg")
                .args(["-v", "error", "-i"]).arg(path)
                .args(["-frames:v", "1", "-vf", "scale=64:48:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                .output()
                .unwrap();
            assert_eq!(out.stdout.len(), 64 * 48 * 3, "{w}x{h}");
            out.stdout
        };
        let (a, b) = (first_frame(&small, 64, 48), first_frame(&big, 128, 96));
        let mean = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>() / a.len() as f64;
        assert!(mean < 6.0, "mean difference {mean}");
        assert!(a.chunks(3).any(|px| px[0] > 150 && px[2] < 90), "red brush missing");
        let frames = Command::new("ffprobe")
            .args(["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0"])
            .arg(&big)
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&frames.stdout).trim(), "3");
    }

    /// RENDER_BASE = app folder, RENDER_SCENE = scene folder, RENDER_HEIGHT = output height.
    #[test]
    #[ignore = "renders a real scene; needs RENDER_BASE, RENDER_SCENE, RENDER_HEIGHT"]
    fn render_real_scene() {
        let _ = env_logger::builder().filter_level(log::LevelFilter::Info).try_init();
        let env = |k: &str| std::env::var(k).unwrap();
        let settings = Settings::default();
        let gpu = GpuContext::new(&[0; 64], (4, 4), &[ShapeLayer { pixels: vec![0; 128 * 128 * 4] }], &settings).unwrap();
        let started = std::time::Instant::now();
        let out = render_scene(
            gpu.device.clone(), gpu.queue.clone(), Path::new(&env("RENDER_BASE")), Path::new(&env("RENDER_SCENE")),
            env("RENDER_HEIGHT").parse().unwrap(), &RenderControl::default(),
        )
        .unwrap();
        log::info!("{} in {:.0} s", out.display(), started.elapsed().as_secs_f64());
    }
}
