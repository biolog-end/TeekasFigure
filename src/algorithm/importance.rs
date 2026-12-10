//! Importance maps: per-pixel error weights that send shapes where a viewer
//! looks. U²-Net marks the main object, UNISAL the fixation points on it.

use std::path::Path;
use std::sync::OnceLock;

use image::{imageops, ImageBuffer, Luma as Gray, RgbImage};
use ort::{ep, session::Session, value::Tensor};

use super::scene_cut::{lost_share, Luma};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const OBJECT_SIDE: u32 = 320;
/// Weight of what both models ignore, before the map is scaled to mean 1.
const FLOOR: f32 = 0.1;
const OBJECT_SHARE: f32 = 0.4;
const FIXATION_SHARE: f32 = 1.0;
/// Share of a keyframe's own map; the rest is the previous map, so shapes
/// do not chase a flickering one.
const KEYFRAME_SHARE: f32 = 0.6;

const STILL_MODEL: &str = "unisal_still.onnx";
const VIDEO_MODEL: &str = "unisal_step.onnx";
const OBJECT_MODEL: &str = "u2net.onnx";

pub struct ImportanceModel {
    fixations: Session,
    object: Session,
    video: bool,
    /// UNISAL's input height and width for the frame size.
    input: (usize, usize),
    /// UNISAL's recurrent state and the last map, between keyframes.
    hidden: Option<Vec<f32>>,
    previous: Option<(Luma, Vec<f32>)>,
}

impl ImportanceModel {
    /// Loads the models from `dir` for frames of `size`, on the GPU through
    /// DirectML when it is available and on the CPU otherwise.
    pub fn load(dir: &Path, size: (u32, u32), video: bool) -> Result<Self, String> {
        let input = unisal_size(size.1, size.0);
        // DirectML plans the graph once when every size is known.
        let sizes = [("h", input.0), ("w", input.1), ("hh", input.0 / 32), ("hw", input.1 / 32)];
        let fixations = session(dir, if video { VIDEO_MODEL } else { STILL_MODEL }, &sizes)?;
        let object = session(dir, OBJECT_MODEL, &[])?;
        Ok(Self { fixations, object, video, input, hidden: None, previous: None })
    }

    /// Weights with mean 1 for every pixel of an RGBA frame. Video frames
    /// carry UNISAL's memory and the previous map until a scene cut.
    pub fn weights(&mut self, rgba: &[u8], size: (u32, u32)) -> Result<Vec<f32>, String> {
        let rgb = RgbImage::from_fn(size.0, size.1, |x, y| {
            let i = 4 * (y * size.0 + x) as usize;
            image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]])
        });
        let luma = self.video.then(|| Luma::from_rgba(rgba, size));
        let cut = match (&luma, &self.previous) {
            (Some(luma), Some((previous, _))) => {
                lost_share(previous, luma) > super::video_pipeline::SCENE_CUT_LOST_SHARE
            }
            _ => false,
        };
        if cut {
            self.hidden = None;
            self.previous = None;
        }
        let fixations = self.fixations(&rgb)?;
        let object = self.object(&rgb)?;
        let mut weights = compose(&fixations, &object);
        if let Some((_, previous)) = &self.previous {
            for (w, p) in weights.iter_mut().zip(previous) {
                *w = KEYFRAME_SHARE * *w + (1.0 - KEYFRAME_SHARE) * p;
            }
            scale_to_mean_one(&mut weights);
        }
        if let Some(luma) = luma {
            self.previous = Some((luma, weights.clone()));
        }
        Ok(weights)
    }

    /// UNISAL fixation density at the frame's size, peak 1.
    fn fixations(&mut self, rgb: &RgbImage) -> Result<Vec<f32>, String> {
        let (h, w) = self.input;
        let frame = Tensor::from_array(([1, 1, 3, h, w], planar(rgb, w as u32, h as u32, 255.0)))
            .map_err(text)?;
        let log_map: Vec<f32> = if self.video {
            let shape = [1, 256, h / 32, w / 32];
            let state = self.hidden.take().unwrap_or_else(|| vec![0.0; shape.iter().product()]);
            let hidden = Tensor::from_array((shape, state)).map_err(text)?;
            let outputs = self.fixations.run(ort::inputs![frame, hidden]).map_err(text)?;
            let (_, next) = outputs[1].try_extract_tensor::<f32>().map_err(text)?;
            self.hidden = Some(next.to_vec());
            outputs[0].try_extract_tensor::<f32>().map_err(text)?.1.to_vec()
        } else {
            let outputs = self.fixations.run(ort::inputs![frame]).map_err(text)?;
            outputs[0].try_extract_tensor::<f32>().map_err(text)?.1.to_vec()
        };
        let peak = log_map.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let density = log_map.iter().map(|v| (v - peak).exp()).collect();
        Ok(upscale(density, (w as u32, h as u32), rgb.dimensions()))
    }

    /// U²-Net object mask at the frame's size, from 0 to 1.
    fn object(&mut self, rgb: &RgbImage) -> Result<Vec<f32>, String> {
        let small = imageops::resize(rgb, OBJECT_SIDE, OBJECT_SIDE, imageops::FilterType::Triangle);
        let max = small.as_raw().iter().copied().max().unwrap_or(0).max(1);
        let side = OBJECT_SIDE as usize;
        let input = Tensor::from_array(([1, 3, side, side], planar(&small, OBJECT_SIDE, OBJECT_SIDE, f32::from(max))))
            .map_err(text)?;
        let outputs = self.object.run(ort::inputs![input]).map_err(text)?;
        let mut mask = outputs[0].try_extract_tensor::<f32>().map_err(text)?.1.to_vec();
        stretch(&mut mask);
        Ok(upscale(mask, (OBJECT_SIDE, OBJECT_SIDE), rgb.dimensions()))
    }
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// ONNX Runtime and DirectML ship next to the models.
fn session(dir: &Path, model: &str, sizes: &[(&str, usize)]) -> Result<Session, String> {
    ort_session(dir, &dir.join(model), sizes)
}

/// Load any ONNX model using the shared DirectML/ONNX Runtime environment from `runtime_dir`.
#[cfg(windows)]
const ORT_LIBRARY: &str = "onnxruntime.dll";
// Linux runs only the training-data tools, on rented NVIDIA machines.
#[cfg(not(windows))]
const ORT_LIBRARY: &str = "libonnxruntime.so";

#[cfg(windows)]
fn execution_provider() -> ep::ExecutionProviderDispatch {
    ep::DirectML::default().build()
}

#[cfg(not(windows))]
fn execution_provider() -> ep::ExecutionProviderDispatch {
    ep::CUDA::default().build()
}

pub(crate) fn ort_session(
    runtime_dir: &Path,
    model_path: &Path,
    sizes: &[(&str, usize)],
) -> Result<Session, String> {
    static ENVIRONMENT: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    let environment = ENVIRONMENT
        .get_or_init(|| {
            let abs_dir = if runtime_dir.is_absolute() {
                runtime_dir.to_path_buf()
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(runtime_dir))
                    .unwrap_or_else(|_| runtime_dir.to_path_buf())
            };
            // Without it ONNX Runtime may pick up an older DirectML from System32.
            #[cfg(windows)]
            let _ = ort::util::preload_dylib(abs_dir.join("DirectML.dll"));
            ort::init_from(abs_dir.join(ORT_LIBRARY))
                .map_err(text)?
                .with_name("teekas_ort")
                .build()
                .map_err(text)
        })
        .as_ref()?;
    let mut builder = Session::builder(environment)
        .map_err(text)?
        .with_execution_providers([execution_provider()])
        .map_err(text)?
        .with_memory_pattern(false)
        .map_err(text)?;
    // On high-core Linux servers, ORT defaults intra_op threads to host physical cores per session;
    // running multiple teacher workers with cached sessions then hits container pids.max.
    #[cfg(not(windows))]
    {
        builder = builder
            .with_intra_threads(2)
            .map_err(text)?
            .with_inter_threads(1)
            .map_err(text)?;
    }
    for &(name, size) in sizes {
        builder = builder.with_dimension_override(name, size as i64).map_err(text)?;
    }
    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("{}: {e}", model_path.display()))
}

/// UNISAL's input: about 110 cells of 32 px with the frame's aspect ratio.
fn unisal_size(height: u32, width: u32) -> (usize, usize) {
    let ratio = height as f32 / width as f32;
    let fit = |n: (usize, usize)| {
        let r = n.0 as f32 / n.1 as f32;
        ratio.min(r) / ratio.max(r)
    };
    let (rows, cols) = (7..14)
        .flat_map(|rows| (7..14).map(move |cols| (rows, cols)))
        .filter(|(rows, cols)| (100..=120).contains(&(rows * cols)))
        .fold((0, 0), |best, n| if best == (0, 0) || fit(n) > fit(best) { n } else { best });
    (rows * 32, cols * 32)
}

/// Channel-planar ImageNet input of `rgb` resized to `width` × `height`.
fn planar(rgb: &RgbImage, width: u32, height: u32, scale: f32) -> Vec<f32> {
    let resized;
    let image = if rgb.dimensions() == (width, height) {
        rgb
    } else {
        resized = imageops::resize(rgb, width, height, imageops::FilterType::Triangle);
        &resized
    };
    let plane = (width * height) as usize;
    let mut out = vec![0.0; 3 * plane];
    for (i, pixel) in image.pixels().enumerate() {
        for c in 0..3 {
            out[c * plane + i] = (f32::from(pixel[c]) / scale - MEAN[c]) / STD[c];
        }
    }
    out
}

fn upscale(map: Vec<f32>, from: (u32, u32), to: (u32, u32)) -> Vec<f32> {
    let image = ImageBuffer::<Gray<f32>, Vec<f32>>::from_raw(from.0, from.1, map).expect("map size");
    imageops::resize(&image, to.0, to.1, imageops::FilterType::Triangle).into_raw()
}

fn stretch(map: &mut [f32]) {
    let (low, high) = map.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
    let range = (high - low).max(1e-6);
    map.iter_mut().for_each(|v| *v = (*v - low) / range);
}

fn scale_to_mean_one(weights: &mut [f32]) {
    let mean = weights.iter().map(|&w| f64::from(w)).sum::<f64>() / weights.len() as f64;
    weights.iter_mut().for_each(|w| *w = (f64::from(*w) / mean) as f32);
}

/// The object raises the whole subject, fixations its focal points on top.
fn compose(fixations: &[f32], object: &[f32]) -> Vec<f32> {
    let peak = fixations.iter().copied().fold(0.0, f32::max).max(1e-6);
    let mut weights: Vec<f32> = fixations
        .iter()
        .zip(object)
        .map(|(f, o)| FLOOR + OBJECT_SHARE * o + FIXATION_SHARE * f / peak)
        .collect();
    scale_to_mean_one(&mut weights);
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unisal_input_keeps_the_aspect_ratio() {
        assert_eq!(unisal_size(260, 462), (256, 416));
        assert_eq!(unisal_size(462, 462), (320, 320));
        assert_eq!(unisal_size(1080, 1920), (256, 416));
        assert_eq!(unisal_size(1920, 1080), (416, 256));
    }

    #[test]
    fn focal_points_outweigh_the_object_and_the_object_the_background() {
        let fixations = [0.0, 0.0, 0.0, 2.0];
        let object = [0.0, 1.0, 1.0, 1.0];
        let weights = compose(&fixations, &object);
        let mean = weights.iter().sum::<f32>() / 4.0;
        assert!((mean - 1.0).abs() < 1e-5);
        assert!(weights[3] > weights[1] && weights[1] > weights[0]);
        assert!((weights[1] / weights[0] - (FLOOR + OBJECT_SHARE) / FLOOR).abs() < 1e-4);
    }

    /// A bright disc on a dark background.
    fn disc(size: (u32, u32), centre: (u32, u32), colors: [[u8; 4]; 2]) -> Vec<u8> {
        let mut rgba = vec![0u8; (size.0 * size.1 * 4) as usize];
        for y in 0..size.1 {
            for x in 0..size.0 {
                let i = 4 * (y * size.0 + x) as usize;
                let inside = (x as f32 - centre.0 as f32).hypot(y as f32 - centre.1 as f32) < size.1 as f32 / 5.0;
                rgba[i..i + 4].copy_from_slice(&colors[usize::from(!inside)]);
            }
        }
        rgba
    }

    fn models_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(std::env::var("TEEKAS_MODELS").expect("TEEKAS_MODELS"))
    }

    /// Run with TEEKAS_MODELS=<dir with the models and runtime>.
    #[test]
    #[ignore = "needs the ONNX models"]
    fn models_find_the_subject() {
        for size in [(320u32, 240u32), (960, 540)] {
            let centre = (size.0 / 2, size.1 / 2);
            let rgba = disc(size, centre, [[230, 60, 40, 255], [20, 30, 40, 255]]);
            for video in [false, true] {
                let mut model = ImportanceModel::load(&models_dir(), size, video).unwrap();
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    let weights = model.weights(&rgba, size).unwrap();
                    let at = |x: u32, y: u32| weights[(y * size.0 + x) as usize];
                    eprintln!("{size:?} video {video}: {:?}, centre {:.2}, corner {:.2}", started.elapsed(), at(centre.0, centre.1), at(5, 5));
                    assert!(at(centre.0, centre.1) > 2.0 * at(5, 5));
                }
            }
        }
    }

    #[test]
    #[ignore = "needs the ONNX models"]
    fn a_scene_cut_forgets_the_previous_shot() {
        let size = (320u32, 240u32);
        let first = disc(size, (160, 120), [[230, 60, 40, 255], [20, 30, 40, 255]]);
        let second = disc(size, (60, 60), [[20, 30, 40, 255], [240, 240, 200, 255]]);
        let mut model = ImportanceModel::load(&models_dir(), size, true).unwrap();
        for _ in 0..3 {
            model.weights(&first, size).unwrap();
        }
        let after_cut = model.weights(&second, size).unwrap();
        let fresh = ImportanceModel::load(&models_dir(), size, true).unwrap().weights(&second, size).unwrap();
        let gap = after_cut.iter().zip(&fresh).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(gap < 1e-3, "{gap}");
        // Within a shot the previous map carries over.
        let held = model.weights(&second, size).unwrap();
        let next = ImportanceModel::load(&models_dir(), size, true).unwrap().weights(&second, size).unwrap();
        assert!(held.iter().zip(&next).any(|(a, b)| (a - b).abs() > 1e-2));
    }

    #[test]
    #[ignore = "benchmarks MobPainter ONNX models via production ort + DirectML.dll"]
    fn benchmark_mobpainter_directml() {
        let cwd = std::env::current_dir().unwrap();
        let resolve = |var: &str, default_rel: &str| {
            let p = std::path::PathBuf::from(
                std::env::var(var).unwrap_or_else(|_| default_rel.to_string()),
            );
            if p.is_absolute() { p } else { cwd.join(p) }
        };
        let runtime_dir = resolve("TEEKAS_MODELS", "release\\models");
        let onnx_dir = resolve("MOBPAINTER_ONNX_DIR", "ml\\artifacts\\onnx");
        let load_model = |model_path: &Path, sizes: &[(&str, usize)]| -> Session {
            static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
            let env = ENV.get_or_init(|| {
                let _ = ort::util::preload_dylib(runtime_dir.join("DirectML.dll"));
                ort::init_from(runtime_dir.join("onnxruntime.dll"))
                    .expect("init onnxruntime.dll")
                    .with_name("mobpainter_bench")
                    .build()
                    .expect("build ort env")
            });
            let mut b = Session::builder(env)
                .unwrap()
                .with_execution_providers([ep::DirectML::default().build()])
                .unwrap()
                .with_memory_pattern(false)
                .unwrap();
            for &(name, val) in sizes {
                b = b.with_dimension_override(name, val as i64).unwrap();
            }
            b.commit_from_file(model_path).expect("load onnx")
        };

        let percentile = |sorted: &[f64], p: f64| -> f64 {
            let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
            sorted[idx.min(sorted.len() - 1)]
        };

        // 1. BrushEncoder (275 brushes x 4 x 64 x 64) - one-time per brush set
        let n_brushes = 275usize;
        let mut brush_sess = load_model(
            &onnx_dir.join("brush_encoder.onnx"),
            &[("n_brushes", n_brushes)],
        );
        let brush_data = vec![0.5f32; n_brushes * 4 * 64 * 64];
        let mut brush_z = Vec::new();
        let mut brush_times = Vec::new();
        for i in 0..12 {
            let t0 = std::time::Instant::now();
            let inp = Tensor::from_array(([n_brushes, 4, 64, 64], brush_data.clone())).unwrap();
            let outs = brush_sess.run(ort::inputs![inp]).unwrap();
            let (_, data) = outs[0].try_extract_tensor::<f32>().unwrap();
            if i == 0 {
                brush_z = data.to_vec();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if i >= 2 {
                brush_times.push(ms);
            }
        }
        brush_times.sort_by(|a, b| a.total_cmp(b));
        let brush_mean = brush_times.iter().sum::<f64>() / brush_times.len() as f64;
        eprintln!(
            "[DirectML] brush_encoder (N={n_brushes}, 64x64): mean={brush_mean:.2} ms | p50={:.2} ms | p95={:.2} ms",
            percentile(&brush_times, 0.50),
            percentile(&brush_times, 0.95),
        );

        for (h, w) in [(256usize, 448usize), (320, 320), (480, 480)] {
            // 2a. Dense CanvasProposalNet
            let mut dense_sess = load_model(
                &onnx_dir.join("mob_painter_dense.onnx"),
                &[("h", h), ("w", w), ("h4", h / 4), ("w4", w / 4)],
            );
            let inp_data = vec![0.25f32; 10 * h * w];
            let mut times = Vec::new();
            for i in 0..35 {
                let t0 = std::time::Instant::now();
                let inp = Tensor::from_array(([1, 10, h, w], inp_data.clone())).unwrap();
                let outs = dense_sess.run(ort::inputs![inp]).unwrap();
                let _ = outs[0].try_extract_tensor::<f32>().unwrap();
                let _ = outs[1].try_extract_tensor::<f32>().unwrap();
                let _ = outs[2].try_extract_tensor::<f32>().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if i >= 5 {
                    times.push(ms);
                }
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            eprintln!(
                "[DirectML] mob_painter_dense ({h}x{w}): mean={mean:.2} ms | p50={:.2} ms | p95={:.2} ms",
                percentile(&times, 0.50),
                percentile(&times, 0.95),
            );

            // 2b. The app's graph: dense net + peak picking + brush matching
            let mut peaks_sess = load_model(
                &onnx_dir.join("mob_painter_peaks.onnx"),
                &[("h", h), ("w", w), ("h4", h / 4), ("w4", w / 4), ("n_brushes", n_brushes)],
            );
            let weights = vec![1.0f32; (h / 4) * (w / 4)];
            let mut times = Vec::new();
            for i in 0..35 {
                let t0 = std::time::Instant::now();
                let inp = Tensor::from_array(([1, 10, h, w], inp_data.clone())).unwrap();
                let cw = Tensor::from_array(([1, 1, h / 4, w / 4], weights.clone())).unwrap();
                let z = Tensor::from_array(([n_brushes, 128], brush_z.clone())).unwrap();
                let outs = peaks_sess.run(ort::inputs![inp, cw, z]).unwrap();
                let _ = outs[0].try_extract_tensor::<f32>().unwrap();
                let _ = outs[1].try_extract_tensor::<i64>().unwrap();
                let _ = outs[2].try_extract_tensor::<f32>().unwrap();
                let _ = outs[3].try_extract_tensor::<f32>().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if i >= 5 {
                    times.push(ms);
                }
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            eprintln!(
                "[DirectML] mob_painter_peaks ({h}x{w}): mean={mean:.2} ms | p50={:.2} ms | p95={:.2} ms",
                percentile(&times, 0.50),
                percentile(&times, 0.95),
            );
        }
    }
}
