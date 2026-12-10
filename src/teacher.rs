//! Teacher labels for MobPainter training, made by the app's own search.
//!
//! Each image is painted the way the app paints it: MobPainter proposals
//! refined by islands. At scheduled steps, on a canvas the network is about to
//! see, the evolution with the base settings finds up to TEACHER_TOP_M strokes
//! that keep clear of each other; they become that canvas's labels.
//! `ml/pack_rust_teacher.py` turns the output into training shards.
//!
//! TEACHER_BASE=<folder with settings.toml> TEACHER_LIST=<file, one image path per line>
//! TEACHER_OUT=<folder> [TEACHER_SHAPES=<folder with raw_shapes>] [TEACHER_TINTED=false]
//! [TEACHER_STRETCH=false (evolve_non_uniform_scale)] [TEACHER_OPACITY=false (evolve_opacity)]
//! [TEACHER_MODELS=<ONNX Runtime and MobPainter models, default TEACHER_BASE/models>]
//! [TEACHER_METRICS=bt709,oklab] [TEACHER_STEPS=300] [TEACHER_SNAPSHOTS=24]
//! [TEACHER_MAX_SIDE=448] [TEACHER_TOP_M=10] [TEACHER_FROM=0] [TEACHER_TO=<list length>]
//! cargo test --release teacher_collect -- --ignored --nocapture

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde_json::json;

use crate::algorithm::hill_climber::evolve_candidates;
use crate::algorithm::{CandidateGenerator, HillClimber, NeuralProposalConfig, NeuralProposalModel};
use crate::bench_image::{env_or, errors};
use crate::gpu::GpuContext;
use crate::settings::Settings;
use crate::types::{CandidateParams, StepResult};

/// The weakest stroke kept as a label, as in `ml/mobpainter/teacher.py`.
const MIN_GAIN: f32 = 0.10;

/// Steps 0 and 1, then denser early than late; `build_snapshot_schedule` in
/// `ml/collect_teacher_data.py`.
fn snapshot_schedule(steps: u32, count: usize) -> Vec<u32> {
    if steps as usize <= count {
        return (0..steps).collect();
    }
    let mut points = vec![0, 1];
    let remaining = count.saturating_sub(2).max(1);
    for i in 0..remaining {
        let frac = (i + 1) as f64 / remaining as f64;
        let step = (1.0 + f64::from(steps - 2) * frac.powf(1.65)).round() as u32;
        if !points.contains(&step) && step < steps {
            points.push(step);
        }
    }
    points.sort_unstable();
    points
}

/// The longer side at most `max_side`, both sides multiples of 32 from 128,
/// as `load_image_for_canvas` in `ml/collect_teacher_data.py`.
fn canvas_size(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    let scale = (f64::from(max_side) / f64::from(width.max(height))).min(1.0);
    let fit = |side: u32| ((f64::from(side) * scale / 32.0).round() as u32 * 32).clamp(128, max_side);
    (fit(width), fit(height))
}

/// A hardware adapter; a software one would take days.
fn device() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no GPU adapter");
    let info = adapter.get_info();
    eprintln!("adapter: {} ({:?}, {:?})", info.name, info.device_type, info.backend);
    assert_ne!(info.device_type, wgpu::DeviceType::Cpu, "software adapter {}", info.name);
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("teacher"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("GPU device");
    (Arc::new(device), Arc::new(queue))
}

/// A strict boolean variable: a typo must not quietly label the wrong mode.
fn flag(name: &str) -> bool {
    match std::env::var(name).as_deref() {
        Err(_) | Ok("false") => false,
        Ok("true") => true,
        Ok(other) => panic!("{name} must be true or false, not {other:?}"),
    }
}

fn label(shape: &CandidateParams, score: f32) -> serde_json::Value {
    json!({
        "x": shape.x,
        "y": shape.y,
        "scale": shape.scale,
        "scale_y": shape.scale_y,
        "rotation": shape.rotation,
        "shape_index": shape.shape_index,
        "gain": -score,
        "mode": shape.use_original_color,
        "body": [shape.r, shape.g, shape.b],
        "alpha": shape.alpha,
        "pattern": shape.pattern_color,
    })
}

#[test]
#[ignore = "GPU data collection; needs TEACHER_BASE, TEACHER_LIST and TEACHER_OUT"]
fn teacher_collect() {
    let base = PathBuf::from(std::env::var("TEACHER_BASE").expect("set TEACHER_BASE"));
    let list = std::fs::read_to_string(std::env::var("TEACHER_LIST").expect("set TEACHER_LIST")).unwrap();
    let images: Vec<&str> = list.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let out = PathBuf::from(std::env::var("TEACHER_OUT").expect("set TEACHER_OUT"));
    let metrics: String = env_or("TEACHER_METRICS", "bt709,oklab".to_string());
    let steps: u32 = env_or("TEACHER_STEPS", 300);
    let schedule = snapshot_schedule(steps, env_or("TEACHER_SNAPSHOTS", 24));
    let max_side: u32 = env_or("TEACHER_MAX_SIDE", 448);
    let top_m: usize = env_or("TEACHER_TOP_M", 10);
    // Tinted brushes as the app paints them: grayscale, each stroke given its best color.
    let tinted = flag("TEACHER_TINTED");
    let stretch = flag("TEACHER_STRETCH");
    let opacity = flag("TEACHER_OPACITY");
    let from: usize = env_or("TEACHER_FROM", 0);
    let to: usize = env_or("TEACHER_TO", images.len()).min(images.len());
    let models = std::env::var("TEACHER_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| base.join("models"));

    let base_settings = Settings::load_or_create(&base.join("settings.toml")).unwrap();
    let shapes_dir = std::env::var("TEACHER_SHAPES")
        .map(|p| PathBuf::from(p).join("raw_shapes"))
        .unwrap_or_else(|_| {
            crate::io::library::shape_dir(&base, base_settings.shape_set.as_deref(), true)
        });
    let (shapes, sources) = crate::io::shape_preprocessor::load_with_sources(
        &shapes_dir,
        base_settings.shape_resolution,
        !tinted,
        2048,
    )
    .unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let stems: Vec<String> = sources
        .iter()
        .take(shapes.len())
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    let brushes_tmp = out.join(format!("brushes.{}.tmp", std::process::id()));
    std::fs::write(&brushes_tmp, serde_json::to_string(&stems).unwrap()).unwrap();
    if std::fs::rename(&brushes_tmp, out.join("brushes.json")).is_err() {
        let _ = std::fs::remove_file(&brushes_tmp);
    }
    eprintln!("{} brushes from {}, schedule {schedule:?}", shapes.len(), shapes_dir.display());

    let (device, queue) = device();
    // Sessions are built for one canvas size; most images share a few sizes.
    let mut networks: HashMap<(bool, (u32, u32)), NeuralProposalModel> = HashMap::new();
    let mut rng = SmallRng::from_entropy();

    for metric in metrics.split(',').map(str::trim) {
        let oklab = match metric {
            "bt709" => false,
            "oklab" => true,
            other => panic!("unknown metric {other}"),
        };
        let settings = Settings {
            perceptual_scoring: !oklab,
            oklab_scoring: oklab,
            use_original_colors: !tinted,
            evolve_non_uniform_scale: stretch,
            evolve_opacity: opacity,
            importance_map: false,
            neural_proposals: true,
            max_shapes: steps,
            ..base_settings.clone()
        };
        let luma_weight = settings.scoring_luma_weight();
        let variants = crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);
        let color_prior = settings.use_original_colors.then(|| {
            Arc::new(crate::algorithm::color_prior::ColorPrior::new(
                &shapes,
                luma_weight,
                crate::algorithm::color_prior::TAU,
                crate::algorithm::color_prior::FLOOR,
            ))
        });
        let similar = Some(Arc::new(crate::algorithm::similar_brushes::similar_brushes(
            &shapes,
            settings.use_original_colors,
            luma_weight,
            crate::algorithm::similar_brushes::COUNT,
            |i| variants.as_ref().map_or(i, |v| v.group_of(i as u32)),
        )));

        for (index, path) in images.iter().enumerate().take(to).skip(from) {
            let dir = out.join(metric).join(format!("{index:06}"));
            if dir.join("labels.json").is_file() {
                continue;
            }
            let Ok(image) = image::open(path) else {
                eprintln!("{metric} {index}: unreadable {path}");
                continue;
            };
            let started = Instant::now();
            let size = canvas_size(image.width(), image.height(), max_side);
            let target = image::DynamicImage::ImageRgb8(image.to_rgb8())
                .resize_exact(size.0, size.1, image::imageops::FilterType::Lanczos3)
                .to_rgba8();
            std::fs::create_dir_all(&dir).unwrap();
            target.save(dir.join("target.png")).unwrap();
            let target = target.into_raw();

            let mut gpu = GpuContext::new_from_device(
                device.clone(),
                queue.clone(),
                wgpu::TextureFormat::Bgra8Unorm,
                &target,
                size,
                &shapes,
                &settings,
            )
            .unwrap();
            gpu.solve_colors = tinted;
            let mut generator = CandidateGenerator::new(settings.clone(), target.clone(), size);
            generator.set_variants(variants.clone());
            generator.set_color_prior(color_prior.clone());
            generator.set_similar(similar.clone());
            if networks.len() >= 8 && !networks.contains_key(&(oklab, size)) {
                networks.clear();
            }
            let neural = networks.remove(&(oklab, size)).unwrap_or_else(|| {
                NeuralProposalModel::load(
                    &models,
                    &models,
                    size,
                    &shapes,
                    &sources,
                    settings.shape_resolution,
                    NeuralProposalConfig {
                        prefer_oklab: oklab,
                        tinted,
                        ..Default::default()
                    },
                )
                .expect("load MobPainter models")
            });
            let mut climber = HillClimber::new();
            climber.set_neural(Some(neural));

            let mut placed: Vec<CandidateParams> = Vec::new();
            let mut snapshots = Vec::new();
            let mut next = 0;
            let mut label_seconds = 0.0;
            loop {
                generator.limit_dyed(placed.iter());
                // The network only ever sees canvases with no runner-up queued.
                if next < schedule.len() && placed.len() as u32 >= schedule[next] && climber.pending_len() == 0 {
                    let step = placed.len() as u32;
                    let labelled = Instant::now();
                    let canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
                    let found = evolve_candidates(&gpu, &mut generator, &settings, &mut rng, top_m);
                    let labels: Vec<_> = found
                        .iter()
                        .filter(|(_, score)| -score > MIN_GAIN)
                        .map(|(shape, score)| label(shape, *score))
                        .collect();
                    if !labels.is_empty() {
                        let name = format!("canvas_{step:03}.png");
                        canvas.save(dir.join(&name)).unwrap();
                        snapshots.push(json!({ "step": step, "canvas": name, "labels": labels }));
                    }
                    label_seconds += labelled.elapsed().as_secs_f64();
                    while next < schedule.len() && schedule[next] <= step {
                        next += 1;
                    }
                }
                match climber.step(&gpu, &mut generator, &settings) {
                    StepResult::Accepted(shape) => placed.push(shape),
                    StepResult::Rejected => {}
                    StepResult::Completed => break,
                    StepResult::Error(message) => panic!("{message}"),
                }
            }
            networks.insert((oklab, size), climber.take_neural().unwrap());

            let canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
            let blank = vec![0u8; target.len()];
            let (_, error_start) = errors(&blank, &target, luma_weight, oklab);
            let (_, error_end) = errors(canvas.as_raw(), &target, luma_weight, oklab);
            let seconds = started.elapsed().as_secs_f64();
            let record = json!({
                "source": path,
                "index": index,
                "metric": metric,
                "tinted": tinted,
                "stretch": stretch,
                "opacity": opacity,
                "width": size.0,
                "height": size.1,
                "placed": placed.len(),
                "error_start": error_start,
                "error_end": error_end,
                "seconds": seconds,
                "label_seconds": label_seconds,
                "snapshots": snapshots,
            });
            // Written last: its presence marks the image done.
            std::fs::write(dir.join("labels.json"), serde_json::to_string(&record).unwrap()).unwrap();
            eprintln!(
                "{metric} {index}: {}x{} {} strokes, {} snapshots, error {error_start:.1} -> {error_end:.2}, {seconds:.1}s ({label_seconds:.1}s labels)",
                size.0,
                size.1,
                placed.len(),
                snapshots.len(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_starts_blank_and_stays_below_the_step_count() {
        let schedule = snapshot_schedule(300, 24);
        assert_eq!(&schedule[..2], &[0, 1]);
        assert!(schedule.windows(2).all(|w| w[0] < w[1]));
        assert!(*schedule.last().unwrap() < 300);
        assert_eq!(snapshot_schedule(5, 24), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn canvas_sides_are_multiples_of_32_within_the_limit() {
        assert_eq!(canvas_size(1920, 1080, 448), (448, 256));
        assert_eq!(canvas_size(100, 50, 448), (128, 128));
        assert_eq!(canvas_size(640, 480, 448), (448, 352));
    }
}
