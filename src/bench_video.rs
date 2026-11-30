//! Headless benchmarks. They run the keyframe pipeline in the same order as
//! the app, without a window, and report costs and picture quality so two
//! builds can be compared.
//!
//! BENCH_BASE=<folder with settings.toml and shape sets> BENCH_VIDEO=<clip>
//! BENCH_OUT=<folder> [BENCH_FRAMES=<n>]
//! cargo test --release bench_video -- --ignored --nocapture

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::algorithm::hill_climber::{evolve_candidates, SEARCH_TRACE};
use crate::algorithm::visibility::AlphaMask;
use crate::algorithm::{CandidateGenerator, HillClimber, VideoPipeline};
use crate::gpu::GpuContext;
use crate::io::video::VideoProcessor;
use crate::settings::Settings;
use crate::types::{CandidateParams, StepResult};

const PRUNE_PASSES: u32 = 3;

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

fn env_number(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Everything the app builds on "Start", minus the window.
struct Stage {
    settings: Settings,
    decoder: VideoProcessor,
    size: (u32, u32),
    frame: Vec<u8>,
    /// Index of the current keyframe.
    keyframe: u32,
    gpu: GpuContext,
    masks: Vec<AlphaMask>,
    generator: CandidateGenerator,
    variants: Option<std::sync::Arc<crate::algorithm::brush_variants::BrushVariants>>,
    pipeline: VideoPipeline,
    shapes: Vec<crate::types::ShapeLayer>,
    similar: Option<std::sync::Arc<Vec<Vec<u32>>>>,
    /// BENCH_PRIOR_TAU / BENCH_PRIOR_FLOOR: color prior for every keyframe.
    prior: Option<std::sync::Arc<crate::algorithm::color_prior::ColorPrior>>,
    /// BENCH_MODELS: the app's models folder computes every keyframe's map.
    importance: Option<crate::algorithm::importance::ImportanceModel>,
    importance_seconds: f64,
    /// BENCH_NEURAL=1: MobPainter engine loaded once and shared across frame 0
    /// (`HillClimber`) and frames 1..N (`VideoPipeline`).
    pending_neural: Option<crate::algorithm::NeuralProposalModel>,
}

impl Stage {
    fn open() -> Self {
        let base = env_path("BENCH_BASE");
        let video = env_path("BENCH_VIDEO");
        let mut settings = Settings::load_or_create(&base.join("settings.toml")).unwrap();
        settings.num_generations = env_number("BENCH_GENERATIONS", settings.num_generations);
        settings.batch_size = env_number("BENCH_BATCH", settings.batch_size);
        settings.children_per_parent = env_number("BENCH_CHILDREN", settings.children_per_parent);
        settings.max_texture_size = env_number("BENCH_MAX_TEXTURE", settings.max_texture_size);
        settings.max_shapes = env_number("BENCH_MAX_SHAPES", settings.max_shapes);
        if let Ok(survival) = std::env::var("BENCH_SURVIVAL") {
            settings.survival_rate = survival.parse().unwrap();
        }
        settings.fewer_replacements = env_number("BENCH_FEWER_REPLACEMENTS", settings.fewer_replacements as u32) == 1;
        settings.max_dyed_share =
            env_number("BENCH_MAX_DYED_PERCENT", (settings.max_dyed_share * 100.0).round() as u32) as f32 / 100.0;
        settings.validate().unwrap();
        let mut decoder = VideoProcessor::new_scaled(
            &video,
            &std::env::temp_dir().join("unused.mp4"),
            settings.target_fps,
            settings.max_texture_size,
        )
        .unwrap();
        let size = (decoder.width, decoder.height);
        let skip = env_number("BENCH_SKIP_FRAMES", 0);
        for _ in 0..skip {
            decoder.next_frame().expect("BENCH_SKIP_FRAMES past end of clip");
        }
        let frame = decoder.next_frame().expect("first frame");
        let shapes_dir = crate::io::library::shape_root(&base, settings.shape_set.as_deref())
            .join(if settings.use_original_colors {
                "raw_shapes"
            } else {
                "input_shapes"
            });
        let (shapes, sources) = crate::io::shape_preprocessor::load_with_sources(
            &shapes_dir,
            settings.shape_resolution,
            settings.use_original_colors,
            2048,
        )
        .unwrap();
        let masks = crate::algorithm::visibility::build_masks(&shapes, settings.shape_resolution);
        let mut gpu = GpuContext::new(&frame, size, &shapes, &settings).unwrap();
        // BENCH_GRID=1: new shapes come from grid search, which needs
        // closed-form colors. BENCH_SOLVE=1: closed-form colors alone.
        let grid = env_number("BENCH_GRID", 0) == 1 && !settings.use_original_colors;
        gpu.solve_colors = grid || (env_number("BENCH_SOLVE", 0) == 1 && !settings.use_original_colors);
        let variants = crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);
        let generator = CandidateGenerator::new(settings.clone(), frame.clone(), size);
        let luma_weight = settings.scoring_luma_weight();
        let prior = std::env::var("BENCH_PRIOR_TAU").ok().map(|tau| {
            let floor = std::env::var("BENCH_PRIOR_FLOOR")
                .ok()
                .map_or(crate::algorithm::color_prior::FLOOR, |f| f.parse().unwrap());
            std::sync::Arc::new(crate::algorithm::color_prior::ColorPrior::new(
                &shapes,
                luma_weight,
                tau.parse().unwrap(),
                floor,
            ))
        });
        let similar = crate::bench_image::similar_from_env(&shapes, &settings, luma_weight, &variants);
        let pending_neural = if env_number("BENCH_NEURAL", 0) == 1 && settings.use_original_colors && !grid {
            let models_dir = std::env::var("BENCH_MODELS")
                .map(PathBuf::from)
                .unwrap_or_else(|_| base.join("models"));
            let mut cfg = crate::algorithm::NeuralProposalConfig::default();
            cfg.top_k_peaks = env_number("BENCH_NEURAL_POS", cfg.top_k_peaks as u32) as usize;
            cfg.brushes_per_peak =
                env_number("BENCH_NEURAL_BRUSHES", cfg.brushes_per_peak as u32) as usize;
            cfg.refine_generations = env_number("BENCH_NEURAL_GENS", cfg.refine_generations);
            cfg.random_tail = env_number("BENCH_NEURAL_TAIL", cfg.random_tail);
            cfg.prefer_oklab = settings.oklab_scoring;
            cfg.max_strokes = env_number("BENCH_NEURAL_STROKES", cfg.max_strokes as u32) as usize;
            Some(
                crate::algorithm::NeuralProposalModel::load(
                    &models_dir,
                    &models_dir,
                    size,
                    &shapes,
                    settings.shape_resolution,
                    cfg,
                )
                .expect("BENCH_NEURAL=1 failed to load MobPainter models"),
            )
        } else {
            None
        };
        let mut stage = Self {
            settings,
            decoder,
            size,
            frame,
            keyframe: 0,
            gpu,
            masks,
            generator,
            variants,
            pipeline: VideoPipeline::new(),
            shapes,
            similar,
            prior,
            importance: std::env::var("BENCH_MODELS").ok().map(|dir| {
                crate::algorithm::importance::ImportanceModel::load(&PathBuf::from(dir), size, true).unwrap()
            }),
            importance_seconds: 0.0,
            pending_neural,
        };
        stage.generator = stage.frame_generator();
        stage.pipeline.use_grid = grid;
        // Shapes ride along with the motion under them, as in the app;
        // BENCH_FLOW=0 turns it off.
        stage.pipeline.use_flow = env_number("BENCH_FLOW", 1) == 1;
        // NeuFlow from the models folder, as in the app; BENCH_NEUFLOW=0
        // rides along with block matching.
        if env_number("BENCH_NEUFLOW", 1) == 1 {
            let models_dir = std::env::var("BENCH_MODELS").map(PathBuf::from).unwrap_or_else(|_| base.join("models"));
            stage
                .pipeline
                .set_optical_flow(crate::algorithm::optical_flow::OpticalFlow::from_models(&models_dir));
        }
        stage.pipeline.set_first_keyframe(&stage.frame, size);
        stage
    }

    /// The generator the app builds for the current keyframe.
    /// BENCH_IMPORTANCE_DIR: `imp_<keyframe>.f32` per keyframe; missing
    /// files count every pixel alike.
    fn frame_importance(&mut self) -> Option<std::sync::Arc<Vec<f32>>> {
        if let Some(model) = &mut self.importance {
            let started = Instant::now();
            let weights = model.weights(&self.frame, self.size).unwrap();
            self.importance_seconds += started.elapsed().as_secs_f64();
            return Some(std::sync::Arc::new(weights));
        }
        let dir = std::env::var("BENCH_IMPORTANCE_DIR").ok()?;
        let path = PathBuf::from(dir).join(format!("imp_{:05}.f32", self.keyframe));
        crate::bench_image::read_importance(&path, self.size)
    }

    fn frame_generator(&mut self) -> CandidateGenerator {
        let mut generator = CandidateGenerator::new(self.settings.clone(), self.frame.clone(), self.size);
        let importance = self.frame_importance();
        let ones = vec![1.0; (self.size.0 * self.size.1) as usize];
        self.gpu.upload_importance(importance.as_deref().unwrap_or(&ones));
        generator.set_importance(importance);
        generator.set_variants(self.variants.clone());
        generator.set_similar(self.similar.clone());
        generator.set_color_prior(self.prior.clone());
        generator
    }

    fn luma_weight(&self) -> f32 {
        self.settings.scoring_luma_weight()
    }

    /// First keyframe: the hill climber fills the canvas.
    fn solve_first_frame(&mut self) {
        let mut climber = HillClimber::new();
        climber.use_grid = self.pipeline.use_grid;
        climber.set_neural(self.pending_neural.take());
        loop {
            self.pipeline.limit_dyed(&mut self.generator);
            match climber.step(&self.gpu, &mut self.generator, &self.settings) {
                StepResult::Accepted(shape) => self.pipeline.record_placed_shape(shape),
                StepResult::Rejected => {}
                StepResult::Completed => break,
                StepResult::Error(message) => panic!("{message}"),
            }
        }
        self.pipeline.set_neural(climber.take_neural());
    }

    /// Decode the next keyframe and make it the target. False at end of clip.
    fn load_next_frame(&mut self) -> bool {
        let Some(next) = self.decoder.next_frame() else {
            return false;
        };
        self.frame = next;
        self.keyframe += 1;
        self.gpu.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.gpu.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.frame,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * self.size.0),
                rows_per_image: Some(self.size.1),
            },
            wgpu::Extent3d {
                width: self.size.0,
                height: self.size.1,
                depth_or_array_layers: 1,
            },
        );
        self.generator = self.frame_generator();
        true
    }

    fn prune(&mut self) -> u32 {
        if !self.settings.efficient_figure_usage {
            return 0;
        }
        self.pipeline.prune_hidden_and_regrow(
            &self.gpu,
            &mut self.generator,
            &self.settings,
            &self.masks,
            PRUNE_PASSES,
        )
    }
}

struct Phase {
    started: Instant,
    evaluated: u64,
    gpu_ns: u64,
}

impl Phase {
    fn begin(gpu: &GpuContext) -> Self {
        Self {
            started: Instant::now(),
            evaluated: gpu.control.evaluated.load(Ordering::Relaxed),
            gpu_ns: gpu.control.evaluation_ns.load(Ordering::Relaxed),
        }
    }

    /// Seconds and candidate evaluations spent since `begin`. Time inside GPU
    /// evaluation (dispatch + readback) is accumulated into `gpu_seconds`.
    fn end(self, gpu: &GpuContext, gpu_seconds: &mut f64) -> (f64, u64) {
        *gpu_seconds +=
            (gpu.control.evaluation_ns.load(Ordering::Relaxed) - self.gpu_ns) as f64 / 1e9;
        (
            self.started.elapsed().as_secs_f64(),
            gpu.control.evaluated.load(Ordering::Relaxed) - self.evaluated,
        )
    }
}

#[test]
#[ignore = "GPU benchmark; needs BENCH_BASE, BENCH_VIDEO and BENCH_OUT"]
fn bench_video() {
    let out = env_path("BENCH_OUT");
    let max_frames = env_number("BENCH_FRAMES", u32::MAX);
    std::fs::create_dir_all(&out).unwrap();
    let mut stage = Stage::open();

    let mut csv = std::fs::File::create(out.join("stats.csv")).unwrap();
    writeln!(
        csv,
        "frame,adapt_s,grow_s,prune_s,adapt_evals,grow_evals,prune_evals,died,grown,pruned,population,gpu_s,dyed,rgb_rmse,weighted_rmse"
    )
    .unwrap();
    let run_started = Instant::now();
    // Seconds and weighted error of every keyframe after the first.
    let (mut later_seconds, mut later_errors) = (0.0, Vec::new());
    // Change of the canvas between keyframes that the target did not make,
    // in percent of full scale, and deaths after the first keyframe.
    let (mut flicker, mut deaths) = (Vec::new(), 0u32);
    let mut previous: Option<(image::RgbaImage, Vec<u8>)> = None;
    // BENCH_CUTS: keyframes to treat as scene cuts ("none" = never) instead
    // of asking the detector.
    let forced_cuts: Option<Vec<u32>> = std::env::var("BENCH_CUTS")
        .ok()
        .map(|list| list.split(',').filter_map(|v| v.trim().parse().ok()).collect());

    // Shape-frames per brush, to see which mobs and colors the search uses.
    let mut usage = vec![0u64; stage.masks.len()];
    for index in 0..max_frames {
        let (mut died, mut grown) = (0u32, 0u32);
        let mut gpu_s = 0.0;
        let (adapt_s, adapt_evals, grow_s, grow_evals);

        if index == 0 {
            let phase = Phase::begin(&stage.gpu);
            stage.solve_first_frame();
            (adapt_s, adapt_evals) = phase.end(&stage.gpu, &mut gpu_s);
            (grow_s, grow_evals) = (0.0, 0);
        } else {
            if !stage.load_next_frame() {
                break;
            }
            stage.pipeline.cut_override = forced_cuts.as_ref().map(|cuts| cuts.contains(&index));
            let phase = Phase::begin(&stage.gpu);
            died = stage.pipeline.adapt_to_new_frame(
                &stage.gpu,
                &mut stage.generator,
                &stage.settings,
                &stage.masks,
            );
            (adapt_s, adapt_evals) = phase.end(&stage.gpu, &mut gpu_s);

            let phase = Phase::begin(&stage.gpu);
            grown =
                stage
                    .pipeline
                    .grow_population(&stage.gpu, &mut stage.generator, &stage.settings);
            (grow_s, grow_evals) = phase.end(&stage.gpu, &mut gpu_s);
            stage.pipeline.rebuild_canvas(&stage.gpu);
        }

        let phase = Phase::begin(&stage.gpu);
        let pruned = stage.prune();
        let (prune_s, prune_evals) = phase.end(&stage.gpu, &mut gpu_s);

        for shape in &stage.pipeline.shapes {
            usage[shape.params.shape_index as usize] += 1;
        }
        let canvas = crate::io::output::read_canvas_image(&stage.gpu).unwrap();
        let (rgb, weighted) = crate::bench_image::errors(
            canvas.as_raw(),
            &stage.frame,
            stage.luma_weight(),
            stage.settings.oklab_scoring,
        );
        if index > 0 {
            later_seconds += adapt_s + grow_s + prune_s;
            later_errors.push(weighted);
            deaths += died;
        }
        if let Some((last_canvas, last_frame)) = &previous {
            let changes = canvas.as_raw().iter().zip(last_canvas.as_raw()).zip(stage.frame.iter().zip(last_frame));
            let (sum, count) = changes
                .enumerate()
                .filter(|(i, _)| i % 4 != 3)
                .fold((0.0f64, 0usize), |(sum, count), (_, ((&c, &lc), (&t, &lt)))| {
                    let made = f64::from(c) - f64::from(lc);
                    let asked = f64::from(t) - f64::from(lt);
                    (sum + (made - asked).abs(), count + 1)
                });
            flicker.push(sum / count as f64 / 255.0 * 100.0);
        }
        previous = Some((canvas.clone(), stage.frame.clone()));
        canvas.save(out.join(format!("canvas_{index:05}.png"))).unwrap();
        image::RgbaImage::from_raw(stage.size.0, stage.size.1, stage.frame.clone())
            .unwrap()
            .save(out.join(format!("target_{index:05}.png")))
            .unwrap();
        writeln!(
            csv,
            "{index},{adapt_s:.3},{grow_s:.3},{prune_s:.3},{adapt_evals},{grow_evals},{prune_evals},{died},{grown},{pruned},{},{gpu_s:.3},{},{rgb:.4},{weighted:.4}",
            stage.pipeline.shapes.len(),
            stage.pipeline.shapes.iter().filter(|s| stage.generator.is_dyed(&s.params)).count()
        )
        .unwrap();
        eprintln!(
            "frame {index}: adapt {adapt_s:.2}s grow {grow_s:.2}s prune {prune_s:.2}s | died {died} grown {grown} pruned {pruned} | {} shapes | lost {:.2} | weighted {weighted:.2}",
            stage.pipeline.shapes.len(),
            stage.pipeline.lost_share
        );
    }
    eprintln!(
        "total {:.1}s, importance maps {:.1}s",
        run_started.elapsed().as_secs_f64(),
        stage.importance_seconds
    );
    if !later_errors.is_empty() {
        eprintln!(
            "  summary: {} later keyframes in {later_seconds:.1}s ({:.2}s each) | mean weighted {:.3} | flicker {:.3} | died {deaths}",
            later_errors.len(),
            later_seconds / later_errors.len() as f64,
            later_errors.iter().sum::<f64>() / later_errors.len() as f64,
            flicker.iter().sum::<f64>() / flicker.len().max(1) as f64
        );
    }
    let usage: Vec<String> = usage.iter().map(u64::to_string).collect();
    std::fs::write(out.join("shape_usage.csv"), usage.join("\n")).unwrap();

    let traces = SEARCH_TRACE.lock().unwrap();
    let mut file = std::fs::File::create(out.join("search_trace.csv")).unwrap();
    for trace in traces.iter() {
        let line: Vec<String> = trace.iter().map(|v| format!("{v:.3}")).collect();
        writeln!(file, "{}", line.join(",")).unwrap();
    }
}

/// Compare search settings on one frozen canvas: every variant runs the same
/// number of searches against identical pixels and nothing is composited.
///
/// Extra env: BENCH_WARM_FRAMES (keyframes to play first, default 30),
/// BENCH_SEARCHES (searches per variant, default 30),
/// BENCH_VARIANTS (comma-separated `generations.batch` pairs; default is the
/// settings file as is).
#[test]
#[ignore = "GPU benchmark; needs BENCH_BASE and BENCH_VIDEO"]
fn bench_search() {
    let warm_frames = env_number("BENCH_WARM_FRAMES", 30);
    let searches = env_number("BENCH_SEARCHES", 30);
    let mut stage = Stage::open();
    let variants: Vec<(u32, u32)> = match std::env::var("BENCH_VARIANTS") {
        Ok(list) => list
            .split(',')
            .map(|variant| {
                let (generations, batch) = variant.trim().split_once('.').expect("gens.batch");
                (generations.parse().unwrap(), batch.parse().unwrap())
            })
            .collect(),
        Err(_) => vec![(stage.settings.num_generations, stage.settings.batch_size)],
    };
    stage.solve_first_frame();
    stage.prune();
    for _ in 0..warm_frames {
        if !stage.load_next_frame() {
            break;
        }
        stage
            .pipeline
            .adapt_to_new_frame(&stage.gpu, &mut stage.generator, &stage.settings, &stage.masks);
        stage
            .pipeline
            .grow_population(&stage.gpu, &mut stage.generator, &stage.settings);
        stage.pipeline.rebuild_canvas(&stage.gpu);
        stage.prune();
    }
    // One more frame without adaptation: the canvas now lags the target, like
    // the state replacement searches actually start from.
    stage.load_next_frame();

    let mut rng = <rand::rngs::SmallRng as rand::SeedableRng>::seed_from_u64(1);
    let full = stage.pipeline.shapes.len();
    for (label, kept) in [("early: 20 shapes placed", 20), ("full canvas", full)] {
        stage.gpu.clear_canvas();
        for record in stage.pipeline.shapes.iter().take(kept) {
            stage.gpu.composite_shape(&record.params);
        }
        eprintln!("== {label}");
        for &(generations, batch) in &variants {
            let mut settings = stage.settings.clone();
            settings.num_generations = generations;
            settings.batch_size = batch;
            SEARCH_TRACE.lock().unwrap().clear();
            let started = Instant::now();
            for _ in 0..searches {
                evolve_candidates(&stage.gpu, &mut stage.generator, &settings, &mut rng, 1);
            }
            let seconds = started.elapsed().as_secs_f64() / f64::from(searches);
            let traces = SEARCH_TRACE.lock().unwrap();
            let mean_at = |generation: usize| -> f64 {
                traces
                    .iter()
                    .map(|t| f64::from(t[generation.min(t.len() - 1)]))
                    .sum::<f64>()
                    / traces.len() as f64
            };
            let last = traces[0].len() - 1;
            let finals: Vec<f64> = traces.iter().map(|t| f64::from(t[last])).collect();
            let mean = finals.iter().sum::<f64>() / finals.len() as f64;
            let deviation = (finals.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                / finals.len() as f64)
                .sqrt();
            eprintln!(
                "gens {generations:2} batch {batch:5}: gen5 {:8.2} gen10 {:8.2} gen15 {:8.2} final {mean:8.2} ± {:.2} (sd {deviation:5.2}) | {:3.0} ms/search",
                mean_at(5),
                mean_at(10),
                mean_at(15),
                deviation / (finals.len() as f64).sqrt(),
                seconds * 1e3
            );
        }
    }
}

/// Raw evaluation throughput by candidate size, on a real frame and shape set.
#[test]
#[ignore = "GPU benchmark; needs BENCH_BASE and BENCH_VIDEO"]
fn bench_eval_throughput() {
    let stage = Stage::open();
    let (gpu, size) = (&stage.gpu, stage.size);
    let count = 9000;
    // Fixed candidates, so score checksums are comparable between builds.
    let mut rng = <rand::rngs::SmallRng as rand::SeedableRng>::seed_from_u64(7);
    for scale in [0.1_f32, 0.2, 0.4, 1.0, 2.0, 4.0, 8.5] {
        let candidates: Vec<CandidateParams> = (0..count)
            .map(|_| CandidateParams {
                shape_index: rand::Rng::gen_range(&mut rng, 0..gpu.num_shapes),
                x: rand::Rng::gen_range(&mut rng, 0.0..size.0 as f32),
                y: rand::Rng::gen_range(&mut rng, 0.0..size.1 as f32),
                rotation: rand::Rng::gen_range(&mut rng, 0.0..std::f32::consts::TAU),
                scale,
                r: 0.5,
                g: 0.5,
                b: 0.5,
                alpha: 1.0,
                scale_y: scale,
                use_original_color: 1.0,
                hue_shift: 0.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                cover_layer: 0.0,
                pattern_color: 0,
            })
            .collect();
        let scores = gpu.evaluate_candidates(&candidates);
        let checksum: f64 = scores.iter().map(|s| f64::from(*s)).sum();
        let hash = scores
            .iter()
            .fold(0u64, |h, s| h.rotate_left(5) ^ u64::from(s.to_bits()));
        let started = Instant::now();
        let rounds = 5;
        for _ in 0..rounds {
            gpu.evaluate_candidates(&candidates);
        }
        let seconds = started.elapsed().as_secs_f64() / rounds as f64;
        eprintln!(
            "scale {scale:4.1} ({:4.0} px): {:6.2} ms per {count} candidates, {:5.2} M candidates/s | sum {checksum:.4} hash {hash:016x}",
            scale * stage.settings.shape_resolution as f32,
            seconds * 1e3,
            count as f64 / seconds / 1e6
        );
    }
}

/// Scene-cut detector reading for every consecutive pair of the PNG frames
/// in BENCH_FRAMES_DIR (sorted by name), one `index lost_share` line each.
#[test]
#[ignore = "needs BENCH_FRAMES_DIR"]
fn bench_cut_detector() {
    use crate::algorithm::scene_cut::{lost_share, Luma};
    let mut files: Vec<PathBuf> = std::fs::read_dir(env_path("BENCH_FRAMES_DIR"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "png"))
        .collect();
    files.sort();
    let mut previous: Option<Luma> = None;
    for (index, file) in files.iter().enumerate() {
        let image = image::open(file).unwrap().to_rgba8();
        let luma = Luma::from_rgba(image.as_raw(), image.dimensions());
        if let Some(previous) = &previous {
            println!("{index} {:.4}", lost_share(previous, &luma));
        }
        previous = Some(luma);
    }
}

/// CPU cost of picking mob colors per kind of brush, on one target frame.
/// BENCH_BASE=<folder with settings.toml and a shape set with variants>
/// BENCH_TARGET=<png>
#[test]
#[ignore = "needs BENCH_BASE and BENCH_TARGET"]
fn bench_recolor() {
    let base = env_path("BENCH_BASE");
    let settings = Settings::load_or_create(&base.join("settings.toml")).unwrap();
    let target = image::open(env_path("BENCH_TARGET")).unwrap().to_rgba8();
    let size = target.dimensions();
    let folder = crate::io::library::shape_root(&base, settings.shape_set.as_deref()).join("raw_shapes");
    let (shapes, sources) =
        crate::io::shape_preprocessor::load_with_sources(&folder, settings.shape_resolution, true, 2048)
            .unwrap();
    let variants = crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);
    let mut generator = CandidateGenerator::new(settings.clone(), target.into_raw(), size);
    let count = 200_000;
    let started = Instant::now();
    let batch = generator.generate_batch(count, size, shapes.len() as u32);
    let plain_batch = started.elapsed().as_secs_f64();
    generator.set_variants(variants);
    let started = Instant::now();
    generator.generate_batch(count, size, shapes.len() as u32);
    eprintln!(
        "generate_batch: {:.0} ns plain set, {:.0} ns with variants",
        plain_batch / count as f64 * 1e9,
        started.elapsed().as_secs_f64() / count as f64 * 1e9
    );
    let name = |i: usize| sources[i].file_name().unwrap().to_string_lossy().into_owned();
    let find = |test: &dyn Fn(&str) -> bool| (0..sources.len()).find(|&i| test(&name(i))).unwrap() as u32;
    for (label, index) in [
        ("fish", find(&|n| n.contains("__pattern_"))),
        ("sheep", find(&|n| n.contains("sheep"))),
        ("llama", find(&|n| n.contains("__llama"))),
        ("plain", find(&|n| !n.contains("__dye_") && !n.contains("__pattern_") && !n.contains("sheep") && !n.contains("llama"))),
    ] {
        for scale in [None, Some(0.2), Some(1.0), Some(5.0)] {
            let candidates: Vec<CandidateParams> = batch
                .iter()
                .map(|c| CandidateParams {
                    shape_index: index,
                    scale: scale.unwrap_or(c.scale),
                    scale_y: scale.unwrap_or(c.scale_y),
                    ..*c
                })
                .collect();
            let started = Instant::now();
            let mut checksum = 0u64;
            for candidate in &candidates {
                let c = generator.recolor(*candidate);
                checksum = checksum.rotate_left(3) ^ u64::from(c.pattern_color) ^ u64::from(c.shape_index) ^ u64::from(c.r.to_bits());
            }
            eprintln!(
                "recolor {label:5} scale {scale:?} ({}): {:.0} ns | checksum {checksum:016x}",
                name(index as usize),
                started.elapsed().as_secs_f64() / count as f64 * 1e9
            );
        }
    }
}
