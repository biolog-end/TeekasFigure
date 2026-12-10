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
    /// Happy Wheels sets: every keyframe's shapes, for the level size.
    letters: Option<crate::io::happy_wheels::Brushes>,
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
        let shapes_dir = crate::io::library::shape_dir(
            &base,
            settings.shape_set.as_deref(),
            settings.use_original_colors,
        );
        let (shapes, sources) = crate::io::shape_preprocessor::load_with_sources(
            &shapes_dir,
            settings.shape_resolution,
            settings.use_original_colors,
            2048,
        )
        .unwrap();
        let settings = Settings { uniform_brushes: crate::io::happy_wheels::uniform_brushes(&sources), ..settings };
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
        let pending_neural = if env_number("BENCH_NEURAL", 0) == 1 && !grid {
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
            cfg.tinted = !settings.use_original_colors;
            // BENCH_NEURAL_MODEL=auto|v3|v4|allpainter
            if let Ok(model) = std::env::var("BENCH_NEURAL_MODEL") {
                cfg.model = model.parse().expect("BENCH_NEURAL_MODEL");
            }
            Some(
                crate::algorithm::NeuralProposalModel::load(
                    &models_dir,
                    &models_dir,
                    size,
                    &shapes,
                    &sources,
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
            letters: crate::io::happy_wheels::brushes(&sources),
        };
        stage.generator = stage.frame_generator();
        stage.pipeline.use_grid = grid;
        // Shapes ride along with the motion under them, as in the app;
        // BENCH_FLOW=0 turns it off.
        stage.pipeline.use_flow = env_number("BENCH_FLOW", 1) == 1;
        stage.pipeline.swap_weak =
            env_number("BENCH_SWAPS", u32::from(stage.settings.swap_weak)) == 1;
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
    let mut level_frames: Vec<Vec<(u64, CandidateParams)>> = Vec::new();
    for index in 0..max_frames {
        let (mut died, mut grown, mut swapped) = (0u32, 0u32, 0u32);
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
            swapped = stage.pipeline.swap_weakest(&stage.gpu, &mut stage.generator, &stage.settings);
            (grow_s, grow_evals) = phase.end(&stage.gpu, &mut gpu_s);
            stage.pipeline.rebuild_canvas(&stage.gpu);
        }

        let phase = Phase::begin(&stage.gpu);
        let pruned = stage.prune();
        let (prune_s, prune_evals) = phase.end(&stage.gpu, &mut gpu_s);

        for shape in &stage.pipeline.shapes {
            usage[shape.params.shape_index as usize] += 1;
        }
        if stage.letters.is_some() {
            level_frames.push(stage.pipeline.shapes.iter().map(|s| (s.id, s.params)).collect());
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
            "frame {index}: adapt {adapt_s:.2}s grow {grow_s:.2}s prune {prune_s:.2}s | died {died} grown {grown} swapped {swapped} pruned {pruned} | {} shapes | lost {:.2} | weighted {weighted:.2}",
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
    if let Some(brushes) = &stage.letters {
        let canvas = [stage.size.0, stage.size.1];
        let fps = f64::from(stage.settings.target_fps);
        let resolution = stage.settings.shape_resolution;
        let level = match brushes {
            crate::io::happy_wheels::Brushes::Letters(letters) if stage.settings.move_only => {
                crate::io::happy_wheels::motion_level_xml(letters, canvas, level_frames, resolution, fps)
            }
            _ => crate::io::happy_wheels::level_xml(brushes, canvas, level_frames, resolution, fps),
        };
        eprintln!(
            "  happy wheels: {} bytes, {} text boxes, {} frames",
            level.xml.len(),
            level.letters,
            level.frames
        );
        std::fs::write(out.join(crate::io::happy_wheels::LEVEL_FILE), &level.xml).unwrap();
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
    let folder = crate::io::library::shape_dir(&base, settings.shape_set.as_deref(), true);
    let (shapes, sources) =
        crate::io::shape_preprocessor::load_with_sources(&folder, settings.shape_resolution, true, 2048)
            .unwrap();
    let started = Instant::now();
    let variants = crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);
    eprintln!("load: {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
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
        ("horse", find(&|n| n.contains("__horse"))),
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

/// Headless Static Screen video benchmark: runs one clip/chunk with env-configured
/// parameters, writes rendered & target frames, computes RGB RMSE/PSNR and switch stats,
/// and saves `metrics.json`.
#[test]
#[ignore = "needs BENCH_VIDEO, BENCH_SHAPES_DIR, BENCH_OUT"]
fn bench_static_screen() {
    use crate::algorithm::static_screen::{optimize_chunk, StaticBrushHelpers};
    use crate::gpu::static_pipeline::StaticGpuContext;
    use crate::settings::{StaticChunkMode, VideoMode};

    let env_f32 = |name: &str, default: f32| -> f32 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let env_bool = |name: &str, default: bool| -> bool {
        env_number(name, u32::from(default)) != 0
    };

    let video = env_path("BENCH_VIDEO");
    let shapes_dir = env_path("BENCH_SHAPES_DIR");
    let out_dir = env_path("BENCH_OUT");
    std::fs::create_dir_all(&out_dir).unwrap();

    let run_name = std::env::var("BENCH_RUN_NAME").unwrap_or_else(|_| "run".into());
    let fps = env_number("BENCH_FPS", 12);
    let skip = env_number("BENCH_SKIP", 0);
    let n_frames = env_number("BENCH_FRAMES", 60) as usize;

    let mut settings = Settings::default();
    settings.video_mode = VideoMode::StaticScreen;
    settings.static_chunk_mode = StaticChunkMode::WholeVideo;
    settings.target_fps = fps;
    settings.max_texture_size = env_number("BENCH_MAX_TEXTURE", 256);
    settings.max_shapes = env_number("BENCH_MAX_SHAPES", 300);
    settings.batch_size = env_number("BENCH_BATCH", 1200);
    settings.num_generations = env_number("BENCH_GENERATIONS", 8);
    settings.survival_rate = env_f32("BENCH_SURVIVAL", 0.05);
    settings.children_per_parent = env_number("BENCH_CHILDREN", 19);
    settings.evolve_opacity = env_bool("BENCH_EVOLVE_OPACITY", false);
    settings.static_opacity_levels = env_number("BENCH_OPACITY_LEVELS", 5);
    settings.static_switch_penalty = env_f32("BENCH_SWITCH_PENALTY", 2.0);
    settings.static_color_refine = env_bool("BENCH_COLOR_REFINE", true);
    settings.static_backfit = env_bool("BENCH_BACKFIT", false);
    settings.evolve_non_uniform_scale = env_bool("BENCH_NON_UNIFORM", true);
    settings.max_aspect = env_number("BENCH_MAX_ASPECT", 4) as f32;
    settings.use_original_colors = env_bool("BENCH_ORIGINAL_COLORS", false);
    settings.perceptual_scoring = env_bool("BENCH_PERCEPTUAL", true);
    settings.oklab_scoring = env_bool("BENCH_OKLAB", false);
    if settings.oklab_scoring {
        settings.perceptual_scoring = false;
    }
    settings.luma_weight = env_f32("BENCH_LUMA_WEIGHT", 2.0);
    settings.scale_min = env_f32("BENCH_SCALE_MIN", 0.04);
    settings.scale_max = env_f32("BENCH_SCALE_MAX", 3.5);
    settings.shape_resolution = env_number("BENCH_SHAPE_RES", 64);
    settings.evolve_rotation = env_bool("BENCH_ROTATION", true);
    settings.use_min_improvement = true;
    settings.min_improvement = -0.1;
    settings.max_rejections = 40;
    settings.validate().unwrap();

    let mut decoder = VideoProcessor::new_scaled(
        &video,
        &std::env::temp_dir().join("unused_static.mp4"),
        fps,
        settings.max_texture_size,
    )
    .unwrap();
    let size = (decoder.width, decoder.height);
    for _ in 0..skip {
        decoder.next_frame().expect("BENCH_SKIP past end of clip");
    }
    let mut targets = Vec::with_capacity(n_frames);
    for _ in 0..n_frames {
        match decoder.next_frame() {
            Some(f) => targets.push(f),
            None => break,
        }
    }
    assert!(!targets.is_empty(), "no frames decoded");
    let nf = targets.len();

    let (shapes, sources) = crate::io::shape_preprocessor::load_with_sources(
        &shapes_dir,
        settings.shape_resolution,
        settings.use_original_colors,
        2048,
    )
    .unwrap();
    if env_bool("BENCH_HW_AUTO_SCALE", false) {
        let root = sources.first().and_then(|s| s.parent()?.parent());
        if let Some(info) = root.and_then(crate::io::happy_wheels::set_info) {
            let [low, high] = crate::io::happy_wheels::scale_range_for_canvas(
                info.sides,
                [size.0, size.1],
                settings.shape_resolution,
            );
            settings.scale_min = low;
            settings.scale_max = high;
            settings.evolve_non_uniform_scale &= info.shapes;
            settings.use_original_colors = false;
        }
    }
    settings.uniform_brushes = crate::io::happy_wheels::uniform_brushes(&sources);
    let gpu = GpuContext::new(&targets[0], size, &shapes, &settings).unwrap();
    let static_gpu = StaticGpuContext::new(&gpu, &targets, None, &settings).unwrap();

    let variants =
        crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);
    let similar = Some(std::sync::Arc::new(
        crate::algorithm::similar_brushes::similar_brushes(
            &shapes,
            settings.use_original_colors,
            settings.scoring_luma_weight(),
            crate::algorithm::similar_brushes::COUNT,
            |i| variants.as_ref().map_or(i, |v| v.group_of(i as u32)),
        ),
    ));
    let helpers = StaticBrushHelpers { variants, similar };

    let rgb_rmse_pair = |a: &[u8], b: &[u8]| -> f64 {
        let mut sum = 0.0f64;
        let pixels = a.len() / 4;
        for i in 0..pixels {
            let dr = f64::from(a[i * 4]) - f64::from(b[i * 4]);
            let dg = f64::from(a[i * 4 + 1]) - f64::from(b[i * 4 + 1]);
            let db = f64::from(a[i * 4 + 2]) - f64::from(b[i * 4 + 2]);
            sum += (dr * dr + dg * dg + db * db) / 3.0;
        }
        (sum / pixels.max(1) as f64).sqrt()
    };

    let black = vec![0u8; (size.0 * size.1 * 4) as usize];
    let initial_rmse: f64 =
        targets.iter().map(|t| rgb_rmse_pair(&black, t)).sum::<f64>() / nf as f64;

    let started = Instant::now();
    let res = optimize_chunk(&gpu, &static_gpu, &targets, &settings, &helpers, 0, |_, _| {}).unwrap();
    let elapsed_sec = started.elapsed().as_secs_f64();

    let (w, h) = size;
    let mut sum_mse = 0.0f64;
    let mut frame_rmses = Vec::with_capacity(nf);
    for t in 0..nf {
        let rendered = static_gpu.read_frame_rgba(&gpu, t as u32);
        let rmse = rgb_rmse_pair(&rendered, &targets[t]);
        frame_rmses.push(rmse);
        sum_mse += rmse * rmse;
        let img = image::RgbaImage::from_raw(w, h, rendered).unwrap();
        img.save(out_dir.join(format!("frame_{t:05}.png"))).unwrap();
        let timg = image::RgbaImage::from_raw(w, h, targets[t].clone()).unwrap();
        timg.save(out_dir.join(format!("target_{t:05}.png"))).unwrap();
    }
    let rgb_rmse = (sum_mse / nf as f64).sqrt();
    let psnr_db = if rgb_rmse > 1e-6 {
        20.0 * (255.0 / rgb_rmse).log10()
    } else {
        99.9
    };

    let placed = res.shapes.len();
    let total_active_instances: usize = res
        .shapes
        .iter()
        .map(|s| s.alphas.iter().filter(|&&a| a > 0.0).count())
        .sum();
    let mean_active_per_frame = total_active_instances as f64 / nf as f64;
    let duty_cycle_pct = if placed > 0 {
        (total_active_instances as f64 / (placed * nf) as f64) * 100.0
    } else {
        0.0
    };
    let switches_per_frame = res.total_switches as f64 / nf as f64;
    let est_hw_xml_kb = (placed as f64 * 115.0 + res.total_switches as f64 * 40.0) / 1024.0;
    let mut actual_hw_xml_kb = None;
    if let Some(hw_brushes) = crate::io::happy_wheels::brushes(&sources) {
        let hw_frames: Vec<Vec<(u64, CandidateParams)>> = (0..nf)
            .map(|t| {
                res.shapes
                    .iter()
                    .filter_map(|s| {
                        let a = s.alphas[t];
                        (a > 0.0).then_some((s.id, CandidateParams { alpha: a, ..s.params }))
                    })
                    .collect()
            })
            .collect();
        let hw_level = crate::io::happy_wheels::static_level_xml(
            &hw_brushes,
            [w, h],
            hw_frames,
            settings.shape_resolution,
            fps as f64,
        );
        let hw_path = out_dir.join(crate::io::happy_wheels::LEVEL_FILE);
        std::fs::write(&hw_path, &hw_level.xml).unwrap();
        actual_hw_xml_kb = Some(hw_level.xml.len() as f64 / 1024.0);
        println!(
            "HW_LEVEL {} | frames={} letters={} art={} resized={} bytes={} ({:.1} KB)",
            run_name,
            hw_level.frames,
            hw_level.letters,
            hw_level.art,
            hw_level.resized,
            hw_level.xml.len(),
            hw_level.xml.len() as f64 / 1024.0,
        );
    }

    let json = serde_json::json!({
        "run_name": run_name,
        "video": video.file_name().unwrap_or_default().to_string_lossy(),
        "width": w,
        "height": h,
        "frames": nf,
        "fps": fps,
        "num_brushes": shapes.len(),
        "max_shapes": settings.max_shapes,
        "placed_shapes": placed,
        "evolve_opacity": settings.evolve_opacity,
        "opacity_levels": if settings.evolve_opacity { settings.static_opacity_levels } else { 2 },
        "switch_penalty": settings.static_switch_penalty,
        "color_refine": settings.static_color_refine,
        "backfit": settings.static_backfit,
        "non_uniform_scale": settings.evolve_non_uniform_scale,
        "perceptual": settings.perceptual_scoring,
        "oklab": settings.oklab_scoring,
        "initial_rmse": initial_rmse,
        "rgb_rmse": rgb_rmse,
        "psnr_db": psnr_db,
        "scored_error": res.final_mean_error,
        "total_switches": res.total_switches,
        "switches_per_frame": switches_per_frame,
        "mean_active_per_frame": mean_active_per_frame,
        "duty_cycle_pct": duty_cycle_pct,
        "est_hw_xml_kb": est_hw_xml_kb,
        "actual_hw_xml_kb": actual_hw_xml_kb,
        "elapsed_sec": elapsed_sec,
        "frame_rmses": frame_rmses,
    });
    let mut f = std::fs::File::create(out_dir.join("metrics.json")).unwrap();
    writeln!(f, "{}", serde_json::to_string_pretty(&json).unwrap()).unwrap();
    println!(
        "BENCH_RESULT {} | {}x{}x{} | shapes={}/{} | RMSE={:.2} (PSNR={:.2} dB) | sw={} ({:.1}/fr) | active={:.1}/fr (duty {:.1}%) | hw_est={:.1} KB | hw_real={:?} KB | {:.1}s",
        run_name,
        w,
        h,
        nf,
        placed,
        settings.max_shapes,
        rgb_rmse,
        psnr_db,
        res.total_switches,
        switches_per_frame,
        mean_active_per_frame,
        duty_cycle_pct,
        est_hw_xml_kb,
        actual_hw_xml_kb.map(|v| (v * 10.0).round() / 10.0),
        elapsed_sec,
    );
}
