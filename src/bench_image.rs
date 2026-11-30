//! Still-image search comparison: the evolutionary search, the same search
//! with solved colors, and the grid search, each from a blank canvas on the
//! same target and brushes. Records error against solver time and shape count.
//!
//! BENCH_BASE=<folder with settings.toml and shape sets> BENCH_TARGET=<image>
//! BENCH_OUT=<folder> [BENCH_LABEL=<name>] [BENCH_METHODS=evolution,solved,grid]
//! [BENCH_SECONDS=<solver time limit per method>] [BENCH_TAG=<suffix of output names>]
//! [SEARCH_GENERATIONS SEARCH_BATCH SEARCH_SURVIVAL SEARCH_CHILDREN: evolution budget] [HYBRID_SEEDS]
//! [PRIOR_TAU PRIOR_FLOOR: method `prior`, the evolution with brushes picked by color]
//! [GRID_SCALES GRID_ROTATIONS GRID_POINTS GRID_SEEDS GRID_GENERATIONS GRID_CHILDREN]
//! cargo test --release bench_image -- --ignored --nocapture

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use crate::algorithm::grid_search::{GridConfig, GridSearch};
use crate::algorithm::{CandidateGenerator, HillClimber};
use crate::gpu::GpuContext;
use crate::settings::Settings;
use crate::types::StepResult;

const SNAPSHOTS: [u32; 6] = [10, 30, 100, 200, 300, 500];

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// RGB RMSE and the scoring's weighted RMSE, both in 0..255 units.
/// BENCH_SWAP=1: children may swap to a similar brush.
pub(crate) fn similar_from_env(
    shapes: &[crate::types::ShapeLayer],
    settings: &Settings,
    luma_weight: f32,
    variants: &Option<std::sync::Arc<crate::algorithm::brush_variants::BrushVariants>>,
) -> Option<std::sync::Arc<Vec<Vec<u32>>>> {
    (env_or("BENCH_SWAP", 0u32) == 1).then(|| {
        std::sync::Arc::new(crate::algorithm::similar_brushes::similar_brushes(
            shapes,
            settings.use_original_colors,
            luma_weight,
            crate::algorithm::similar_brushes::COUNT,
            |i| variants.as_ref().map_or(i, |v| v.group_of(i as u32)),
        ))
    })
}

/// Row-major f32 weights of a `size` frame from a raw little-endian file.
pub(crate) fn read_importance(path: &std::path::Path, size: (u32, u32)) -> Option<std::sync::Arc<Vec<f32>>> {
    let bytes = std::fs::read(path).ok()?;
    let weights: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    assert_eq!(weights.len(), (size.0 * size.1) as usize, "importance map size of {}", path.display());
    Some(std::sync::Arc::new(weights))
}

/// OKLab of an 8-bit sRGB color.
pub(crate) fn oklab(rgb: [u8; 3]) -> [f64; 3] {
    let lin = rgb.map(|c| {
        let c = f64::from(c) / 255.0;
        if c > 0.04045 { ((c + 0.055) / 1.055).powf(2.4) } else { c / 12.92 }
    });
    let mix = |m: [f64; 3], v: [f64; 3]| m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    let root = [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
    .map(|m| mix(m, lin).cbrt());
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
    .map(|m| mix(m, root))
}

pub(crate) fn errors(canvas: &[u8], target: &[u8], luma_weight: f32, oklab_scoring: bool) -> (f64, f64) {
    let (mut rgb, mut weighted) = (0.0_f64, 0.0_f64);
    for (c, t) in canvas.chunks_exact(4).zip(target.chunks_exact(4)) {
        let d = [0, 1, 2].map(|i| (f64::from(c[i]) - f64::from(t[i])) / 255.0);
        let plain = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        rgb += plain;
        weighted += if oklab_scoring {
            let (a, b) = (oklab([c[0], c[1], c[2]]), oklab([t[0], t[1], t[2]]));
            let d = [0, 1, 2].map(|i| a[i] - b[i]);
            let w = f64::from(luma_weight);
            6.0 * (w * d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (w + 2.0)
        } else if luma_weight <= 0.0 {
            plain
        } else {
            let w = f64::from(luma_weight);
            let y = 0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2];
            let cb = (d[2] - y) / 1.8556;
            let cr = (d[0] - y) / 1.5748;
            3.0 * (w * y * y + cb * cb + cr * cr) / (w + 2.0)
        };
    }
    let pixels = (canvas.len() / 4) as f64;
    (
        (rgb / pixels / 3.0).sqrt() * 255.0,
        (weighted / pixels / 3.0).sqrt() * 255.0,
    )
}

enum Method {
    Evolution(HillClimber, CandidateGenerator),
    Grid(GridSearch, GridConfig),
    /// Evolution whose first population includes the grid's best points.
    Hybrid(GridSearch, CandidateGenerator, rand::rngs::SmallRng),
}

#[test]
#[ignore = "GPU benchmark; needs BENCH_BASE, BENCH_TARGET and BENCH_OUT"]
fn bench_image() {
    let base = PathBuf::from(std::env::var("BENCH_BASE").expect("set BENCH_BASE"));
    let target_path = PathBuf::from(std::env::var("BENCH_TARGET").expect("set BENCH_TARGET"));
    let label: String = env_or("BENCH_LABEL", "run".to_string());
    let out = PathBuf::from(std::env::var("BENCH_OUT").expect("set BENCH_OUT")).join(&label);
    std::fs::create_dir_all(&out).unwrap();
    let methods: String = env_or("BENCH_METHODS", "evolution,solved,grid".to_string());
    let time_limit: f64 = env_or("BENCH_SECONDS", f64::INFINITY);
    let tag: String = env_or("BENCH_TAG", String::new());
    let hybrid_seeds: usize = env_or("HYBRID_SEEDS", 2000);
    let trace = env_or("BENCH_TRACE", 1u32) == 1;

    let settings = Settings::load_or_create(&base.join("settings.toml")).unwrap();
    let settings = Settings {
        num_generations: env_or("SEARCH_GENERATIONS", settings.num_generations),
        batch_size: env_or("SEARCH_BATCH", settings.batch_size),
        survival_rate: env_or("SEARCH_SURVIVAL", settings.survival_rate),
        children_per_parent: env_or("SEARCH_CHILDREN", settings.children_per_parent),
        ..settings
    };
    let luma_weight = settings.scoring_luma_weight();
    let image = image::open(&target_path).unwrap();
    let image = if image.width() > settings.max_texture_size
        || image.height() > settings.max_texture_size
    {
        image.resize(
            settings.max_texture_size,
            settings.max_texture_size,
            image::imageops::FilterType::Triangle,
        )
    } else {
        image
    };
    let target = image.to_rgba8();
    let size = target.dimensions();
    target.save(out.join("target.png")).unwrap();
    let target = target.into_raw();
    let shapes_dir = crate::io::library::shape_root(&base, settings.shape_set.as_deref()).join(
        if settings.use_original_colors {
            "raw_shapes"
        } else {
            "input_shapes"
        },
    );
    let (shapes, sources) = crate::io::shape_preprocessor::load_with_sources(
        &shapes_dir,
        settings.shape_resolution,
        settings.use_original_colors,
        2048,
    )
    .unwrap();
    let variants =
        crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);
    let similar = similar_from_env(&shapes, &settings, luma_weight, &variants);
    eprintln!(
        "{label}: {}x{} target, {} brushes from {}",
        size.0,
        size.1,
        shapes.len(),
        shapes_dir.display()
    );

    let mut summary = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out.parent().unwrap().join("summary.csv"))
        .unwrap();
    for method_name in methods.split(',').map(str::trim) {
        let mut gpu = GpuContext::new(&target, size, &shapes, &settings).unwrap();
        gpu.solve_colors = method_name != "evolution" && !settings.use_original_colors;
        // BENCH_IMPORTANCE: raw f32 map of how much each pixel's error counts;
        // BENCH_MODELS: the app's models folder computes it instead.
        let importance = std::env::var("BENCH_IMPORTANCE")
            .ok()
            .and_then(|path| read_importance(std::path::Path::new(&path), size))
            .or_else(|| {
                let dir = PathBuf::from(std::env::var("BENCH_MODELS").ok()?);
                let mut model = crate::algorithm::importance::ImportanceModel::load(&dir, size, false).unwrap();
                Some(std::sync::Arc::new(model.weights(&target, size).unwrap()))
            });
        if let Some(weights) = &importance {
            gpu.upload_importance(weights);
        }
        let started = Instant::now();
        let mut method = match method_name {
            "evolution" | "solved" | "prior" | "neural" => {
                let mut generator = CandidateGenerator::new(settings.clone(), target.clone(), size);
                generator.set_variants(variants.clone());
                generator.set_importance(importance.clone());
                generator.set_similar(similar.clone());
                if method_name == "prior" {
                    generator.set_color_prior(Some(std::sync::Arc::new(
                        crate::algorithm::color_prior::ColorPrior::new(
                            &shapes,
                            luma_weight,
                            env_or("PRIOR_TAU", crate::algorithm::color_prior::TAU),
                            env_or("PRIOR_FLOOR", crate::algorithm::color_prior::FLOOR),
                        ),
                    )));
                }
                let mut climber = HillClimber::new();
                if method_name == "neural" {
                    let runtime_dir = std::env::var("BENCH_MODELS")
                        .map(PathBuf::from)
                        .unwrap_or_else(|_| base.join("models"));
                    let models_dir = std::env::var("MOBPAINTER_ONNX_DIR")
                        .map(PathBuf::from)
                        .unwrap_or_else(|_| runtime_dir.clone());
                    let def_ncfg = crate::algorithm::NeuralProposalConfig::default();
                    let ncfg = crate::algorithm::NeuralProposalConfig {
                        top_k_peaks: env_or("NEURAL_PEAKS", def_ncfg.top_k_peaks),
                        brushes_per_peak: env_or("NEURAL_BRUSHES", def_ncfg.brushes_per_peak),
                        refine_generations: env_or("NEURAL_GENS", def_ncfg.refine_generations),
                        random_tail: env_or("NEURAL_RANDOM", def_ncfg.random_tail),
                        refine_survivors: env_or("NEURAL_SURVIVORS", def_ncfg.refine_survivors),
                        refine_children_per_parent: env_or(
                            "NEURAL_CHILDREN",
                            def_ncfg.refine_children_per_parent,
                        ),
                        prefer_oklab: settings.oklab_scoring,
                        max_strokes: env_or("NEURAL_STROKES", def_ncfg.max_strokes),
                        island_share: env_or("NEURAL_ISLAND_SHARE", def_ncfg.island_share),
                        refine_step_scale: env_or("NEURAL_STEP", def_ncfg.refine_step_scale),
                        ..def_ncfg
                    };
                    let neural = crate::algorithm::NeuralProposalModel::load(
                        &runtime_dir,
                        &models_dir,
                        size,
                        &shapes,
                        settings.shape_resolution,
                        ncfg,
                    )
                    .expect("load MobPainter ONNX models for `neural` benchmark");
                    climber.set_neural(Some(neural));
                }
                Method::Evolution(climber, generator)
            }
            "grid" | "hybrid" => {
                let config = GridConfig {
                    scales: env_or("GRID_SCALES", GridConfig::default().scales),
                    rotations: env_or("GRID_ROTATIONS", GridConfig::default().rotations),
                    points_per_side: env_or("GRID_POINTS", GridConfig::default().points_per_side),
                    seeds_per_scale: env_or("GRID_SEEDS", GridConfig::default().seeds_per_scale),
                    generations: env_or("GRID_GENERATIONS", GridConfig::default().generations),
                    children: env_or("GRID_CHILDREN", GridConfig::default().children),
                };
                let search = GridSearch::new(&gpu, &settings, &config);
                eprintln!(
                    "  grid: {} points scored in {:.1}s",
                    search.len(),
                    started.elapsed().as_secs_f64()
                );
                if method_name == "grid" {
                    Method::Grid(search, config)
                } else {
                    let mut generator = CandidateGenerator::new(settings.clone(), target.clone(), size);
                    generator.set_variants(variants.clone());
                    generator.set_similar(similar.clone());
                    Method::Hybrid(search, generator, rand::SeedableRng::from_entropy())
                }
            }
            other => panic!("unknown method {other}"),
        };
        let mut solver_seconds = started.elapsed().as_secs_f64();
        eprintln!("  setup {solver_seconds:.2}s");

        let name = format!("{method_name}{tag}");
        let mut csv = std::fs::File::create(out.join(format!("{name}.csv"))).unwrap();
        writeln!(csv, "seconds,shapes,rgb_rmse,weighted_rmse").unwrap();
        let mut shapes_placed = 0u32;
        let mut last = (0.0, 0.0);
        while solver_seconds < time_limit {
            let step_started = Instant::now();
            let result = match &mut method {
                Method::Evolution(climber, generator) => {
                    climber.step(&gpu, generator, &settings)
                }
                Method::Grid(search, config) => search.step(&gpu, &settings, config),
                Method::Hybrid(search, _, _) if search.placed >= settings.max_shapes => {
                    StepResult::Completed
                }
                Method::Hybrid(search, generator, rng) => {
                    let seeds = search.seed_points(hybrid_seeds);
                    match crate::algorithm::hill_climber::evolve_seeded(&gpu, generator, &settings, rng, seeds) {
                        Some((shape, score)) if score < 0.0 && (!settings.use_min_improvement || score < settings.min_improvement) => {
                            search.place(&gpu, &shape).unwrap();
                            StepResult::Accepted(shape)
                        }
                        _ => StepResult::Completed,
                    }
                }
            };
            // Wait for the composite so its GPU time counts toward this step.
            gpu.device.poll(wgpu::Maintain::Wait);
            solver_seconds += step_started.elapsed().as_secs_f64();
            match result {
                StepResult::Accepted(_) => shapes_placed += 1,
                StepResult::Rejected => continue,
                StepResult::Completed => break,
                StepResult::Error(message) => panic!("{message}"),
            }
            // Scoring the canvas on the CPU idles the GPU, which then drops
            // its clocks; BENCH_TRACE=0 scores only the snapshots.
            if trace || SNAPSHOTS.contains(&shapes_placed) {
                let canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
                last = errors(canvas.as_raw(), &target, luma_weight, settings.oklab_scoring);
                writeln!(csv, "{solver_seconds:.3},{shapes_placed},{:.4},{:.4}", last.0, last.1).unwrap();
                if SNAPSHOTS.contains(&shapes_placed) {
                    canvas
                        .save(out.join(format!("{name}_{shapes_placed:04}.png")))
                        .unwrap();
                }
            }
        }
        let canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
        last = errors(canvas.as_raw(), &target, luma_weight, settings.oklab_scoring);
        canvas.save(out.join(format!("{name}_final.png"))).unwrap();
        eprintln!(
            "  {name:9}: {shapes_placed:4} shapes in {solver_seconds:7.1}s | rgb rmse {:.2} weighted {:.2}",
            last.0, last.1
        );
        writeln!(
            summary,
            "{label},{name},{solver_seconds:.2},{shapes_placed},{:.4},{:.4}",
            last.0, last.1
        )
        .unwrap();
    }
}

/// Search quality on frozen canvases: the evolutionary search builds a canvas
/// of BENCH_WARM shapes, then every searcher looks for the next shape on it
/// without placing it. Lower best score = better search.
///
/// GRID_VARIANTS: `points.rotations.scales.seeds.generations.children` list,
/// separated by commas. BENCH_SEARCHES: evolution repeats (default 5).
#[test]
#[ignore = "GPU benchmark; needs BENCH_BASE and BENCH_TARGET"]
fn bench_image_search() {
    use crate::algorithm::hill_climber::evolve_candidates;
    let base = PathBuf::from(std::env::var("BENCH_BASE").expect("set BENCH_BASE"));
    let settings = Settings::load_or_create(&base.join("settings.toml")).unwrap();
    let image = image::open(std::env::var("BENCH_TARGET").expect("set BENCH_TARGET")).unwrap();
    let image = image.resize(
        settings.max_texture_size,
        settings.max_texture_size,
        image::imageops::FilterType::Triangle,
    );
    let target = image.to_rgba8();
    let size = target.dimensions();
    let target = target.into_raw();
    let shapes_dir = crate::io::library::shape_root(&base, settings.shape_set.as_deref()).join(
        if settings.use_original_colors { "raw_shapes" } else { "input_shapes" },
    );
    let (shapes, sources) = crate::io::shape_preprocessor::load_with_sources(
        &shapes_dir,
        settings.shape_resolution,
        settings.use_original_colors,
        2048,
    )
    .unwrap();
    let variants =
        crate::algorithm::brush_variants::BrushVariants::load(&sources, &shapes, &settings);
    let searches: u32 = env_or("BENCH_SEARCHES", 5);
    let variants_list: String = env_or("GRID_VARIANTS", "4.4.7.3.6.16".to_string());
    let mut gpu = GpuContext::new(&target, size, &shapes, &settings).unwrap();
    gpu.solve_colors = !settings.use_original_colors;
    let mut generator = CandidateGenerator::new(settings.clone(), target.clone(), size);
    generator.set_variants(variants);
    let mut climber = HillClimber::new();
    let warm: String = env_or("BENCH_WARM", "30,150".to_string());
    let mut rng = <rand::rngs::SmallRng as rand::SeedableRng>::seed_from_u64(5);
    for warm in warm.split(',').map(|w| w.trim().parse::<u32>().unwrap()) {
        while climber.placed_shapes < warm {
            if let StepResult::Completed = climber.step(&gpu, &mut generator, &settings) {
                break;
            }
        }
        eprintln!("== canvas with {} shapes", climber.placed_shapes);
        let mut scores = Vec::new();
        let started = Instant::now();
        for _ in 0..searches {
            if let Some((_, score)) = evolve_candidates(&gpu, &mut generator, &settings, &mut rng, 1).first() {
                scores.push(*score);
            }
        }
        let mean = scores.iter().sum::<f32>() / scores.len() as f32;
        let best = scores.iter().copied().fold(f32::MAX, f32::min);
        eprintln!(
            "  evolution            : mean {mean:9.2} best {best:9.2} | {:6.0} ms/search",
            started.elapsed().as_secs_f64() * 1e3 / f64::from(searches)
        );
        for variant in variants_list.split(',') {
            let v: Vec<f32> = variant.trim().split('.').map(|x| x.parse().unwrap()).collect();
            let config = GridConfig {
                points_per_side: v[0],
                rotations: v[1] as u32,
                scales: v[2] as u32,
                seeds_per_scale: v[3] as usize,
                generations: v[4] as u32,
                children: v[5] as u32,
            };
            let started = Instant::now();
            let mut search = GridSearch::new(&gpu, &settings, &config);
            let built = started.elapsed().as_secs_f64();
            let started = Instant::now();
            let mut polished = Vec::new();
            for _ in 0..3 {
                if let Some((_, score)) = search.best(&gpu, &settings, &config) {
                    polished.push(score);
                }
            }
            let mean = polished.iter().sum::<f32>() / polished.len() as f32;
            eprintln!(
                "  grid {variant:16}: mean {mean:9.2} grid point {:9.2} | {:9} points, full score {built:5.2}s, polish {:4.0} ms",
                search.best_point_score(),
                search.len(),
                started.elapsed().as_secs_f64() * 1e3 / 3.0
            );
        }
    }
}

/// Cached grid scores against a full rescore after BENCH_STEPS placements.
#[test]
#[ignore = "GPU diagnostic; needs BENCH_BASE and BENCH_TARGET"]
fn bench_grid_staleness() {
    let base = PathBuf::from(std::env::var("BENCH_BASE").expect("set BENCH_BASE"));
    let settings = Settings::load_or_create(&base.join("settings.toml")).unwrap();
    let image = image::open(std::env::var("BENCH_TARGET").expect("set BENCH_TARGET")).unwrap();
    let image = image.resize(
        settings.max_texture_size,
        settings.max_texture_size,
        image::imageops::FilterType::Triangle,
    );
    let target = image.to_rgba8();
    let size = target.dimensions();
    let shapes_dir = crate::io::library::shape_root(&base, settings.shape_set.as_deref()).join(
        if settings.use_original_colors { "raw_shapes" } else { "input_shapes" },
    );
    let (shapes, _) = crate::io::shape_preprocessor::load_with_sources(
        &shapes_dir,
        settings.shape_resolution,
        settings.use_original_colors,
        2048,
    )
    .unwrap();
    let mut gpu = GpuContext::new(target.as_raw(), size, &shapes, &settings).unwrap();
    gpu.solve_colors = !settings.use_original_colors;
    let config = GridConfig::default();
    let mut search = GridSearch::new(&gpu, &settings, &config);
    for _ in 0..env_or("BENCH_STEPS", 40u32) {
        search.step(&gpu, &settings, &config);
    }
    let fresh = GridSearch::new(&gpu, &settings, &config);
    let (mut stale, mut worst) = (0usize, 0.0_f32);
    for (&cached, &now) in search.scores().iter().zip(fresh.scores()) {
        let gap = (cached - now).abs();
        if gap > 1e-3 * now.abs().max(1.0) {
            stale += 1;
            worst = worst.max(gap);
        }
    }
    eprintln!(
        "{} placed: {stale} of {} cached scores stale, worst gap {worst:.3}; best point cached {:.2} fresh {:.2}",
        search.placed,
        fresh.len(),
        search.best_point_score(),
        fresh.best_point_score()
    );
}

/// Predicted gain of each placement against what compositing actually
/// achieved, for the evolutionary and the grid search on their own canvases.
#[test]
#[ignore = "GPU diagnostic; needs BENCH_BASE and BENCH_TARGET"]
fn bench_realized_gain() {
    use crate::algorithm::hill_climber::evolve_candidates;
    let base = PathBuf::from(std::env::var("BENCH_BASE").expect("set BENCH_BASE"));
    let settings = Settings::load_or_create(&base.join("settings.toml")).unwrap();
    let luma_weight = settings.scoring_luma_weight();
    let image = image::open(std::env::var("BENCH_TARGET").expect("set BENCH_TARGET")).unwrap();
    let image = image.resize(
        settings.max_texture_size,
        settings.max_texture_size,
        image::imageops::FilterType::Triangle,
    );
    let target = image.to_rgba8();
    let size = target.dimensions();
    let target = target.into_raw();
    let shapes_dir = crate::io::library::shape_root(&base, settings.shape_set.as_deref()).join(
        if settings.use_original_colors { "raw_shapes" } else { "input_shapes" },
    );
    let (shapes, _) = crate::io::shape_preprocessor::load_with_sources(
        &shapes_dir,
        settings.shape_resolution,
        settings.use_original_colors,
        2048,
    )
    .unwrap();
    // Sum of color_error over the canvas, in the units of a candidate score.
    let total_error = |gpu: &GpuContext| {
        let canvas = crate::io::output::read_canvas_image(gpu).unwrap();
        let (_, weighted) = errors(canvas.as_raw(), &target, luma_weight, settings.oklab_scoring);
        (weighted / 255.0).powi(2) * 3.0 * f64::from(size.0 * size.1)
    };
    let steps: u32 = env_or("BENCH_STEPS", 120);
    for method in ["evolution", "grid"] {
        let mut gpu = GpuContext::new(&target, size, &shapes, &settings).unwrap();
        gpu.solve_colors = !settings.use_original_colors;
        let mut generator = CandidateGenerator::new(settings.clone(), target.clone(), size);
        let config = GridConfig::default();
        let mut grid = (method == "grid").then(|| GridSearch::new(&gpu, &settings, &config));
        let mut rng = <rand::rngs::SmallRng as rand::SeedableRng>::seed_from_u64(9);
        let mut before = total_error(&gpu);
        let mut rows = Vec::new();
        for _ in 0..steps {
            let found = match &mut grid {
                Some(search) => search.best(&gpu, &settings, &config),
                None => evolve_candidates(&gpu, &mut generator, &settings, &mut rng, 1).first().copied(),
            };
            let Some((shape, predicted)) = found else { break };
            if predicted >= settings.min_improvement {
                break;
            }
            match &mut grid {
                // `step` re-runs the search; place exactly this shape instead.
                Some(search) => search.place(&gpu, &shape).unwrap(),
                None => gpu.composite_shape(&shape),
            }
            let after = total_error(&gpu);
            rows.push((f64::from(predicted), after - before, shape.scale));
            before = after;
        }
        for (label, range) in [("first 20", 0..20), ("20..60", 20..60), ("60..", 60..rows.len())] {
            let part = &rows[range.start.min(rows.len())..range.end.min(rows.len())];
            let predicted: f64 = part.iter().map(|r| r.0).sum();
            let realized: f64 = part.iter().map(|r| r.1).sum();
            let scale = part.iter().map(|r| f64::from(r.2)).sum::<f64>() / part.len().max(1) as f64;
            eprintln!(
                "{method:9} {label:8}: predicted {predicted:9.1} realized {realized:9.1} ({:5.1}% of predicted) mean scale {scale:.2}",
                100.0 * realized / predicted
            );
        }
        eprintln!("{method:9} final weighted rmse {:.2}", (before / 3.0 / f64::from(size.0 * size.1)).sqrt() * 255.0);
    }
}
