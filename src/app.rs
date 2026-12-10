// Application struct and main event loop using winit 0.30 ApplicationHandler trait.
//
// The app runs in a single window with two screens:
//   * Screen::Settings    - the egui configuration form (start state)
//   * Screen::Generation  - the live approximation + statistics overlay
//
// Pressing "Start" in the Settings screen loads the chosen media + shapes,
// builds the GPU resources on the already-created device, and switches to the
// Generation screen. The window + surface + egui are shared across both.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::EventLoop;
use winit::keyboard::{Key, NamedKey};
use winit::window::Window;

use crate::algorithm::{CandidateGenerator, HillClimber};
use crate::error::AppError;
use crate::gpu::GpuContext;
use crate::io;
use crate::overlay::OverlayState;
use crate::settings::Settings;
use crate::types::{GenerationState, StepResult};
use crate::ui::{Language, ScreenAction, SettingsScreen};

/// Compute window dimensions that fit within 90% of the display while preserving aspect ratio.
///
/// If the target fits within 90% of the display in both dimensions, the target size is used as-is.
/// Otherwise, the target is scaled down uniformly so that neither dimension exceeds 90% of the
/// corresponding display dimension.
///
/// # Arguments
/// * `target_size` - (width, height) of the target image/video in pixels
/// * `display_size` - (width, height) of the display/monitor in pixels
///
/// # Returns
/// The computed (width, height) for the window, preserving the target's aspect ratio.
pub fn compute_window_size(target_size: (u32, u32), display_size: (u32, u32)) -> (u32, u32) {
    let (tw, th) = target_size;
    let (dw, dh) = display_size;

    // Maximum allowed dimensions: 90% of display
    let max_w = (dw as f64 * 0.9).floor() as u32;
    let max_h = (dh as f64 * 0.9).floor() as u32;

    // If target already fits, use it as-is
    if tw <= max_w && th <= max_h {
        return (tw, th);
    }

    // Scale down preserving aspect ratio
    let scale_x = max_w as f64 / tw as f64;
    let scale_y = max_h as f64 / th as f64;
    let scale = scale_x.min(scale_y);

    let new_w = (tw as f64 * scale).floor() as u32;
    let new_h = (th as f64 * scale).floor() as u32;

    // Ensure at least 1×1
    (new_w.max(1), new_h.max(1))
}

/// Build a surface configuration for the given size/format (device-independent).
fn make_surface_config(
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::SurfaceConfiguration {
    wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: width.max(1),
        height: height.max(1),
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: wgpu::CompositeAlphaMode::Auto,
        view_formats: vec![],
    }
}

/// The two screens the window can display.
enum Screen {
    /// Configuration form (start state).
    Settings(SettingsScreen),
    /// Live generation + overlay.
    Generation(Box<GenerationView>),
}

struct GenerationView {
    gpu: Arc<GpuContext>,
    overlay: OverlayState,
    latest: Arc<Mutex<OverlayState>>,
    worker: std::thread::JoinHandle<()>,
    settings: Settings,
    last_metrics: (Instant, u64, u64),
    rate: f64,
    evaluation_percent: f64,
    source_name: String,
    panel_visible: bool,
}
impl GenerationView {
    fn start(mut generation: GenerationContext, window: Arc<Window>) -> Self {
        let gpu = generation.gpu.clone();
        let overlay = generation.overlay.clone();
        let latest = Arc::new(Mutex::new(overlay.clone()));
        let published = latest.clone();
        let settings = generation.settings.clone();
        let source_name = generation
            .source_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let worker = std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if generation.static_first_frame.is_some() {
                    generation.run_static_screen_video(&window, &published);
                    *published.lock().unwrap() = generation.overlay.clone();
                    return;
                }
                while generation.gpu.control.checkpoint() {
                    if generation
                        .gpu
                        .control
                        .snapshot
                        .swap(false, Ordering::Relaxed)
                    {
                        generation.snapshot();
                    }
                    // The UI's Pause button sets this before setting `paused`,
                    // so the worker handles it before it goes to sleep. The
                    // method sets `paused = true` itself once encoding is done
                    // (or fails), so pause always eventually takes effect.
                    if generation
                        .gpu
                        .control
                        .partial_video_requested
                        .swap(false, Ordering::Relaxed)
                    {
                        generation.save_partial_video_and_scene_snapshot(&window, Vec::new());
                        *published.lock().unwrap() = generation.overlay.clone();
                        continue;
                    }
                    generation.run_generation_step(&window);
                    generation.overlay.placed_shapes = generation
                        .video_pipeline
                        .as_ref()
                        .map(|p| p.shapes.len() as u32)
                        .unwrap_or(generation.climber.placed_shapes);
                    *published.lock().unwrap() = generation.overlay.clone();
                    if generation.climber.state == GenerationState::Completed {
                        break;
                    }
                    if crate::monitor::available_memory() < 256 * 1024 * 1024 {
                        panic!("Generation stopped: less than 256 MiB free RAM / Генерация остановлена: мало памяти");
                    }
                }
            }));
            if let Err(error) = outcome {
                let message = error
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| error.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "Generation worker failed".into());
                generation.overlay.add_notification(message, 3600.0, true);
            }
            *published.lock().unwrap() = generation.overlay.clone();
        });
        Self {
            gpu,
            overlay,
            latest,
            worker,
            settings,
            last_metrics: (Instant::now(), 0, 0),
            rate: 0.0,
            evaluation_percent: 0.0,
            source_name,
            panel_visible: true,
        }
    }
    fn snapshot(&self) {
        let result = crate::io::output::save_canvas_png(
            &self.gpu,
            &crate::io::media_loader::get_base_dir().join("output"),
            &crate::io::output::snapshot_filename(),
        );
        let (message, error) = match result {
            Ok(path) => (format!("Saved / Сохранено: {}", path.display()), false),
            Err(e) => (e.to_string(), true),
        };
        self.latest
            .lock()
            .unwrap()
            .add_notification(message, 15.0, error);
    }
    fn render_controls(
        &mut self,
        ctx: &egui::Context,
        active_gpu: &str,
        metrics: crate::monitor::Sample,
    ) {
        let control = self.gpu.control.clone();
        let elapsed = self.last_metrics.0.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            let count = control.evaluated.load(Ordering::Relaxed);
            let ns = control.evaluation_ns.load(Ordering::Relaxed);
            self.rate = count.saturating_sub(self.last_metrics.1) as f64 / elapsed;
            self.evaluation_percent =
                (ns.saturating_sub(self.last_metrics.2) as f64 / 1e9 / elapsed * 100.0)
                    .clamp(0.0, 100.0);
            self.last_metrics = (Instant::now(), count, ns);
        }
        let lang = self.overlay.language;
        self.overlay.placed_shapes = control.placed.load(Ordering::Relaxed) as u32;
        if !self.panel_visible {
            egui::Area::new(egui::Id::new("show_generation_controls"))
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-10.0, 10.0))
                .show(ctx, |ui| {
                    if ui
                        .button(lang.t("Show panel · H", "Показать панель · H"))
                        .clicked()
                    {
                        self.panel_visible = true;
                    }
                });
            return;
        }
        egui::SidePanel::right("generation_controls")
            .default_width(330.0).min_width(260.0).max_width(440.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false])
                    .max_height((ui.available_height() - 78.0).max(40.0))
                    .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading(lang.t("Progress", "Ход работы"));
                    if ui.small_button(lang.t("Hide · H", "Скрыть · H")).clicked() { self.panel_visible = false; }
                });
                ui.label(&self.source_name);
                if let Some(st) = &self.overlay.static_screen {
                    stat_row(
                        ui,
                        lang.t("Mode", "Режим"),
                        lang.t("Static Screen", "Статический экран").into(),
                    );
                    stat_row(
                        ui,
                        lang.t("Chunk", "Блок"),
                        format!(
                            "#{} ({} {})",
                            st.chunk_index,
                            st.chunk_frames,
                            lang.t("frames", "кадров")
                        ),
                    );
                    let avg_sw = if st.chunk_frames > 0 {
                        st.total_switches as f64 / st.chunk_frames as f64
                    } else {
                        0.0
                    };
                    stat_row(
                        ui,
                        lang.t("Switches", "Переключений"),
                        format!("{} ({:.1}/{})", st.total_switches, avg_sw, lang.t("fr", "кадр")),
                    );
                    stat_row(
                        ui,
                        lang.t("Mean frame error", "Ср. ошибка кадра"),
                        format!("{:.1}", st.mean_error),
                    );
                }
                stat_row(ui, lang.t("Shapes", "Фигур"), self.overlay.placed_shapes.to_string());
                let current = control.search_generation.load(Ordering::Relaxed);
                let total = control.search_total.load(Ordering::Relaxed).max(1);
                ui.add(egui::ProgressBar::new(current as f32 / total as f32).text(format!("{}: {current} / {total}", lang.t("Current search", "Текущий поиск"))));
                ui.small(lang.t("One search places at most one shape. The last pass evaluates the final offspring.", "Один поиск добавляет не более одной фигуры. Последний проход оценивает итоговое поколение."));
                let rejected = control.rejections.load(Ordering::Relaxed);
                stat_row(ui, lang.t("Rejected searches in a row", "Отклонено поисков подряд"), format!("{rejected} / {}", self.settings.max_rejections));
                // Every search starts with no best yet; the row stays so nothing below moves.
                let best = f32::from_bits(control.best_score.load(Ordering::Relaxed));
                stat_row(ui, lang.t("Best delta (negative improves)", "Лучшее изменение ошибки (минус - улучшение)"), if best.is_finite() { format!("{best:.3}") } else { "-".into() });
                if self.settings.use_min_improvement { stat_row(ui, lang.t("Acceptance threshold", "Порог принятия"), format!("{:.3}", self.settings.min_improvement)); }
                ui.separator();
                self.brush_rows(ui);
                ui.separator();
                ui.label(format!("GPU: {active_gpu}"));
                let percent = |v: Option<f64>| {
                    v.map(|n| format!("{n:.1}%"))
                        .unwrap_or_else(|| lang.t("unavailable", "нет данных").into())
                };
                let mib = |v: Option<u64>| {
                    v.map(|n| format!("{:.0} MiB", n as f64 / 1048576.0))
                        .unwrap_or_else(|| lang.t("unavailable", "нет данных").into())
                };
                stat_row(ui, "CPU", percent(metrics.cpu_percent));
                stat_row(ui, "RAM", mib(metrics.ram_bytes));
                stat_row(
                    ui,
                    lang.t(
                        "GPU process (busiest engine)",
                        "GPU приложения (самый занятый движок)"
                    ),
                    percent(metrics.gpu_percent),
                )
                .on_hover_text(&metrics.gpu_engine);
                stat_row(
                    ui,
                    lang.t(
                        "Process dedicated GPU memory",
                        "Выделенная GPU-память приложения"
                    ),
                    mib(metrics.gpu_memory_bytes),
                );
                stat_row(
                    ui,
                    lang.t("Candidates / second", "Кандидатов / секунду"),
                    format!("{:.0}", self.rate),
                );
                stat_row(
                    ui,
                    lang.t(
                        "Time in GPU evaluation + transfers + wait",
                        "Время на GPU-оценку + передачу + ожидание"
                    ),
                    format!("{:.1}%", self.evaluation_percent),
                );
                stat_row(
                    ui,
                    lang.t(
                        "Evolution generations evaluated (total)",
                        "Вычислено поколений (всего)"
                    ),
                    control.generations.load(Ordering::Relaxed).to_string(),
                );
                ui.small(lang.t(
                    "OS counters: once per second. Evaluation time is not GPU utilization.",
                    "Системные счётчики: раз в секунду. Время оценки - не загрузка GPU.",
                ));
                });
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    let paused = control.paused.load(Ordering::Relaxed);
                    let (pause, resume) = (lang.t("Pause", "Пауза"), lang.t("Resume", "Продолжить"));
                    // Sized for the longer caption, so toggling never rewraps the row.
                    let width = [pause, resume]
                        .map(|text| {
                            ui.fonts(|f| f.layout_no_wrap(text.into(), egui::TextStyle::Button.resolve(ui.style()), egui::Color32::WHITE).size().x)
                        })
                        .into_iter()
                        .fold(0.0, f32::max)
                        + 2.0 * ui.spacing().button_padding.x;
                    if ui
                        .add_enabled(
                            !self.worker.is_finished(),
                            egui::Button::new(if paused { resume } else { pause })
                                .min_size(egui::vec2(width, 0.0)),
                        )
                        .clicked()
                    {
                        if paused {
                            // Resume is instant: nothing to encode first.
                            control.paused.store(false, Ordering::Relaxed);
                        } else if self.overlay.is_video {
                            // Pause-on-video asks the worker to make a partial
                            // MP4 (and a scene snapshot when `export_scene` is
                            // on) from everything committed so far, then
                            // auto-pause. The worker clears the flag; the
                            // paused state is set by the worker once encoding
                            // is done so progress isn't frozen mid-ffmpeg.
                            control
                                .partial_video_requested
                                .store(true, Ordering::Relaxed);
                        } else {
                            control.paused.store(true, Ordering::Relaxed);
                        }
                    }
                    if ui.button(lang.t("Snapshot", "Снимок")).clicked() {
                        self.snapshot();
                    }
                    if ui
                        .button(lang.t("Stop / Settings", "Остановить / Настройки"))
                        .clicked()
                    {
                        control.cancelled.store(true, Ordering::Relaxed);
                    }
                });
                if control.cancelled.load(Ordering::Relaxed) {
                    ui.label(lang.t("Stopping…", "Остановка…"));
                } else if self.worker.is_finished() {
                    ui.label(lang.t("Processing finished", "Обработка завершена"));
                }
            });
    }

    /// The brush report block: a row per loaded brush up to `SHOWN_BRUSHES`,
    /// then one for the rest, so its height stays the same for the whole run.
    fn brush_rows(&self, ui: &mut egui::Ui) {
        const SHOWN_BRUSHES: usize = 6;
        let lang = self.overlay.language;
        ui.label(lang.t("Brushes: shapes · visible share", "Кисти: фигур · видимая доля"));
        if self.overlay.is_video {
            ui.small(lang.t(
                "Per keyframe on average, over all keyframes so far.",
                "В среднем на кадр, по всем готовым кадрам.",
            ));
        }
        let value = |shapes: f64, share: f64| {
            let shapes = if self.overlay.is_video { format!("{shapes:.1}") } else { format!("{shapes:.0}") };
            format!("{shapes} · {:.1}%", share * 100.0)
        };
        let rows = &self.overlay.brushes;
        for i in 0..self.overlay.brush_kinds.min(SHOWN_BRUSHES) {
            match rows.get(i) {
                Some(row) => stat_row(ui, &row.name, value(row.shapes, row.share)),
                None => stat_row(ui, "", String::new()),
            };
        }
        if self.overlay.brush_kinds > SHOWN_BRUSHES {
            let rest = rows.get(SHOWN_BRUSHES..).unwrap_or_default();
            stat_row(
                ui,
                lang.t("Others", "Остальные"),
                value(rest.iter().fold(0.0, |s, r| s + r.shapes), rest.iter().fold(0.0, |s, r| s + r.share)),
            );
        }
    }
}
/// Width of the progress panel's value column.
const VALUE_WIDTH: f32 = 104.0;

/// A panel row: the label wraps beside a fixed-width value column, so a
/// changing value never rewraps it and moves the rows below.
fn stat_row(ui: &mut egui::Ui, label: &str, value: String) -> egui::Response {
    ui.horizontal_top(|ui| {
        let width = (ui.available_width() - VALUE_WIDTH - ui.spacing().item_spacing.x).max(0.0);
        ui.allocate_ui(egui::vec2(width, 0.0), |ui| {
            ui.set_min_width(width);
            ui.add(egui::Label::new(label).wrap());
        });
        ui.allocate_ui_with_layout(
            egui::vec2(VALUE_WIDTH, 0.0),
            egui::Layout::right_to_left(egui::Align::Min),
            |ui| ui.add(egui::Label::new(value).extend()),
        );
    })
    .response
}

impl Drop for GenerationView {
    fn drop(&mut self) {
        self.gpu.control.cancelled.store(true, Ordering::Relaxed);
    }
}

/// All state that only exists while generation is running.
pub struct GenerationContext {
    pub gpu: Arc<GpuContext>,
    pub climber: HillClimber,
    pub generator: CandidateGenerator,
    pub overlay: OverlayState,
    pub settings: Settings,
    pub source_path: PathBuf,
    pub output_folder: PathBuf,
    auto_saved: bool,
    pub video_pipeline: Option<crate::algorithm::VideoPipeline>,
    pub video_decoder: Option<crate::io::video::VideoProcessor>,
    /// Index of the next output frame file (video PNG sequence).
    output_frame_index: u64,
    /// First output frame this run makes.
    first_new_frame: u64,
    /// The final MP4 starts at `first_new_frame` instead of the lowest frame on disk.
    new_part_only: bool,
    /// The current keyframe was restored from a scene and is already saved.
    skip_keyframe_output: bool,
    base_dir: PathBuf,
    scene_writer: Option<io::scene::SceneWriter>,
    image_scene_shapes: Vec<(u64, crate::types::CandidateParams)>,
    /// Per-brush alpha masks for the visibility scans of `efficient_figure_usage`
    /// and the brush report. Built once so the scans touch only CPU.
    shape_masks: Vec<crate::algorithm::visibility::AlphaMask>,
    /// The image's current canvas, or every video keyframe so far.
    brush_tally: io::brush_report::BrushTally,
    brush_report_at: Instant,
    /// Vanilla color variants of the loaded mobs, for every frame's generator.
    variants: Option<Arc<crate::algorithm::brush_variants::BrushVariants>>,
    /// Brush pick weights by color, for every frame's generator.
    color_prior: Option<Arc<crate::algorithm::color_prior::ColorPrior>>,
    /// Look-alike brushes a child may swap to, for every frame's generator.
    similar: Option<Arc<Vec<Vec<u32>>>>,
    /// Weights every keyframe's error by where a viewer looks.
    importance: Option<crate::algorithm::importance::ImportanceModel>,
    /// Captured (downscaled) frames for the image-mode progress GIF.
    gif_frames: Vec<image::RgbaImage>,
    /// Placed-shape count at which the next GIF frame should be captured.
    gif_next_capture: u32,
    /// Placed-shape interval between GIF captures.
    gif_capture_stride: u32,
    /// When `Some`, video runs in Static Screen mode starting from this first decoded frame.
    static_first_frame: Option<Vec<u8>>,
}

/// The remembered scene folder when it belongs to this video, or an error
/// saying why that scene can't continue at `keyframe`.
fn resumable_scene(
    base_dir: &std::path::Path,
    media_path: &std::path::Path,
    canvas: (u32, u32),
    sources: &[PathBuf],
    settings: &Settings,
    keyframe: u64,
) -> Result<Option<PathBuf>, AppError> {
    let Some(folder) = crate::ui::settings_screen::last_scene_folder(base_dir).filter(|f| f.is_dir()) else {
        return Ok(None);
    };
    let Ok(manifest) = io::scene::read_manifest(&folder) else {
        return Ok(None);
    };
    let source_name = media_path.file_name().unwrap_or_default().to_string_lossy();
    if !manifest.is_video || manifest.source_name != source_name {
        return Ok(None);
    }
    let names: Vec<String> = sources
        .iter()
        .map(|p| p.file_name().unwrap_or_default().to_string_lossy().into_owned())
        .collect();
    let output_fps = settings.target_fps as f64 * (settings.interpolation_steps as f64 + 1.0);
    io::resume::check_scene_match(&manifest, &source_name, canvas, &names, settings.interpolation_steps, output_fps, keyframe)
        .map_err(|why| AppError::Resume(format!("{why} ({})", folder.display())))?;
    Ok(Some(folder))
}

/// Holds all shared application state and the active screen.
pub struct App {
    /// Shared GPU device (cloned into GpuContext on Start).
    device: Arc<wgpu::Device>,
    /// Shared GPU queue.
    queue: Arc<wgpu::Queue>,
    /// The wgpu surface for presenting frames.
    surface: wgpu::Surface<'static>,
    /// Surface texture format.
    surface_format: wgpu::TextureFormat,
    /// The winit window (Arc for wgpu surface compatibility).
    window: Arc<Window>,
    /// egui winit integration state.
    egui_state: egui_winit::State,
    /// egui wgpu renderer.
    egui_renderer: egui_wgpu::Renderer,
    /// egui context.
    egui_ctx: egui::Context,
    /// Base directory (for shapes, output, presets).
    base_dir: PathBuf,
    /// Output folder.
    output_folder: PathBuf,
    /// Active screen.
    screen: Screen,
    /// Frame timing for FPS calculation.
    frame_times: Vec<Instant>,
    active_gpu: String,
    available_gpus: Vec<String>,
    monitor: crate::monitor::Monitor,
    pending_exit: bool,
    next_redraw: Option<Instant>,
    repaint_delay: Duration,
    occluded: bool,
}

impl App {
    /// Create a new App starting on the Settings screen.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface: wgpu::Surface<'static>,
        surface_format: wgpu::TextureFormat,
        window: Arc<Window>,
        egui_state: egui_winit::State,
        egui_renderer: egui_wgpu::Renderer,
        egui_ctx: egui::Context,
        base_dir: PathBuf,
        settings: Settings,
        language: Language,
        active_gpu: String,
        available_gpus: Vec<String>,
    ) -> Self {
        // Configure the surface for the initial (settings) window size.
        let size = window.inner_size();
        surface.configure(
            &device,
            &make_surface_config(size.width, size.height, surface_format),
        );

        let mut settings_screen = SettingsScreen::new(&base_dir, settings, language);
        settings_screen.active_gpu = active_gpu.clone();
        settings_screen.available_gpus = available_gpus.clone();
        settings_screen.shape_layer_limit = (device.limits().max_texture_array_layers as usize).min(2048);
        settings_screen.render_gpu = Some((device.clone(), queue.clone()));
        settings_screen.dialog_owner = dialog_owner(&window);
        let output_folder = base_dir.join("output");

        Self {
            device,
            queue,
            surface,
            surface_format,
            window,
            egui_state,
            egui_renderer,
            egui_ctx,
            base_dir,
            output_folder,
            screen: Screen::Settings(settings_screen),
            frame_times: Vec::with_capacity(60),
            active_gpu,
            available_gpus,
            monitor: crate::monitor::Monitor::new(),
            pending_exit: false,
            next_redraw: Some(Instant::now()),
            repaint_delay: Duration::ZERO,
            occluded: false,
        }
    }

    /// Run the application event loop. Consumes self and the event loop.
    pub fn run(self, event_loop: EventLoop<()>) {
        let mut app_handler = AppHandler { app: Some(self) };
        event_loop.run_app(&mut app_handler).unwrap();
    }

    /// Compute rolling average FPS from recent frame times.
    fn compute_fps(&mut self) -> f32 {
        let now = Instant::now();
        self.frame_times.push(now);
        if self.frame_times.len() > 60 {
            self.frame_times.remove(0);
        }
        if self.frame_times.len() < 2 {
            return 0.0;
        }
        let oldest = self.frame_times[0];
        let elapsed = now.duration_since(oldest).as_secs_f32();
        if elapsed > 0.0 {
            (self.frame_times.len() - 1) as f32 / elapsed
        } else {
            0.0
        }
    }

    /// Reconfigure the surface for a new size.
    fn reconfigure_surface(&self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface.configure(
            &self.device,
            &make_surface_config(width, height, self.surface_format),
        );
    }

    /// Transition from Settings to Generation: load media + shapes, build GPU
    /// resources on the shared device, and assemble the GenerationContext.
    fn begin_generation(
        &mut self,
        media_path: PathBuf,
        settings: Settings,
        language: Language,
        start: io::resume::StartRequest,
    ) -> Result<GenerationContext, AppError> {
        // 1. Load the target frame (image, or first frame of a video).
        settings.validate()?;
        if settings.max_texture_size > self.device.limits().max_texture_dimension_2d
            || settings.shape_resolution > self.device.limits().max_texture_dimension_2d
        {
            return Err(AppError::GpuInit(
                "Requested resolution exceeds this GPU's limit / Разрешение превышает предел GPU"
                    .into(),
            ));
        }
        let is_video = io::media_loader::is_video_path(&media_path);
        let is_static_screen = is_video && settings.video_mode == crate::settings::VideoMode::StaticScreen;
        let start = if is_video { start } else { io::resume::StartRequest::default() };
        let stride = if is_static_screen { 1 } else { settings.interpolation_steps as u64 + 1 };
        let output_fps = settings.target_fps as f64 * stride as f64;
        let keyframe = io::resume::resume_keyframe(start.point, output_fps, stride);
        let mut video_decoder = if is_video {
            Some(crate::io::video::VideoProcessor::new_scaled_from(
                &media_path,
                &self.output_folder.join("result.mp4"),
                settings.target_fps,
                settings.max_texture_size,
                keyframe / stride,
            )?)
        } else {
            None
        };
        let (target_data, target_size) = if let Some(decoder) = &mut video_decoder {
            let data = decoder
                .next_frame()
                .ok_or_else(|| AppError::Ffmpeg("Cannot decode first frame".into()))?;
            (data, (decoder.width, decoder.height))
        } else {
            let img = io::shape_conversion::open_bounded(
                &media_path,
                crate::monitor::available_memory() / 3,
            )
            .map_err(|e| AppError::GpuInit(e.to_string()))?;
            let img = if img.width() > settings.max_texture_size
                || img.height() > settings.max_texture_size
            {
                img.resize(
                    settings.max_texture_size,
                    settings.max_texture_size,
                    image::imageops::FilterType::Triangle,
                )
            } else {
                img
            };
            let rgba = img.to_rgba8();
            let size = rgba.dimensions();
            (rgba.into_raw(), size)
        };
        log::info!(
            "Media loaded: {}x{}, is_video={}",
            target_size.0,
            target_size.1,
            is_video
        );

        // 2. Compute target preview window size (applied only after loading
        //    succeeds, and never forcing a surface size before the OS actually
        //    resizes the window).
        let display_size = self
            .window
            .current_monitor()
            .map(|m| {
                let s = m.size();
                (s.width, s.height)
            })
            .unwrap_or((1920, 1080));
        // Leave room for controls even when processing a tiny image, retaining aspect ratio.
        let preview_scale = (900.0 / target_size.0 as f64)
            .max(650.0 / target_size.1 as f64)
            .max(1.0);
        let win_size = compute_window_size(
            (
                (target_size.0 as f64 * preview_scale) as u32,
                (target_size.1 as f64 * preview_scale) as u32,
            ),
            display_size,
        );

        // 3. Load and preprocess shapes (raw_shapes/ keeps original colors).
        let preserve_color = settings.use_original_colors;
        let shapes_folder = io::library::shape_dir(
            &self.base_dir,
            settings.shape_set.as_deref(),
            preserve_color,
        );
        log::info!(
            "Loading shapes from '{}' (original colors: {})",
            shapes_folder.display(),
            settings.use_original_colors
        );
        let shape_count = std::fs::read_dir(&shapes_folder)
            .map_err(|_| AppError::NoShapes {
                path: shapes_folder.clone(),
            })?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(io::media_loader::is_supported_image_extension)
                        .unwrap_or(false)
            })
            .count()
            .min(self.device.limits().max_texture_array_layers as usize)
            .min(2048);
        crate::gpu::safety::validate(
            &settings,
            &self.device.limits(),
            target_size,
            shape_count as u32,
            is_video,
        )?;
        let (mut shapes, mut shape_sources) = io::shape_preprocessor::load_with_sources(
            &shapes_folder,
            settings.shape_resolution,
            preserve_color,
            shape_count,
        )?;
        // Each shape occupies one layer of a GPU texture array, so the count is
        // hard-bounded by the device's `max_texture_array_layers`. Clamp here to
        // avoid a device error when more brushes were prepared than the GPU can
        // hold as array layers.
        let max_layers = self.device.limits().max_texture_array_layers as usize;
        if shapes.len() > max_layers {
            log::warn!(
                "Loaded {} shapes but GPU supports only {} texture array layers; \
                 using the first {}.",
                shapes.len(),
                max_layers,
                max_layers
            );
            shapes.truncate(max_layers);
            shape_sources.truncate(max_layers);
        }
        let settings = Settings {
            uniform_brushes: crate::io::happy_wheels::uniform_brushes(&shape_sources),
            ..settings
        };
        io::shape_preprocessor::check_vram_budget(
            settings.shape_resolution,
            shapes.len() as u32,
            settings.vram_budget_mb,
        )?;
        log::info!("Loaded {} shape(s)", shapes.len());

        // 4. Build GPU resources on the shared device.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let gpu_result = GpuContext::new_from_device(
            self.device.clone(),
            self.queue.clone(),
            self.surface_format,
            &target_data,
            target_size,
            &shapes,
            &settings,
        );
        self.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        if let Some(error) = validation.or(memory) {
            return Err(AppError::GpuInit(error.to_string()));
        }
        let mut gpu = gpu_result?;
        let use_grid = settings.grid_search
            && !settings.use_original_colors
            && shapes.len() <= crate::algorithm::grid_search::MAX_BRUSHES;
        if settings.grid_search && !use_grid {
            log::info!(
                "Grid search needs at most {} tinted brushes; using the evolution",
                crate::algorithm::grid_search::MAX_BRUSHES
            );
        }
        // New tinted shapes take the color (and, with evolving opacity, the
        // alpha) that fits the target best under them; the grid relies on it.
        gpu.solve_colors = !settings.use_original_colors;
        let gpu = Arc::new(gpu);

        // 5. Algorithm components.
        let mut climber = HillClimber::new();
        climber.use_grid = use_grid;
        // The networks were trained on BT.709 and OKLab error maps only.
        let scoring_fits = settings.perceptual_scoring || settings.oklab_scoring;
        let models_dir = self.base_dir.join("models");
        let allpainter_present =
            crate::algorithm::NeuralProposalModel::allpainter_present(&models_dir);
        // Only AllPainter has learned tinted brushes and non-uniform scaling.
        let colors_fit = settings.use_original_colors || allpainter_present;
        let uses_mobpainter = settings.use_original_colors
            && crate::io::mob_library::scene_mapping(&shape_sources)
                .is_ok_and(|rows| rows.iter().all(|row| !row["entity_type"].is_null()));
        let stretch_conflict =
            settings.evolve_non_uniform_scale && (uses_mobpainter || !allpainter_present);
        if settings.neural_proposals && stretch_conflict {
            log::info!("MobPainter does not support non-uniform scale; using the evolution");
        }
        if !is_static_screen
            && settings.neural_proposals
            && colors_fit
            && scoring_fits
            && !use_grid
            && !stretch_conflict
        {
            if crate::algorithm::NeuralProposalModel::models_present(&models_dir) {
                let ncfg = crate::algorithm::NeuralProposalConfig {
                    prefer_oklab: settings.oklab_scoring,
                    tinted: !settings.use_original_colors,
                    ..Default::default()
                };
                match crate::algorithm::NeuralProposalModel::load(
                    &models_dir,
                    &models_dir,
                    target_size,
                    &shapes,
                    &shape_sources,
                    settings.shape_resolution,
                    ncfg,
                ) {
                    Ok(neural) => {
                        log::info!(
                            "MobPainter {} neural proposals active ({} brushes, oklab_model={})",
                            neural.family_name(),
                            neural.num_brushes(),
                            neural.uses_oklab_model()
                        );
                        climber.set_neural(Some(neural));
                    }
                    Err(error) => {
                        log::warn!("MobPainter unavailable, using classic evolution: {error}");
                    }
                }
            }
        }
        let variants =
            crate::algorithm::brush_variants::BrushVariants::load(&shape_sources, &shapes, &settings);
        let static_first_frame = is_static_screen.then(|| target_data.clone());
        let mut generator = CandidateGenerator::new(settings.clone(), target_data, target_size);
        generator.set_variants(variants.clone());
        let luma_weight = settings.scoring_luma_weight();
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
        generator.set_color_prior(color_prior.clone());
        generator.set_similar(similar.clone());
        let mut overlay = OverlayState::with_language(settings.max_shapes, is_video, language);
        let mut importance = None;
        if settings.importance_map {
            let models = self.base_dir.join("models");
            match crate::algorithm::importance::ImportanceModel::load(&models, target_size, is_video) {
                Ok(model) => importance = Some(model),
                Err(error) => {
                    log::warn!("Importance map unavailable: {error}");
                    overlay.add_notification(
                        language.t("Importance map unavailable (models/ folder)", "Карта важности недоступна (папка models/)").to_string(),
                        8.0,
                        true,
                    );
                }
            }
        }
        apply_importance(&mut importance, &gpu, &mut generator);
        let brush_tally = io::brush_report::BrushTally::new(&shape_sources);
        overlay.brush_kinds = brush_tally.len();

        let resumable = if !is_static_screen
            && start.point != io::resume::StartPoint::Beginning
            && settings.export_scene
        {
            resumable_scene(&self.base_dir, &media_path, target_size, &shape_sources, &settings, keyframe)?
        } else {
            None
        };
        let mut restored = None;
        let scene_writer = if let Some(folder) = &resumable {
            let manifest = io::scene::read_manifest(folder)?;
            let keep = keyframe - manifest.first_output_frame + 1;
            let (writer, last) =
                io::scene::SceneWriter::resume(folder, keep, settings.shape_resolution)?;
            log::info!("Resuming scene {} after its frame {keyframe}", folder.display());
            restored = Some(last);
            Some(writer)
        } else if settings.export_scene {
            let fps = video_decoder.as_ref().map(|d| d.fps * stride as f64).unwrap_or(1.0);
            Some(io::scene::SceneWriter::new(
                &self.output_folder,
                &media_path,
                target_size,
                fps,
                is_video,
                &settings,
                &shapes,
                &shape_sources,
                &io::scene::SceneMeta {
                    brush_folder: shapes_folder.clone(),
                    first_output_frame: keyframe,
                    start_seconds: keyframe as f64 / output_fps,
                },
            )?)
        } else {
            None
        };
        if let (true, Some(writer)) = (is_video, &scene_writer) {
            crate::ui::settings_screen::remember_last_scene(&self.base_dir, writer.folder());
        }

        let video_pipeline = (is_video && !is_static_screen).then(|| {
            let mut pipeline = crate::algorithm::VideoPipeline::new();
            pipeline.use_grid = use_grid;
            pipeline.use_flow = true;
            pipeline.swap_weak = settings.swap_weak;
            pipeline.set_optical_flow(crate::algorithm::optical_flow::OpticalFlow::from_models(
                &self.base_dir.join("models"),
            ));
            match restored.take() {
                Some(shapes) => pipeline.restore(
                    shapes,
                    ((keyframe / stride) as u32).max(1),
                    generator.target_pixels(),
                    target_size,
                ),
                None => pipeline.set_first_keyframe(generator.target_pixels(), target_size),
            }
            pipeline
        });
        let resumed = is_video && resumable.is_some();
        if resumed {
            // The kept keyframe is already on disk; its run continues with the next one.
            video_pipeline.as_ref().unwrap().rebuild_canvas(&gpu);
            climber.placed_shapes = settings.max_shapes;
        }
        if is_static_screen {
            overlay.static_screen = Some(crate::overlay::state::StaticScreenStatus {
                chunk_index: 1,
                chunk_frames: 0,
                preview_frame: 0,
                total_switches: 0,
                mean_error: 0.0,
            });
        }
        overlay.frame_number = (keyframe / stride) as u32;
        let first_new_frame = keyframe + resumed as u64;
        let ctx = GenerationContext {
            gpu,
            climber,
            generator,
            overlay,
            settings: settings.clone(),
            source_path: media_path.clone(),
            output_folder: self.output_folder.clone(),
            auto_saved: false,
            video_pipeline,
            video_decoder,
            output_frame_index: first_new_frame,
            first_new_frame,
            new_part_only: start.new_part_only,
            skip_keyframe_output: resumed,
            base_dir: self.base_dir.clone(),
            scene_writer,
            image_scene_shapes: Vec::new(),
            shape_masks: crate::algorithm::visibility::build_masks(&shapes, settings.shape_resolution),
            brush_tally,
            brush_report_at: Instant::now(),
            variants,
            color_prior,
            similar,
            importance,
            gif_frames: Vec::new(),
            // Spread ~gif_frames captures across the placement process. Only
            // collect for image mode when the toggle is on.
            gif_next_capture: if !is_video && settings.save_progress_gif {
                (settings.max_shapes / settings.gif_frames.max(1)).max(1)
            } else {
                u32::MAX
            },
            gif_capture_stride: (settings.max_shapes / settings.gif_frames.max(1)).max(1),
            static_first_frame,
        };

        // 6. Video decoder setup.
        if is_video {
            let removed = if start.point == io::resume::StartPoint::Beginning {
                io::output::clean_frame_sequence(&self.output_folder)
            } else {
                io::resume::delete_frames_from(&self.output_folder, first_new_frame)
            };
            if removed > 0 {
                log::info!(
                    "Removed {} leftover frame_*.png file(s) from a previous run",
                    removed
                );
            }
        }

        if !self.window.is_maximized() {
            let _ = self
                .window
                .request_inner_size(winit::dpi::PhysicalSize::new(win_size.0, win_size.1));
        }
        // Reconfigure to the window's *actual* size right now; if the OS applies
        // `request_inner_size` asynchronously, `WindowEvent::Resized` will
        // reconfigure again to match the new size.
        let actual = self.window.inner_size();
        self.reconfigure_surface(actual.width, actual.height);

        self.window
            .set_title("TeekasFigure - Running  (Space: pause, S: snapshot, Esc: settings)");
        Ok(ctx)
    }

    /// Render a frame for whichever screen is active.
    fn render_frame(&mut self) {
        // Retry transient surface failures even if the settings UI was idle.
        self.repaint_delay = Duration::from_millis(250);
        if self.occluded
            || self.window.inner_size().width == 0
            || self.window.inner_size().height == 0
        {
            return;
        }
        let fps = self.compute_fps();
        if let Screen::Generation(ref mut g) = self.screen {
            if let Ok(latest) = g.latest.lock() {
                g.overlay = latest.clone();
            }
            g.overlay.fps = fps;
            g.overlay.placed_shapes = g.gpu.control.placed.load(Ordering::Relaxed) as u32;
        }

        // Acquire surface texture.
        let surface_texture = match self.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost) => {
                let size = self.window.inner_size();
                self.reconfigure_surface(size.width, size.height);
                return;
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                log::error!("Out of GPU memory for surface texture");
                return;
            }
            Err(e) => {
                log::warn!("Surface texture error: {:?}", e);
                return;
            }
        };

        let surf_size = surface_texture.texture.size();
        let win_size = self.window.inner_size();
        if surf_size.width != win_size.width || surf_size.height != win_size.height {
            drop(surface_texture);
            self.reconfigure_surface(win_size.width, win_size.height);
            self.window.request_redraw();
            return;
        }
        let surf_w = surf_size.width.max(1) as f32;
        let surf_h = surf_size.height.max(1) as f32;

        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Frame Encoder"),
            });

        // Run egui for the active screen, capturing any requested action.
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let ctx = self.egui_ctx.clone();
        let mut start_request: Option<(PathBuf, Settings, Language, io::resume::StartRequest)> = None;
        let mut canvas_rect = None;
        let full_output = ctx.run(raw_input, |ectx| match &mut self.screen {
            Screen::Settings(s) => {
                if let ScreenAction::Start {
                    media_path,
                    settings,
                    language,
                    start,
                } = s.render(ectx)
                {
                    start_request = Some((media_path, settings, language, start));
                }
            }
            Screen::Generation(g) => {
                g.render_controls(ectx, &self.active_gpu, self.monitor.sample());
                canvas_rect = Some(ectx.available_rect());
                g.overlay.render(ectx);
            }
        });
        self.repaint_delay = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|viewport| viewport.repaint_delay)
            .unwrap_or(Duration::MAX);

        // Background: blit the canvas (generation) or clear to dark (settings).
        match &self.screen {
            Screen::Generation(g) => {
                let rect = canvas_rect.expect("Generation canvas layout");
                let ppp = full_output.pixels_per_point;
                let x = (rect.min.x * ppp).clamp(0.0, (surf_w - 1.0).max(0.0));
                let y = (rect.min.y * ppp).clamp(0.0, (surf_h - 1.0).max(0.0));
                let w = (rect.width() * ppp).clamp(0.0, surf_w - x);
                let h = (rect.height() * ppp).clamp(0.0, surf_h - y);
                g.gpu
                    .blit_canvas_to_surface(&mut encoder, &surface_view, [x, y, w, h]);
            }
            Screen::Settings(_) => {
                let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Settings Clear Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.05,
                                g: 0.06,
                                b: 0.09,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
        }

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [surf_size.width.max(1), surf_size.height.max(1)],
            pixels_per_point: full_output.pixels_per_point,
        };

        for (id, image_delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, image_delta);
        }

        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        {
            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut render_pass = render_pass.forget_lifetime();
            self.egui_renderer
                .render(&mut render_pass, &paint_jobs, &screen_descriptor);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        surface_texture.present();

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        // Handle a Start request after rendering (so the settings screen exists
        // when we need to report errors).
        if let Some((media_path, settings, language, start)) = start_request {
            match self.begin_generation(media_path, settings, language, start) {
                Ok(gen) => {
                    self.frame_times.clear();
                    self.screen = Screen::Generation(Box::new(GenerationView::start(
                        gen,
                        self.window.clone(),
                    )));
                }
                Err(e) => {
                    log::error!("Failed to start generation: {}", e);
                    if let Screen::Settings(s) = &mut self.screen {
                        s.set_status(format!("{}", e), true);
                    }
                }
            }
        }
    }
}

impl GenerationContext {
    /// Run the entire video in Static Screen mode: stream chunks, optimize stationary
    /// shapes with per-frame opacity schedules on GPU, live-loop preview, save PNGs + scene,
    /// and encode the final MP4.
    fn run_static_screen_video(
        &mut self,
        window: &Window,
        published: &Arc<Mutex<OverlayState>>,
    ) {
        use crate::algorithm::static_screen::{
            optimize_chunk, ChunkReader, StaticBrushHelpers,
        };
        use crate::gpu::static_pipeline::{self, StaticGpuContext};

        let Some(first_frame) = self.static_first_frame.take() else {
            return;
        };
        let limits = self.gpu.device.limits();
        let max_vram_frames = static_pipeline::max_chunk_frames(
            self.gpu.canvas_size,
            self.settings.vram_budget_mb,
            limits.max_storage_buffer_binding_size,
            limits.max_compute_workgroups_per_dimension,
            self.importance.is_some(),
        );
        let mut reader = ChunkReader::new(
            first_frame,
            self.gpu.canvas_size,
            &self.settings,
            max_vram_frames,
        );
        let helpers = StaticBrushHelpers {
            variants: self.variants.clone(),
            similar: self.similar.clone(),
        };

        if let Err(e) = std::fs::create_dir_all(&self.output_folder) {
            self.overlay
                .add_notification(format!("Output folder error: {e}"), 3600.0, true);
            return;
        }

        let mut next_shape_id = 0u64;
        let mut chunk_index = 0u32;

        loop {
            if !self.gpu.control.checkpoint() {
                return;
            }
            let targets = reader.next_chunk(|| {
                self.video_decoder
                    .as_mut()
                    .and_then(|decoder| decoder.next_frame())
            });
            if targets.is_empty() {
                break;
            }
            chunk_index = chunk_index.saturating_add(1);
            let chunk_len = targets.len() as u32;
            log::info!(
                "Static Screen chunk #{chunk_index}: {chunk_len} frame(s), max_shapes={}",
                self.settings.max_shapes
            );
            window.set_title(&format!(
                "TeekasFigure - Static Screen Chunk #{chunk_index} ({chunk_len} frames)"
            ));

            // Compute per-frame importance weights if importance map is enabled.
            let importance_maps = if let Some(ref mut imp_model) = self.importance {
                let mut maps = Vec::with_capacity(targets.len());
                let mut failed = false;
                for frame in &targets {
                    if !self.gpu.control.checkpoint() {
                        return;
                    }
                    match imp_model.weights(frame, self.gpu.canvas_size) {
                        Ok(w) => maps.push(w),
                        Err(err) => {
                            log::warn!("Importance map failed for chunk: {err}");
                            failed = true;
                            break;
                        }
                    }
                }
                if failed {
                    self.importance = None;
                    None
                } else {
                    Some(maps)
                }
            } else {
                None
            };

            let static_gpu = match StaticGpuContext::new(
                &self.gpu,
                &targets,
                importance_maps.as_deref(),
                &self.settings,
            ) {
                Ok(ctx) => ctx,
                Err(e) => {
                    log::error!("StaticGpuContext init failed: {e}");
                    self.overlay
                        .add_notification(format!("GPU error: {e}"), 3600.0, true);
                    return;
                }
            };

            self.gpu.control.placed.store(0, Ordering::Relaxed);
            self.gpu.control.rejections.store(0, Ordering::Relaxed);
            self.overlay.placed_shapes = 0;
            self.overlay.static_screen = Some(crate::overlay::state::StaticScreenStatus {
                chunk_index,
                chunk_frames: chunk_len,
                preview_frame: 0,
                total_switches: 0,
                mean_error: 0.0,
            });
            *published.lock().unwrap() = self.overlay.clone();

            let gpu_arc = self.gpu.clone();
            let settings = self.settings.clone();
            let result = match optimize_chunk(
                &gpu_arc,
                &static_gpu,
                &targets,
                &settings,
                &helpers,
                next_shape_id,
                |progress, shapes| {
                    self.overlay.placed_shapes = progress.placed_shapes;
                    self.overlay.frame_number = progress.preview_frame;
                    self.overlay.static_screen = Some(crate::overlay::state::StaticScreenStatus {
                        chunk_index,
                        chunk_frames: progress.chunk_frames,
                        preview_frame: progress.preview_frame,
                        total_switches: progress.total_switches,
                        mean_error: progress.mean_frame_error,
                    });
                    if gpu_arc.control.partial_video_requested.swap(false, Ordering::Relaxed) {
                        self.save_static_partial(window, &static_gpu, shapes, targets.len());
                    }
                    *published.lock().unwrap() = self.overlay.clone();
                },
            ) {
                Ok(res) => res,
                Err(e) => {
                    log::error!("Static Screen chunk #{chunk_index} failed: {e}");
                    self.overlay
                        .add_notification(format!("Static Screen error: {e}"), 3600.0, true);
                    return;
                }
            };

            if !self.gpu.control.checkpoint() {
                return;
            }

            log::info!(
                "Static Screen chunk #{chunk_index} done: {} shapes, {} switches, mean_err={:.2}",
                result.shapes.len(),
                result.total_switches,
                result.final_mean_error
            );

            // Persist all frames of this chunk to disk (PNG sequence) and SceneWriter.
            for t in 0..targets.len() {
                if !self.gpu.control.checkpoint() {
                    return;
                }
                let frame_shapes =
                    match self.save_static_frame(&static_gpu, &result.shapes, t, self.output_frame_index) {
                        Ok(shapes) => shapes,
                        Err(e) => {
                            self.overlay.add_notification(e, 3600.0, true);
                            return;
                        }
                    };
                self.output_frame_index = self
                    .output_frame_index
                    .checked_add(1)
                    .expect("Video frame index overflow");

                if let Some(writer) = &mut self.scene_writer {
                    if let Err(err) = writer.write_frame(frame_shapes.iter().copied()) {
                        self.scene_failure(err);
                        return;
                    }
                }
                let params_only: Vec<_> = frame_shapes.iter().map(|(_, p)| *p).collect();
                self.brush_tally
                    .add_frame(self.gpu.canvas_size, &self.shape_masks, &params_only);
            }
            self.overlay.brushes = self.brush_tally.rows();
            *published.lock().unwrap() = self.overlay.clone();

            next_shape_id = next_shape_id.saturating_add(result.shapes.len() as u64);

            if self
                .gpu
                .control
                .partial_video_requested
                .swap(false, Ordering::Relaxed)
            {
                self.save_partial_video_and_scene_snapshot(window, Vec::new());
                *published.lock().unwrap() = self.overlay.clone();
            }
        }

        if self.gpu.control.checkpoint() {
            self.finalize_video(window);
        }
    }

    /// Saves chunk frame `t` as `frame_<index>.png` and returns the shapes visible in it.
    fn save_static_frame(
        &self,
        static_gpu: &crate::gpu::static_pipeline::StaticGpuContext,
        shapes: &[crate::algorithm::static_screen::StaticShape],
        t: usize,
        index: u64,
    ) -> Result<io::scene::Shapes, String> {
        let (w, h) = self.gpu.canvas_size;
        let rgba = static_gpu.read_frame_rgba(&self.gpu, t as u32);
        let img = image::RgbaImage::from_raw(w, h, rgba)
            .ok_or_else(|| "Failed to build output RGBA image".to_string())?;
        img.save(self.output_folder.join(format!("frame_{index:05}.png")))
            .map_err(|e| format!("Save stopped: {e}"))?;
        Ok(shapes
            .iter()
            .filter_map(|s| {
                let a = s.alphas[t];
                (a > 0.0).then_some((s.id, crate::types::CandidateParams { alpha: a, ..s.params }))
            })
            .collect())
    }

    /// Partial export in the middle of a Static Screen chunk: the chunk's frames as
    /// they look with the shapes placed so far follow the committed ones. They are
    /// written past `output_frame_index` and removed again, since the chunk goes on.
    fn save_static_partial(
        &mut self,
        window: &Window,
        static_gpu: &crate::gpu::static_pipeline::StaticGpuContext,
        shapes: &[crate::algorithm::static_screen::StaticShape],
        chunk_frames: usize,
    ) {
        let mut pending = Vec::with_capacity(chunk_frames);
        for t in 0..chunk_frames {
            match self.save_static_frame(static_gpu, shapes, t, self.output_frame_index + t as u64) {
                Ok(frame) => pending.push(frame),
                Err(e) => {
                    self.overlay.add_notification(e, 20.0, true);
                    break;
                }
            }
        }
        self.save_partial_video_and_scene_snapshot(window, pending);
        io::resume::delete_frames_from(&self.output_folder, self.output_frame_index);
    }

    /// Execute generation iterations for the current frame.
    fn run_generation_step(&mut self, window: &Window) {
        if self.climber.state != GenerationState::Running {
            return;
        }
        let mutations_per_frame = self.settings.mutations_per_frame;
        let mut accepted_count = 0u32;
        let max_attempts = mutations_per_frame.saturating_mul(100);
        let slice_started = Instant::now();
        let mut attempts = 0u32;

        while accepted_count < mutations_per_frame && attempts < max_attempts {
            if !self.gpu.control.checkpoint() {
                return;
            }
            if slice_started.elapsed().as_millis() >= 20 && attempts > 0 {
                break;
            }
            match &self.video_pipeline {
                Some(pipeline) => pipeline.limit_dyed(&mut self.generator),
                None => self.generator.limit_dyed(self.image_scene_shapes.iter().map(|(_, p)| p)),
            }
            let result = self
                .climber
                .step(&self.gpu, &mut self.generator, &self.settings);
            attempts += 1;
            if !self.gpu.control.checkpoint() {
                return;
            }

            match result {
                StepResult::Accepted(candidate) => {
                    accepted_count += 1;
                    if let Some(ref mut pipeline) = self.video_pipeline {
                        pipeline.record_placed_shape(candidate);
                    } else {
                        // The brush report, pruning, scene export and the
                        // recolored-mob limit all read the shape list.
                        self.image_scene_shapes
                            .push((self.image_scene_shapes.len() as u64, candidate));
                    }
                    if self.climber.placed_shapes <= 5 {
                        log::info!(
                            "Shape #{}: pos=({:.0},{:.0}) scale={:.3} color=({:.2},{:.2},{:.2}) alpha={:.2}",
                            self.climber.placed_shapes, candidate.x, candidate.y,
                            candidate.scale, candidate.r, candidate.g, candidate.b, candidate.alpha
                        );
                    }
                }
                StepResult::Rejected => {}
                StepResult::Completed => {
                    self.auto_save_on_completion(window);
                    break;
                }
                StepResult::Error(msg) => {
                    log::error!("Generation step error: {}", msg);
                    self.overlay
                        .add_notification(format!("Generation error: {}", msg), 5.0, true);
                    break;
                }
            }
        }

        self.maybe_capture_gif_frame();
        if self.video_pipeline.is_none() && self.brush_report_at.elapsed() >= Duration::from_secs(1) {
            self.count_image_brushes();
        }
    }

    /// The brush report of the image's current canvas.
    fn count_image_brushes(&mut self) {
        let shapes: Vec<_> = self.image_scene_shapes.iter().map(|(_, p)| *p).collect();
        self.brush_tally.clear();
        self.brush_tally.add_frame(self.gpu.canvas_size, &self.shape_masks, &shapes);
        self.overlay.brushes = self.brush_tally.rows();
        self.brush_report_at = Instant::now();
    }

    /// Writes `<source>_brushes.txt` next to the result.
    fn save_brush_report(&mut self) {
        let stem = self.source_path.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
        let path = self.output_folder.join(format!("{stem}_brushes.txt"));
        let source = self.source_path.file_name().unwrap_or_default().to_string_lossy();
        if let Err(e) = self.brush_tally.save(&path, &source, self.overlay.language, self.overlay.is_video) {
            log::error!("Brush report failed: {e}");
            self.overlay
                .add_notification(format!("Brush report failed: {e}"), 15.0, true);
        }
    }

    /// Capture a downscaled canvas frame for the progress GIF when the next
    /// placed-shape threshold is reached (no-op unless enabled in image mode).
    fn maybe_capture_gif_frame(&mut self) {
        if !self.settings.save_progress_gif
            || self.overlay.is_video
            || self.gif_frames.len() >= self.settings.gif_frames as usize
            || self.climber.placed_shapes < self.gif_next_capture
        {
            return;
        }
        match io::output::read_canvas_image(&self.gpu) {
            Ok(img) => {
                let img = io::output::downscale_to_width(img, self.settings.gif_max_width);
                if img.as_raw().len() as u64 * 3 > crate::monitor::available_memory() {
                    self.settings.save_progress_gif = false;
                    self.gif_next_capture = u32::MAX;
                    self.overlay.add_notification(
                        "GIF capture stopped: low RAM / Захват GIF остановлен: мало памяти".into(),
                        30.0,
                        true,
                    );
                    return;
                }
                self.gif_frames.push(img);
            }
            Err(e) => log::warn!("Progress GIF frame capture failed: {}", e),
        }
        self.gif_next_capture = self
            .gif_next_capture
            .saturating_add(self.gif_capture_stride.max(1));
    }

    /// Auto-save the canvas when generation completes (max_shapes reached).
    fn auto_save_on_completion(&mut self, window: &Window) {
        if !self.gpu.control.checkpoint() {
            return;
        }
        if self.auto_saved {
            return;
        }

        if self.overlay.is_video {
            self.handle_video_frame_complete(window);
            return;
        }

        // Prune fully covered shapes before persisting anything: the saved PNG,
        // the scene.json and the progress GIF all pick up the pruned-and-regrown
        // state, so a Minecraft export never ships mobs that nothing can see.
        if self.settings.efficient_figure_usage {
            let removed = self.prune_image_shapes_and_regrow(3);
            if removed > 0 {
                log::info!(
                    "efficient_figure_usage: pruned {} hidden shape(s) before image save",
                    removed
                );
            }
        }

        self.auto_saved = true;
        window.set_title("TeekasFigure - Completed");
        self.count_image_brushes();
        self.save_brush_report();

        let filename = io::output::completion_filename(&self.source_path);
        match io::output::save_canvas_png(&self.gpu, &self.output_folder, &filename) {
            Ok(path) => {
                log::info!("Auto-save on completion: {}", path.display());
                self.overlay.add_notification(
                    format!("Completed! Saved: {}", filename),
                    5.0,
                    false,
                );
            }
            Err(e) => {
                log::error!("Auto-save failed: {}", e);
                self.overlay
                    .add_notification(format!("Auto-save failed: {}", e), 5.0, true);
            }
        }

        if let Some(writer) = &mut self.scene_writer {
            if let Err(e) = writer.write_frame(self.image_scene_shapes.iter().copied()) {
                self.scene_failure(e);
                return;
            }
        }
        self.finish_scene();
        self.save_progress_gif_if_enabled();
    }

    /// Image-mode counterpart of `VideoPipeline::prune_hidden_and_regrow`.
    /// After the hill climber has filled the canvas, drop shapes that are
    /// fully covered by later shapes and evolve new ones to take their slots,
    /// repeating until stable or `max_passes` passes have run. Returns the
    /// total number of shapes removed across all passes.
    fn prune_image_shapes_and_regrow(&mut self, max_passes: u32) -> u32 {
        use crate::algorithm::hill_climber::evolve_best_candidate;
        use rand::rngs::SmallRng;
        use rand::SeedableRng;

        let mut rng = SmallRng::from_entropy();
        let mut total_removed: u32 = 0;

        for pass in 0..max_passes {
            if !self.gpu.control.checkpoint() {
                break;
            }
            let removed = self.remove_hidden_image_shapes();
            if removed == 0 {
                break;
            }
            total_removed = total_removed.saturating_add(removed);

            let floor = if pass > 0 {
                crate::algorithm::visibility::regrowth_floor(&self.gpu, self.generator.target_pixels(), &self.settings)
            } else {
                None
            };
            // Evolve a replacement per freed slot. Each winner is composited
            // and appended immediately so the next replacement targets the
            // next-worst remaining gap.
            for _ in 0..removed {
                if !self.gpu.control.checkpoint() {
                    return total_removed;
                }
                self.generator
                    .limit_dyed(self.image_scene_shapes.iter().map(|(_, p)| p));
                let best = match self.climber.neural_mut() {
                    Some(neural) => crate::algorithm::hill_climber::evolve_neural_candidates(
                        &self.gpu,
                        &mut self.generator,
                        &self.settings,
                        &mut rng,
                        neural,
                        1,
                        &[],
                    )
                    .into_iter()
                    .next(),
                    None => evolve_best_candidate(
                        &self.gpu,
                        &mut self.generator,
                        &self.settings,
                        &mut rng,
                    ),
                };
                let Some((candidate, score)) = best else {
                    break;
                };
                self.gpu.composite_shape(&candidate);
                // Pruning leaves gaps, so the count may be an id still in use.
                let id = self.image_scene_shapes.iter().map(|(id, _)| id + 1).max().unwrap_or(0);
                self.image_scene_shapes.push((id, candidate));
                self.gpu.control.placed.store(
                    self.image_scene_shapes.len() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                if floor.is_some_and(|floor| score > floor) {
                    // No more regrowth, but nothing the last shapes hid may stay.
                    return total_removed.saturating_add(self.remove_hidden_image_shapes());
                }
            }
        }
        total_removed
    }

    /// Drop every image shape fully covered by later ones and rebuild the
    /// canvas without them. Returns how many were dropped.
    fn remove_hidden_image_shapes(&mut self) -> u32 {
        let params: Vec<_> = self
            .image_scene_shapes
            .iter()
            .map(|(_, p)| *p)
            .collect();
        let hidden = crate::algorithm::visibility::find_hidden_shapes(
            self.gpu.canvas_size,
            &self.shape_masks,
            &params,
            4,
        );
        if hidden.is_empty() {
            return 0;
        }
        // Hidden indices are top-to-bottom, so removing in that order never
        // shifts the earlier ones.
        for &i in &hidden {
            self.image_scene_shapes.remove(i);
        }

        // Rebuild the canvas so the evolution evaluates against the right
        // context - without the holes the removed shapes used to fill.
        self.gpu.clear_canvas();
        for (_, p) in &self.image_scene_shapes {
            self.gpu.composite_shape(p);
        }
        self.gpu.control.placed.store(
            self.image_scene_shapes.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        hidden.len() as u32
    }

    fn scene_failure(&mut self, error: AppError) {
        log::error!("{error}");
        self.overlay
            .add_notification(error.to_string(), 3600.0, true);
        self.climber.state = GenerationState::Completed;
        self.auto_saved = true;
        // Drop writes an incomplete manifest with the successfully saved count.
        self.scene_writer = None;
    }

    fn finish_scene(&mut self) {
        if let Some(mut writer) = self.scene_writer.take() {
            match writer.finish() {
                Ok(path) => {
                    if self.overlay.is_video {
                        crate::ui::settings_screen::remember_last_scene(&self.base_dir, &path);
                    }
                    self.overlay.add_notification(
                        format!("Scene / Раскладка: {}", path.display()),
                        3600.0,
                        false,
                    );
                    if let Some((level, stats)) = writer.happy_wheels_level() {
                        self.overlay.add_notification(
                            format!(
                                "Happy Wheels: {} ({} frames / кадров, {} letters or shapes / букв или фигур, {} resized / подогнано по размеру, {} of {} art shapes / из {} фигур-арта)",
                                level.display(),
                                stats.frames,
                                stats.letters,
                                stats.resized,
                                stats.art,
                                io::happy_wheels::ART_LIMIT,
                                io::happy_wheels::ART_LIMIT,
                            ),
                            3600.0,
                            stats.resized > 0 || stats.art > io::happy_wheels::ART_LIMIT,
                        );
                    }
                }
                Err(error) => self.scene_failure(error),
            }
        }
    }

    /// Assemble and save the progress GIF (image mode) if enabled and frames
    /// were captured. Captures one final frame of the completed canvas first.
    fn save_progress_gif_if_enabled(&mut self) {
        if !self.settings.save_progress_gif {
            return;
        }
        // Always include the finished canvas as the last frame.
        if let Ok(img) = io::output::read_canvas_image(&self.gpu) {
            self.gif_frames.push(io::output::downscale_to_width(
                img,
                self.settings.gif_max_width,
            ));
        }
        if self.gif_frames.is_empty() {
            return;
        }
        let gif_name = io::output::process_gif_filename(&self.source_path);
        match io::output::save_progress_gif_cancellable(
            &self.gif_frames,
            &self.output_folder,
            &gif_name,
            self.settings.gif_fps,
            Some(&self.gpu.control.cancelled),
        ) {
            Ok(path) => {
                log::info!(
                    "Saved progress GIF ({} frames): {}",
                    self.gif_frames.len(),
                    path.display()
                );
                self.overlay
                    .add_notification(format!("Saved GIF: {}", gif_name), 6.0, false);
            }
            Err(e) => {
                log::error!("Progress GIF save failed: {}", e);
                self.overlay
                    .add_notification(format!("GIF save failed: {}", e), 6.0, true);
            }
        }
        // Free the captured frames now that the GIF is written.
        self.gif_frames = Vec::new();
    }

    /// Handle video frame completion: save current frame, advance to next.
    fn handle_video_frame_complete(&mut self, window: &Window) {
        // Hand the loaded MobPainter session from frame-0's climber over to
        // VideoPipeline so pruning, regrowth, and scene-cut refills on all
        // subsequent keyframes reuse the same DirectML engine with zero extra VRAM.
        if let (Some(pipeline), Some(neural)) =
            (self.video_pipeline.as_mut(), self.climber.take_neural())
        {
            pipeline.set_neural(Some(neural));
        }

        if !std::mem::take(&mut self.skip_keyframe_output) {
            if !self.write_keyframe_output() {
                return;
            }
        }
        self.load_next_keyframe(window);
    }

    /// Prunes, interpolates and saves the keyframe just finished; false when
    /// the run stopped.
    fn write_keyframe_output(&mut self) -> bool {
        // After the keyframe has been laid down but before anything about this
        // frame reaches disk, strip shapes that are fully hidden behind later
        // ones and evolve replacements. Hidden mobs in a Minecraft scene are
        // the clearest win: they consume the per-frame playback budget while
        // contributing nothing to the picture. New replacements inherit the
        // just-born fade-in, so they slide into the next interpolation window
        // cleanly instead of popping.
        if self.settings.efficient_figure_usage {
            if let Some(pipeline) = self.video_pipeline.as_mut() {
                let removed = pipeline.prune_hidden_and_regrow(
                    &self.gpu,
                    &mut self.generator,
                    &self.settings,
                    &self.shape_masks,
                    3,
                );
                if removed > 0 {
                    log::info!(
                        "efficient_figure_usage: pruned {} hidden shape(s) on frame {}",
                        removed,
                        self.overlay.frame_number
                    );
                }
            }
        }

        // Render interpolated frames between the previous and current keyframe.
        let interp = self.settings.interpolation_steps;
        if interp > 0 && self.video_pipeline.as_ref().is_some_and(|p| p.frame_index > 0) {
            if self.video_pipeline.is_some() {
                for step in 1..=interp {
                    if !self.gpu.control.checkpoint() {
                        return false;
                    }
                    let t = step as f32 / (interp as f32 + 1.0);
                    self.video_pipeline
                        .as_ref()
                        .unwrap()
                        .render_interpolated_frame(&self.gpu, t);
                    let inter_filename = format!("frame_{:05}.png", self.output_frame_index);
                    self.output_frame_index = self
                        .output_frame_index
                        .checked_add(1)
                        .expect("Video frame index overflow");
                    if let Err(e) =
                        io::output::save_canvas_png(&self.gpu, &self.output_folder, &inter_filename)
                    {
                        self.overlay
                            .add_notification(format!("Save stopped: {e}"), 3600.0, true);
                        self.climber.state = GenerationState::Completed;
                        return false;
                    } else {
                        log::debug!("Saved interpolated frame: {}", inter_filename);
                    }
                    if let Some(writer) = &mut self.scene_writer {
                        if let Err(error) = writer.write_frame(
                            self.video_pipeline.as_ref().unwrap().interpolated_shapes(t),
                        ) {
                            self.scene_failure(error);
                            return false;
                        }
                    }
                }
                self.video_pipeline
                    .as_ref()
                    .unwrap()
                    .rebuild_canvas(&self.gpu);
            }
        }

        let frame_num = self.overlay.frame_number;
        log::info!(
            "Frame {} complete with {} shapes in pipeline",
            frame_num,
            self.video_pipeline
                .as_ref()
                .map(|p| p.shapes.len())
                .unwrap_or(0)
        );
        let filename = format!("frame_{:05}.png", self.output_frame_index);
        self.output_frame_index = self
            .output_frame_index
            .checked_add(1)
            .expect("Video frame index overflow");
        match io::output::save_canvas_png(&self.gpu, &self.output_folder, &filename) {
            Ok(path) => log::info!("Saved video keyframe: {}", path.display()),
            Err(e) => {
                self.overlay
                    .add_notification(format!("Save stopped: {e}"), 3600.0, true);
                self.climber.state = GenerationState::Completed;
                return false;
            }
        }

        if let (Some(writer), Some(pipeline)) = (&mut self.scene_writer, &self.video_pipeline) {
            if let Err(error) = writer.write_frame(pipeline.shapes.iter().map(|s| (s.id, s.params)))
            {
                self.scene_failure(error);
                return false;
            }
        }
        if let Some(pipeline) = &self.video_pipeline {
            let shapes: Vec<_> = pipeline.shapes.iter().map(|s| s.params).collect();
            self.brush_tally.add_frame(self.gpu.canvas_size, &self.shape_masks, &shapes);
            self.overlay.brushes = self.brush_tally.rows();
        }

        true
    }

    /// Loads the next source frame and adapts the shapes to it, or finishes the video.
    fn load_next_keyframe(&mut self, window: &Window) {
        let frame_num = self.overlay.frame_number;
        if let Some(ref mut decoder) = self.video_decoder {
            if let Some(frame_data) = decoder.next_frame() {
                self.gpu.queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &self.gpu.target,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &frame_data,
                    wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * self.gpu.canvas_size.0),
                        rows_per_image: Some(self.gpu.canvas_size.1),
                    },
                    wgpu::Extent3d {
                        width: self.gpu.canvas_size.0,
                        height: self.gpu.canvas_size.1,
                        depth_or_array_layers: 1,
                    },
                );

                self.generator = CandidateGenerator::new(
                    self.settings.clone(),
                    frame_data,
                    self.gpu.canvas_size,
                );
                self.generator.set_variants(self.variants.clone());
                self.generator.set_color_prior(self.color_prior.clone());
                self.generator.set_similar(self.similar.clone());
                apply_importance(&mut self.importance, &self.gpu, &mut self.generator);

                if let Some(ref mut pipeline) = self.video_pipeline {
                    if !(pipeline.shapes.is_empty() && self.generator.empty_canvas_is_solution()) {
                        let before = pipeline.shapes.len();
                        let dead = pipeline.adapt_to_new_frame(
                            &self.gpu,
                            &mut self.generator,
                            &self.settings,
                            &self.shape_masks,
                        );
                        // After adapting/replacing existing shapes, grow the
                        // population toward max_shapes so new content appearing in
                        // later frames actually gets represented (the frame may have
                        // started nearly empty - e.g. a black opening frame - and
                        // would otherwise stay frozen at a handful of shapes for the
                        // whole clip).
                        if !self.gpu.control.checkpoint() {
                            return;
                        }
                        let grown = pipeline.grow_population(
                            &self.gpu,
                            &mut self.generator,
                            &self.settings,
                        );
                        let swapped = pipeline.swap_weakest(
                            &self.gpu,
                            &mut self.generator,
                            &self.settings,
                        );
                        log::info!(
                        "Frame {}: adapted {} shapes, {} died (scene change), {} grown, {} swapped, {} total",
                        frame_num + 1,
                        before,
                        dead,
                        grown,
                        swapped,
                        pipeline.shapes.len()
                    );
                        pipeline.rebuild_canvas(&self.gpu);
                    }
                }

                // Video growth is handled by the pipeline above. Mark the climber
                // full so its next step Completes and simply advances to the next frame.
                self.climber = HillClimber::new();
                self.climber.placed_shapes = self.settings.max_shapes;
                if let Some(ref pipeline) = self.video_pipeline {
                    log::info!(
                        "Frame {}: {} shapes after adaptation + rebirth + growth",
                        self.overlay.frame_number + 1,
                        pipeline.shapes.len(),
                    );
                }
                self.overlay.frame_number = self.overlay.frame_number.saturating_add(1);
                self.overlay.placed_shapes = self
                    .video_pipeline
                    .as_ref()
                    .map(|p| p.shapes.len() as u32)
                    .unwrap_or(self.climber.placed_shapes);

                window.set_title(&format!(
                    "TeekasFigure - Frame {} - Running",
                    self.overlay.frame_number
                ));
            } else {
                self.finalize_video(window);
            }
        } else {
            self.auto_saved = true;
            self.climber.state = GenerationState::Completed;
        }
    }

    /// Make an MP4 from whatever video frames have been committed so far
    /// (triggered by Pause). If a Minecraft scene export is in progress, also
    /// drop a timestamped `scene_snapshot_*.json` next to the live `scene.json`
    /// so the mod can play back what's generated without waiting for the whole
    /// run to finish. Idempotent: a repeated pause while already paused is a
    /// no-op in the UI handler, but is safe here either way.
    /// `pending` are uncommitted frames already saved as PNGs after the committed
    /// ones; they go into the MP4 and the Happy Wheels level, not the scene.
    fn save_partial_video_and_scene_snapshot(&mut self, window: &Window, pending: Vec<io::scene::Shapes>) {
        let last = self.output_frame_index + pending.len() as u64;
        let nothing_new = self.new_part_only && last <= self.first_new_frame;
        if nothing_new || io::resume::lowest_frame_index(&self.output_folder).is_none() {
            self.overlay.add_notification(
                "No completed video frames yet / Пока нет готовых кадров".into(),
                6.0,
                true,
            );
            // Still fulfil the pause request - the user asked for a pause and
            // got one, we just had nothing to encode.
            self.gpu
                .control
                .paused
                .store(true, std::sync::atomic::Ordering::Relaxed);
            window.set_title("TeekasFigure - Paused");
            return;
        }

        let committed = self.output_frame_index;
        log::info!("Encoding partial video from {committed} committed and {} pending frames", pending.len());
        window.set_title("TeekasFigure - Creating partial video…");

        let stem = self
            .source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
        let output_mp4 = self
            .output_folder
            .join(format!("{stem}_partial_{stamp}.mp4"));
        let args = self.ffmpeg_assembly_args(&output_mp4, last);
        let encode_result =
            crate::io::video::encode_cancellable(&args, &self.gpu.control.cancelled);
        if self
            .gpu
            .control
            .cancelled
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }
        let encoded_ok = matches!(&encode_result, Ok(o) if o.status.success());
        let file_ready = std::fs::metadata(&output_mp4)
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);
        if encoded_ok && file_ready {
            self.overlay.add_notification(
                format!(
                    "Видео из готовых кадров сохранено / Partial video saved: {}",
                    output_mp4.display()
                ),
                20.0,
                false,
            );
        } else {
            let detail = match &encode_result {
                Ok(o) if !o.status.success() => {
                    let stderr = String::from_utf8_lossy(&o.stderr);
                    format!("ffmpeg exited with {}: {}", o.status, stderr.trim())
                }
                Ok(_) => "ffmpeg succeeded but output file is missing or empty".into(),
                Err(e) => format!("failed to launch ffmpeg: {e}"),
            };
            self.overlay
                .add_notification(format!("Partial video failed: {detail}"), 20.0, true);
        }

        if let Some(writer) = &mut self.scene_writer {
            match writer.snapshot_scene_json() {
                Ok(path) => self.overlay.add_notification(
                    format!(
                        "Minecraft-сцена сохранена / Scene saved: {}",
                        path.display()
                    ),
                    20.0,
                    false,
                ),
                Err(e) => self.overlay.add_notification(
                    format!("Minecraft scene snapshot failed: {e}"),
                    20.0,
                    true,
                ),
            }
            match writer.snapshot_happy_wheels_level(pending) {
                Ok(Some((path, level))) => self.overlay.add_notification(
                    format!(
                        "Happy Wheels: {} ({} frames / кадров, {} letters or shapes / букв или фигур, {} of {} art shapes / из {} фигур-арта)",
                        path.display(),
                        level.frames,
                        level.letters,
                        level.art,
                        io::happy_wheels::ART_LIMIT,
                        io::happy_wheels::ART_LIMIT,
                    ),
                    20.0,
                    level.art > io::happy_wheels::ART_LIMIT,
                ),
                Ok(None) => {}
                Err(e) => self.overlay.add_notification(
                    format!("Happy Wheels level snapshot failed: {e}"),
                    20.0,
                    true,
                ),
            }
        }

        self.gpu
            .control
            .paused
            .store(true, std::sync::atomic::Ordering::Relaxed);
        window.set_title("TeekasFigure - Paused (partial video saved)");
    }

    /// FFmpeg argv for assembling `frame_%05d.png` into `output_mp4`, honoring
    /// `preserve_audio` by muxing the source audio when available. Shared by
    /// the final encode and the pause-time partial encode so the two paths
    /// stay consistent - same codec, same even-dimension pad, same quality.
    /// `frame_count` is informational (ffmpeg stops at the last available
    /// numbered frame on its own); callers pass it just so the log line
    /// matches the committed frame count.
    fn ffmpeg_assembly_args(&self, output_mp4: &std::path::Path, _frame_count: u64) -> Vec<String> {
        let fps = self.video_decoder.as_ref().map(|d| d.fps).unwrap_or(30.0);
        let interp = if self.settings.video_mode == crate::settings::VideoMode::StaticScreen {
            0
        } else {
            self.settings.interpolation_steps
        };
        let output_fps = fps * (interp as f64 + 1.0);
        let first = self.first_mp4_frame();
        let frames_pattern = self.output_folder.join("frame_%05d.png");
        let framerate = format!("{output_fps}");
        let frames_pattern_str = frames_pattern.to_str().unwrap_or("").to_string();
        let output_mp4_str = output_mp4.to_str().unwrap_or("").to_string();
        let source_str = self.source_path.to_str().unwrap_or("").to_string();
        let mut args: Vec<String> = vec![
            "-y".into(),
            "-start_number".into(),
            first.to_string(),
            "-framerate".into(),
            framerate,
            "-i".into(),
            frames_pattern_str,
        ];
        let want_audio = self.settings.preserve_audio && !source_str.is_empty();
        if want_audio {
            if first > 0 {
                args.push("-ss".into());
                args.push(format!("{:.6}", first as f64 / output_fps));
            }
            args.push("-i".into());
            args.push(source_str);
            args.push("-map".into());
            args.push("0:v:0".into());
            args.push("-map".into());
            args.push("1:a:0?".into());
            args.push("-c:a".into());
            args.push("aac".into());
            args.push("-shortest".into());
        }
        args.push("-c:v".into());
        args.push("libx264".into());
        args.push("-vf".into());
        args.push("pad=ceil(iw/2)*2:ceil(ih/2)*2".into());
        args.push("-pix_fmt".into());
        args.push("yuv420p".into());
        args.push("-v".into());
        args.push("quiet".into());
        args.push(output_mp4_str);
        args
    }

    /// Output frame the MP4 starts at: this run's first, or the lowest on disk.
    fn first_mp4_frame(&self) -> u64 {
        if self.new_part_only {
            self.first_new_frame
        } else {
            io::resume::lowest_frame_index(&self.output_folder).unwrap_or(0)
        }
    }

    /// Encode the saved frames into the final MP4.
    fn finalize_video(&mut self, window: &Window) {
        self.finish_scene();
        self.save_brush_report();
        self.auto_saved = true;
        self.climber.state = GenerationState::Completed;
        window.set_title("TeekasFigure - Video Complete");
        self.overlay
            .add_notification("Video processing complete!".to_string(), 10.0, false);

        log::info!("All frames processed, encoding to MP4...");
        let stem = self
            .source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let output_mp4 = if self.new_part_only {
            self.output_folder.join(format!("{stem}_from_{}_result.mp4", self.first_new_frame))
        } else {
            self.output_folder.join(format!("{stem}_result.mp4"))
        };

        let args = self.ffmpeg_assembly_args(&output_mp4, self.output_frame_index);

        let encode_result =
            crate::io::video::encode_cancellable(&args, &self.gpu.control.cancelled);
        if self.gpu.control.cancelled.load(Ordering::Relaxed) {
            return;
        }

        let encoded_ok = matches!(&encode_result, Ok(o) if o.status.success());
        let file_ready = std::fs::metadata(&output_mp4)
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);

        if encoded_ok && file_ready {
            let size_bytes = std::fs::metadata(&output_mp4).map(|m| m.len()).unwrap_or(0);
            let total_frames = self.output_frame_index;
            log::info!(
                "VIDEO READY: '{}' written ({} frames, {} bytes). The file is complete and playable.",
                output_mp4.display(), total_frames, size_bytes
            );
            println!(
                "VIDEO READY: {} ({} frames, {} bytes) - file is complete and playable.",
                output_mp4.display(),
                total_frames,
                size_bytes
            );
            window.set_title("TeekasFigure - Video Ready (file saved)");
            self.overlay.add_notification(
                format!("Video ready: {}", output_mp4.display()),
                15.0,
                false,
            );
        } else {
            let detail = match &encode_result {
                Ok(o) if !o.status.success() => {
                    let stderr = String::from_utf8_lossy(&o.stderr);
                    format!("ffmpeg exited with {}: {}", o.status, stderr.trim())
                }
                Ok(_) => "ffmpeg succeeded but output file is missing or empty".to_string(),
                Err(e) => format!("failed to launch ffmpeg: {}", e),
            };
            log::error!("FFmpeg encoding failed: {}", detail);
            window.set_title("TeekasFigure - Video encoding FAILED");
            self.overlay
                .add_notification(format!("Video encoding failed: {}", detail), 15.0, true);
        }
    }

    /// Save a manual snapshot of the current canvas.
    fn snapshot(&mut self) {
        log::info!("Snapshot save requested (S key)");
        let filename = io::output::snapshot_filename();
        match io::output::save_canvas_png(&self.gpu, &self.output_folder, &filename) {
            Ok(path) => {
                log::info!("Snapshot saved: {}", path.display());
                self.overlay
                    .add_notification(format!("Saved: {}", filename), 3.0, false);
            }
            Err(e) => {
                log::error!("Snapshot save failed: {}", e);
                self.overlay
                    .add_notification(format!("Save failed: {}", e), 5.0, true);
            }
        }
    }
}

/// Wrapper struct that implements `ApplicationHandler` for winit 0.30.
struct AppHandler {
    app: Option<App>,
}

impl ApplicationHandler for AppHandler {
    fn resumed(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {}

    fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let Some(app) = self.app.as_mut() else {
            return;
        };

        // Pass events to egui first.
        let egui_response = app.egui_state.on_window_event(&app.window, &event);
        // egui marks RedrawRequested itself as needing paint. Re-requesting it
        // here would create an unbounded loop and defeat the refresh timer.
        if egui_response.repaint && !matches!(event, WindowEvent::RedrawRequested) {
            app.window.request_redraw();
        }
        if egui_response.consumed {
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                log::info!("Close requested, shutting down");
                app.pending_exit = true;
                if let Screen::Generation(g) = &app.screen {
                    g.gpu.control.cancelled.store(true, Ordering::Relaxed);
                } else if let Screen::Settings(s) = &app.screen {
                    s.cancel_file_job();
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key,
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match logical_key {
                Key::Named(NamedKey::Space) => {
                    if let Screen::Generation(g) = &app.screen {
                        let control = &g.gpu.control;
                        let paused = control.paused.load(Ordering::Relaxed);
                        if paused {
                            control.paused.store(false, Ordering::Relaxed);
                        } else if g.overlay.is_video {
                            control
                                .partial_video_requested
                                .store(true, Ordering::Relaxed);
                        } else {
                            control.paused.store(true, Ordering::Relaxed);
                        }
                    }
                }
                Key::Character(ref c) if c.eq_ignore_ascii_case("s") => {
                    if let Screen::Generation(g) = &app.screen {
                        g.snapshot();
                    }
                }
                Key::Character(ref c) if c.eq_ignore_ascii_case("h") => {
                    if let Screen::Generation(g) = &mut app.screen {
                        g.panel_visible = !g.panel_visible;
                    }
                }
                Key::Named(NamedKey::Escape) => {
                    if let Screen::Generation(g) = &app.screen {
                        g.gpu.control.cancelled.store(true, Ordering::Relaxed);
                    } else if let Screen::Settings(s) = &mut app.screen {
                        if !s.cancel_browser() {
                            app.pending_exit = true;
                        }
                    }
                }
                _ => {}
            },

            WindowEvent::Resized(new_size) => {
                app.reconfigure_surface(new_size.width, new_size.height);
                app.window.request_redraw();
            }
            WindowEvent::Occluded(occluded) => {
                app.occluded = occluded;
                app.window.request_redraw();
            }

            WindowEvent::RedrawRequested => {
                let stopped = match &app.screen {
                    Screen::Generation(g)
                        if g.gpu.control.cancelled.load(Ordering::Relaxed)
                            && g.worker.is_finished() =>
                    {
                        Some((g.settings.clone(), g.overlay.language))
                    }
                    _ => None,
                };
                if let Some((settings, language)) = stopped {
                    let mut screen = SettingsScreen::new(&app.base_dir, settings, language);
                    screen.active_gpu = app.active_gpu.clone();
                    screen.available_gpus = app.available_gpus.clone();
                    screen.shape_layer_limit = (app.device.limits().max_texture_array_layers as usize).min(2048);
                    screen.render_gpu = Some((app.device.clone(), app.queue.clone()));
                    screen.dialog_owner = dialog_owner(&app.window);
                    app.screen = Screen::Settings(screen);
                    app.window.set_title("TeekasFigure - Settings");
                }
                if app.pending_exit {
                    if let Screen::Settings(s) = &app.screen {
                        if !s.is_busy() {
                            s.persist_state();
                            event_loop.exit();
                            return;
                        }
                    }
                }
                app.render_frame();
                // Refresh only the presentation. Evolution stays on the worker.
                // Idle settings wait for egui/input; hidden/minimized windows
                // do not continuously submit presentation work to the GPU.
                let delay = if app.occluded {
                    Some(Duration::from_secs(1))
                } else {
                    match &app.screen {
                        Screen::Generation(g) => Some(generation_refresh_interval(
                            g.panel_visible,
                            g.gpu.control.paused.load(Ordering::Relaxed),
                            g.worker.is_finished(),
                        )),
                        Screen::Settings(s) if s.is_busy() || app.pending_exit => {
                            Some(Duration::from_millis(100))
                        }
                        Screen::Settings(_) => (app.repaint_delay != Duration::MAX)
                            .then_some(app.repaint_delay.max(Duration::from_millis(33))),
                    }
                };
                app.next_redraw = delay.and_then(|delay| Instant::now().checked_add(delay));
            }

            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        if let Some(app) = self.app.as_mut() {
            if app.next_redraw.is_some_and(|next| next <= Instant::now()) {
                app.window.request_redraw();
                app.next_redraw = None;
            }
            event_loop.set_control_flow(match app.next_redraw {
                Some(next) => winit::event_loop::ControlFlow::WaitUntil(next),
                None => winit::event_loop::ControlFlow::Wait,
            });
        }
    }
}

/// Weights the error of the generator's target by its importance map. A model
/// that fails is dropped and every pixel counts alike again.
fn apply_importance(
    model: &mut Option<crate::algorithm::importance::ImportanceModel>,
    gpu: &GpuContext,
    generator: &mut CandidateGenerator,
) {
    let Some(importance) = model else {
        return;
    };
    match importance.weights(generator.target_pixels(), gpu.canvas_size) {
        Ok(weights) => {
            gpu.upload_importance(&weights);
            generator.set_importance(Some(Arc::new(weights)));
        }
        Err(error) => {
            log::warn!("Importance map failed: {error}");
            *model = None;
            gpu.upload_importance(&vec![1.0; (gpu.canvas_size.0 * gpu.canvas_size.1) as usize]);
        }
    }
}

fn generation_refresh_interval(panel_visible: bool, paused: bool, finished: bool) -> Duration {
    if paused || finished {
        Duration::from_millis(250)
    } else if panel_visible {
        Duration::from_millis(67)
    } else {
        Duration::from_millis(100)
    }
}

fn dialog_owner(window: &winit::window::Window) -> usize {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match window.window_handle().map(|h| h.as_raw()) {
        Ok(RawWindowHandle::Win32(handle)) => handle.hwnd.get() as usize,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One generation exactly as the Start button runs it, with the window
    /// hidden. BENCH_BASE = app folder (settings.toml, input_media, output),
    /// BENCH_MEDIA = file name inside input_media.
    #[cfg(windows)]
    #[test]
    #[ignore = "full generation run; needs BENCH_BASE and BENCH_MEDIA"]
    fn run_generation_headless() {
        use winit::platform::windows::EventLoopBuilderExtWindows;
        let _ = env_logger::builder()
            .filter_level(log::LevelFilter::Info)
            .try_init();
        let base_dir = PathBuf::from(std::env::var("BENCH_BASE").unwrap());
        let media = base_dir
            .join("input_media")
            .join(std::env::var("BENCH_MEDIA").unwrap());
        let settings = Settings::load_or_create(&base_dir.join("settings.toml")).unwrap();
        let language = crate::ui::i18n::load_language(&base_dir);

        let event_loop = EventLoop::builder().with_any_thread(true).build().unwrap();
        #[allow(deprecated)]
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_visible(false))
                .unwrap(),
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window.clone()).unwrap();
        let (device, queue, surface_format, active_gpu, available_gpus) = pollster::block_on(
            GpuContext::init_device_with_surface(&instance, &surface, settings.gpu_adapter.as_deref()),
        )
        .unwrap();
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui_ctx.viewport_id(),
            &window,
            None,
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);
        let mut app = App::new(
            Arc::new(device),
            Arc::new(queue),
            surface,
            surface_format,
            window.clone(),
            egui_state,
            egui_renderer,
            egui_ctx,
            base_dir,
            settings.clone(),
            language,
            active_gpu,
            available_gpus,
        );

        let started = Instant::now();
        let mut generation = app.begin_generation(media, settings, language, Default::default()).unwrap();
        while generation.gpu.control.checkpoint() {
            generation.run_generation_step(&window);
            if generation.climber.state == GenerationState::Completed {
                break;
            }
        }
        log::info!("Generation finished in {:.0} s", started.elapsed().as_secs_f64());
    }

    #[cfg(windows)]
    fn headless_app(base_dir: &std::path::Path, settings: &Settings) -> (App, Arc<Window>) {
        use winit::platform::windows::EventLoopBuilderExtWindows;
        let event_loop = EventLoop::builder().with_any_thread(true).build().unwrap();
        #[allow(deprecated)]
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_visible(false))
                .unwrap(),
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window.clone()).unwrap();
        let (device, queue, surface_format, active_gpu, available_gpus) =
            pollster::block_on(GpuContext::init_device_with_surface(&instance, &surface, None)).unwrap();
        let egui_ctx = egui::Context::default();
        let egui_state =
            egui_winit::State::new(egui_ctx.clone(), egui_ctx.viewport_id(), &window, None, None, None);
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);
        let app = App::new(
            Arc::new(device),
            Arc::new(queue),
            surface,
            surface_format,
            window.clone(),
            egui_state,
            egui_renderer,
            egui_ctx,
            base_dir.to_path_buf(),
            settings.clone(),
            crate::ui::Language::English,
            active_gpu,
            available_gpus,
        );
        std::mem::forget(event_loop);
        (app, window)
    }

    #[cfg(windows)]
    fn run_to_end(app: &mut App, window: &Window, media: &std::path::Path, settings: &Settings, start: io::resume::StartRequest) {
        let mut generation = app
            .begin_generation(media.to_path_buf(), settings.clone(), crate::ui::Language::English, start)
            .unwrap();
        while generation.gpu.control.checkpoint() {
            generation.run_generation_step(window);
            if generation.climber.state == GenerationState::Completed {
                break;
            }
        }
    }

    /// Pause in the middle of a Static Screen chunk: the partial MP4 holds the whole
    /// chunk with the shapes placed so far, the run then goes on and ends with every
    /// frame once.
    #[cfg(windows)]
    #[test]
    #[ignore = "requires a GPU and FFmpeg"]
    fn static_screen_pause_exports_the_running_chunk_headless() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path();
        io::media_loader::ensure_directories(base).unwrap();
        let media = base.join("input_media/clip.mkv");
        let status = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x48:r=10:d=2", "-c:v", "ffv1"])
            .arg(&media)
            .status()
            .unwrap();
        assert!(status.success());
        for i in 0..2 {
            let img = image::RgbaImage::from_fn(32, 32, |x, y| {
                let inside = (x as i32 - 16).pow(2) + (y as i32 - 16).pow(2) < 100 + 150 * i;
                image::Rgba([255, 255, 255, if inside { 255 } else { 0 }])
            });
            img.save(base.join(format!("input_shapes/dot{i}.png"))).unwrap();
        }
        let settings = Settings {
            video_mode: crate::settings::VideoMode::StaticScreen,
            static_chunk_mode: crate::settings::StaticChunkMode::WholeVideo,
            max_shapes: 30,
            shape_resolution: 32,
            batch_size: 64,
            target_fps: 10,
            preserve_audio: false,
            neural_proposals: false,
            importance_map: false,
            ..Settings::default()
        };
        let (mut app, window) = headless_app(base, &settings);
        let mut generation = app
            .begin_generation(media, settings, crate::ui::Language::English, Default::default())
            .unwrap();
        let gpu = generation.gpu.clone();
        gpu.control.partial_video_requested.store(true, Ordering::Relaxed);
        let resumer = std::thread::spawn(move || {
            while !gpu.control.paused.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(5));
            }
            let placed = gpu.control.placed.load(Ordering::Relaxed);
            gpu.control.paused.store(false, Ordering::Relaxed);
            placed
        });
        let published = Arc::new(Mutex::new(generation.overlay.clone()));
        generation.run_static_screen_video(&window, &published);
        let placed_at_pause = resumer.join().unwrap();
        let placed = generation.gpu.control.placed.load(Ordering::Relaxed);
        assert!(placed_at_pause < placed, "paused at {placed_at_pause} of {placed} shapes");

        let out = base.join("output");
        let mp4_frames = |path: &std::path::Path| {
            let o = std::process::Command::new("ffprobe")
                .args(["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                    "stream=nb_read_frames", "-of", "csv=p=0"])
                .arg(path)
                .output()
                .unwrap();
            String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().unwrap()
        };
        let partial: Vec<_> = std::fs::read_dir(&out)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("clip_partial_"))
            .collect();
        assert_eq!(partial.len(), 1);
        assert_eq!(mp4_frames(&partial[0]), 20);
        assert_eq!(mp4_frames(&out.join("clip_result.mp4")), 20);
        assert!(out.join("frame_00019.png").exists());
        assert!(!out.join("frame_00020.png").exists());
    }

    /// Generates a short clip, then resumes it from a frame number: the kept
    /// frames stay untouched, the scene continues and the seam is as smooth as
    /// any other frame step.
    #[cfg(windows)]
    #[test]
    #[ignore = "requires a GPU and FFmpeg"]
    fn resume_continues_scene_headless() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path();
        io::media_loader::ensure_directories(base).unwrap();
        let media = base.join("input_media/clip.mkv");
        let status = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x48:r=10:d=2", "-c:v", "ffv1"])
            .arg(&media)
            .status()
            .unwrap();
        assert!(status.success());
        for (i, color) in [[220u8, 40, 40], [40, 200, 60], [50, 70, 230], [240, 230, 60]].iter().enumerate() {
            let img = image::RgbaImage::from_fn(32, 32, |x, y| {
                let inside = (x as i32 - 16).pow(2) + (y as i32 - 16).pow(2) < 200 + 40 * i as i32;
                image::Rgba([color[0], color[1], color[2], if inside { 255 } else { 0 }])
            });
            img.save(base.join(format!("raw_shapes/b{i}.png"))).unwrap();
        }
        let settings = Settings {
            use_original_colors: true,
            max_shapes: 12,
            shape_resolution: 32,
            batch_size: 64,
            target_fps: 10,
            interpolation_steps: 1,
            export_scene: true,
            preserve_audio: false,
            neural_proposals: false,
            importance_map: false,
            ..Settings::default()
        };
        let (mut app, window) = headless_app(base, &settings);
        run_to_end(&mut app, &window, &media, &settings, Default::default());
        let out = base.join("output");
        let first_scene = crate::ui::settings_screen::last_scene_folder(base).unwrap();
        let total = io::scene::read_manifest(&first_scene).unwrap().frame_count;
        assert_eq!(total, 39, "20 keyframes + 19 interpolated");
        let png = |i: u64| image::open(out.join(format!("frame_{i:05}.png"))).unwrap().to_rgba8();
        let diff = |a: &image::RgbaImage, b: &image::RgbaImage| {
            a.as_raw().iter().zip(b.as_raw()).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>() / a.as_raw().len() as f64
        };
        let kept: Vec<_> = (0..=20).map(png).collect();
        let worst_step = (1..total).map(|i| diff(&png(i - 1), &png(i))).fold(0.0, f64::max);

        let start = io::resume::StartRequest { point: io::resume::StartPoint::Frame(21), new_part_only: true };
        run_to_end(&mut app, &window, &media, &settings, start);
        let scene = crate::ui::settings_screen::last_scene_folder(base).unwrap();
        let manifest = io::scene::read_manifest(&scene).unwrap();
        assert!(manifest.complete);
        assert_eq!(manifest.frame_count, total);
        assert_eq!(scene.file_name().unwrap().to_string_lossy().matches("frames").count(), 1);
        for (i, frame) in kept.iter().enumerate() {
            assert_eq!(frame, &png(i as u64), "kept frame {i} changed");
        }
        let seam = diff(&png(20), &png(21));
        assert!(seam <= worst_step * 1.5 + 1.0, "seam {seam} vs worst step {worst_step}");
        let mp4_frames = |name: &str| {
            let o = std::process::Command::new("ffprobe")
                .args(["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                    "stream=nb_read_frames", "-of", "csv=p=0"])
                .arg(out.join(name))
                .output()
                .unwrap();
            String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().unwrap()
        };
        assert_eq!(mp4_frames("clip_from_21_result.mp4"), total - 21);
        assert!(!out.join(format!("frame_{:05}.png", total)).exists());

        // Without the scene export: a fresh keyframe at 1 s, the whole folder in the MP4.
        let fresh = Settings { export_scene: false, ..settings.clone() };
        let start = io::resume::StartRequest { point: io::resume::StartPoint::Time(1.0), new_part_only: false };
        run_to_end(&mut app, &window, &media, &fresh, start);
        for (i, frame) in kept.iter().take(20).enumerate() {
            assert_eq!(frame, &png(i as u64), "kept frame {i} changed");
        }
        assert_eq!(mp4_frames("clip_result.mp4"), total);
        assert_eq!(crate::ui::settings_screen::last_scene_folder(base).unwrap(), scene);
    }

    #[test]
    #[ignore = "requires a real GPU; renders the generation screen and verifies visible shapes"]
    fn generation_canvas_stays_visible_beside_controls() {
        use crate::types::{CandidateParams, ShapeLayer};
        let settings = Settings {
            batch_size: 32,
            shape_resolution: 128,
            ..Settings::default()
        };
        let shape = image::load_from_memory(include_bytes!("../assets/teekasfigure.png"))
            .unwrap()
            .resize_exact(128, 128, image::imageops::FilterType::Lanczos3)
            .to_rgba8();
        let shapes = [ShapeLayer {
            pixels: shape.into_raw(),
        }];
        let output_gpu =
            GpuContext::new(&vec![0; 1000 * 780 * 4], (1000, 780), &shapes, &settings).unwrap();
        let gpu = Arc::new(
            GpuContext::new_from_device(
                output_gpu.device.clone(),
                output_gpu.queue.clone(),
                wgpu::TextureFormat::Rgba8Unorm,
                &vec![0; 256 * 256 * 4],
                (256, 256),
                &shapes,
                &settings,
            )
            .unwrap(),
        );
        // A black opening must finish immediately without evaluating millions of candidates.
        let mut generator =
            CandidateGenerator::new(settings.clone(), vec![0; 256 * 256 * 4], (256, 256));
        let mut climber = HillClimber::new();
        assert!(matches!(
            climber.step(&gpu, &mut generator, &settings),
            StepResult::Completed
        ));
        assert_eq!(gpu.control.evaluated.load(Ordering::Relaxed), 0);
        assert_eq!(climber.placed_shapes, 0);
        assert_eq!(climber.current_mse, 0.0);
        assert!(io::output::read_canvas_image(&gpu)
            .unwrap()
            .pixels()
            .all(|p| p.0 == [0, 0, 0, 255]));
        // Content appearing after the black frame must re-enable evolution.
        generator = CandidateGenerator::new(settings.clone(), vec![255; 256 * 256 * 4], (256, 256));
        assert!(!generator.empty_canvas_is_solution());
        let forced = Settings {
            use_min_improvement: false,
            ..settings.clone()
        };
        assert!(!CandidateGenerator::new(forced, vec![0; 4], (1, 1)).empty_canvas_is_solution());
        gpu.composite_shape(&CandidateParams {
            shape_index: 0,
            x: 128.0,
            y: 128.0,
            rotation: 0.0,
            scale: 1.7,
            scale_y: 1.7,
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
        });
        gpu.control.placed.store(1, Ordering::Relaxed);
        gpu.control.begin_search(10);
        gpu.control.searched(-2.0);
        let overlay = OverlayState::with_language(4000, false, Language::Russian);
        let mut view = GenerationView {
            gpu: gpu.clone(),
            overlay: overlay.clone(),
            latest: Arc::new(Mutex::new(overlay)),
            worker: std::thread::spawn(|| {}),
            settings,
            last_metrics: (Instant::now(), 0, 0),
            rate: 133444.0,
            evaluation_percent: 94.0,
            source_name: "Проверка видимого холста.png".into(),
            panel_visible: true,
        };
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 780.0))),
            ..Default::default()
        };
        // Where each text of the panel is drawn, on a context of its own so the
        // renderer below still gets the font texture from the first frame.
        let probe = egui::Context::default();
        let layout = |view: &mut GenerationView, metrics: crate::monitor::Sample| {
            let mut texts = std::collections::BTreeMap::new();
            // The first pass lets egui settle sizes it remembers between frames.
            for _ in 0..2 {
                texts.clear();
                let output = probe.run(input.clone(), |ctx| view.render_controls(ctx, "NVIDIA GeForce RTX 3050 Ti Laptop GPU · Vulkan", metrics.clone()));
                for clipped in output.shapes {
                    if let egui::Shape::Text(text) = clipped.shape {
                        texts.insert(text.galley.text().to_string(), text.pos);
                    }
                }
            }
            texts
        };
        view.overlay.brush_kinds = 8;
        gpu.control.begin_search(10);
        let empty = layout(&mut view, crate::monitor::Sample::default());
        gpu.control.searched(-123.456);
        gpu.control.paused.store(true, Ordering::Relaxed);
        view.rate = 1234567.0;
        view.overlay.brushes = (0..8)
            .map(|i| io::brush_report::BrushRow { name: format!("brush{i}"), shapes: 1234.0, share: 0.123 })
            .collect();
        let full = layout(
            &mut view,
            crate::monitor::Sample {
                cpu_percent: Some(100.0),
                ram_bytes: Some(123456 << 20),
                gpu_percent: Some(100.0),
                gpu_engine: "3D".into(),
                gpu_memory_bytes: Some(123456 << 20),
            },
        );
        gpu.control.paused.store(false, Ordering::Relaxed);
        for text in ["Вычислено поколений (всего)", "Кисти: фигур · видимая доля", "Остальные", "Снимок", "Остановить / Настройки"] {
            assert_eq!(empty.get(text), full.get(text), "{text} moved");
            assert!(empty.contains_key(text), "{text} is missing");
        }
        assert!(full.contains_key("brush5") && !full.contains_key("brush6"));
        gpu.control.searched(-2.0);
        view.overlay.brushes.truncate(3);
        let mut renderer =
            egui_wgpu::Renderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm, None, 1, false);
        for iteration in 0..6 {
            view.panel_visible = iteration < 3;
            let mut canvas_rect = None;
            let result = ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1000.0, 780.0),
                    )),
                    ..Default::default()
                },
                |ctx| {
                    view.render_controls(
                        ctx,
                        "NVIDIA GeForce RTX 3050 Ti Laptop GPU · Vulkan",
                        crate::monitor::Sample::default(),
                    );
                    canvas_rect = Some(ctx.available_rect());
                    view.overlay.render(ctx);
                },
            );
            let rect = canvas_rect.unwrap();
            if view.panel_visible {
                assert!(
                    rect.width() > 500.0 && rect.width() < 740.0,
                    "Canvas area: {rect:?}"
                );
            } else {
                assert_eq!(
                    rect.width(),
                    1000.0,
                    "Hiding the panel restores the full canvas width"
                );
            }
            let jobs = ctx.tessellate(result.shapes, result.pixels_per_point);
            let descriptor = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [1000, 780],
                pixels_per_point: 1.0,
            };
            for (id, delta) in &result.textures_delta.set {
                renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
            }
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            gpu.blit_canvas_to_surface(
                &mut encoder,
                &output_gpu.canvas_view,
                [rect.min.x, rect.min.y, rect.width(), rect.height()],
            );
            renderer.update_buffers(&gpu.device, &gpu.queue, &mut encoder, &jobs, &descriptor);
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &output_gpu.canvas_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                renderer.render(&mut pass.forget_lifetime(), &jobs, &descriptor);
            }
            gpu.queue.submit(Some(encoder.finish()));
            for id in result.textures_delta.free {
                renderer.free_texture(&id);
            }
            if iteration == 2 {
                io::output::read_canvas_image(&output_gpu)
                    .unwrap()
                    .save("target/generation-preview.png")
                    .unwrap();
            }
        }
        let image = io::output::read_canvas_image(&output_gpu).unwrap();
        let visible_pixels = image
            .enumerate_pixels()
            .filter(|(x, y, p)| *x < 650 && *y > 200 && (p[0] > 60 || p[1] > 60 || p[2] > 60))
            .count();
        assert!(
            visible_pixels > 10_000,
            "The canvas should contain visible, unobscured shapes"
        );
        image.save("target/generation-panel-hidden.png").unwrap();
    }

    #[test]
    fn test_target_fits_within_display() {
        let result = compute_window_size((800, 600), (1920, 1080));
        assert_eq!(result, (800, 600));
    }

    #[test]
    fn test_target_exceeds_width() {
        let result = compute_window_size((2000, 500), (1920, 1080));
        assert_eq!(result.0, 1728);
        assert_eq!(result.1, 432);
    }

    #[test]
    fn test_target_exceeds_height() {
        let result = compute_window_size((500, 1200), (1920, 1080));
        assert_eq!(result.0, 405);
        assert_eq!(result.1, 972);
    }

    #[test]
    fn test_target_exceeds_both_dimensions() {
        let result = compute_window_size((3000, 2000), (1920, 1080));
        assert_eq!(result.0, 1458);
        assert_eq!(result.1, 972);
        assert!(result.0 <= 1728);
        assert!(result.1 <= 972);
    }

    #[test]
    fn test_exact_90_percent_boundary() {
        let result = compute_window_size((1728, 972), (1920, 1080));
        assert_eq!(result, (1728, 972));
    }

    #[test]
    fn test_small_target_on_large_display() {
        let result = compute_window_size((100, 100), (3840, 2160));
        assert_eq!(result, (100, 100));
    }

    #[test]
    fn test_square_target_exceeding_display() {
        let result = compute_window_size((2000, 2000), (1920, 1080));
        assert_eq!(result.0, 972);
        assert_eq!(result.1, 972);
        assert!(result.0 <= 1728);
        assert!(result.1 <= 972);
    }

    #[test]
    fn test_aspect_ratio_preserved() {
        let result = compute_window_size((1600, 900), (1000, 800));
        let original_ratio = 1600.0_f64 / 900.0;
        let result_ratio = result.0 as f64 / result.1 as f64;
        assert!((original_ratio - result_ratio).abs() < 0.01);
        assert!(result.0 <= 900);
        assert!(result.1 <= 720);
    }
}
