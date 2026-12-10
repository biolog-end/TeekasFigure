mod algorithm;
mod app;
#[cfg(test)]
mod bench_image;
#[cfg(test)]
mod bench_video;
#[cfg(test)]
mod teacher;
mod error;
mod gpu;
mod io;
mod monitor;
mod overlay;
mod settings;
mod types;
mod ui;

use std::sync::Arc;

use winit::event_loop::EventLoop;
use winit::window::Window;

use crate::app::App;
use crate::error::AppError;
use crate::gpu::GpuContext;
use crate::settings::Settings;

fn main() {
    env_logger::init();
    install_crash_log_hook();
    log::info!("TeekasFigure starting...");

    if let Err(e) = run() {
        log::error!("Fatal error: {}", e);
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

/// Write uncaught panics with a backtrace to `<base_dir>/logs/crash.log` so
/// crashes are diagnosable even when launched without a console window.
fn install_crash_log_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let base_dir = io::media_loader::get_base_dir();
        let logs_dir = base_dir.join("logs");
        if std::fs::create_dir_all(&logs_dir).is_ok() {
            let timestamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
            let backtrace = std::backtrace::Backtrace::force_capture();
            let entry = format!(
                "=== Panic at {timestamp} ===\n{info}\nBacktrace:\n{backtrace}\n\n"
            );
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(logs_dir.join("crash.log"))
            {
                let _ = std::io::Write::write_all(&mut file, entry.as_bytes());
            }
        }
        default_hook(info);
    }));
}

fn run() -> Result<(), AppError> {
    // 1. Base directory (next to the executable).
    let base_dir = io::media_loader::get_base_dir();
    log::info!("Base directory: {}", base_dir.display());

    // 2. Ensure the working directories exist.
    let created_dirs = io::media_loader::ensure_directories(&base_dir)?;
    if !created_dirs.is_empty() {
        log::info!("Created directories: {:?}", created_dirs);
    }

    // 3. Load settings.toml (the UI pulls its initial values from here). An
    //    invalid file is not fatal - the Settings screen lets the user fix it
    //    and revalidates before starting.
    let settings_path = base_dir.join("settings.toml");
    let settings = Settings::load_or_create(&settings_path)?;
    if let Err(e) = settings.validate() {
        log::warn!(
            "settings.toml has invalid values ({}). You can fix them in the UI.",
            e
        );
    } else {
        log::info!("Settings loaded and validated");
    }

    // 4. Load the saved UI language preference.
    let language = ui::i18n::load_language(&base_dir);

    // 5. Event loop + window. The window starts at a comfortable size for the
    //    Settings form and is resized to the media when generation starts.
    let event_loop = EventLoop::new()
        .map_err(|e| AppError::GpuInit(format!("Failed to create event loop: {}", e)))?;

    let window_attrs = Window::default_attributes()
        .with_title("TeekasFigure - Settings")
        .with_window_icon(Some(app_icon()))
        .with_inner_size(winit::dpi::PhysicalSize::new(1000u32, 780u32))
        .with_resizable(true);

    #[allow(deprecated)]
    let window = Arc::new(
        event_loop
            .create_window(window_attrs)
            .map_err(|e| AppError::GpuInit(format!("Failed to create window: {}", e)))?,
    );

    // 6. Instance + surface, then a device/queue compatible with the surface.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let surface = instance
        .create_surface(window.clone())
        .map_err(|e| AppError::GpuInit(format!("Failed to create surface: {}", e)))?;

    let (device, queue, surface_format, active_gpu, available_gpus) = pollster::block_on(
        GpuContext::init_device_with_surface(&instance, &surface, settings.gpu_adapter.as_deref()),
    )?;
    let device = Arc::new(device);
    let queue = Arc::new(queue);

    // 7. egui setup using the shared device.
    let egui_ctx = egui::Context::default();
    let viewport_id = egui_ctx.viewport_id();
    let egui_state =
        egui_winit::State::new(egui_ctx.clone(), viewport_id, &window, None, None, None);
    let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);

    // 8. Build the app on the Settings screen and run.
    let app = App::new(
        device,
        queue,
        surface,
        surface_format,
        window,
        egui_state,
        egui_renderer,
        egui_ctx,
        base_dir,
        settings,
        language,
        active_gpu,
        available_gpus,
    );

    app.run(event_loop);

    Ok(())
}

fn app_icon() -> winit::window::Icon {
    let image = image::load_from_memory(include_bytes!("../assets/teekasfigure.png"))
        .expect("Bundled icon is a valid PNG")
        .to_rgba8();
    let (width, height) = image.dimensions();
    winit::window::Icon::from_rgba(image.into_raw(), width, height)
        .expect("Bundled icon has valid RGBA dimensions")
}
