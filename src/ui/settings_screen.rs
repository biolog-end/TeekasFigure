// The "Settings" screen: an egui form for configuring the approximator before
// launching generation. Features:
//   * media file picker (lists input_media/)
//   * smart sliders + toggles (conflicting/irrelevant options grey out)
//   * named presets (create / load / save / delete)
//   * English / Russian UI
//   * persists to settings.toml on Start (and on explicit Save)

use std::path::{Path, PathBuf};

use super::{
    native_dialog::{self, BrowsePurpose},
    thumbnails::Thumbnails,
};
use crate::io::{library, media_loader};
use crate::settings::{self, Settings};
use std::collections::HashSet;

use super::i18n::{self, Language};

/// Result of rendering the settings screen for one frame.
pub enum ScreenAction {
    /// Nothing to do this frame.
    None,
    /// User pressed Start with a valid media file and validated settings.
    Start {
        media_path: PathBuf,
        settings: Settings,
        language: Language,
        start: crate::io::resume::StartRequest,
    },
}

/// A preset selected in the Presets dropdown (either built into the app or a user file).
#[derive(Clone, PartialEq, Eq, Debug)]
enum SelectedPreset {
    Builtin(settings::BuiltinPresetId),
    User(String),
}

impl SelectedPreset {
    fn encode(&self) -> String {
        match self {
            Self::Builtin(id) => format!("builtin:{}", id.key()),
            Self::User(name) => format!("user:{name}"),
        }
    }

    fn decode(raw: &str) -> Option<Self> {
        if let Some(key) = raw.strip_prefix("builtin:") {
            settings::BuiltinPresetId::from_key(key).map(Self::Builtin)
        } else {
            raw.strip_prefix("user:")
                .filter(|name| !name.is_empty())
                .map(|name| Self::User(name.to_string()))
        }
    }
}

/// Lightweight UI selection state persisted next to `settings.toml` so
/// returning from a run or restarting the app keeps the last picked target
/// media and preset.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
struct UiState {
    #[serde(default)]
    selected_media: Option<String>,
    #[serde(default)]
    selected_preset: Option<String>,
    /// The scene folder the last video run wrote, for resuming it.
    #[serde(default)]
    last_scene_folder: Option<PathBuf>,
}

const UI_STATE_FILE: &str = "ui_state.toml";

fn load_ui_state(base_dir: &Path) -> UiState {
    std::fs::read_to_string(base_dir.join(UI_STATE_FILE))
        .ok()
        .and_then(|s| toml::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_ui_state(base_dir: &Path, state: &UiState) {
    if let Ok(text) = toml::to_string_pretty(state) {
        let _ = std::fs::write(base_dir.join(UI_STATE_FILE), text);
    }
}

pub fn remember_last_scene(base_dir: &Path, folder: &Path) {
    let mut state = load_ui_state(base_dir);
    state.last_scene_folder = Some(folder.to_path_buf());
    save_ui_state(base_dir, &state);
}

pub fn last_scene_folder(base_dir: &Path) -> Option<PathBuf> {
    load_ui_state(base_dir).last_scene_folder
}

/// Owns the editable settings form and all UI-only state.
pub struct SettingsScreen {
    /// Working copy of the settings (bound to the widgets).
    pub settings: Settings,
    /// Current UI language.
    pub language: Language,

    base_dir: PathBuf,
    settings_path: PathBuf,
    presets_dir: PathBuf,
    media_dir: PathBuf,

    /// Discovered media files in input_media/.
    media_files: Vec<PathBuf>,
    selected_media: Option<usize>,

    /// Discovered user preset names.
    presets: Vec<String>,
    selected_preset: Option<SelectedPreset>,
    new_preset_name: String,

    /// Last status line (message, is_error).
    status: Option<(String, bool)>,
    browser: Option<(
        BrowsePurpose,
        std::sync::mpsc::Receiver<native_dialog::DialogResult>,
    )>,
    job: Option<std::sync::mpsc::Receiver<JobResult>>,
    thumbnails: Thumbnails,
    shape_photos: Vec<library::ShapePhoto>,
    marked_media: HashSet<PathBuf>,
    marked_shapes: HashSet<PathBuf>,
    pending_delete: Vec<PathBuf>,
    pending_delete_base: PathBuf,
    undo_base: PathBuf,
    builtin_shape_sets: Vec<&'static library::BuiltinShapeSet>,
    folder_shape_sets: Vec<library::FolderShapeSet>,
    shape_sets: Vec<String>,
    displayed_shape_set: Option<String>,
    current_mob_view: Option<crate::io::mob_library::MobView>,
    /// The set when it is Happy Wheels letters or shapes.
    current_happy_wheels: Option<crate::io::happy_wheels::SetInfo>,
    /// Selected media and max texture size, and the canvas they give (probed once).
    media_canvas: Option<(PathBuf, u32, Option<[u32; 2]>)>,
    allpainter_available: bool,
    frame_form: super::frame_set_form::FrameSetForm,
    frame_progress: Option<std::sync::Arc<crate::io::frame_set::Progress>>,
    adaptation_progress: Option<std::sync::Arc<crate::io::frame_set::Progress>>,
    adaptation_preview: Option<crate::io::palette_adaptation::Report>,
    dropped_files: Vec<PathBuf>,
    can_undo: bool,
    pub dialog_owner: usize,
    conversion_source: PathBuf,
    conversion_destination: PathBuf,
    pub active_gpu: String,
    pub available_gpus: Vec<String>,
    pub shape_layer_limit: usize,
    start_form: super::start_form::StartForm,
    /// Device the scene re-render runs on.
    pub render_gpu: Option<(std::sync::Arc<wgpu::Device>, std::sync::Arc<wgpu::Queue>)>,
    render_height: u32,
    render_job: Option<RenderJob>,
    render_modal_open: bool,
}

struct RenderJob {
    control: std::sync::Arc<crate::io::scene_render::RenderControl>,
    handle: std::thread::JoinHandle<Result<PathBuf, crate::error::AppError>>,
}

impl Drop for SettingsScreen {
    fn drop(&mut self) {
        if let Some(job) = &self.render_job {
            job.control.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

struct JobResult {
    result: Result<String, String>,
    select_media: Option<PathBuf>,
    select_shape_set: Option<String>,
    mob_view: Option<crate::io::mob_library::MobView>,
    adapted: Option<crate::io::palette_adaptation::Report>,
}

impl SettingsScreen {
    fn is_builtin_shape_set(&self) -> bool {
        library::is_builtin_shape_set(self.settings.shape_set.as_deref())
    }

    fn current_folder_set(&self) -> Option<&library::FolderShapeSet> {
        let id = self.settings.shape_set.as_deref()?;
        self.folder_shape_sets.iter().find(|set| set.id == id)
    }

    fn is_read_only_shape_set(&self) -> bool {
        self.is_builtin_shape_set() || self.current_folder_set().is_some()
    }

    fn can_forget_shape_set(&self) -> bool {
        self.settings
            .shape_set
            .as_deref()
            .is_some_and(|id| !library::is_builtin_shape_set(Some(id)))
    }

    fn add_folder_shape_set(&mut self, folder: PathBuf) {
        let lang = self.language;
        match library::add_folder_shape_set(&self.base_dir, &folder) {
            Ok(added) => {
                self.settings.shape_set = added.id;
                self.refresh_library();
                self.enforce_smart_rules();
                let message = if added.already_exists {
                    format!(
                        "{} '{}' ({})",
                        lang.t("Selected existing set", "Выбран существующий набор"),
                        added.name,
                        added.image_count
                    )
                } else {
                    format!(
                        "{} '{}' ({})",
                        lang.t("Added set", "Добавлен набор"),
                        added.name,
                        added.image_count
                    )
                };
                self.set_status(message, false);
            }
            Err(error) => self.set_status(error, true),
        }
    }

    fn forget_selected_shape_set(&mut self) {
        let Some(id) = self.settings.shape_set.clone() else {
            return;
        };
        let lang = self.language;
        match library::forget_shape_set(&self.base_dir, &id) {
            Ok(name) => {
                self.settings.shape_set = None;
                self.refresh_library();
                self.enforce_smart_rules();
                self.set_status(
                    format!(
                        "{} '{}' ({})",
                        lang.t("Removed set from list", "Набор убран из списка"),
                        name,
                        lang.t(
                            "folder on disk was not deleted",
                            "папка на диске не удалена"
                        )
                    ),
                    false,
                );
            }
            Err(error) => self.set_status(error, true),
        }
    }

    fn is_mob_set(&self) -> bool {
        self.current_mob_view.is_some()
    }

    /// True when the neural network checkbox selects MobPainter (v3) rather than
    /// AllPainter: a Minecraft mob set in original-color (raw shapes) mode.
    fn uses_mobpainter(&self) -> bool {
        self.is_mob_set() && self.settings.use_original_colors
    }

    /// True when the active neural model cannot run together with non-uniform scaling
    /// (MobPainter v3, or when AllPainter weights are absent).
    fn neural_blocks_non_uniform_scale(&self) -> bool {
        self.uses_mobpainter() || !self.allpainter_available
    }

    /// True when any active setting is unsupported by Minecraft mob playback.
    fn has_minecraft_setting_conflicts(&self) -> bool {
        let is_video = self.selected_is_video();
        !self.settings.use_original_colors
            || self.settings.evolve_opacity
            || self.settings.evolve_non_uniform_scale
            || self.settings.evolve_hue
            || self.settings.evolve_saturation
            || self.settings.evolve_brightness
            || self.settings.grid_search
            || (is_video && self.settings.video_recolor)
            || (is_video && self.settings.interpolation_steps > 0)
            || (self.current_mob_view == Some(crate::io::mob_library::MobView::Front)
                && self.settings.evolve_rotation)
    }

    fn use_mob_settings(&mut self) {
        self.settings.use_original_colors = true;
        self.settings.evolve_opacity = false;
        self.settings.evolve_non_uniform_scale = false;
        self.settings.evolve_hue = false;
        self.settings.evolve_saturation = false;
        self.settings.evolve_brightness = false;
        self.settings.video_recolor = false;
        self.settings.grid_search = false;
        self.settings.interpolation_steps = 0;
        self.settings.export_scene = true;
        if self.current_mob_view == Some(crate::io::mob_library::MobView::Front) {
            self.settings.evolve_rotation = false;
        }
    }

    fn is_happy_wheels_set(&self) -> bool {
        self.current_happy_wheels.is_some()
    }

    fn is_happy_wheels_shape_set(&self) -> bool {
        self.current_happy_wheels.is_some_and(|info| info.shapes)
    }

    /// Brush scales that keep Happy Wheels letters or shapes within the sizes the
    /// game draws, for the selected media's canvas, or a 16:9 one while it is unknown.
    fn happy_wheels_scale_range(&self) -> Option<[f32; 2]> {
        let canvas = self.media_canvas.as_ref().and_then(|(_, _, canvas)| *canvas);
        self.current_happy_wheels.map(|info| {
            let resolution = self.settings.shape_resolution;
            match canvas {
                Some(canvas) => crate::io::happy_wheels::scale_range_for_canvas(info.sides, canvas, resolution),
                None => crate::io::happy_wheels::scale_range(info.sides, self.settings.max_texture_size, resolution),
            }
            .map(|v| (v * 1000.0).round() / 1000.0)
        })
    }

    /// Canvas size the generator will use for the selected media; probed once per
    /// media and max texture size, only for Happy Wheels letters.
    fn refresh_media_canvas(&mut self) {
        if !self.is_happy_wheels_set() {
            return;
        }
        let Some(path) = self.selected_media.and_then(|i| self.media_files.get(i)).cloned() else {
            self.media_canvas = None;
            return;
        };
        let max = self.settings.max_texture_size;
        if self.media_canvas.as_ref().is_some_and(|(p, m, _)| *p == path && *m == max) {
            return;
        }
        let canvas = if media_loader::is_video_path(&path) {
            crate::io::video::scaled_size(&path, max).ok()
        } else {
            image::image_dimensions(&path).ok().map(|(w, h)| fit_image([w, h], max))
        };
        self.media_canvas = Some((path, max, canvas));
    }

    /// True when a setting would distort letters or shapes in the Happy Wheels level.
    fn has_happy_wheels_setting_conflicts(&self) -> bool {
        let shapes = self.is_happy_wheels_shape_set();
        // Shapes can't slide; a stretched circle stays round on its own.
        let mode_conflict = if shapes {
            self.settings.move_only && self.settings.video_mode != settings::VideoMode::StaticScreen
        } else {
            self.settings.evolve_non_uniform_scale
        };
        self.happy_wheels_scale_range().is_some_and(|[low, high]| {
            mode_conflict || self.settings.scale_min < low || self.settings.scale_max > high
        })
    }

    fn use_happy_wheels_settings(&mut self) {
        if let Some([low, high]) = self.happy_wheels_scale_range() {
            self.settings.scale_min = low;
            self.settings.scale_max = high;
        }
        // Rectangles and triangles stretch in the game; letters don't.
        let shapes = self.is_happy_wheels_shape_set();
        self.settings.evolve_non_uniform_scale = shapes;
        if shapes {
            self.settings.move_only = false;
        }
        // The game plays the letters at its own 30 ticks a second; in-between
        // frames would only add letters or triggers.
        self.settings.interpolation_steps = 0;
        self.settings.target_fps = happy_wheels_fps(self.settings.target_fps);
        self.settings.export_scene = true;
    }

    fn happy_wheels_controls(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        let is_video = self.selected_is_video();
        let happy_wheels = self.settings.export_scene && self.is_happy_wheels_set();
        if happy_wheels && self.has_happy_wheels_setting_conflicts() {
            ui.colored_label(
                WARNING_ORANGE,
                if self.is_happy_wheels_shape_set() {
                    lang.t(
                        "⚠ Game shapes can't slide, so \"Shapes only move\" is off for them, and a side needs 5 units or more. Click \"Use settings for Happy Wheels\".",
                        "⚠ Фигуры игры не умеют скользить, поэтому «Фигуры только двигаются» для них выключается, а сторона должна быть от 5 единиц. Нажмите «Настроить для Happy Wheels».",
                    )
                } else {
                    lang.t(
                        "⚠ Letters need uniform scale and a scale range that keeps font sizes within 10–100. Click \"Use settings for Happy Wheels\".",
                        "⚠ Буквам нужны равномерный масштаб и диапазон масштаба, при котором размер шрифта остаётся в 10–100. Нажмите «Настроить для Happy Wheels».",
                    )
                },
            );
        }
        let fps = self.settings.target_fps;
        if happy_wheels && is_video && happy_wheels_fps(fps) != fps {
            ui.colored_label(
                WARNING_ORANGE,
                format!(
                    "{} {fps} FPS {} {} FPS.",
                    lang.t("⚠ The game counts 30 ticks a second:", "⚠ Игра считает 30 тиков в секунду:"),
                    lang.t(
                        "gives frames unequal tick counts and the video judders. Use",
                        "даёт кадрам неравное число тиков, и видео дёргается. Лучше",
                    ),
                    happy_wheels_fps(fps),
                ),
            );
        }
        let static_mode = is_video && self.settings.video_mode == settings::VideoMode::StaticScreen;
        if static_mode {
            ui.label(egui::RichText::new(lang.t(
                "In Static Screen mode, each letter is placed once in a foreground group and toggled via opacity triggers (deleted automatically after its last active frame).",
                "В режиме «Статический экран» каждая буква создаётся один раз в передней группе и переключается триггерами прозрачности (а после последнего кадра автоматически удаляется).",
            )).weak());
        } else {
            toggle(
                ui,
                is_video,
                &mut self.settings.move_only,
                lang.t("Shapes only move", "Фигуры только двигаются"),
            );
            ui.label(egui::RichText::new(lang.t(
                "Once placed, a video shape keeps its letter, size, rotation and color and only moves. The level then holds one letter per shape that slides, instead of a new set of letters for every frame: far fewer letters and faster loading, at some cost in quality.",
                "После появления фигура в видео сохраняет букву, размер, поворот и цвет и только двигается. Тогда в уровне по одной букве на фигуру, и она скользит, а не новый набор букв на каждый кадр: букв намного меньше и уровень грузится быстрее, но качество немного ниже.",
            )).weak());
            slider_f32(
                ui,
                is_video && self.settings.move_only,
                &mut self.settings.move_cost,
                0.0..=0.05,
                lang.t("Move penalty", "Штраф за перемещение"),
            );
            ui.label(egui::RichText::new(lang.t(
                "Every move is one command in the level. Higher = shapes move only when it pays off: a smaller level, slightly lower quality. 0.01: about −25% size at +2% error; past 0.02 shapes die instead of moving and the level stops shrinking.",
                "Каждое перемещение - отдельная команда в уровне. Больше = фигуры двигаются, только когда это окупается: уровень меньше, качество чуть ниже. 0.01: около −25% размера при +2% ошибки; после 0.02 фигуры начинают умирать вместо перемещения, и уровень больше не уменьшается.",
            )).weak());
            if happy_wheels && is_video && !self.settings.move_only {
                ui.label(lang.t(
                    "Every video frame becomes its own set of letters: the level holds frames × shapes letters and loads longer the more there are.",
                    "Каждый кадр видео - свой набор букв: в уровне будет кадры × фигуры букв, и чем их больше, тем дольше он загружается.",
                ));
            }
        }
        if ui
            .add_enabled(
                self.is_happy_wheels_set(),
                egui::Button::new(lang.t("Use settings for Happy Wheels", "Настроить для Happy Wheels")),
            )
            .clicked()
        {
            self.use_happy_wheels_settings();
        }
        ui.label(egui::RichText::new(lang.t(
            "Pick the \"Happy Wheels letters\" set and turn on scene export in General. When an image or video is done, happy_wheels_level.xml appears in its scene folder: copy all of it and paste it in the game's editor under Load Level. Letters are text boxes, so they don't count toward the shape limit. A video starts a second after the level does. The \"Happy Wheels shapes\" set uses the game's own rectangles, circles, rings and triangles: they count toward its limit of 10 000 art shapes and can't slide, so use them for images or Static Screen.",
            "Выбери набор «Буквы Happy Wheels» и включи экспорт сцены в «Основном». Когда картинка или видео готовы, в папке сцены появится happy_wheels_level.xml: скопируй его целиком и вставь в редакторе игры через Load Level. Буквы - это текстовые поля, поэтому лимит фигур они не тратят. Видео начинается через секунду после старта уровня. Набор «Фигуры Happy Wheels» - это собственные прямоугольники, круги, бублики и треугольники игры: они тратят её лимит в 10 000 фигур-арта и не умеют скользить, так что они для картинок и «Статического экрана».",
        )).weak());
    }

    pub fn new(base_dir: &Path, settings: Settings, language: Language) -> Self {
        let mut screen = Self {
            settings,
            language,
            base_dir: base_dir.to_path_buf(),
            settings_path: base_dir.join("settings.toml"),
            presets_dir: base_dir.join("presets"),
            media_dir: base_dir.join("input_media"),
            media_files: Vec::new(),
            selected_media: None,
            presets: Vec::new(),
            selected_preset: None,
            new_preset_name: String::new(),
            status: None,
            browser: None,
            job: None,
            thumbnails: Thumbnails::default(),
            shape_photos: Vec::new(),
            marked_media: HashSet::new(),
            marked_shapes: HashSet::new(),
            pending_delete: Vec::new(),
            pending_delete_base: base_dir.to_path_buf(),
            undo_base: base_dir.to_path_buf(),
            builtin_shape_sets: Vec::new(),
            folder_shape_sets: Vec::new(),
            shape_sets: Vec::new(),
            displayed_shape_set: None,
            current_mob_view: None,
            current_happy_wheels: None,
            media_canvas: None,
            allpainter_available: false,
            frame_form: Default::default(),
            frame_progress: None,
            adaptation_progress: None,
            adaptation_preview: None,
            dropped_files: Vec::new(),
            can_undo: false,
            dialog_owner: 0,
            conversion_source: base_dir.join("raw_shapes"),
            conversion_destination: base_dir.join("input_shapes"),
            active_gpu: String::new(),
            available_gpus: Vec::new(),
            shape_layer_limit: 2048,
            start_form: Default::default(),
            render_gpu: None,
            render_height: 1080,
            render_job: None,
            render_modal_open: false,
        };
        screen.refresh_media();
        screen.refresh_library();
        screen.refresh_presets();
        screen.restore_ui_state();
        screen.enforce_smart_rules();
        screen
    }

    fn restore_ui_state(&mut self) {
        let state = load_ui_state(&self.base_dir);
        if let Some(name) = state.selected_media {
            if let Some(idx) = self.media_files.iter().position(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy() == name)
                    .unwrap_or(false)
            }) {
                self.selected_media = Some(idx);
            }
        }
        if let Some(raw) = state.selected_preset {
            match SelectedPreset::decode(&raw) {
                Some(SelectedPreset::Builtin(id)) => {
                    self.selected_preset = Some(SelectedPreset::Builtin(id));
                }
                Some(SelectedPreset::User(name))
                    if self.presets.iter().any(|n| n == &name) =>
                {
                    self.selected_preset = Some(SelectedPreset::User(name));
                }
                _ => {}
            }
        }
    }

    fn save_ui_state(&self) {
        let selected_media = self
            .selected_media
            .and_then(|i| self.media_files.get(i))
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned());
        let selected_preset = self.selected_preset.as_ref().map(SelectedPreset::encode);
        save_ui_state(
            &self.base_dir,
            &UiState {
                selected_media,
                selected_preset,
                last_scene_folder: last_scene_folder(&self.base_dir),
            },
        );
    }

    /// Persist UI selections (selected media, preset) and valid settings on exit.
    pub fn persist_state(&self) {
        self.save_ui_state();
        if self.settings.validate().is_ok() {
            let _ = self.settings.save(&self.settings_path);
        }
    }

    /// Rescan input_media/ for supported files.
    fn refresh_media(&mut self) {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.media_dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(media_loader::is_supported_extension)
                        .unwrap_or(false)
            })
            .collect();
        files.sort_by_key(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default()
        });

        // Preserve the current selection by name if possible.
        let prev = self
            .selected_media
            .and_then(|i| self.media_files.get(i).cloned());
        self.media_files = files;
        self.selected_media = match prev {
            Some(prev_path) => self.media_files.iter().position(|p| *p == prev_path),
            None => None,
        };
        if self.selected_media.is_none() && !self.media_files.is_empty() {
            self.selected_media = Some(0);
        }
    }

    /// Rescan the presets directory.
    fn refresh_presets(&mut self) {
        self.presets = settings::list_presets(&self.presets_dir);
        if let Some(SelectedPreset::User(name)) = &self.selected_preset {
            if !self.presets.iter().any(|n| n == name) {
                self.selected_preset = None;
            }
        }
    }

    pub fn set_status(&mut self, message: impl Into<String>, is_error: bool) {
        self.status = Some((message.into(), is_error));
    }

    pub fn cancel_browser(&mut self) -> bool {
        if !self.pending_delete.is_empty() {
            self.pending_delete.clear();
            return true;
        }
        if !self.dropped_files.is_empty() {
            self.dropped_files.clear();
            return true;
        }
        self.browser.is_some() || self.job.is_some()
    }

    pub fn is_busy(&self) -> bool {
        self.browser.is_some() || self.job.is_some()
    }

    pub fn cancel_file_job(&self) {
        if let Some(progress) = &self.adaptation_progress {
            progress.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(progress) = &self.frame_progress {
            progress
                .cancelled
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn refresh_library(&mut self) {
        self.refresh_media();
        self.builtin_shape_sets = library::builtin_shape_sets(&self.base_dir);
        self.folder_shape_sets = library::folder_shape_sets(&self.base_dir);
        self.shape_sets = library::shape_sets(&self.base_dir);
        if let Some(id) = self.settings.shape_set.as_deref() {
            if library::is_forgotten_frame_set(&self.base_dir, id)
                || (id.starts_with("folder_")
                    && !self.folder_shape_sets.iter().any(|s| s.id == id))
            {
                self.settings.shape_set = None;
            }
        }
        let shape_root = self.shape_base();
        let is_read_only = self.is_read_only_shape_set();
        self.shape_photos =
            library::shapes_for_set(&self.base_dir, self.settings.shape_set.as_deref());
        self.current_mob_view = crate::io::mob_library::detect_mob_set(&shape_root);
        self.current_happy_wheels = crate::io::happy_wheels::set_info(&shape_root);
        self.allpainter_available =
            crate::algorithm::NeuralProposalModel::allpainter_present(&self.base_dir.join("models"));
        if self.displayed_shape_set != self.settings.shape_set {
            self.marked_shapes.clear();
            let conv_root = if is_read_only {
                &self.base_dir
            } else {
                &shape_root
            };
            self.conversion_source = conv_root.join("raw_shapes");
            self.conversion_destination = conv_root.join("input_shapes");
        }
        self.displayed_shape_set = self.settings.shape_set.clone();
        self.marked_media.retain(|p| self.media_files.contains(p));
        if is_read_only {
            self.marked_shapes.clear();
        } else {
            self.marked_shapes
                .retain(|p| self.shape_photos.iter().any(|s| s.preview == *p));
        }
        let undo_roots: Vec<PathBuf> = if is_read_only {
            vec![self.base_dir.clone()]
        } else {
            vec![self.base_dir.clone(), shape_root]
        };
        let last = undo_roots
            .into_iter()
            .filter_map(|root| {
                library::last_deleted(&root)
                    .map(|batch| (batch.file_name().unwrap().to_os_string(), root))
            })
            .max_by(|a, b| a.0.cmp(&b.0));
        self.can_undo = last.is_some();
        self.undo_base = last
            .map(|(_, root)| root)
            .unwrap_or_else(|| self.base_dir.clone());
        self.thumbnails.clear();
    }

    fn shape_base(&self) -> PathBuf {
        library::shape_root(&self.base_dir, self.settings.shape_set.as_deref())
    }

    /// Force settings into a self-consistent state (resolve conflicts).
    /// Called every frame so toggles immediately reflect their effects.
    fn enforce_smart_rules(&mut self) {
        // diversity_mode and the min-improvement threshold conflict: diversity
        // wants to always accept the best candidate so penalties can steer it.
        if self.settings.diversity_mode {
            self.settings.use_min_improvement = false;
        }
        // MobPainter does not support non-uniform scaling, so they cannot run together.
        if self.neural_blocks_non_uniform_scale() && self.settings.evolve_non_uniform_scale {
            self.settings.neural_proposals = false;
        }
    }

    /// Is the currently-selected media a video?
    fn selected_is_video(&self) -> bool {
        self.selected_media
            .and_then(|i| self.media_files.get(i))
            .map(|p| media_loader::is_video_path(p))
            .unwrap_or(false)
    }

    /// Render the whole screen and return any requested action.
    pub fn render(&mut self, ctx: &egui::Context) -> ScreenAction {
        ctx.data_mut(|data| data.insert_temp(egui::Id::new("ui_language"), self.language));
        self.poll_import(ctx);
        if self.displayed_shape_set != self.settings.shape_set {
            self.refresh_library();
        }
        self.thumbnails.poll(ctx);
        if !self.is_busy() && self.pending_delete.is_empty() && self.dropped_files.is_empty() {
            let import = ctx.input_mut(|input| {
                if input.consume_key(egui::Modifiers::CTRL | egui::Modifiers::SHIFT, egui::Key::O) {
                    Some(BrowsePurpose::Shapes)
                } else if input.consume_key(egui::Modifiers::CTRL, egui::Key::O) {
                    Some(BrowsePurpose::Media)
                } else {
                    None
                }
            });
            if let Some(purpose) = import {
                if matches!(purpose, BrowsePurpose::Shapes) && self.is_read_only_shape_set() {
                    self.set_status(
                        if self.is_builtin_shape_set() {
                            self.language.t(
                                "Built-in sets are read-only; switch to Main photo library or a custom set to add photos.",
                                "Встроенные наборы только для чтения; переключитесь на основную библиотеку или свой набор, чтобы добавить фото.",
                            )
                        } else {
                            self.language.t(
                                "Linked folder sets are read-only in the app; add files to the folder directly and click Refresh.",
                                "Подключённые папки открыты только для чтения; добавьте файлы прямо в папку и нажмите «Обновить».",
                            )
                        },
                        true,
                    );
                } else {
                    self.browse(purpose);
                }
            }
        }
        self.refresh_media_canvas();
        self.enforce_smart_rules();
        let mut action = ScreenAction::None;

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.header(ui);
                ui.separator();
                self.library_toolbar(ui);
                ui.columns(2, |columns| {
                    self.media_section(&mut columns[0]);
                    self.import_section(&mut columns[1]);
                });
                self.conversion_section(ui);
                ui.separator();
                self.gpu_section(ui);
                ui.separator();
                self.presets_section(ui);
                ui.separator();
                self.parameters(ui);
                ui.separator();
                action = self.footer(ui);
            });
        });

        self.file_modals(ctx);
        self.poll_render(ctx);
        if self.render_modal_open {
            let modal = egui::Modal::new(egui::Id::new("scene_render")).show(ctx, |ui| {
                ui.set_max_width(420.0);
                ui.heading(self.language.t("Video from a scene", "Видео из сцены"));
                self.render_controls(ui);
                if let Some((message, error)) = &self.status {
                    let color = if *error { WARNING_ORANGE } else { egui::Color32::from_rgb(130, 210, 170) };
                    ui.colored_label(color, message);
                }
                ui.separator();
                ui.button(self.language.t("Close", "Закрыть")).clicked()
            });
            if modal.inner || modal.should_close() {
                self.render_modal_open = false;
            }
        }
        let busy = self.is_busy();
        let frame_action = self.frame_form.show(
            ctx,
            self.language,
            busy,
            &self.base_dir,
            self.settings.shape_resolution,
        );
        match frame_action {
            Some(super::frame_set_form::Action::Browse) => self.browse(BrowsePurpose::VideoFrames),
            Some(super::frame_set_form::Action::Start(options, use_target)) => {
                self.create_frame_set(options, use_target)
            }
            None => {}
        }

        action
    }

    fn header(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        ui.horizontal(|ui| {
            ui.heading("TeekasFigure");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut changed = false;
                changed |= ui
                    .selectable_value(&mut self.language, Language::Russian, "Русский")
                    .changed();
                changed |= ui
                    .selectable_value(&mut self.language, Language::English, "English")
                    .changed();
                ui.label(lang.t("Language:", "Язык:"));
                if changed {
                    i18n::save_language(&self.base_dir, self.language);
                }
            });
        });
        ui.label(lang.t(
            "Configure the generator, then press Start.",
            "Настройте генератор и нажмите «Пуск».",
        ));
    }

    fn library_toolbar(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.t(
                "Add files with the buttons or drag them into this window.",
                "Добавьте файлы кнопками или перетащите их в это окно.",
            ));
            if ui
                .add_enabled(
                    !self.is_busy(),
                    egui::Button::new(lang.t("Refresh", "Обновить")),
                )
                .clicked()
            {
                self.refresh_library();
            }
            if ui
                .add_enabled(
                    self.can_undo && !self.is_busy(),
                    egui::Button::new(lang.t("Undo deletion", "Отменить удаление")),
                )
                .clicked()
            {
                let base = self.undo_base.clone();
                self.start_job(move || {
                    library::undo_delete(&base).map(|()| "Restored / Восстановлено".into())
                });
            }
        });
        if self.is_busy() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(if self.browser.is_some() {
                    lang.t(
                        "Choose files in the Windows dialog…",
                        "Выберите файлы в окне Windows…",
                    )
                } else {
                    lang.t("Processing files…", "Обработка файлов…")
                });
            });
        }
        if let Some(progress) = &self.frame_progress {
            let done = progress
                .completed
                .load(std::sync::atomic::Ordering::Relaxed);
            let total = progress
                .total
                .load(std::sync::atomic::Ordering::Relaxed)
                .max(1);
            ui.label(progress.stage.lock().unwrap().as_str());
            ui.add(
                egui::ProgressBar::new(done as f32 / total as f32)
                    .text(format!("{done} / {total}")),
            );
            if ui
                .button(lang.t("Cancel extraction", "Отменить создание набора"))
                .clicked()
            {
                progress
                    .cancelled
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if let Some(progress) = &self.adaptation_progress {
            let done = progress.completed.load(std::sync::atomic::Ordering::Relaxed);
            let total = progress.total.load(std::sync::atomic::Ordering::Relaxed);
            ui.label(progress.stage.lock().unwrap().as_str());
            if total > 0 {
                ui.add(egui::ProgressBar::new((done as f32 / total as f32).min(1.0)).text(format!("{done} / ~{total}")));
            } else {
                ui.label(format!("{}: {done}", lang.t("Frames processed", "Обработано кадров")));
            }
            if ui.button(lang.t("Cancel adaptation", "Отменить адаптацию")).clicked() {
                progress.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if let Some((message, error)) = &self.status {
            ui.colored_label(
                if *error {
                    egui::Color32::from_rgb(255, 140, 100)
                } else {
                    egui::Color32::from_rgb(130, 210, 170)
                },
                message,
            );
        }
        ui.add_space(6.0);
    }

    fn browse(&mut self, purpose: BrowsePurpose) {
        let folder = match purpose {
            BrowsePurpose::Source => self.conversion_source.clone(),
            BrowsePurpose::Destination => self.conversion_destination.clone(),
            BrowsePurpose::SceneFolder => self.base_dir.join("output"),
            BrowsePurpose::ShapeFolder => self
                .current_folder_set()
                .and_then(|set| set.path.parent())
                .filter(|parent| parent.is_dir())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| self.base_dir.clone()),
            _ => self.base_dir.clone(),
        };
        self.browser = Some((
            purpose,
            native_dialog::open(
                purpose,
                folder,
                self.dialog_owner,
                self.language == Language::Russian,
            ),
        ));
    }

    fn media_section(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.heading(lang.t("1. What to recreate", "1. Что собираем"));
            ui.label(lang.t(
                "Choose the target image or video. Click its preview to use it.",
                "Образец для финального результата. Нажмите на превью, чтобы выбрать его.",
            ));
            ui.add_enabled_ui(!self.is_busy(), |ui| {
                if ui
                    .button(lang.t("+ Add images / videos…", "+ Добавить фото / видео…"))
                    .on_hover_text("Ctrl+O")
                    .clicked()
                {
                    self.browse(BrowsePurpose::Media);
                }
                let chosen = self
                    .selected_media
                    .and_then(|i| self.media_files.get(i))
                    .cloned();
                let (pick, _) = photo_grid(
                    ui,
                    "target_library",
                    &self.media_files,
                    chosen.as_ref(),
                    &mut self.marked_media,
                    &mut self.thumbnails,
                    lang,
                    false,
                    false,
                );
                if let Some(pick) = pick {
                    self.selected_media = self.media_files.iter().position(|p| *p == pick);
                    self.save_ui_state();
                }
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .small_button(lang.t("Mark all", "Отметить все"))
                        .clicked()
                    {
                        self.marked_media.extend(self.media_files.clone());
                    }
                    if ui
                        .small_button(lang.t("Clear marks", "Снять отметки"))
                        .clicked()
                    {
                        self.marked_media.clear();
                    }
                    if ui
                        .add_enabled(
                            !self.marked_media.is_empty(),
                            egui::Button::new(format!(
                                "{} ({})",
                                lang.t("Delete", "Удалить"),
                                self.marked_media.len()
                            )),
                        )
                        .clicked()
                    {
                        self.pending_delete = self.marked_media.iter().cloned().collect();
                        self.pending_delete_base = self.base_dir.clone();
                    }
                });
            });
            if let Some(path) = self.selected_media.and_then(|i| self.media_files.get(i)) {
                ui.colored_label(
                    egui::Color32::from_rgb(110, 200, 250),
                    format!(
                        "{}: {}",
                        lang.t("Target", "Выбрано"),
                        path.file_name().unwrap_or_default().to_string_lossy()
                    ),
                );
            } else {
                ui.label(lang.t(
                    "Add a target to start.",
                    "Добавьте образец для начала работы.",
                ));
            }
            self.adaptation_section(ui);
        });
    }

    fn adaptation_section(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        let target = self.selected_media.and_then(|i| self.media_files.get(i)).cloned();
        let raw_dir = library::shape_dir(&self.base_dir, self.settings.shape_set.as_deref(), true);
        let has_raw = self.shape_photos.iter().any(|p| p.preview.parent() == Some(raw_dir.as_path()));
        ui.separator();
        if ui.add_enabled(!self.is_busy() && target.is_some() && has_raw,
            egui::Button::new(lang.t("Optimize for selected sprite set", "Оптимизировать под выбранный набор"))).clicked() {
            self.adapt_target(target.clone().unwrap());
        }
        ui.small(lang.t(
            "Creates and selects a new target. Original stays in the library. Best suited to original-color sprites.",
            "Создаёт и выбирает новый образец. Исходник остаётся в библиотеке. Для спрайтов с исходными цветами.",
        ));
        if !has_raw {
            ui.small(lang.t("Add original sprites to this set first.", "Сначала добавьте исходные спрайты в этот набор."));
        }
        egui::CollapsingHeader::new(lang.t("Palette adaptation controls", "Параметры адаптации палитры"))
            .show(ui, |ui| {
                ui.add_enabled_ui(!self.is_busy(), |ui| {
                    let options = &mut self.settings.palette_adaptation;
                    slider_u32(ui,true,&mut options.colors,4..=64,lang.t("Palette colors (up to 256)", "Цветов в палитре (до 256)"));
                    slider_f32(ui,true,&mut options.strength,0.0..=1.0,lang.t("Adaptation strength", "Сила адаптации"));
                    slider_f32(ui,true,&mut options.smoothing,0.0..=1.0,lang.t("Edge-preserving smoothing", "Сглаживание с сохранением границ"));
                    slider_f32(ui,true,&mut options.contrast,0.0..=1.0,lang.t("Luma contrast / detail", "Контраст и детали по яркости"));
                    slider_f32(ui,true,&mut options.desaturation,0.0..=1.0,lang.t("Desaturation", "Приглушение насыщенности"));
                    toggle(ui,true,&mut options.mix_colors,lang.t("Mix palette colors (stable dithering)", "Смешивать цвета палитры (стабильный дизеринг)"));
                    slider_u32(ui,options.mix_colors,&mut options.dither_size,1..=16,
                        lang.t("Pattern cell (target px)", "Размер ячейки (px образца)"));
                });
                ui.small(lang.t(
                    "Palette and exposure stay fixed throughout the video. Resolution and FPS use generation settings. Large sprites cannot reproduce a fine pixel pattern; try larger cells or disable mixing.",
                    "Палитра и параметры яркости постоянны для всего видео. Размер и FPS - из настроек генерации. Крупные спрайты не повторят мелкую сетку: увеличьте ячейки или выключите смешивание.",
                ));
            });
        if let Some((source,adapted,palette)) = self.adaptation_preview.as_ref()
            .map(|p| (p.source.clone(),p.path.clone(),p.palette.clone())) {
            if target.as_ref() == Some(&adapted) || target.as_ref() == Some(&source) {
                ui.horizontal(|ui| {
                    for (path,label) in [(&source,lang.t("Original", "Исходник")),(&adapted,lang.t("Adapted", "Адаптировано"))] {
                        ui.vertical(|ui| {
                            ui.label(label);
                            if let Some(texture) = self.thumbnails.get(path) {
                                let size = texture.size_vec2();
                                ui.image((texture.id(),size * (120.0 / size.x).min(80.0 / size.y)));
                            }
                            if ui.add_enabled(!self.is_busy(),egui::Button::new(lang.t("Use", "Выбрать"))).clicked() {
                                self.selected_media = self.media_files.iter().position(|p| p == path);
                                self.save_ui_state();
                            }
                        });
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(lang.t("Set palette:", "Палитра набора:"));
                    for color in &palette {
                        let (rect,_) = ui.allocate_exact_size(egui::vec2(12.0,12.0),egui::Sense::hover());
                        ui.painter().rect_filled(rect,2.0,egui::Color32::from_rgb(color[0],color[1],color[2]));
                    }
                });
            }
        }
    }

    fn adapt_target(&mut self, source: PathBuf) {
        let base = self.base_dir.clone();
        let shape_folder = library::shape_dir(&self.base_dir, self.settings.shape_set.as_deref(), true);
        let settings = self.settings.clone();
        let layer_limit = self.shape_layer_limit;
        let progress = std::sync::Arc::new(crate::io::frame_set::Progress::default());
        self.adaptation_progress = Some(progress.clone());
        self.start_file_job(move || {
            match crate::io::palette_adaptation::create(&base,&source,&shape_folder,settings.shape_resolution,layer_limit,
                settings.max_texture_size,settings.target_fps,settings.preserve_audio,settings.luma_weight,
                &settings.palette_adaptation,&progress) {
                Ok(report) => JobResult {
                    result: Ok(report.message.clone()), select_media: Some(report.path.clone()),
                    select_shape_set: None, mob_view: None, adapted: Some(report),
                },
                Err(error) => JobResult { result:Err(error),select_media:None,select_shape_set:None,mob_view:None,adapted:None },
            }
        });
    }

    fn import_section(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.heading(lang.t("2. Building blocks", "2. Из каких картинок"));
            ui.label(lang.t("Photos used to build the target. Grayscale copies are prepared automatically.", "Фотографии, из которых строится образец. Чёрно-белые копии готовятся автоматически."));
            ui.add_enabled_ui(!self.is_busy(), |ui| {
                let selected_set_label = match self.settings.shape_set.as_deref() {
                    None => lang.t("Main photo library", "Основная библиотека").to_string(),
                    Some(name) => library::find_builtin_shape_set(name)
                        .map(|set| lang.t(set.en, set.ru).to_string())
                        .or_else(|| {
                            self.folder_shape_sets
                                .iter()
                                .find(|set| set.id == name)
                                .map(|set| set.name.clone())
                        })
                        .unwrap_or_else(|| name.to_string()),
                };
                let mut forget_clicked = false;
                ui.horizontal_wrapped(|ui| {
                    egui::ComboBox::from_id_salt("active_shape_set")
                        .selected_text(selected_set_label)
                        .show_ui(ui, |ui| {
                            if !self.builtin_shape_sets.is_empty() {
                                ui.label(
                                    egui::RichText::new(lang.t("Built-in", "Встроенные"))
                                        .small()
                                        .weak(),
                                );
                                for set in &self.builtin_shape_sets {
                                    ui.selectable_value(
                                        &mut self.settings.shape_set,
                                        Some(set.id.to_string()),
                                        lang.t(set.en, set.ru),
                                    );
                                }
                                ui.separator();
                                ui.label(
                                    egui::RichText::new(lang.t("Custom", "Свои"))
                                        .small()
                                        .weak(),
                                );
                            }
                            ui.selectable_value(
                                &mut self.settings.shape_set,
                                None,
                                lang.t("Main photo library", "Основная библиотека"),
                            );
                            for set in &self.folder_shape_sets {
                                ui.selectable_value(
                                    &mut self.settings.shape_set,
                                    Some(set.id.clone()),
                                    &set.name,
                                )
                                .on_hover_text(set.path.display().to_string());
                            }
                            for name in &self.shape_sets {
                                ui.selectable_value(
                                    &mut self.settings.shape_set,
                                    Some(name.clone()),
                                    name,
                                );
                            }
                        });
                    let can_forget = self.can_forget_shape_set();
                    if ui
                        .add_enabled(
                            can_forget,
                            egui::Button::new(lang.t("Remove set", "Убрать набор")),
                        )
                        .on_hover_text(if can_forget {
                            lang.t(
                                "Forget this set in the app without deleting the folder or files on disk.",
                                "Убрать набор из списка приложения, не удаляя папку и файлы на диске.",
                            )
                        } else {
                            lang.t(
                                "Only custom sets can be removed from the list.",
                                "Из списка можно убрать только свои наборы.",
                            )
                        })
                        .clicked()
                    {
                        forget_clicked = true;
                    }
                });
                if forget_clicked {
                    self.forget_selected_shape_set();
                } else if self.displayed_shape_set != self.settings.shape_set {
                    self.refresh_library();
                    self.enforce_smart_rules();
                }
                let is_builtin_set = self.is_builtin_shape_set();
                let current_folder = self.current_folder_set().cloned();
                let is_read_only = is_builtin_set || current_folder.is_some();
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button(lang.t("+ Add folder as set…", "+ Добавить папку как набор…"))
                        .on_hover_text(lang.t(
                            "Register any folder with images as a set. Files stay in place and are never modified or deleted.",
                            "Добавить любую папку с картинками как набор. Файлы остаются на месте, приложение их не изменяет и не удаляет.",
                        ))
                        .clicked()
                    {
                        self.browse(BrowsePurpose::ShapeFolder);
                    }
                    if ui.button(lang.t("Create set from video…", "Создать набор из видео…")).clicked() {
                        self.frame_form.open = true;
                        if let Some(path) = self.selected_media.and_then(|i|self.media_files.get(i)).filter(|p|media_loader::is_video_path(p)) { self.frame_form.video = Some(path.clone()); }
                    }
                    if ui
                        .button(lang.t("Video from a scene…", "Видео из сцены…"))
                        .on_hover_text(lang.t(
                            "Make a video at any resolution from an exported scene.",
                            "Сделать видео в любом разрешении из сохранённой сцены.",
                        ))
                        .clicked()
                    {
                        self.render_modal_open = true;
                    }
                });
                let add_button = ui
                    .add_enabled(
                        !is_read_only,
                        egui::Button::new(lang.t("+ Add photos…", "+ Добавить фотографии…")),
                    )
                    .on_hover_text(if is_builtin_set {
                        lang.t(
                            "Built-in sets are read-only. Switch to Main photo library to add photos.",
                            "Встроенные наборы только для чтения. Переключитесь на основную библиотеку, чтобы добавить фото.",
                        )
                    } else if current_folder.is_some() {
                        lang.t(
                            "Linked folders are read-only in the app. Add files directly to the folder and click Refresh.",
                            "Подключённые папки открыты только для чтения. Добавьте файлы прямо в папку и нажмите «Обновить».",
                        )
                    } else {
                        "Ctrl+Shift+O"
                    });
                if add_button.clicked() {
                    self.browse(BrowsePurpose::Shapes);
                }
                let paths: Vec<_> = self.shape_photos.iter().map(|p| p.preview.clone()).collect();
                photo_grid(
                    ui,
                    "shape_library",
                    &paths,
                    None,
                    &mut self.marked_shapes,
                    &mut self.thumbnails,
                    lang,
                    !is_read_only,
                    is_read_only,
                );
                if is_builtin_set {
                    ui.small(lang.t(
                        "Built-in set (read-only).",
                        "Встроенный набор (только чтение).",
                    ));
                } else if let Some(folder_set) = current_folder {
                    if !folder_set.path.is_dir() {
                        ui.colored_label(
                            WARNING_ORANGE,
                            format!(
                                "⚠ {}: {}",
                                lang.t("Folder not found", "Папка не найдена"),
                                folder_set.path.display()
                            ),
                        );
                    } else {
                        ui.small(format!(
                            "{}: {}",
                            lang.t(
                                "Linked folder (read-only)",
                                "Подключённая папка (только чтение)"
                            ),
                            folder_set.path.display()
                        ));
                    }
                } else {
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button(lang.t("Mark all", "Отметить все")).clicked() { self.marked_shapes.extend(paths); }
                        if ui.small_button(lang.t("Clear marks", "Снять отметки")).clicked() { self.marked_shapes.clear(); }
                        if ui.add_enabled(!self.marked_shapes.is_empty(), egui::Button::new(format!("{} ({})", lang.t("Delete", "Удалить"), self.marked_shapes.len()))).clicked() {
                            self.pending_delete = self.shape_photos.iter().filter(|p| self.marked_shapes.contains(&p.preview)).flat_map(|p| p.files()).collect();
                            self.pending_delete_base = self.shape_base();
                        }
                    });
                }
            });
            let raw_dir = library::shape_dir(&self.base_dir, self.settings.shape_set.as_deref(), true);
            let ready = self.shape_photos.iter().filter(|p| if self.settings.use_original_colors {
                p.preview.parent() == Some(raw_dir.as_path())
            } else { p.prepared.is_some() }).count();
            ui.label(format!("{}: {ready} / {} · {}", lang.t("Available", "Доступно"), self.shape_photos.len(), if self.settings.use_original_colors {
                lang.t("original colors", "исходные цвета")
            } else { lang.t("grayscale shapes", "чёрно-белые фигуры") }));
            if ready < self.shape_photos.len() {
                ui.small(lang.t("Some files need conversion or are available in the other color mode.", "Часть файлов требует конвертации или доступна в другом цветовом режиме."));
            }
        });
    }

    fn conversion_section(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        egui::CollapsingHeader::new(lang.t("Folder conversion", "Конвертация папки")).show(ui, |ui| {
            ui.add_enabled_ui(!self.is_busy(), |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.button(lang.t("Source folder…", "Исходная папка…")).clicked() { self.browse(BrowsePurpose::Source); }
                    ui.label(self.conversion_source.display().to_string());
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button(lang.t("Output folder…", "Папка результата…")).clicked() { self.browse(BrowsePurpose::Destination); }
                    ui.label(self.conversion_destination.display().to_string());
                });
                ui.label(lang.t("Matching prepared PNG copies are updated. Use the default output folder to include them in generation.", "Готовые одноимённые PNG-копии обновляются. Для сборки используйте папку результата по умолчанию."));
                if ui.button(lang.t("Reset folders", "Папки по умолчанию")).clicked() {
                    let root = if self.is_read_only_shape_set() {
                        self.base_dir.clone()
                    } else {
                        self.shape_base()
                    };
                    self.conversion_source = root.join("raw_shapes");
                    self.conversion_destination = root.join("input_shapes");
                }
                if ui.button(lang.t("Convert folder to grayscale", "Конвертировать в чёрно-белые фигуры")).clicked() {
                    let source = self.conversion_source.clone();
                    let dest = self.conversion_destination.clone();
                    let resolution = self.settings.shape_resolution;
                    self.start_job(move || crate::io::shape_conversion::convert_folder(&source, &dest, resolution));
                }
            });
        });
    }

    fn start_job(&mut self, work: impl FnOnce() -> Result<String, String> + Send + 'static) {
        self.start_file_job(move || JobResult {
            result: work(),
            select_media: None,
            select_shape_set: None,
            mob_view: None,
            adapted: None,
        });
    }

    fn start_file_job(&mut self, work: impl FnOnce() -> JobResult + Send + 'static) {
        let (tx, rx) = std::sync::mpsc::channel();
        self.job = Some(rx);
        self.status = None;
        std::thread::spawn(move || {
            let _ = tx.send(work());
        });
    }

    fn import_paths(&mut self, paths: Vec<PathBuf>, shapes: bool) {
        let base = if shapes {
            self.shape_base()
        } else {
            self.base_dir.clone()
        };
        let resolution = self.settings.shape_resolution;
        self.start_file_job(move || {
            let report = library::import(&base, &paths, shapes, resolution);
            let message = report.message();
            JobResult {
                result: if report.errors.is_empty() {
                    Ok(message)
                } else {
                    Err(message)
                },
                select_media: report.first_media,
                select_shape_set: None,
                mob_view: None,
                adapted: None,
            }
        });
    }

    fn create_frame_set(&mut self, options: crate::io::frame_set::Options, use_target: bool) {
        let base = self.base_dir.clone();
        let progress = std::sync::Arc::new(crate::io::frame_set::Progress::default());
        self.frame_progress = Some(progress.clone());
        self.start_file_job(move || {
            match crate::io::frame_set::create(&base, &options, &progress) {
                Ok(name) => {
                    let count = library::scan(
                        &base.join("frame_sets").join(&name).join("raw_shapes"),
                        false,
                    )
                    .len();
                    let mut message = format!("Set created / Набор создан: {count}");
                    let mut target = None;
                    if use_target {
                        let report =
                            library::import(&base, &[options.video], false, options.resolution);
                        if !report.errors.is_empty() {
                            message.push_str(&format!(". {}", report.message()));
                        }
                        target = report.first_media;
                    }
                    JobResult {
                        result: Ok(message),
                        select_media: target,
                        select_shape_set: Some(name),
                        mob_view: None,
                        adapted: None,
                    }
                }
                Err(error) => JobResult {
                    result: Err(error),
                    select_media: None,
                    select_shape_set: None,
                    mob_view: None,
                    adapted: None,
                },
            }
        });
    }

    fn poll_import(&mut self, ctx: &egui::Context) {
        if let Some(job) = &self.job {
            match job.try_recv() {
                Ok(outcome) => {
                    self.job = None;
                    self.frame_progress = None;
                    self.adaptation_progress = None;
                    if let Some(report) = outcome.adapted {
                        self.adaptation_preview = Some(report);
                    }
                    if let Some(view) = outcome.mob_view {
                        self.use_mob_settings();
                        self.settings.evolve_rotation = view == crate::io::mob_library::MobView::Top;
                    }
                    if let Some(set) = outcome.select_shape_set {
                        self.settings.shape_set = Some(set);
                    }
                    self.refresh_library();
                    if let Some(path) = outcome.select_media {
                        self.selected_media = self.media_files.iter().position(|p| *p == path);
                        self.save_ui_state();
                    }
                    match outcome.result {
                        Ok(m) => self.set_status(m, false),
                        Err(m) => self.set_status(m, true),
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.job = None;
                    self.frame_progress = None;
                    self.adaptation_progress = None;
                    self.refresh_library();
                    self.set_status("File operation failed / Ошибка обработки файлов", true);
                }
                Err(_) => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
            }
        }
        let selection = self
            .browser
            .as_ref()
            .and_then(|(purpose, rx)| match rx.try_recv() {
                Ok(paths) => Some((*purpose, paths)),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some((
                    *purpose,
                    Err("Windows dialog closed unexpectedly / Ошибка окна выбора".into()),
                )),
                Err(_) => None,
            });
        if let Some((purpose, result)) = selection {
            self.browser = None;
            match result {
                Ok(paths) if !paths.is_empty() => {
                    match purpose {
                        BrowsePurpose::Source => self.conversion_source = paths[0].clone(),
                        BrowsePurpose::Destination => {
                            self.conversion_destination = paths[0].clone()
                        }
                        BrowsePurpose::Media => self.import_paths(paths, false),
                        BrowsePurpose::Shapes => self.import_paths(paths, true),
                        BrowsePurpose::ShapeFolder => self.add_folder_shape_set(paths[0].clone()),
                        BrowsePurpose::VideoFrames => {
                            self.frame_form.video = Some(paths[0].clone())
                        }
                        BrowsePurpose::SceneFolder => self.start_render(paths[0].clone()),
                        BrowsePurpose::MinecraftMobs => {
                            let base = self.base_dir.clone();
                            let folder = paths[0].clone();
                            let resolution = self.settings.shape_resolution;
                            self.start_file_job(move || match crate::io::mob_library::import_set(&base,&folder,resolution) {
                            Ok(imported) => JobResult {result:Ok("Mob set imported / Набор мобов добавлен".into()),select_media:None,select_shape_set:Some(imported.name),mob_view:Some(imported.view),adapted:None},
                            Err(error) => JobResult {result:Err(error),select_media:None,select_shape_set:None,mob_view:None,adapted:None},
                        });
                        }
                    }
                }
                Err(e) => self.set_status(e, true),
                _ => {}
            }
        }
    }

    fn file_modals(&mut self, ctx: &egui::Context) {
        let lang = self.language;
        let dropped: Vec<_> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for path in dropped {
            if !self.dropped_files.contains(&path) {
                self.dropped_files.push(path);
            }
        }
        if !ctx.input(|i| i.raw.hovered_files.is_empty()) {
            egui::Area::new(egui::Id::new("drop_hint"))
                .order(egui::Order::Tooltip)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style())
                        .inner_margin(24.0)
                        .show(ui, |ui| {
                            ui.heading(
                                lang.t("Drop files to add them", "Отпустите файлы, чтобы добавить"),
                            );
                            ui.label(lang.t(
                                "Next, choose target or building blocks.",
                                "Затем выберите: образец или картинки для сборки.",
                            ));
                        });
                });
        }
        if !self.dropped_files.is_empty() && !self.is_busy() {
            egui::Modal::new(egui::Id::new("drop_destination")).show(ctx, |ui| {
                ui.heading(lang.t("Where to add the files?", "Куда добавить файлы?"));
                ui.label(format!(
                    "{}: {}",
                    lang.t("Files", "Файлов"),
                    self.dropped_files.len()
                ));
                ui.label(lang.t(
                    "The app copies files; external originals stay in place.",
                    "Приложение скопирует файлы; исходные фотографии останутся на месте.",
                ));
                if ui
                    .button(lang.t(
                        "1. Target images / videos",
                        "1. Что собираем - фото / видео",
                    ))
                    .clicked()
                {
                    let paths = std::mem::take(&mut self.dropped_files);
                    self.import_paths(paths, false);
                }
                let shapes_drop_label = if self.is_read_only_shape_set() {
                    lang.t(
                        "2. Building block photos (Main photo library)",
                        "2. Из каких картинок (Основная библиотека)",
                    )
                } else {
                    lang.t(
                        "2. Building block photos",
                        "2. Из каких картинок - фотографии",
                    )
                };
                if ui.button(shapes_drop_label).clicked() {
                    let paths = std::mem::take(&mut self.dropped_files);
                    if self.is_read_only_shape_set() {
                        self.settings.shape_set = None;
                        self.refresh_library();
                        self.enforce_smart_rules();
                    }
                    self.import_paths(paths, true);
                }
                if ui.button(lang.t("Cancel", "Отмена")).clicked() {
                    self.dropped_files.clear();
                }
            });
        } else if !self.pending_delete.is_empty() && !self.is_busy() {
            egui::Modal::new(egui::Id::new("delete_photos")).show(ctx, |ui| {
                ui.heading(lang.t("Remove marked photos?", "Удалить отмеченные фотографии?"));
                ui.label(lang.t("Library files and their prepared copies will be moved to the app trash. External originals stay in place. Use Undo deletion to restore them, even after restarting.", "Файлы библиотеки и их готовые копии переместятся в корзину приложения. Внешние оригиналы останутся на месте. Кнопка «Отменить удаление» восстановит файлы, даже после перезапуска."));
                ui.horizontal(|ui| {
                    if ui.button(lang.t("Delete", "Удалить")).clicked() {
                        let paths = std::mem::take(&mut self.pending_delete);
                        let base = self.pending_delete_base.clone();
                        self.start_job(move || library::delete(&base, &paths).map(|()| "Removed from library. Undo deletion is available. / Удалено из библиотеки. Можно отменить удаление.".into()));
                    }
                    if ui.button(lang.t("Cancel", "Отмена")).clicked() { self.pending_delete.clear(); }
                });
            });
        }
    }

    fn gpu_section(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        ui.strong(format!(
            "{}: {}",
            lang.t("Active GPU", "Используемая видеокарта"),
            self.active_gpu
        ));
        egui::ComboBox::from_id_salt("gpu_preference")
            .selected_text(self.settings.gpu_adapter.as_deref().unwrap_or(lang.t(
                "Auto: prefer discrete GPU",
                "Авто: приоритет дискретной GPU",
            )))
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.settings.gpu_adapter,
                    None,
                    lang.t(
                        "Auto: prefer discrete GPU",
                        "Авто: приоритет дискретной GPU",
                    ),
                );
                for name in &self.available_gpus {
                    ui.selectable_value(&mut self.settings.gpu_adapter, Some(name.clone()), name);
                }
            });
        ui.label(lang.t(
            "GPU selection takes effect after saving settings and restarting the app.",
            "Выбор GPU применяется после сохранения настроек и перезапуска приложения.",
        ));
        if self
            .settings
            .gpu_adapter
            .as_ref()
            .map(|name| !self.available_gpus.contains(name))
            .unwrap_or(false)
        {
            ui.colored_label(
                egui::Color32::from_rgb(255, 160, 45),
                lang.t(
                    "Saved GPU is unavailable; using the active GPU shown above.",
                    "Сохранённая GPU недоступна; используется видеокарта, указанная выше.",
                ),
            );
        }
    }

    fn presets_section(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        ui.strong(lang.t("Presets", "Пресеты"));

        ui.horizontal(|ui| {
            let selected_label = match &self.selected_preset {
                Some(SelectedPreset::Builtin(id)) => {
                    let p = settings::find_builtin_preset(*id);
                    lang.t(p.en, p.ru).to_string()
                }
                Some(SelectedPreset::User(name)) => name.clone(),
                None => lang.t("- none -", "- нет -").to_string(),
            };

            let prev_preset = self.selected_preset.clone();
            egui::ComboBox::from_id_salt("preset_picker")
                .selected_text(selected_label)
                .width(220.0)
                .show_ui(ui, |ui| {
                    ui.label(
                        egui::RichText::new(lang.t("Built-in", "Встроенные"))
                            .small()
                            .weak(),
                    );
                    for p in settings::builtin_presets() {
                        ui.selectable_value(
                            &mut self.selected_preset,
                            Some(SelectedPreset::Builtin(p.id)),
                            lang.t(p.en, p.ru),
                        );
                    }
                    if !self.presets.is_empty() {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(lang.t("Saved", "Сохранённые"))
                                .small()
                                .weak(),
                        );
                        for name in &self.presets {
                            ui.selectable_value(
                                &mut self.selected_preset,
                                Some(SelectedPreset::User(name.clone())),
                                name.clone(),
                            );
                        }
                    }
                });
            if self.selected_preset != prev_preset {
                self.save_ui_state();
            }

            let has_selection = self.selected_preset.is_some();
            if ui
                .add_enabled(
                    has_selection,
                    egui::Button::new(lang.t("Load", "Загрузить")),
                )
                .clicked()
            {
                match self.selected_preset.clone() {
                    Some(SelectedPreset::Builtin(id)) => {
                        let p = settings::find_builtin_preset(id);
                        self.settings = p.apply_preserving(&self.settings);
                        if matches!(
                            id,
                            settings::BuiltinPresetId::MobsFast
                                | settings::BuiltinPresetId::MobsQuality
                        ) && !self.is_mob_set()
                            && self
                                .builtin_shape_sets
                                .iter()
                                .any(|s| s.id == library::BUILTIN_MOB_SET_ID)
                        {
                            self.settings.shape_set = Some(library::BUILTIN_MOB_SET_ID.to_string());
                            self.refresh_library();
                        }
                        self.enforce_smart_rules();
                        self.save_ui_state();
                        self.set_status(
                            format!(
                                "{} '{}'",
                                lang.t("Loaded preset", "Загружен пресет"),
                                lang.t(p.en, p.ru)
                            ),
                            false,
                        );
                    }
                    Some(SelectedPreset::User(name)) => {
                        match settings::load_preset(&self.presets_dir, &name) {
                            Ok(s) => {
                                self.settings = s;
                                if self.displayed_shape_set != self.settings.shape_set {
                                    self.refresh_library();
                                }
                                self.enforce_smart_rules();
                                self.save_ui_state();
                                self.set_status(
                                    format!(
                                        "{} '{}'",
                                        lang.t("Loaded preset", "Загружен пресет"),
                                        name
                                    ),
                                    false,
                                );
                            }
                            Err(e) => self.set_status(
                                format!("{}: {}", lang.t("Load failed", "Ошибка загрузки"), e),
                                true,
                            ),
                        }
                    }
                    None => {}
                }
            }

            let is_user_preset = matches!(self.selected_preset, Some(SelectedPreset::User(_)));
            if ui
                .add_enabled(
                    is_user_preset,
                    egui::Button::new(lang.t("Delete", "Удалить")),
                )
                .clicked()
            {
                if let Some(SelectedPreset::User(name)) = self.selected_preset.clone() {
                    match settings::delete_preset(&self.presets_dir, &name) {
                        Ok(_) => {
                            self.selected_preset = None;
                            self.refresh_presets();
                            self.save_ui_state();
                            self.set_status(
                                format!("{} '{}'", lang.t("Deleted preset", "Удалён пресет"), name),
                                false,
                            );
                        }
                        Err(e) => self.set_status(
                            format!("{}: {}", lang.t("Delete failed", "Ошибка удаления"), e),
                            true,
                        ),
                    }
                }
            }
        });

        ui.horizontal(|ui| {
            ui.label(lang.t("New / overwrite:", "Создать / перезаписать:"));
            ui.add(
                egui::TextEdit::singleline(&mut self.new_preset_name)
                    .desired_width(220.0)
                    .hint_text(lang.t("preset name", "имя пресета")),
            );
            if ui
                .button(lang.t("Save as preset", "Сохранить как пресет"))
                .clicked()
            {
                let name = settings::sanitize_preset_name(&self.new_preset_name);
                if name.is_empty() {
                    self.set_status(lang.t("Enter a preset name", "Введите имя пресета"), true);
                } else {
                    match settings::save_preset(&self.presets_dir, &name, &self.settings) {
                        Ok(_) => {
                            self.new_preset_name.clear();
                            self.refresh_presets();
                            self.selected_preset = Some(SelectedPreset::User(name.clone()));
                            self.save_ui_state();
                            self.set_status(
                                format!("{} '{}'", lang.t("Saved preset", "Сохранён пресет"), name),
                                false,
                            );
                        }
                        Err(e) => self.set_status(
                            format!("{}: {}", lang.t("Save failed", "Ошибка сохранения"), e),
                            true,
                        ),
                    }
                }
            }
        });
    }

    /// Video engine switch at the top of the parameters; images always use frame adaptation.
    fn video_mode_switcher(&mut self, ui: &mut egui::Ui, is_video: bool) {
        let lang = self.language;
        ui.add_enabled_ui(is_video, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new(lang.t("Video mode:", "Режим видео:")).strong());
                ui.selectable_value(
                    &mut self.settings.video_mode,
                    settings::VideoMode::Adaptive,
                    lang.t("Frame adaptation", "Адаптация по кадрам"),
                );
                ui.selectable_value(
                    &mut self.settings.video_mode,
                    settings::VideoMode::StaticScreen,
                    lang.t("Static screen", "Статический экран"),
                );
            });
        });
        ui.small(if !is_video {
            lang.t(
                "Applies to videos; an image is selected.",
                "Действует для видео; сейчас выбрано изображение.",
            )
        } else if self.settings.video_mode == settings::VideoMode::StaticScreen {
            lang.t(
                "Shapes stay in place and only switch on, off or change opacity from frame to frame.",
                "Фигуры стоят на месте и от кадра к кадру только включаются, выключаются или меняют прозрачность.",
            )
        } else {
            lang.t(
                "Shapes move, change and are replaced from frame to frame.",
                "Фигуры двигаются, меняются и заменяются от кадра к кадру.",
            )
        });
        ui.separator();
    }

    fn parameters(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        let is_video = self.selected_is_video();
        self.video_mode_switcher(ui, is_video);
        let static_mode = is_video && self.settings.video_mode == settings::VideoMode::StaticScreen;

        egui::CollapsingHeader::new(lang.t("General", "Основное"))
            .default_open(true)
            .show(ui, |ui| {
                if ui.checkbox(&mut self.settings.perceptual_scoring,
                    lang.t("Prioritize brightness (BT.709 luma / color)", "Приоритет яркости (BT.709: яркость / цвет)")).changed()
                    && self.settings.perceptual_scoring {
                    self.settings.oklab_scoring = false;
                }
                if ui.checkbox(&mut self.settings.oklab_scoring,
                    lang.t("Compare colors in OKLab", "Сравнивать цвета в OKLab")).changed()
                    && self.settings.oklab_scoring {
                    self.settings.perceptual_scoring = false;
                }
                slider_f32(ui,self.settings.perceptual_scoring || self.settings.oklab_scoring,&mut self.settings.luma_weight,1.0..=12.0,
                    lang.t("Luma weight (chroma: 1 + 1)", "Вес яркости (цвет: 1 + 1)"));
                ui.small(lang.t(
                    "Applies to ALL image / video modes. Default: 1:1:1. Neither box uses RGB. OKLab is closer to how the eye sees color differences; the luma weight applies to its lightness. This is a tunable preference, not a complete human-vision model.",
                    "Для ВСЕХ режимов фото / видео. По умолчанию 1:1:1. Без галочек - RGB. OKLab ближе к тому, как глаз различает цвета; вес яркости действует на его светлоту. Это настраиваемый приоритет, а не полная модель зрения.",
                ));
                toggle(ui, true, &mut self.settings.export_scene,
                    lang.t("Export scene: shapes and every output frame", "Экспорт сцены: фигуры и каждый кадр"));
                ui.small(lang.t(
                    "Saved in output/: source brushes, stable IDs, position, size, rotation and layer order. Lets a video continue from any point, be made again at any resolution and, with a Minecraft mob set, play in Minecraft.",
                    "В output/: исходные фигуры, постоянные ID, положение, размер, поворот и слои. Позволяет продолжить видео с любого места, пересобрать его в любом разрешении, а с набором мобов Minecraft - воспроизвести в игре.",
                ));
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.batch_size,
                    1..=20_000,
                    lang.t(
                        "Batch size (initial population)",
                        "Размер пакета (нач. популяция)",
                    ),
                );
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.max_shapes,
                    1..=1_000_000,
                    if static_mode {
                        lang.t("Max shapes per chunk / video", "Макс. фигур на блок / видео")
                    } else {
                        lang.t("Max shapes", "Макс. фигур")
                    },
                );
                if static_mode {
                    ui.small(lang.t(
                        "Total stationary shapes shared across every frame of a chunk (or the whole video).",
                        "Общее число неподвижных фигур на все кадры одного блока (или всего видео).",
                    ));
                } else {
                    slider_u32(
                        ui,
                        true,
                        &mut self.settings.mutations_per_frame,
                        1..=100,
                        lang.t("Placements per frame", "Размещений за кадр"),
                    );
                }
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.max_texture_size,
                    16..=2048,
                    if static_mode {
                        lang.t(
                            "Max frame size (px, affects chunk VRAM)",
                            "Макс. размер кадра (px, влияет на VRAM блока)",
                        )
                    } else {
                        lang.t("Max texture size (px)", "Макс. размер текстуры (px)")
                    },
                );
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.vram_budget_mb,
                    128..=4096,
                    lang.t("VRAM budget (MB)", "Бюджет VRAM (МБ)"),
                );
            });

        let export_scene = self.settings.export_scene;
        // Minecraft hints only matter when the scene of a mob set is exported.
        let minecraft = export_scene && self.is_mob_set();

        egui::CollapsingHeader::new(lang.t("Shapes & scale", "Фигуры и масштаб"))
            .default_open(true)
            .show(ui, |ui| {
                slider_f32(
                    ui,
                    true,
                    &mut self.settings.scale_min,
                    0.01..=1.0,
                    lang.t("Min scale", "Мин. масштаб"),
                );
                slider_f32(
                    ui,
                    true,
                    &mut self.settings.scale_max,
                    0.1..=20.0,
                    lang.t("Max scale", "Макс. масштаб"),
                );
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.shape_resolution,
                    16..=1024,
                    lang.t(
                        "Shape resolution (needs prepared shapes)",
                        "Разрешение фигур (нужны подготовленные)",
                    ),
                );
                toggle(
                    ui,
                    true,
                    &mut self.settings.evolve_rotation,
                    lang.t("Evolve rotation", "Поворот фигур"),
                );
                if minecraft
                    && self.current_mob_view == Some(crate::io::mob_library::MobView::Front)
                {
                    if self.settings.evolve_rotation {
                        ui.colored_label(
                            WARNING_ORANGE,
                            lang.t(
                                "⚠ Not supported in Minecraft for front-view mobs - turn off for stability",
                                "⚠ Не поддерживается в Minecraft для вида спереди - выключите для стабильности",
                            ),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new(lang.t(
                                "Not supported in Minecraft for front-view mobs - keep off for stability",
                                "Не поддерживается в Minecraft для вида спереди - держите выключенным для стабильности",
                            ))
                            .weak()
                            .small(),
                        );
                    }
                }
                toggle(
                    ui,
                    true,
                    &mut self.settings.evolve_opacity,
                    if static_mode {
                        lang.t(
                            "Variable opacity over time (otherwise binary on/off)",
                            "Переменная прозрачность во времени (иначе только вкл/выкл)",
                        )
                    } else {
                        lang.t("Evolve opacity", "Эволюция прозрачности")
                    },
                );
                if !static_mode {
                    minecraft_incompatible_warning(
                        ui,
                        lang,
                        minecraft,
                        self.settings.evolve_opacity,
                    );
                }
                if ui
                    .checkbox(
                        &mut self.settings.use_original_colors,
                        lang.t(
                            "Use original shape colors (raw_shapes/)",
                            "Оригинальные цвета фигур (raw_shapes/)",
                        ),
                    )
                    .changed()
                {
                    self.enforce_smart_rules();
                }
                if minecraft && !self.settings.use_original_colors {
                    ui.colored_label(
                        WARNING_ORANGE,
                        lang.t(
                            "⚠ Minecraft requires original shape colors - turn on for stability",
                            "⚠ Для Minecraft нужны оригинальные цвета фигур - включите для стабильности",
                        ),
                    );
                }
                let use_mobpainter = self.uses_mobpainter();
                let neural_blocks_stretch = !static_mode && self.neural_blocks_non_uniform_scale();
                let max_brushes = crate::algorithm::grid_search::MAX_BRUSHES;
                let tinted_brushes = self.shape_photos.iter().filter(|p| p.prepared.is_some()).count();
                let grid_active = !static_mode
                    && self.settings.grid_search
                    && !self.settings.use_original_colors
                    && tinted_brushes <= max_brushes;
                // Tinted brushes need AllPainter; the grid search replaces the network.
                let neural_colors_fit =
                    self.settings.use_original_colors || self.allpainter_available;
                let neural_enabled = !static_mode
                    && neural_colors_fit
                    && !grid_active
                    && (self.settings.perceptual_scoring || self.settings.oklab_scoring);
                if !static_mode {
                    let neural_label = if use_mobpainter {
                        lang.t(
                            "MobPainter neural network instead of evolution",
                            "Нейросеть MobPainter вместо эволюции",
                        )
                    } else {
                        lang.t(
                            "AllPainter neural network instead of evolution",
                            "Нейросеть AllPainter вместо эволюции",
                        )
                    };
                    if toggle(
                        ui,
                        neural_enabled,
                        &mut self.settings.neural_proposals,
                        neural_label,
                    )
                    .changed()
                        && self.settings.neural_proposals
                        && neural_blocks_stretch
                    {
                        self.settings.evolve_non_uniform_scale = false;
                    }
                    let neural_hint = if use_mobpainter {
                        lang.t(
                            "Faster than evolution (several times on images), slightly lower quality. Needs BT.709 or OKLab scoring; cannot be used with non-uniform scale.",
                            "Быстрее эволюции (на картинках в несколько раз), качество немного ниже. Нужно сравнение BT.709 или OKLab; не работает вместе с неравномерным масштабом.",
                        )
                    } else {
                        lang.t(
                            "Faster than evolution, but quality can be significantly worse. Needs BT.709 or OKLab scoring; grid search turns it off.",
                            "Быстрее эволюции, но качество может быть сильно хуже. Нужно сравнение BT.709 или OKLab; поиск сеткой её отключает.",
                        )
                    };
                    ui.label(egui::RichText::new(neural_hint).weak());
                    if neural_blocks_stretch && self.settings.evolve_non_uniform_scale {
                        ui.label(
                            egui::RichText::new(lang.t(
                                "(enabling turns off non-uniform scale)",
                                "(включение отключит неравномерный масштаб)",
                            ))
                            .weak()
                            .italics(),
                        );
                    }
                    toggle(
                        ui,
                        !self.settings.use_original_colors && tinted_brushes <= max_brushes,
                        &mut self.settings.grid_search,
                        &format!(
                            "{} {max_brushes} {}",
                            lang.t("Fast grid search (up to", "Быстрый поиск сеткой (до"),
                            lang.t("tinted brushes)", "тонированных кистей)"),
                        ),
                    );
                    ui.label(egui::RichText::new(lang.t(
                        "Several times faster than the evolution and slightly coarser. Ignores diversity mode and non-uniform scale.",
                        "В разы быстрее эволюции и немного грубее. Не учитывает режим разнообразия и неравномерный масштаб.",
                    )).weak());
                    minecraft_incompatible_warning(ui, lang, minecraft, self.settings.grid_search);
                }
                toggle(
                    ui,
                    true,
                    &mut self.settings.importance_map,
                    lang.t("Importance map", "Карта важности"),
                );
                ui.label(egui::RichText::new(lang.t(
                    "More shapes on the main object and its focal points (faces, eyes); the background gets coarser.",
                    "Больше фигур на главном объекте и его ключевых точках (лица, глаза); фон грубее.",
                )).weak());
                if ui
                    .checkbox(
                        &mut self.settings.evolve_non_uniform_scale,
                        lang.t(
                            "Non-uniform (per-axis) scale",
                            "Неравномерный масштаб по осям",
                        ),
                    )
                    .changed()
                    && self.settings.evolve_non_uniform_scale
                    && neural_blocks_stretch
                {
                    self.settings.neural_proposals = false;
                }
                if neural_blocks_stretch && self.settings.neural_proposals && neural_enabled {
                    ui.label(
                        egui::RichText::new(lang.t(
                            "Not supported by MobPainter (enabling turns off MobPainter).",
                            "Не поддерживается в MobPainter (включение отключит MobPainter).",
                        ))
                        .weak()
                        .italics(),
                    );
                }
                slider_f32(
                    ui,
                    self.settings.evolve_non_uniform_scale,
                    &mut self.settings.max_aspect,
                    1.0..=50.0,
                    lang.t("Max stretch (long side / short side)", "Макс. вытянутость (длинная сторона / короткая)"),
                );
                ui.label(egui::RichText::new(lang.t(
                    "Thin slivers cover little area, so the error barely notices them, but the eye does. Lower = fewer spikes.",
                    "Тонкие шипы покрывают мало площади, ошибка их почти не замечает, а глаз замечает. Меньше = меньше шипов.",
                )).weak());
                minecraft_incompatible_warning(
                    ui,
                    lang,
                    minecraft,
                    self.settings.evolve_non_uniform_scale,
                );

                // Hue/saturation evolution only makes sense in real-color mode.
                let real_color = self.settings.use_original_colors;
                if !real_color {
                    ui.label(egui::RichText::new(lang.t(
                        "Hue / saturation evolution applies only in original-color mode.",
                        "Эволюция оттенка/насыщенности работает только в режиме реального цвета.",
                    )).weak().italics());
                }
                toggle(
                    ui,
                    real_color,
                    &mut self.settings.evolve_hue,
                    lang.t(
                        "Evolve hue (real-color mode)",
                        "Эволюция оттенка (реальный цвет)",
                    ),
                );
                minecraft_incompatible_warning(ui, lang, minecraft, self.settings.evolve_hue);
                toggle(
                    ui,
                    real_color,
                    &mut self.settings.evolve_saturation,
                    lang.t(
                        "Evolve saturation (real-color mode)",
                        "Эволюция насыщенности (реальный цвет)",
                    ),
                );
                minecraft_incompatible_warning(
                    ui,
                    lang,
                    minecraft,
                    self.settings.evolve_saturation,
                );
                toggle(
                    ui,
                    real_color,
                    &mut self.settings.evolve_brightness,
                    lang.t(
                        "Evolve brightness (real-color mode)",
                        "Эволюция яркости (реальный цвет)",
                    ),
                );
                minecraft_incompatible_warning(
                    ui,
                    lang,
                    minecraft,
                    self.settings.evolve_brightness,
                );
            });

        egui::CollapsingHeader::new(lang.t("Evolution algorithm", "Алгоритм эволюции"))
            .default_open(false)
            .show(ui, |ui| {
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.num_generations,
                    1..=20,
                    lang.t("Generations per placement", "Поколений на размещение"),
                );
                slider_f32(
                    ui,
                    true,
                    &mut self.settings.survival_rate,
                    0.01..=1.0,
                    lang.t("Survival rate", "Доля выживания"),
                );
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.children_per_parent,
                    1..=50,
                    lang.t("Children per parent", "Детей на родителя"),
                );
                slider_u32(
                    ui,
                    true,
                    &mut self.settings.max_rejections,
                    1..=500,
                    lang.t("Max consecutive rejections", "Макс. отказов подряд"),
                );

                // use_min_improvement conflicts with diversity_mode.
                let umi_enabled = !self.settings.diversity_mode;
                toggle(
                    ui,
                    umi_enabled,
                    &mut self.settings.use_min_improvement,
                    lang.t("Use min-improvement threshold", "Порог мин. улучшения"),
                );
                if self.settings.diversity_mode {
                    ui.label(
                        egui::RichText::new(lang.t(
                            "(disabled - conflicts with diversity mode)",
                            "(выкл. - конфликтует с режимом разнообразия)",
                        ))
                        .weak()
                        .italics(),
                    );
                }
                let mi_enabled = self.settings.use_min_improvement && !self.settings.diversity_mode;
                slider_f32(
                    ui,
                    mi_enabled,
                    &mut self.settings.min_improvement,
                    -50.0..=0.0,
                    lang.t("Min improvement", "Мин. улучшение"),
                );
            });

        egui::CollapsingHeader::new(lang.t("Shape diversity", "Разнообразие фигур"))
            .default_open(false)
            .show(ui, |ui| {
                toggle(
                    ui,
                    true,
                    &mut self.settings.diversity_mode,
                    lang.t("Diversity mode", "Режим разнообразия"),
                );
                let div = self.settings.diversity_mode;
                slider_f32(
                    ui,
                    div,
                    &mut self.settings.diversity_penalty_increment,
                    0.0..=10.0,
                    lang.t("Penalty increment per use", "Штраф за использование"),
                );
                toggle(
                    ui,
                    div,
                    &mut self.settings.diversity_decay_enabled,
                    lang.t("Decay other penalties", "Затухание штрафов остальных"),
                );
                let decay = div && self.settings.diversity_decay_enabled;
                slider_f32(
                    ui,
                    decay,
                    &mut self.settings.diversity_decay_amount,
                    0.0..=10.0,
                    lang.t("Decay amount", "Величина затухания"),
                );
            });

        egui::CollapsingHeader::new("Minecraft")
            .default_open(false)
            .show(ui, |ui| {
                if ui.add_enabled(self.job.is_none() && self.browser.is_none(), egui::Button::new(lang.t("Import mobs from Minecraft…", "Импортировать мобов из Minecraft…"))).clicked() { self.browse(BrowsePurpose::MinecraftMobs); }
                if self.settings.export_scene && self.is_mob_set() && self.has_minecraft_setting_conflicts() {
                    ui.colored_label(
                        WARNING_ORANGE,
                        lang.t(
                            "⚠ Some active settings are not supported in Minecraft (marked in other sections). Click \"Use settings for real mobs\" or disable them for stability.",
                            "⚠ Часть включённых настроек не поддерживается в Minecraft (отмечены в других разделах). Нажмите «Настроить для настоящих мобов» или выключите их для стабильности.",
                        ),
                    );
                }
                if ui.button(lang.t("Use settings for real mobs", "Настроить для настоящих мобов")).clicked() {
                    self.use_mob_settings();
                }
                ui.label(egui::RichText::new(lang.t(
                    "Fabric mod: export mobs from above or facing forward in the pause menu, import the set here, turn on scene export in General, then open the resulting scene.json in the mod. The view is detected automatically.",
                    "Мод Fabric: в меню паузы экспортируй мобов сверху или лицом вперёд, импортируй набор здесь, включи экспорт сцены в «Основном», затем открой готовый scene.json в моде. Ракурс определится автоматически." )).weak());

                ui.separator();
                let real_color = self.settings.use_original_colors;
                slider_f32(
                    ui,
                    real_color,
                    &mut self.settings.max_dyed_share,
                    0.0..=1.0,
                    lang.t("Recolored mobs, share", "Доля перекрашенных мобов"),
                );
                ui.label(egui::RichText::new(lang.t(
                    "Dyed sheep and shulkers and tinted tropical fish, as a share of the mob limit; 1 = no limit. Llama carpets and natural looks (horse coats, cat breeds) do not count. Only for mob sets exported with color variants.",
                    "Овцы и шалкеры в краске и окрашенные тропические рыбы, доля от предела мобов; 1 = без предела. Ковры лам и природные окрасы (масти лошадей, породы кошек) не считаются. Только для наборов мобов, выгруженных с цветами.",
                )).weak());
                toggle(
                    ui,
                    real_color,
                    &mut self.settings.llama_carpet_colors,
                    lang.t("Llama carpet colors", "Цвета ковров лам"),
                );
                toggle(
                    ui,
                    real_color,
                    &mut self.settings.shulker_colors,
                    lang.t("Shulker colors", "Цвета шалкеров"),
                );
                ui.label(egui::RichText::new(lang.t(
                    "Java Edition gives colored shulkers only through commands.",
                    "В Java-версии цветных шалкеров можно получить только командами.",
                )).weak());
            });

        egui::CollapsingHeader::new("Happy Wheels")
            .default_open(false)
            .show(ui, |ui| self.happy_wheels_controls(ui));

        if !static_mode {
            egui::CollapsingHeader::new(
                lang.t("Progress GIF (image mode)", "GIF процесса (для картинок)"),
            )
            .default_open(false)
            .show(ui, |ui| {
                if is_video {
                    ui.label(
                        egui::RichText::new(lang.t(
                            "Selected input is a video - the progress GIF applies to images only.",
                            "Выбрано видео - GIF процесса работает только для изображений.",
                        ))
                        .weak()
                        .italics(),
                    );
                }
                let gif_on_enabled = !is_video;
                toggle(
                    ui,
                    gif_on_enabled,
                    &mut self.settings.save_progress_gif,
                    lang.t(
                        "Save creation GIF next to the image",
                        "Сохранять GIF создания рядом с картинкой",
                    ),
                );
                let gif_params = gif_on_enabled && self.settings.save_progress_gif;
                slider_u32(
                    ui,
                    gif_params,
                    &mut self.settings.gif_frames,
                    2..=2000,
                    lang.t("Captured frames (approx.)", "Кадров (примерно)"),
                );
                slider_u32(
                    ui,
                    gif_params,
                    &mut self.settings.gif_fps,
                    1..=50,
                    lang.t("GIF playback FPS", "FPS воспроизведения GIF"),
                );
                slider_u32(
                    ui,
                    gif_params,
                    &mut self.settings.gif_max_width,
                    16..=2048,
                    lang.t("Max GIF width (px)", "Макс. ширина GIF (px)"),
                );
            });
        }

        let video_header = if static_mode {
            lang.t("Static Screen · Video", "Статический экран · Видео")
        } else {
            lang.t("Video (used for video input)", "Видео (для видео-файлов)")
        };
        egui::CollapsingHeader::new(video_header)
        .default_open(is_video || static_mode)
        .show(ui, |ui| {
            if !is_video {
                ui.label(
                    egui::RichText::new(lang.t(
                        "Selected input is an image - video options are inactive.",
                        "Выбрано изображение - параметры видео неактивны.",
                    ))
                    .weak()
                    .italics(),
                );
            }
            slider_u32(
                ui,
                is_video,
                &mut self.settings.target_fps,
                1..=60,
                lang.t("Target FPS", "Целевой FPS"),
            );
            if static_mode {
                let video = self
                    .selected_media
                    .and_then(|i| self.media_files.get(i))
                    .filter(|p| media_loader::is_video_path(p))
                    .cloned();
                self.start_form.show(ui, lang, video.as_deref(), &self.base_dir, export_scene);
                toggle(
                    ui,
                    is_video,
                    &mut self.settings.preserve_audio,
                    lang.t("Keep original audio", "Сохранять исходный звук"),
                );

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);

                ui.label(
                    egui::RichText::new(lang.t("Chunking (time scope)", "Разбиение видео на блоки"))
                        .strong(),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(
                        &mut self.settings.static_chunk_mode,
                        settings::StaticChunkMode::SceneCuts,
                        lang.t("By scene cuts", "По сменам сцен"),
                    );
                    ui.selectable_value(
                        &mut self.settings.static_chunk_mode,
                        settings::StaticChunkMode::WholeVideo,
                        lang.t("Whole video", "Всё видео целиком"),
                    );
                    ui.selectable_value(
                        &mut self.settings.static_chunk_mode,
                        settings::StaticChunkMode::FixedWindow,
                        lang.t("Fixed window", "Окно N кадров"),
                    );
                });

                match self.settings.static_chunk_mode {
                    settings::StaticChunkMode::SceneCuts => {
                        slider_f32(
                            ui,
                            true,
                            &mut self.settings.static_scene_cut_threshold,
                            0.15..=0.95,
                            lang.t("Scene-cut sensitivity", "Порог смены сцены"),
                        );
                        ui.small(lang.t(
                            "Lower = splits scenes more readily; higher = keeps longer shots together.",
                            "Ниже = чаще делит на сцены; выше = объединяет более длинные сцены.",
                        ));
                    }
                    settings::StaticChunkMode::FixedWindow => {
                        slider_u32(
                            ui,
                            true,
                            &mut self.settings.static_chunk_frames,
                            10..=2000,
                            lang.t("Frames per chunk", "Кадров в блоке"),
                        );
                    }
                    settings::StaticChunkMode::WholeVideo => {
                        ui.small(lang.t(
                            "One shared static-shape dictionary across the whole video (splits automatically only if VRAM cap is reached).",
                            "Один общий набор неподвижных фигур на всё видео (делится автоматически, только если упирается в лимит VRAM).",
                        ));
                    }
                }

                // Live VRAM capacity estimate for a typical 16:9 frame at max_texture_size.
                let approx_w = self.settings.max_texture_size.max(16);
                let approx_h = ((approx_w as f32 * 9.0 / 16.0).round() as u32).max(16);
                let (max_bind, max_wg) = self
                    .render_gpu
                    .as_ref()
                    .map(|(dev, _)| {
                        let l = dev.limits();
                        (l.max_storage_buffer_binding_size, l.max_compute_workgroups_per_dimension)
                    })
                    .unwrap_or((128 * 1024 * 1024, 65_535));
                let (est_mb, max_frames) = crate::algorithm::static_screen::estimate_vram_summary(
                    (approx_w, approx_h),
                    None,
                    &self.settings,
                    max_bind,
                    max_wg,
                );
                ui.label(
                    egui::RichText::new(format!(
                        "{}: ~{} {} ({}×{}, ~{} {} / {})",
                        lang.t("VRAM capacity per chunk", "Вместимость блока в VRAM"),
                        max_frames,
                        lang.t("frames", "кадров"),
                        approx_w,
                        approx_h,
                        est_mb,
                        lang.t("MB", "МБ"),
                        format!("{} {}", self.settings.vram_budget_mb, lang.t("MB", "МБ")),
                    ))
                    .small()
                    .color(egui::Color32::from_rgb(130, 215, 200)),
                );

                ui.add_space(4.0);
                slider_f32(
                    ui,
                    true,
                    &mut self.settings.static_switch_penalty,
                    0.0..=100.0,
                    lang.t(
                        "Switch penalty (equiv. pixels)",
                        "Штраф за переключение (экв. пикселей)",
                    ),
                );
                ui.small(lang.t(
                    "0 = maximum accuracy; higher = suppresses 1-frame flicker and produces fewer visibility switches.",
                    "0 = максимум точности; выше = убирает лишнее мигание на 1 кадр и уменьшает число переключений.",
                ));

                if self.settings.evolve_opacity {
                    slider_u32(
                        ui,
                        true,
                        &mut self.settings.static_opacity_levels,
                        2..=20,
                        lang.t("Opacity levels (incl. off)", "Ступеней прозрачности (вкл. выкл)"),
                    );
                    ui.small(lang.t(
                        "2 = binary on/off (0%/100%), 5 = 0/25/50/75/100%. More levels = smoother shading and color mixing.",
                        "2 = только вкл/выкл (0%/100%), 5 = 0/25/50/75/100%. Больше ступеней = плавнее оттенки и смешивание цветов.",
                    ));
                }

                if !self.settings.use_original_colors {
                    toggle(
                        ui,
                        true,
                        &mut self.settings.static_color_refine,
                        lang.t(
                            "Analytically refine color across active frames",
                            "Аналитически уточнять цвет фигуры по активным кадрам",
                        ),
                    );
                    ui.small(lang.t(
                        "Solves the mathematically optimal constant RGB color of each placed shape across all frames where it is visible.",
                        "Находит математически оптимальный постоянный RGB-цвет каждой фигуры сразу по всем кадрам, где она включена.",
                    ));
                }

                toggle(
                    ui,
                    true,
                    &mut self.settings.static_backfit,
                    lang.t(
                        "Re-solve shape timelines",
                        "Пересчитывать таймлайны фигур",
                    ),
                );
                ui.small(lang.t(
                    "Every 10 placed shapes, re-decides in which frames each shape is shown, accounting for the shapes placed over it; fully hidden shapes free their slots. About 8% slower, error 0.1–1.4% lower.",
                    "Каждые 10 фигур заново решает, в каких кадрах показывать каждую, с учётом фигур поверх неё; полностью скрытые фигуры освобождают место. Примерно на 8% медленнее, ошибка ниже на 0.1–1.4%.",
                ));
            } else {
                slider_u32(
                    ui,
                    is_video,
                    &mut self.settings.interpolation_steps,
                    0..=20,
                    lang.t("Interpolation steps", "Шаги интерполяции"),
                );
                let video = self
                    .selected_media
                    .and_then(|i| self.media_files.get(i))
                    .filter(|p| media_loader::is_video_path(p))
                    .cloned();
                self.start_form.show(ui, lang, video.as_deref(), &self.base_dir, export_scene);
                if minecraft {
                    if self.settings.interpolation_steps > 0 {
                        ui.colored_label(
                            WARNING_ORANGE,
                            lang.t(
                                "⚠ Not supported in Minecraft (interpolated frames are skipped) - set to 0 for stability",
                                "⚠ Не поддерживается в Minecraft (промежуточные кадры пропускаются) - поставьте 0 для стабильности",
                            ),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new(lang.t(
                                "Not supported in Minecraft (interpolated frames are skipped) - keep at 0",
                                "Не поддерживается в Minecraft (промежуточные кадры пропускаются) - держите 0",
                            ))
                            .weak()
                            .small(),
                        );
                    }
                }
                slider_u32(
                    ui,
                    is_video,
                    &mut self.settings.mutations_per_shape,
                    1..=50,
                    lang.t("Mutations per shape", "Мутаций на фигуру"),
                );
                slider_f32(
                    ui,
                    is_video,
                    &mut self.settings.displacement_weight,
                    0.0..=100.0,
                    lang.t("Displacement weight", "Вес смещения"),
                );
                slider_f32(
                    ui,
                    is_video,
                    &mut self.settings.scene_change_tolerance,
                    -10.0..=10.0,
                    lang.t("Scene-change tolerance", "Порог смены сцены"),
                );
                toggle(
                    ui,
                    is_video,
                    &mut self.settings.preserve_audio,
                    lang.t("Keep original audio", "Сохранять исходный звук"),
                );

                let recolor_enabled = is_video && !self.settings.use_original_colors;
                toggle(
                    ui,
                    recolor_enabled,
                    &mut self.settings.video_recolor,
                    lang.t(
                        "Recolor shapes to new frame",
                        "Перекрашивать под новый кадр",
                    ),
                );
                minecraft_incompatible_warning(ui, lang, minecraft, self.settings.video_recolor);
                toggle(
                    ui,
                    is_video,
                    &mut self.settings.fewer_replacements,
                    lang.t("Fewer replacements", "Меньше замен"),
                );
                ui.label(egui::RichText::new(lang.t(
                    "Replaces a shape only when it makes its part of the frame worse, not when it merely stopped helping. Fewer mob swaps in Minecraft, slightly lower quality.",
                    "Заменяет фигуру, только если она портит свой участок кадра, а не когда она просто перестала помогать. Меньше смен мобов в Minecraft, качество немного ниже.",
                )).weak());
                toggle(
                    ui,
                    is_video,
                    &mut self.settings.swap_weak,
                    lang.t("Replace weak shapes with better ones", "Заменять слабые фигуры более сильными"),
                );
                ui.label(egui::RichText::new(lang.t(
                    "When every shape is in use, a new shape takes the place of the weakest one if it helps the frame more. Without it, content that appears later (a second line of text under the first) may get no shapes at all. Slower keyframes and more replacements.",
                    "Когда все фигуры уже заняты, новая фигура занимает место самой слабой, если она полезнее для кадра. Без этого то, что появляется позже (вторая строка текста под первой), может остаться совсем без фигур. Ключевые кадры медленнее, замен больше.",
                )).weak());
                let swaps = is_video && self.settings.swap_weak;
                slider_f32(
                    ui,
                    swaps,
                    &mut self.settings.swap_margin,
                    1.0..=4.0,
                    lang.t("How many times better", "Во сколько раз лучше"),
                );
                slider_f32(
                    ui,
                    swaps,
                    &mut self.settings.swap_min_gain,
                    0.0..=1.0,
                    lang.t("Least frame gain, %", "Минимальный выигрыш кадра, %"),
                );
                slider_f32(
                    ui,
                    swaps,
                    &mut self.settings.swap_share,
                    0.01..=0.3,
                    lang.t("Most swaps per keyframe (share of shapes)", "Максимум замен за ключевой кадр (доля фигур)"),
                );
                slider_u32(
                    ui,
                    swaps,
                    &mut self.settings.swap_idle_keyframes,
                    0..=10,
                    lang.t("Pause after a keyframe without swaps", "Пауза после кадра без замен"),
                );
                ui.label(egui::RichText::new(lang.t(
                    "A new shape is tried only if it is that many times better than the weakest one, and kept only if the whole frame improves by the least gain. Lower values and a larger share hand over shapes faster but replace more; the pause, in keyframes, saves time while nothing needs swapping.",
                    "Новую фигуру пробуют, только если она во столько раз лучше самой слабой, и оставляют, только если весь кадр улучшился хотя бы на минимальный выигрыш. Меньшие значения и большая доля быстрее передают фигуры новому, но замен больше; пауза в ключевых кадрах экономит время, пока менять нечего.",
                )).weak());
                toggle(
                    ui,
                    is_video,
                    &mut self.settings.efficient_figure_usage,
                    lang.t(
                        "Efficient figure usage (slower)",
                        "Эффективное использование фигур (медленнее)",
                    ),
                );
                ui.label(egui::RichText::new(lang.t(
                    "After each completed keyframe, removes fully covered shapes, evolves replacements for the freed slots, and checks again. Applies to every sprite set and scene export.",
                    "После завершения каждого ключевого кадра удаляет полностью перекрытые фигуры, эволюционирует замены на освободившиеся места и проверяет снова. Работает с любыми наборами и экспортом сцены.",
                )).weak());
            }
        });
    }

    fn footer(&mut self, ui: &mut egui::Ui) -> ScreenAction {
        let lang = self.language;
        let mut action = ScreenAction::None;

        ui.horizontal(|ui| {
            let start = ui.add_sized(
                [160.0, 36.0],
                egui::Button::new(egui::RichText::new(lang.t("▶  Start", "▶  Пуск")).size(18.0)),
            );

            if ui
                .button(lang.t("Save settings.toml", "Сохранить settings.toml"))
                .clicked()
            {
                self.save_settings_file();
            }

            if start.clicked() {
                action = self.try_start();
            }
        });

        if let Some((msg, is_error)) = &self.status {
            let color = if *is_error {
                egui::Color32::from_rgb(255, 90, 90)
            } else {
                egui::Color32::from_rgb(120, 220, 120)
            };
            ui.colored_label(color, msg);
        }

        action
    }

    fn save_settings_file(&mut self) {
        let lang = self.language;
        match self.settings.validate() {
            Ok(_) => match self.settings.save(&self.settings_path) {
                Ok(_) => self.set_status(
                    lang.t("Saved settings.toml", "Сохранено в settings.toml"),
                    false,
                ),
                Err(e) => self.set_status(
                    format!("{}: {}", lang.t("Save failed", "Ошибка сохранения"), e),
                    true,
                ),
            },
            Err(e) => self.set_status(
                format!(
                    "{}: {}",
                    lang.t("Invalid settings", "Неверные настройки"),
                    e
                ),
                true,
            ),
        }
    }

    fn poll_render(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.render_job else { return };
        if !job.handle.is_finished() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
            return;
        }
        let lang = self.language;
        let job = self.render_job.take().unwrap();
        match job.handle.join() {
            Ok(Ok(path)) => self.set_status(
                format!("{} {}", lang.t("Video ready:", "Видео готово:"), path.display()),
                false,
            ),
            Ok(Err(e)) => self.set_status(e.to_string(), true),
            Err(_) => self.set_status("Scene render crashed / Рендер сцены упал", true),
        }
    }

    fn render_controls(&mut self, ui: &mut egui::Ui) {
        let lang = self.language;
        ui.label(lang.t(
            "Pick a folder in output/ made with \"Export scene\" on. Brushes come from their original images, so any resolution stays sharp. The video is saved next to it in output/.",
            "Выберите папку в output/, сделанную с включённым «Экспортом сцены». Кисти берутся из исходных картинок, поэтому видео чёткое в любом разрешении. Готовое видео ляжет в output/.",
        ));
        if let Some(job) = &self.render_job {
            let done = job.control.done.load(std::sync::atomic::Ordering::Relaxed);
            let total = job.control.total.load(std::sync::atomic::Ordering::Relaxed).max(1);
            ui.horizontal(|ui| {
                ui.add(
                    egui::ProgressBar::new(done as f32 / total as f32)
                        .text(format!("{done} / {total}"))
                        .desired_width(220.0),
                );
                if ui.button(lang.t("Cancel", "Отмена")).clicked() {
                    job.control.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            ui.label(lang.t(
                "You can close this window: the video keeps rendering.",
                "Окно можно закрыть: видео продолжит собираться.",
            ));
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.t("Height:", "Высота:"));
            for h in [720u32, 1080, 1440, 2160] {
                ui.radio_value(&mut self.render_height, h, format!("{h}p"));
            }
            ui.add(egui::DragValue::new(&mut self.render_height).range(64..=8192).suffix(" px"));
        });
        let can = self.render_gpu.is_some() && self.browser.is_none();
        if ui
            .add_enabled(can, egui::Button::new(lang.t("Choose a scene and make the video…", "Выбрать сцену и сделать видео…")))
            .clicked()
        {
            self.browse(BrowsePurpose::SceneFolder);
        }
    }

    fn start_render(&mut self, folder: PathBuf) {
        let lang = self.language;
        if !folder.join("scene.json").is_file() {
            self.set_status(lang.t("This folder has no scene.json", "В этой папке нет scene.json"), true);
            return;
        }
        let Some((device, queue)) = self.render_gpu.clone() else {
            return;
        };
        let control = std::sync::Arc::new(crate::io::scene_render::RenderControl::default());
        let (base, height, worker_control) = (self.base_dir.clone(), self.render_height, control.clone());
        let handle = std::thread::spawn(move || {
            crate::io::scene_render::render_scene(device, queue, &base, &folder, height, &worker_control)
        });
        self.render_job = Some(RenderJob { control, handle });
    }

    fn try_start(&mut self) -> ScreenAction {
        let lang = self.language;

        let media_path = match self
            .selected_media
            .and_then(|i| self.media_files.get(i))
            .cloned()
        {
            Some(p) => p,
            None => {
                self.set_status(
                    lang.t(
                        "Select an input file first",
                        "Сначала выберите входной файл",
                    ),
                    true,
                );
                return ScreenAction::None;
            }
        };

        if self.render_job.is_some() {
            self.set_status(
                lang.t("Wait for the scene video to finish", "Дождитесь окончания видео из сцены"),
                true,
            );
            return ScreenAction::None;
        }
        if self.is_busy() || !self.pending_delete.is_empty() || !self.dropped_files.is_empty() {
            self.set_status(
                lang.t("Wait for file processing", "Дождитесь обработки файлов"),
                true,
            );
            return ScreenAction::None;
        }
        if let Err(e) = self.settings.validate() {
            self.set_status(
                format!(
                    "{}: {}",
                    lang.t("Invalid settings", "Неверные настройки"),
                    e
                ),
                true,
            );
            return ScreenAction::None;
        }

        let start = match self.start_form.request() {
            Ok(start) if media_loader::is_video_path(&media_path) => start,
            Ok(_) => Default::default(),
            Err((en, ru)) => {
                self.set_status(lang.t(en, ru), true);
                return ScreenAction::None;
            }
        };

        // Persist the form and UI selections so returning from a run or restarting keeps them.
        self.save_ui_state();
        if let Err(e) = self.settings.save(&self.settings_path) {
            log::warn!("Failed to persist settings.toml on start: {}", e);
        }

        ScreenAction::Start {
            media_path,
            settings: self.settings.clone(),
            language: self.language,
            start,
        }
    }
}

/// Only visible rows request thumbnails; even very large folders stay scrollable.
#[allow(clippy::too_many_arguments)]
fn photo_grid(
    ui: &mut egui::Ui,
    id: &str,
    paths: &[PathBuf],
    chosen: Option<&PathBuf>,
    marked: &mut HashSet<PathBuf>,
    thumbnails: &mut Thumbnails,
    lang: Language,
    mark_on_click: bool,
    read_only: bool,
) -> (Option<PathBuf>, usize) {
    let mut picked = None;
    let columns = ((ui.available_width() / 126.0) as usize).max(1);
    let rows = paths.len().div_ceil(columns);
    let row_height = if read_only { 104.0 } else { 128.0 };
    egui::ScrollArea::vertical()
        .id_salt(id)
        .max_height(264.0)
        .min_scrolled_height(144.0)
        .auto_shrink([false, false])
        .show_rows(ui, row_height, rows, |ui, range| {
            for row in range {
                ui.horizontal(|ui| {
                    for path in paths.iter().skip(row * columns).take(columns) {
                        ui.push_id(path, |ui| {
                            ui.vertical(|ui| {
                                ui.set_width(116.0);
                                let selected = chosen == Some(path)
                                    || (!read_only && mark_on_click && marked.contains(path));
                                let button = if let Some(texture) = thumbnails.get(path) {
                                    egui::Button::image(
                                        egui::Image::new(&texture).fit_to_exact_size(
                                            texture.size_vec2()
                                                * (108.0 / texture.size_vec2().x)
                                                    .min(76.0 / texture.size_vec2().y),
                                        ),
                                    )
                                } else {
                                    egui::Button::new(if media_loader::is_video_path(path) {
                                        lang.t("Video", "Видео")
                                    } else {
                                        lang.t("Preview…", "Превью…")
                                    })
                                }
                                .selected(selected);
                                if ui.add_sized([116.0, 80.0], button).clicked() {
                                    picked = Some(path.clone());
                                    if !read_only && mark_on_click && !marked.remove(path) {
                                        marked.insert(path.clone());
                                    }
                                }
                                let name = path.file_name().unwrap_or_default().to_string_lossy();
                                ui.add(egui::Label::new(name.as_ref()).truncate())
                                    .on_hover_text(path.display().to_string());
                                if !read_only {
                                    let mut checked = marked.contains(path);
                                    if ui
                                        .checkbox(&mut checked, lang.t("Mark", "Отметить"))
                                        .changed()
                                    {
                                        if checked {
                                            marked.insert(path.clone());
                                        } else {
                                            marked.remove(path);
                                        }
                                    }
                                }
                            });
                        });
                    }
                });
            }
        });
    if paths.is_empty() {
        ui.weak(lang.t("No files yet", "Пока нет файлов"));
    }
    (picked, rows)
}

/// Blender-style arithmetic expression parser for numeric inputs.
/// Supports `+`, `-`, `*`, `/`, `%`, `^`/`**`, unicode `×`/`÷`, parentheses,
/// unary `+`/`-`, decimal `.` or `,`, and scientific notation (e.g. `462*2`,
/// `(1920-64)/4`, `2^10`, `0,5*3`). Returns `None` on invalid syntax,
/// division by zero, or non-finite results.
pub(crate) fn parse_math_expr(input: &str) -> Option<f64> {
    let normalized: String = input
        .chars()
        .map(|c| match c {
            ',' => '.',
            '×' => '*',
            '÷' => '/',
            '−' | '–' => '-',
            other => other,
        })
        .collect();
    let mut parser = MathParser {
        bytes: normalized.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_add()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() || !val.is_finite() {
        return None;
    }
    Some(val)
}

pub(crate) fn parse_math_u32(input: &str) -> Option<f64> {
    parse_math_expr(input)
        .filter(|&v| v >= 0.0)
        .map(|v| v.round())
}

struct MathParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> MathParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_add(&mut self) -> Option<f64> {
        let mut lhs = self.parse_mul()?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.pos += 1;
            let rhs = self.parse_mul()?;
            lhs = if op == b'+' { lhs + rhs } else { lhs - rhs };
        }
        Some(lhs)
    }

    fn parse_mul(&mut self) -> Option<f64> {
        let mut lhs = self.parse_unary()?;
        while let Some(op @ (b'*' | b'/' | b'%')) = self.peek() {
            // Leave `**` for parse_pow.
            if op == b'*' && self.bytes.get(self.pos + 1) == Some(&b'*') {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_unary()?;
            lhs = match op {
                b'*' => lhs * rhs,
                b'/' => {
                    if rhs == 0.0 {
                        return None;
                    }
                    lhs / rhs
                }
                _ => {
                    if rhs == 0.0 {
                        return None;
                    }
                    lhs % rhs
                }
            };
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<f64> {
        match self.peek()? {
            b'+' => {
                self.pos += 1;
                self.parse_unary()
            }
            b'-' => {
                self.pos += 1;
                self.parse_unary().map(|v| -v)
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Option<f64> {
        let base = self.parse_primary()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_unary()?;
            Some(base.powf(exp))
        } else if self.peek() == Some(b'*') && self.bytes.get(self.pos + 1) == Some(&b'*') {
            self.pos += 2;
            let exp = self.parse_unary()?;
            Some(base.powf(exp))
        } else {
            Some(base)
        }
    }

    fn parse_primary(&mut self) -> Option<f64> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'(') {
            if self.depth >= 64 {
                return None;
            }
            self.depth += 1;
            self.pos += 1;
            let val = self.parse_add()?;
            if self.peek() != Some(b')') {
                return None;
            }
            self.pos += 1;
            self.depth -= 1;
            return Some(val);
        }
        let start = self.pos;
        let mut saw_digit = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            saw_digit = true;
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            }
        }
        if !saw_digit {
            return None;
        }
        // Optional scientific exponent (`1e4`, `2.5e-2`).
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            let exp_start = self.pos;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let digits_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == digits_start {
                self.pos = exp_start;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .ok()?
            .parse::<f64>()
            .ok()
    }
}

/// A u32 slider that supports typing exact numbers or math expressions (`462*2`), greyed out when disabled.
fn slider_u32(
    ui: &mut egui::Ui,
    enabled: bool,
    value: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    label: &str,
) {
    ui.add_enabled(
        enabled,
        egui::Slider::new(&mut *value, range.clone())
            .text(label)
            .custom_parser(parse_math_u32)
            .clamping(egui::SliderClamping::Never),
    );
    unstable_warning(ui, enabled && !range.contains(value));
}

/// An f32 slider that supports typing exact numbers or math expressions (`1/3`, `0.5*2`), greyed out when disabled.
fn slider_f32(
    ui: &mut egui::Ui,
    enabled: bool,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    label: &str,
) {
    ui.add_enabled(
        enabled,
        egui::Slider::new(&mut *value, range.clone())
            .text(label)
            .max_decimals(4)
            .custom_parser(parse_math_expr)
            .clamping(egui::SliderClamping::Never),
    );
    unstable_warning(
        ui,
        enabled && (!value.is_finite() || !range.contains(value)),
    );
}

const WARNING_ORANGE: egui::Color32 = egui::Color32::from_rgb(255, 160, 45);

fn unstable_warning(ui: &mut egui::Ui, show: bool) {
    let lang = ui
        .ctx()
        .data(|data| data.get_temp::<Language>(egui::Id::new("ui_language")))
        .unwrap_or_default();
    if show {
        ui.colored_label(
            WARNING_ORANGE,
            lang.t(
                "⚠ Unstable value: may cause problems",
                "⚠ Нестабильное значение: возможны проблемы",
            ),
        );
    }
}

/// Shown under every setting that Minecraft mob playback does not support when
/// `export_scene` is enabled. Highlights in orange if the setting is currently on.
fn minecraft_incompatible_warning(
    ui: &mut egui::Ui,
    lang: Language,
    export_scene: bool,
    is_conflicting: bool,
) {
    if !export_scene {
        return;
    }
    if is_conflicting {
        ui.colored_label(
            WARNING_ORANGE,
            lang.t(
                "⚠ Not supported in Minecraft - turn off for stability",
                "⚠ Не поддерживается в Minecraft - выключите для стабильности",
            ),
        );
    } else {
        ui.label(
            egui::RichText::new(lang.t(
                "Not supported in Minecraft - keep off for stability",
                "Не поддерживается в Minecraft - держите выключенным для стабильности",
            ))
            .weak()
            .small(),
        );
    }
}

/// A labelled checkbox. When disabled, draws an `×` cross inside the square
/// instead of a dimmed checkmark so it is clearly inactive while keeping the
/// saved boolean value intact.
/// Image size after the generator's `DynamicImage::resize` into `max`×`max`, which rounds.
fn fit_image(size: [u32; 2], max: u32) -> [u32; 2] {
    if size[0] <= max && size[1] <= max {
        return size;
    }
    let ratio = (max as f64 / size[0] as f64).min(max as f64 / size[1] as f64);
    size.map(|v| ((v as f64 * ratio).round() as u32).max(1))
}

/// Nearest frame rate that is a whole number of Happy Wheels ticks (30 a second);
/// at any other rate frames last unequal tick counts (12 FPS: 3, 2, 3, 2…) and the video judders.
fn happy_wheels_fps(fps: u32) -> u32 {
    [1u32, 2, 3, 5, 6, 10, 15, 30]
        .into_iter()
        .min_by_key(|&f| (f.abs_diff(fps), std::cmp::Reverse(f)))
        .unwrap()
}

fn toggle(ui: &mut egui::Ui, enabled: bool, value: &mut bool, label: &str) -> egui::Response {
    if enabled {
        return ui.checkbox(value, label);
    }
    ui.add_enabled_ui(false, |ui| {
        let mut unchecked = false;
        let response = ui.checkbox(&mut unchecked, label);
        if ui.is_rect_visible(response.rect) {
            let (small_icon_rect, _) = ui.spacing().icon_rectangles(response.rect);
            let mut stroke = ui.style().interact(&response).fg_stroke;
            stroke.width = stroke.width.max(1.5);
            ui.painter().line_segment(
                [small_icon_rect.left_top(), small_icon_rect.right_bottom()],
                stroke,
            );
            ui.painter().line_segment(
                [small_icon_rect.right_top(), small_icon_rect.left_bottom()],
                stroke,
            );
        }
        response
    })
    .inner
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires a GPU; writes target/scene-preview-*.png"]
    fn scene_controls_preview() {
        use crate::types::ShapeLayer;
        const SIZE: (u32, u32) = (900, 760);
        let temp = tempfile::tempdir().unwrap();
        crate::io::media_loader::ensure_directories(temp.path()).unwrap();
        let settings = crate::settings::Settings { export_scene: true, ..Default::default() };
        let gpu = crate::gpu::GpuContext::new(&vec![0; (SIZE.0 * SIZE.1 * 4) as usize], SIZE, &[ShapeLayer { pixels: vec![255; 128 * 128 * 4] }], &settings).unwrap();
        let mut screen = super::SettingsScreen::new(temp.path(), settings, super::Language::Russian);
        screen.render_gpu = Some((gpu.device.clone(), gpu.queue.clone()));
        let mut renderer = egui_wgpu::Renderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm, None, 1, false);
        let mut snapshot = |name: &str, draw: &mut dyn FnMut(&egui::Context)| {
            let ctx = egui::Context::default();
            for _ in 0..3 {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(SIZE.0 as f32, SIZE.1 as f32))),
                    ..Default::default()
                };
                let output = ctx.run(input, |ctx| draw(ctx));
                let jobs = ctx.tessellate(output.shapes, 1.0);
                let descriptor = egui_wgpu::ScreenDescriptor { size_in_pixels: [SIZE.0, SIZE.1], pixels_per_point: 1.0 };
                for (id, delta) in &output.textures_delta.set {
                    renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
                }
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.update_buffers(&gpu.device, &gpu.queue, &mut encoder, &jobs, &descriptor);
                {
                    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &gpu.canvas_view,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    renderer.render(&mut pass.forget_lifetime(), &jobs, &descriptor);
                }
                gpu.queue.submit(Some(encoder.finish()));
            }
            crate::io::output::read_canvas_image(&gpu).unwrap().save(format!("target/scene-preview-{name}.png")).unwrap();
        };
        snapshot("general", &mut |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| screen.parameters(ui));
        });
        screen.render_modal_open = true;
        snapshot("modal", &mut |ctx| {
            screen.render(ctx);
        });
        screen.render_modal_open = false;
        screen.current_happy_wheels = Some(crate::io::happy_wheels::SetInfo { sides: crate::io::happy_wheels::FONT_SIZES.map(|size| size * 1.04), shapes: false });
        snapshot("happy-wheels", &mut |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| screen.happy_wheels_controls(ui));
        });
        screen.current_happy_wheels = Some(crate::io::happy_wheels::SetInfo { sides: [5.0, 880.0], shapes: true });
        screen.settings.move_only = true;
        snapshot("happy-wheels-shapes", &mut |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| screen.happy_wheels_controls(ui));
        });
        screen.settings.move_only = false;
        screen.current_happy_wheels = None;
        screen.settings.evolve_non_uniform_scale = true;
        snapshot("stretch", &mut |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().vertical_scroll_offset(400.0).show(ui, |ui| screen.parameters(ui));
            });
        });
        screen.settings.evolve_non_uniform_scale = false;
        screen.media_files = vec!["clip.mp4".into()];
        screen.selected_media = Some(0);
        screen.settings.video_mode = crate::settings::VideoMode::StaticScreen;
        snapshot("static-screen", &mut |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| screen.parameters(ui));
            });
        });
    }

    #[test]
    fn last_scene_survives_saving_other_ui_state() {
        let tmp = tempfile::tempdir().unwrap();
        super::remember_last_scene(tmp.path(), std::path::Path::new("output/a_video_1"));
        super::save_ui_state(tmp.path(), &super::UiState {
            selected_media: Some("x.mp4".into()),
            last_scene_folder: super::last_scene_folder(tmp.path()),
            ..Default::default()
        });
        assert_eq!(super::last_scene_folder(tmp.path()), Some("output/a_video_1".into()));
    }

    use super::*;
    #[test]
    fn dropped_files_wait_for_destination_then_select_the_imported_target() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        std::fs::create_dir(&base).unwrap();
        let source = temp.path().join("новый образец.png");
        image::RgbImage::new(3, 3).save(&source).unwrap();
        let mut screen = SettingsScreen::new(&base, Settings::default(), Language::Russian);
        let ctx = egui::Context::default();
        let _ = ctx.run(
            egui::RawInput {
                dropped_files: vec![egui::DroppedFile {
                    path: Some(source.clone()),
                    ..Default::default()
                }],
                ..Default::default()
            },
            |ctx| {
                screen.render(ctx);
            },
        );
        assert_eq!(screen.dropped_files, vec![source.clone()]);
        assert!(screen.job.is_none());
        assert!(screen.media_files.is_empty());
        let paths = std::mem::take(&mut screen.dropped_files);
        screen.import_paths(paths, false);
        let deadline = std::time::Instant::now();
        while screen.job.is_some() {
            screen.poll_import(&ctx);
            assert!(deadline.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(screen.media_files.len(), 1);
        assert_eq!(screen.selected_media, Some(0));
        assert!(screen.shape_photos.is_empty());
        assert!(source.exists());
        assert!(
            matches!(screen.try_start(), ScreenAction::Start { media_path, .. } if media_path == base.join("input_media/новый образец.png"))
        );
    }

    #[test]
    fn rendering_keeps_manual_values_and_draws_orange_warning() {
        let ctx = egui::Context::default();
        ctx.data_mut(|data| data.insert_temp(egui::Id::new("ui_language"), Language::Russian));
        let mut value = 5_000_000u32;
        let mut decimal = 25.0;
        let output = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                slider_u32(ui, true, &mut value, 1..=20, "Generations");
                slider_f32(ui, true, &mut decimal, 0.1..=20.0, "Scale");
            });
        });
        assert_eq!(value, 5_000_000);
        assert_eq!(decimal, 25.0);
        assert!(output.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("Нестабильное значение")
                && t.galley
                    .job
                    .sections
                    .iter()
                    .any(|section| section.format.color == egui::Color32::from_rgb(255, 160, 45)),
            _ => false,
        }));
    }

    #[test]
    fn math_expr_parser_evaluates_blender_style_expressions() {
        assert_eq!(parse_math_expr("462*2"), Some(924.0));
        assert_eq!(parse_math_expr(" 1920 / 4 "), Some(480.0));
        assert_eq!(parse_math_expr("(462 + 38) * 2"), Some(1000.0));
        assert_eq!(parse_math_expr("2^10"), Some(1024.0));
        assert_eq!(parse_math_expr("2**8"), Some(256.0));
        assert_eq!(parse_math_expr("0,5 * 3"), Some(1.5));
        assert_eq!(parse_math_expr("-1.5 + 4"), Some(2.5));
        assert_eq!(parse_math_expr("10 * -2"), Some(-20.0));
        assert_eq!(parse_math_expr("1e3 + 500"), Some(1500.0));
        assert_eq!(parse_math_u32("500 / 3"), Some(167.0));
        assert_eq!(parse_math_u32("5 - 10"), None);
        assert_eq!(parse_math_expr("10 / 0"), None);
        assert_eq!(parse_math_expr("462*"), None);
        assert_eq!(parse_math_expr(""), None);
    }

    #[test]
    fn ui_state_persists_selected_media_and_preset_across_restarts() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let media = base.join("input_media");
        std::fs::create_dir_all(&media).unwrap();
        image::RgbImage::new(2, 2).save(media.join("a_first.png")).unwrap();
        image::RgbImage::new(2, 2).save(media.join("b_second.png")).unwrap();

        let mut screen = SettingsScreen::new(base, Settings::default(), Language::Russian);
        assert_eq!(screen.selected_media, Some(0));
        screen.selected_media = Some(1);
        screen.selected_preset = Some(SelectedPreset::Builtin(settings::BuiltinPresetId::MobsFast));
        screen.persist_state();

        let reopened = SettingsScreen::new(base, Settings::default(), Language::Russian);
        assert_eq!(reopened.selected_media, Some(1));
        assert_eq!(
            reopened.selected_preset,
            Some(SelectedPreset::Builtin(settings::BuiltinPresetId::MobsFast))
        );
    }

    fn create_builtin_mob_set(base: &Path, view: &str) {
        let dir = base
            .join("builtin_shapes")
            .join(library::BUILTIN_MOB_SET_ID);
        std::fs::create_dir_all(dir.join("raw_shapes")).unwrap();
        std::fs::create_dir_all(dir.join("input_shapes")).unwrap();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([30, 120, 40, 255]))
            .save(dir.join("raw_shapes/minecraft__cow.png"))
            .unwrap();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([120, 120, 120, 255]))
            .save(dir.join("input_shapes/minecraft__cow.png.png"))
            .unwrap();
        let mapping = serde_json::json!({
            "schema_version": 1,
            "view": view,
            "complete": true,
            "entries": [{
                "source_name": "minecraft__cow.png",
                "entity_type": "minecraft:cow",
                "reference_size_blocks": [2.0, 2.0],
                "depth_blocks": 1.5,
                "yaw_offset_degrees": 180.0,
                "pivot_blocks": [0.0, 0.0, 0.0]
            }]
        });
        std::fs::write(
            dir.join("mob_mapping.json"),
            serde_json::to_vec(&mapping).unwrap(),
        )
        .unwrap();
    }

    fn create_allpainter_stubs(base: &Path) {
        let models = base.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(
            models.join(crate::algorithm::neural_proposal::PEAKS_MODEL_ALL),
            b"stub",
        )
        .unwrap();
        std::fs::write(
            models.join(crate::algorithm::neural_proposal::BRUSH_ENCODER_MODEL_ALL),
            b"stub",
        )
        .unwrap();
    }

    fn rendered_texts(screen: &mut SettingsScreen) -> Vec<String> {
        let ctx = egui::Context::default();
        let output = ctx.run(egui::RawInput::default(), |ctx| {
            screen.render(ctx);
        });
        output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) => Some(t.galley.text().to_string()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn neural_checkbox_switches_between_mobpainter_and_allpainter() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        create_builtin_mob_set(base, "top");
        create_allpainter_stubs(base);

        // 1. Built-in mob set + original colors -> MobPainter (and built-in name shown).
        let settings = Settings {
            shape_set: Some(library::BUILTIN_MOB_SET_ID.to_string()),
            use_original_colors: true,
            perceptual_scoring: true,
            ..Settings::default()
        };
        let mut screen = SettingsScreen::new(base, settings, Language::English);
        assert!(screen.uses_mobpainter());
        let texts = rendered_texts(&mut screen);
        assert!(texts.iter().any(|t| t.contains("Minecraft mobs (top view)")));
        assert!(texts.iter().any(|t| t.contains("MobPainter neural network")));
        assert!(!texts.iter().any(|t| t.contains("AllPainter neural network")));
        assert!(texts.iter().any(|t| t.contains("slightly lower quality")));

        // 2. Mob set + tinted mode (not raw shapes) -> AllPainter.
        screen.settings.use_original_colors = false;
        assert!(!screen.uses_mobpainter());
        let texts = rendered_texts(&mut screen);
        assert!(texts.iter().any(|t| t.contains("AllPainter neural network")));
        assert!(!texts.iter().any(|t| t.contains("MobPainter neural network")));
        assert!(texts.iter().any(|t| t.contains("significantly worse")));

        // 3. Non-mob set + original colors -> AllPainter.
        screen.settings.shape_set = None;
        screen.settings.use_original_colors = true;
        screen.refresh_library();
        assert!(!screen.uses_mobpainter());
        let texts = rendered_texts(&mut screen);
        assert!(texts.iter().any(|t| t.contains("AllPainter neural network")));
        assert!(!texts.iter().any(|t| t.contains("MobPainter neural network")));
    }

    #[test]
    fn mobpainter_and_non_uniform_scale_cannot_run_together_but_allpainter_can() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        create_builtin_mob_set(base, "top");
        create_allpainter_stubs(base);

        // MobPainter mode: enabling non-uniform scale forces neural_proposals off.
        let settings = Settings {
            shape_set: Some(library::BUILTIN_MOB_SET_ID.to_string()),
            use_original_colors: true,
            perceptual_scoring: true,
            neural_proposals: true,
            evolve_non_uniform_scale: true,
            ..Settings::default()
        };
        let screen = SettingsScreen::new(base, settings, Language::English);
        assert!(screen.settings.evolve_non_uniform_scale);
        assert!(!screen.settings.neural_proposals);

        // AllPainter mode (non-mob set): both can remain enabled together.
        let allpainter_settings = Settings {
            shape_set: None,
            use_original_colors: false,
            perceptual_scoring: true,
            neural_proposals: true,
            evolve_non_uniform_scale: true,
            ..Settings::default()
        };
        let screen_all = SettingsScreen::new(base, allpainter_settings, Language::English);
        assert!(screen_all.settings.evolve_non_uniform_scale);
        assert!(screen_all.settings.neural_proposals);
    }

    #[test]
    fn happy_wheels_settings_resolve_every_conflict() {
        let temp = tempfile::tempdir().unwrap();
        let settings = Settings { evolve_non_uniform_scale: true, ..Default::default() };
        let mut screen = SettingsScreen::new(temp.path(), settings, Language::English);
        assert!(!screen.has_happy_wheels_setting_conflicts());
        screen.current_happy_wheels = Some(crate::io::happy_wheels::SetInfo { sides: crate::io::happy_wheels::FONT_SIZES.map(|size| size * 1.04), shapes: false });
        assert!(screen.has_happy_wheels_setting_conflicts());
        screen.use_happy_wheels_settings();
        assert!(!screen.has_happy_wheels_setting_conflicts());
        assert!(screen.settings.export_scene && !screen.settings.evolve_non_uniform_scale);
        assert!(screen.settings.scale_min < screen.settings.scale_max);
    }

    #[test]
    fn minecraft_warnings_and_moved_color_controls_behave_as_expected() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        create_builtin_mob_set(base, "top");

        // Mob color variant controls are moved into the collapsed Minecraft tab,
        // so they should not appear inside the default-open Shapes & scale section.
        let settings = Settings {
            shape_set: Some(library::BUILTIN_MOB_SET_ID.to_string()),
            use_original_colors: true,
            export_scene: true,
            evolve_opacity: true,
            evolve_non_uniform_scale: true,
            ..Settings::default()
        };
        let mut screen = SettingsScreen::new(base, settings, Language::English);
        assert!(screen.has_minecraft_setting_conflicts());
        let texts = rendered_texts(&mut screen);
        assert!(!texts.iter().any(|t| t.contains("Recolored mobs, share")));
        assert!(!texts.iter().any(|t| t.contains("Llama carpet colors")));
        assert!(!texts.iter().any(|t| t.contains("Shulker colors")));
        assert!(
            texts
                .iter()
                .any(|t| t.contains("Not supported in Minecraft - turn off for stability")),
            "expected Minecraft incompatibility warnings when export_scene is on"
        );

        assert!(texts.iter().any(|t| t.contains("Export scene: shapes and every output frame")));

        // Scene export of a set that is not Minecraft mobs is not for Minecraft.
        screen.current_mob_view = None;
        let texts_other_set = rendered_texts(&mut screen);
        assert!(!texts_other_set.iter().any(|t| t.contains("Not supported in Minecraft")));
        assert!(!texts_other_set.iter().any(|t| t.contains("Minecraft requires original shape colors")));
        screen.current_mob_view = Some(crate::io::mob_library::MobView::Top);

        // Disabling scene export removes the incompatibility warnings.
        screen.settings.export_scene = false;
        let texts_off = rendered_texts(&mut screen);
        assert!(!texts_off
            .iter()
            .any(|t| t.contains("Not supported in Minecraft")));

        // `use_mob_settings` resolves every Minecraft setting conflict.
        screen.use_mob_settings();
        assert!(!screen.has_minecraft_setting_conflicts());
        assert_eq!(screen.settings.interpolation_steps, 0);
    }

    #[test]
    fn disabled_toggle_draws_cross_and_preserves_value() {
        let ctx = egui::Context::default();
        let mut checked = true;
        let output = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                toggle(ui, false, &mut checked, "Disabled option");
            });
        });
        assert!(checked, "disabled toggle must keep the saved value intact");
        let line_segments = output
            .shapes
            .iter()
            .filter(|s| matches!(s.shape, egui::Shape::LineSegment { .. }))
            .count();
        let polylines = output
            .shapes
            .iter()
            .filter(|s| matches!(s.shape, egui::Shape::Path(_)))
            .count();
        assert_eq!(line_segments, 2, "expected two diagonal strokes for the X cross");
        assert_eq!(polylines, 0, "disabled toggle must not draw a checkmark");
    }

    #[test]
    fn folder_shape_set_ui_add_render_and_forget_leaves_folder_untouched() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        std::fs::create_dir(&base).unwrap();

        let folder = temp.path().join("my_stickers");
        std::fs::create_dir(&folder).unwrap();
        let img1 = folder.join("one.png");
        let img2 = folder.join("two.png");
        image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 0, 0, 255]))
            .save(&img1)
            .unwrap();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([0, 255, 0, 255]))
            .save(&img2)
            .unwrap();

        let mut screen = SettingsScreen::new(&base, Settings::default(), Language::English);
        assert!(!screen.can_forget_shape_set());

        screen.add_folder_shape_set(folder.clone());
        assert!(screen.settings.shape_set.is_some());
        assert!(screen.settings.validate().is_ok());
        assert!(screen.is_read_only_shape_set());
        assert!(screen.can_forget_shape_set());
        assert_eq!(screen.shape_photos.len(), 2);

        let texts = rendered_texts(&mut screen);
        assert!(texts.iter().any(|t| t.contains("my_stickers")));
        assert!(texts.iter().any(|t| t.contains("+ Add folder as set")));
        assert!(texts.iter().any(|t| t.contains("Remove set")));
        assert!(texts.iter().any(|t| t.contains("Available: 2 / 2")));

        // Reopening restores the registered folder set and loads its images.
        let saved_settings = screen.settings.clone();
        let reopened = SettingsScreen::new(&base, saved_settings, Language::English);
        assert_eq!(reopened.folder_shape_sets.len(), 1);
        assert_eq!(reopened.shape_photos.len(), 2);

        // Forgetting removes the set from the app without deleting the folder on disk.
        screen.forget_selected_shape_set();
        assert!(screen.settings.shape_set.is_none());
        assert!(screen.folder_shape_sets.is_empty());
        assert!(!screen.can_forget_shape_set());
        assert!(folder.is_dir());
        assert!(img1.is_file());
        assert!(img2.is_file());
    }

    #[test]
    fn happy_wheels_scale_range_follows_the_selected_media_canvas() {
        let temp = tempfile::tempdir().unwrap();
        let photo = temp.path().join("photo.png");
        image::RgbImage::new(400, 300).save(&photo).unwrap();
        let settings = Settings { max_texture_size: 256, ..Settings::default() };
        let resolution = settings.shape_resolution;
        let mut screen = SettingsScreen::new(temp.path(), settings, Language::English);
        screen.current_happy_wheels = Some(crate::io::happy_wheels::SetInfo { sides: crate::io::happy_wheels::FONT_SIZES.map(|size| size * 1.04), shapes: false });
        screen.media_files = vec![photo];
        screen.selected_media = Some(0);
        screen.refresh_media_canvas();
        let expected = crate::io::happy_wheels::scale_range_for_canvas(crate::io::happy_wheels::FONT_SIZES.map(|size| size * 1.04), [256, 192], resolution)
            .map(|v| (v * 1000.0).round() / 1000.0);
        assert_eq!(screen.happy_wheels_scale_range(), Some(expected));
        assert_eq!(super::fit_image([400, 300], 256), [256, 192]);
    }

    #[test]
    fn happy_wheels_fps_snaps_to_whole_ticks() {
        let snapped: Vec<u32> = [12, 13, 15, 24, 25, 60].map(super::happy_wheels_fps).to_vec();
        assert_eq!(snapped, [10, 15, 15, 30, 30, 30]);
    }

    #[test]
    fn static_screen_mode_hides_unused_and_renames_controls() {
        let temp = tempfile::tempdir().unwrap();
        let settings = Settings {
            video_mode: settings::VideoMode::StaticScreen,
            evolve_opacity: true,
            use_original_colors: false,
            ..Settings::default()
        };
        let mut screen = SettingsScreen::new(temp.path(), settings, Language::English);
        screen.media_files = vec!["clip.mp4".into()];
        screen.selected_media = Some(0);
        let texts = rendered_texts(&mut screen);

        // Mode switch & Static Screen controls are visible.
        assert!(texts.iter().any(|t| t.contains("Static screen")));
        assert!(texts.iter().any(|t| t.contains("Frame adaptation")));
        assert!(texts.iter().any(|t| t.contains("Max shapes per chunk / video")));
        assert!(texts.iter().any(|t| t.contains("Variable opacity over time")));
        assert!(texts.iter().any(|t| t.contains("Static Screen · Video")));
        assert!(texts.iter().any(|t| t.contains("Switch penalty")));
        assert!(texts.iter().any(|t| t.contains("Opacity levels")));
        assert!(texts.iter().any(|t| t.contains("Analytically refine color")));

        // Unused controls are removed completely from the UI.
        assert!(!texts.iter().any(|t| t.contains("Placements per frame")));
        assert!(!texts.iter().any(|t| t.contains("Fast grid search")));
        assert!(!texts.iter().any(|t| t.contains("AllPainter neural network")));
        assert!(!texts.iter().any(|t| t.contains("MobPainter neural network")));
        assert!(!texts.iter().any(|t| t.contains("Progress GIF")));
        assert!(!texts.iter().any(|t| t.contains("Interpolation steps")));
        assert!(!texts.iter().any(|t| t.contains("Mutations per shape")));
        assert!(!texts.iter().any(|t| t.contains("Displacement weight")));

        // An image keeps every frame-adaptation control even with Static Screen chosen.
        screen.media_files = vec!["photo.png".into()];
        let texts = rendered_texts(&mut screen);
        assert!(texts.iter().any(|t| t.contains("Placements per frame")));
        assert!(!texts.iter().any(|t| t.contains("Switch penalty")));
    }
}
