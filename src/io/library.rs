//! App-owned image libraries. External source files are only ever read.
use super::{import::import_files, media_loader, shape_conversion};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub struct ShapePhoto {
    pub preview: PathBuf,
    pub prepared: Option<PathBuf>,
}
impl ShapePhoto {
    pub fn files(&self) -> Vec<PathBuf> {
        let mut paths = vec![self.preview.clone()];
        if let Some(path) = &self.prepared {
            if *path != self.preview {
                paths.push(path.clone());
            }
        }
        paths
    }
}

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| media_loader::SUPPORTED_IMAGE_EXTENSIONS.contains(&e.to_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn scan(folder: &Path, videos: bool) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && (is_image(p) || videos && media_loader::is_video_path(p)))
        .collect();
    files.sort_by_key(|p| {
        p.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase()
    });
    files
}

pub fn shapes(base: &Path) -> Vec<ShapePhoto> {
    let raw = scan(&base.join("raw_shapes"), false);
    let ready = scan(&base.join("input_shapes"), false);
    let mut stems = HashMap::<String, usize>::new();
    for path in &raw {
        *stems
            .entry(
                path.file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_lowercase(),
            )
            .or_default() += 1;
    }
    let mut used = HashSet::new();
    let mut photos = Vec::new();
    for path in raw {
        let extended = base.join("input_shapes").join(format!(
            "{}.png",
            path.file_name().unwrap().to_string_lossy()
        ));
        let legacy = base.join("input_shapes").join(format!(
            "{}.png",
            path.file_stem().unwrap().to_string_lossy()
        ));
        let prepared = if stems[&path.file_stem().unwrap().to_string_lossy().to_lowercase()] == 1
            && legacy.is_file()
        {
            Some(legacy)
        } else if extended.is_file() {
            Some(extended)
        } else {
            None
        };
        let prepared = prepared.filter(|p| used.insert(p.clone()));
        photos.push(ShapePhoto {
            preview: path,
            prepared,
        });
    }
    // Existing prepared-only assets remain visible and removable too.
    photos.extend(
        ready
            .into_iter()
            .filter(|p| !used.contains(p))
            .map(|p| ShapePhoto {
                preview: p.clone(),
                prepared: Some(p),
            }),
    );
    photos
}

pub struct ImportReport {
    pub imported: usize,
    pub first_media: Option<PathBuf>,
    pub errors: Vec<String>,
}
impl ImportReport {
    pub fn message(&self) -> String {
        let mut message = format!("Imported / Добавлено: {}", self.imported);
        if !self.errors.is_empty() {
            message.push_str(&format!(
                ". Errors / Ошибок: {}. {}",
                self.errors.len(),
                self.errors
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; ")
            ));
        }
        message
    }
}

/// Import independently so one bad file cannot hide other successful additions.
pub fn import(base: &Path, paths: &[PathBuf], as_shapes: bool, resolution: u32) -> ImportReport {
    let mut report = ImportReport {
        imported: 0,
        first_media: None,
        errors: Vec::new(),
    };
    let mut existing_stems: HashSet<_> = if as_shapes {
        scan(&base.join("raw_shapes"), false)
    } else {
        Vec::new()
    }
    .iter()
    .map(|p| {
        p.file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase()
    })
    .collect();
    let mut prepared_by_source: HashMap<_, _> = if as_shapes { shapes(base) } else { Vec::new() }
        .into_iter()
        .filter_map(|p| p.prepared.map(|ready| (p.preview, ready)))
        .collect();
    for path in paths {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let result = (|| -> Result<PathBuf, String> {
            if !path.is_file()
                || !(is_image(path) || !as_shapes && media_loader::is_video_path(path))
            {
                return Err("Unsupported file / Неподдерживаемый файл".into());
            }
            // Decode before copying a shape, avoiding unprepared library entries on failure.
            let converted = if as_shapes {
                shape_conversion::validate_resolution(resolution)?;
                let img = shape_conversion::open_bounded(path, 512 * 1024 * 1024)
                    .map_err(|e| e.to_string())?;
                Some(shape_conversion::process_shape(&img, resolution))
            } else {
                None
            };
            let destination = base.join(if as_shapes {
                "raw_shapes"
            } else {
                "input_media"
            });
            let imported = if as_shapes {
                let name = available_shape_name(base, path, &mut existing_stems)?;
                super::import::import_as(path, &destination, &name)?
            } else {
                import_files(&[path.clone()], &destination)?.remove(0)
            };
            if let Some(img) = converted {
                let ready = base.join("input_shapes");
                std::fs::create_dir_all(&ready).map_err(|e| e.to_string())?;
                // Full file name keeps jpg/png with the same stem independent.
                let output = prepared_by_source
                    .get(&imported)
                    .cloned()
                    .unwrap_or_else(|| {
                        ready.join(format!(
                            "{}.png",
                            imported.file_name().unwrap().to_string_lossy()
                        ))
                    });
                super::output::check_disk_space(&ready, u64::from(resolution).pow(2) * 4)
                    .map_err(|e| e.to_string())?;
                img.save(&output).map_err(|e| e.to_string())?;
                prepared_by_source.insert(imported.clone(), output);
            }
            Ok(imported)
        })();
        match result {
            Ok(path) => {
                report.imported += 1;
                if !as_shapes && report.first_media.is_none() {
                    report.first_media = Some(path);
                }
            }
            Err(e) => report.errors.push(format!("{name}: {e}")),
        }
    }
    report
}

/// Reserve a name across originals and prepared assets, including legacy files.
/// This avoids treating a pre-existing unrelated PNG as the new photo's copy.
fn available_shape_name(
    base: &Path,
    source: &Path,
    existing_stems: &mut HashSet<String>,
) -> Result<std::ffi::OsString, String> {
    let raw = base.join("raw_shapes");
    if source
        .canonicalize()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        == raw.canonicalize().ok()
    {
        return Ok(source.file_name().ok_or("Invalid filename")?.to_os_string());
    }
    let stem = source
        .file_stem()
        .ok_or("Invalid filename")?
        .to_string_lossy();
    let ext = source.extension().unwrap_or_default().to_string_lossy();
    for suffix in 0u64.. {
        let stem = if suffix == 0 {
            stem.to_string()
        } else {
            format!("{stem}_{suffix}")
        };
        let name = format!("{stem}.{ext}");
        if !existing_stems.contains(&stem.to_lowercase())
            && !raw.join(&name).exists()
            && !base
                .join("input_shapes")
                .join(format!("{name}.png"))
                .exists()
            && !base
                .join("input_shapes")
                .join(format!("{stem}.png"))
                .exists()
        {
            existing_stems.insert(stem.to_lowercase());
            return Ok(name.into());
        }
    }
    unreachable!()
}

const LIBRARIES: [&str; 3] = ["input_media", "raw_shapes", "input_shapes"];

/// A read-only shape set bundled with the application under `builtin_shapes/<id>/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinShapeSet {
    pub id: &'static str,
    pub en: &'static str,
    pub ru: &'static str,
}

/// Stable folder ID of the built-in top-view Minecraft mob set.
pub const BUILTIN_MOB_SET_ID: &str = "minecraft_mobs";

/// Stable folder ID of the built-in Happy Wheels letters set.
pub const BUILTIN_HAPPY_WHEELS_SET_ID: &str = "happy_wheels_letters";

/// Stable folder ID of the built-in OverChess palette set.
pub const BUILTIN_OVERCHESS_SET_ID: &str = "OverChess";

const BUILTIN_SHAPE_SETS: [BuiltinShapeSet; 7] = [
    BuiltinShapeSet {
        id: BUILTIN_MOB_SET_ID,
        en: "Minecraft mobs (top view)",
        ru: "Мобы Minecraft (вид сверху)",
    },
    BuiltinShapeSet {
        id: BUILTIN_OVERCHESS_SET_ID,
        en: "OverChess",
        ru: "OverChess",
    },
    BuiltinShapeSet {
        id: BUILTIN_HAPPY_WHEELS_SET_ID,
        en: "Happy Wheels letters",
        ru: "Буквы Happy Wheels",
    },
    BuiltinShapeSet {
        id: "happy_wheels_letters_210",
        en: "Happy Wheels letters (210)",
        ru: "Буквы Happy Wheels (210)",
    },
    BuiltinShapeSet {
        id: "happy_wheels_letters_small",
        en: "Happy Wheels symbols (9)",
        ru: "Символы Happy Wheels (9)",
    },
    BuiltinShapeSet {
        id: "happy_wheels_letters_duo",
        en: "Happy Wheels symbols (2: M and —)",
        ru: "Символы Happy Wheels (2: M и —)",
    },
    BuiltinShapeSet {
        id: "happy_wheels_shapes",
        en: "Happy Wheels shapes (12)",
        ru: "Фигуры Happy Wheels (12)",
    },
];

const SHAPE_SETS_FILE: &str = "shape_sets.toml";

/// A user-added folder registered as a read-only shape set.
/// The app only ever reads from `path` and never modifies or deletes it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FolderShapeSet {
    /// Stable identifier stored in `Settings::shape_set` (no `/`, `\`, `:`, or leading `.`).
    pub id: String,
    /// Display name shown in the UI (defaults to the folder name).
    pub name: String,
    /// Folder path on disk.
    pub path: PathBuf,
}

/// Outcome of registering a folder as a shape set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedFolderSet {
    /// Set identifier to select in `Settings::shape_set` (`None` = Main photo library).
    pub id: Option<String>,
    /// Display name of the set.
    pub name: String,
    /// True if the folder was already known as an active set.
    pub already_exists: bool,
    /// Number of supported images found in the folder.
    pub image_count: usize,
}

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
struct ShapeSetRegistry {
    #[serde(default)]
    folders: Vec<FolderShapeSet>,
    /// Names of `frame_sets/<name>` directories the app was told to forget
    /// without deleting the folder on disk.
    #[serde(default)]
    forgotten_frame_sets: Vec<String>,
}

fn load_registry(base: &Path) -> ShapeSetRegistry {
    std::fs::read_to_string(base.join(SHAPE_SETS_FILE))
        .ok()
        .and_then(|text| toml::from_str(&text).ok())
        .unwrap_or_default()
}

fn save_registry(base: &Path, registry: &ShapeSetRegistry) -> Result<(), String> {
    std::fs::create_dir_all(base).map_err(|e| e.to_string())?;
    let text = toml::to_string_pretty(registry).map_err(|e| e.to_string())?;
    std::fs::write(base.join(SHAPE_SETS_FILE), text).map_err(|e| e.to_string())
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

/// List all user-added folder shape sets saved in `shape_sets.toml`.
pub fn folder_shape_sets(base: &Path) -> Vec<FolderShapeSet> {
    load_registry(base).folders
}

/// Look up a user-added folder shape set by its stable ID.
pub fn find_folder_shape_set(base: &Path, id: &str) -> Option<FolderShapeSet> {
    load_registry(base).folders.into_iter().find(|s| s.id == id)
}

/// Returns true if `id` is a `frame_sets/<id>` set that the user asked the app to forget.
pub fn is_forgotten_frame_set(base: &Path, id: &str) -> bool {
    load_registry(base)
        .forgotten_frame_sets
        .iter()
        .any(|name| name == id)
}

/// Look up a built-in shape set descriptor by its stable folder ID.
pub fn find_builtin_shape_set(id: &str) -> Option<&'static BuiltinShapeSet> {
    BUILTIN_SHAPE_SETS.iter().find(|set| set.id == id)
}

/// Returns true if `set` names a built-in shape set bundled with the app.
pub fn is_builtin_shape_set(set: Option<&str>) -> bool {
    set.and_then(find_builtin_shape_set).is_some()
}

/// Return the built-in shape sets installed under `<base>/builtin_shapes/<id>/`
/// (either structured with `raw_shapes/` or holding images directly in the folder).
pub fn builtin_shape_sets(base: &Path) -> Vec<&'static BuiltinShapeSet> {
    BUILTIN_SHAPE_SETS
        .iter()
        .filter(|set| {
            let dir = base.join("builtin_shapes").join(set.id);
            dir.join("raw_shapes").is_dir() || !scan(&dir, false).is_empty()
        })
        .collect()
}

pub fn shape_root(base: &Path, set: Option<&str>) -> PathBuf {
    match set {
        Some(name)
            if !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', ':']) =>
        {
            if find_builtin_shape_set(name).is_some() {
                let builtin = base.join("builtin_shapes").join(name);
                if builtin.is_dir() {
                    return builtin;
                }
            }
            if let Some(folder_set) = find_folder_shape_set(base, name) {
                return folder_set.path;
            }
            base.join("frame_sets").join(name)
        }
        _ => base.to_path_buf(),
    }
}

/// Resolve the actual folder containing shape images for a set and color mode.
///
/// For app-managed and built-in sets this returns `<root>/raw_shapes` (original
/// colors) or `<root>/input_shapes` (grayscale). For linked external folders it
/// reads images directly from the folder (or from its `raw_shapes/` /
/// `input_shapes/` subfolders if structured like an exported set), so both
/// original-color and grayscale modes work without touching the user's folder.
pub fn shape_dir(base: &Path, set: Option<&str>, use_original_colors: bool) -> PathBuf {
    if let Some(folder_set) = set.and_then(|id| find_folder_shape_set(base, id)) {
        let root = folder_set.path;
        if !scan(&root, false).is_empty() {
            return root;
        }
        let raw = root.join("raw_shapes");
        let ready = root.join("input_shapes");
        if raw.is_dir() && !scan(&raw, false).is_empty() {
            if !use_original_colors && ready.is_dir() && !scan(&ready, false).is_empty() {
                return ready;
            }
            return raw;
        }
        if !use_original_colors && ready.is_dir() && !scan(&ready, false).is_empty() {
            return ready;
        }
        return root;
    }
    let root = shape_root(base, set);
    if is_builtin_shape_set(set) && !scan(&root, false).is_empty() {
        return root;
    }
    if use_original_colors {
        root.join("raw_shapes")
    } else {
        root.join("input_shapes")
    }
}

/// List previewable shapes for the active set.
///
/// For linked external folders and flat built-in sets, images can be used directly
/// in both original-color and grayscale modes (`shape_preprocessor::load_with_sources`
/// converts on load), so every discovered image reports `prepared = Some(...)`.
pub fn shapes_for_set(base: &Path, set: Option<&str>) -> Vec<ShapePhoto> {
    if let Some(folder_set) = set.and_then(|id| find_folder_shape_set(base, id)) {
        let root = folder_set.path;
        let direct = scan(&root, false);
        if !direct.is_empty() {
            return direct
                .into_iter()
                .map(|p| ShapePhoto {
                    preview: p.clone(),
                    prepared: Some(p),
                })
                .collect();
        }
        let mut structured = shapes(&root);
        if root.join("raw_shapes").is_dir() && !scan(&root.join("raw_shapes"), false).is_empty() {
            for photo in &mut structured {
                if photo.prepared.is_none() {
                    photo.prepared = Some(photo.preview.clone());
                }
            }
        }
        return structured;
    }
    let root = shape_root(base, set);
    if is_builtin_shape_set(set) {
        let direct = scan(&root, false);
        if !direct.is_empty() {
            return direct
                .into_iter()
                .map(|p| ShapePhoto {
                    preview: p.clone(),
                    prepared: Some(p),
                })
                .collect();
        }
    }
    shapes(&root)
}

fn all_frame_sets(base: &Path) -> Vec<String> {
    let mut names: Vec<_> = std::fs::read_dir(base.join("frame_sets"))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                && e.path().join("raw_shapes").is_dir()
        })
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| !n.starts_with('.'))
        .collect();
    names.sort();
    names
}

pub fn shape_sets(base: &Path) -> Vec<String> {
    let forgotten: HashSet<String> = load_registry(base)
        .forgotten_frame_sets
        .into_iter()
        .collect();
    all_frame_sets(base)
        .into_iter()
        .filter(|name| !forgotten.contains(name))
        .collect()
}

fn count_folder_images(folder: &Path) -> usize {
    let direct = scan(folder, false).len();
    if direct > 0 {
        return direct;
    }
    let raw = scan(&folder.join("raw_shapes"), false).len();
    if raw > 0 {
        return raw;
    }
    scan(&folder.join("input_shapes"), false).len()
}

fn make_folder_set_id(base_name: &str, used_ids: &HashSet<String>) -> String {
    let mut slug = String::new();
    let mut prev_underscore = false;
    for ch in base_name.chars() {
        if ch.is_alphanumeric() || ch == '-' || ch == '_' {
            slug.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !slug.is_empty() {
            slug.push('_');
            prev_underscore = true;
        }
        if slug.chars().count() >= 40 {
            break;
        }
    }
    let slug = slug.trim_matches(['_', '-']);
    let stem = if slug.is_empty() { "set" } else { slug };
    for suffix in 1u64.. {
        let candidate = if suffix == 1 {
            format!("folder_{stem}")
        } else {
            format!("folder_{stem}_{suffix}")
        };
        if !used_ids.contains(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

fn make_unique_display_name(base_name: &str, used_lower: &HashSet<String>) -> String {
    for suffix in 1u64.. {
        let candidate = if suffix == 1 {
            base_name.to_string()
        } else {
            format!("{base_name} ({suffix})")
        };
        if !used_lower.contains(&candidate.to_lowercase()) {
            return candidate;
        }
    }
    unreachable!()
}

/// Register a user folder as a shape set without copying or modifying any files.
pub fn add_folder_shape_set(base: &Path, folder: &Path) -> Result<AddedFolderSet, String> {
    if !folder.is_dir() {
        return Err("Selected folder does not exist / Выбранная папка не существует".into());
    }
    let image_count = count_folder_images(folder);

    // Selecting the app's own main library or a built-in set simply switches to it.
    if same_path(folder, base)
        || same_path(folder, &base.join("raw_shapes"))
        || same_path(folder, &base.join("input_shapes"))
    {
        return Ok(AddedFolderSet {
            id: None,
            name: "Main photo library".into(),
            already_exists: true,
            image_count: shapes(base).len(),
        });
    }
    for builtin in builtin_shape_sets(base) {
        let builtin_dir = base.join("builtin_shapes").join(builtin.id);
        if same_path(folder, &builtin_dir) || same_path(folder, &builtin_dir.join("raw_shapes")) {
            return Ok(AddedFolderSet {
                id: Some(builtin.id.to_string()),
                name: builtin.en.to_string(),
                already_exists: true,
                image_count: count_folder_images(&builtin_dir),
            });
        }
    }

    let mut registry = load_registry(base);

    // Selecting one of the app's own `frame_sets/<name>` folders restores it if forgotten.
    let frame_sets_root = base.join("frame_sets");
    if let (Ok(resolved), Ok(fs_root)) = (folder.canonicalize(), frame_sets_root.canonicalize()) {
        if resolved.parent() == Some(fs_root.as_path()) && resolved.join("raw_shapes").is_dir() {
            if let Some(name) = resolved
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|n| !n.is_empty() && !n.starts_with('.'))
            {
                let before = registry.forgotten_frame_sets.len();
                registry.forgotten_frame_sets.retain(|n| n != name);
                let restored = registry.forgotten_frame_sets.len() != before;
                if restored {
                    save_registry(base, &registry)?;
                }
                return Ok(AddedFolderSet {
                    id: Some(name.to_string()),
                    name: name.to_string(),
                    already_exists: !restored,
                    image_count,
                });
            }
        }
    }

    // If this folder is already registered, select the existing entry instead of duplicating.
    if let Some(existing) = registry
        .folders
        .iter()
        .find(|entry| same_path(&entry.path, folder))
    {
        return Ok(AddedFolderSet {
            id: Some(existing.id.clone()),
            name: existing.name.clone(),
            already_exists: true,
            image_count,
        });
    }

    if image_count == 0 {
        return Err(
            "No supported images found in the selected folder / В выбранной папке нет поддерживаемых изображений"
                .into(),
        );
    }

    let base_name = folder
        .file_name()
        .map(|s| s.to_string_lossy().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| folder.display().to_string());

    let used_ids: HashSet<String> = BUILTIN_SHAPE_SETS
        .iter()
        .map(|s| s.id.to_string())
        .chain(all_frame_sets(base))
        .chain(registry.folders.iter().map(|s| s.id.clone()))
        .collect();
    let id = make_folder_set_id(&base_name, &used_ids);

    let used_names: HashSet<String> = registry
        .folders
        .iter()
        .map(|s| s.name.to_lowercase())
        .chain(shape_sets(base).into_iter().map(|n| n.to_lowercase()))
        .collect();
    let name = make_unique_display_name(&base_name, &used_names);

    registry.folders.push(FolderShapeSet {
        id: id.clone(),
        name: name.clone(),
        path: folder.to_path_buf(),
    });
    save_registry(base, &registry)?;

    Ok(AddedFolderSet {
        id: Some(id),
        name,
        already_exists: false,
        image_count,
    })
}

/// Forget a custom shape set in the app without deleting any folder or files on disk.
/// Returns the forgotten set's display name on success.
pub fn forget_shape_set(base: &Path, id: &str) -> Result<String, String> {
    if find_builtin_shape_set(id).is_some() {
        return Err("Built-in sets cannot be removed / Встроенные наборы нельзя убрать".into());
    }
    let mut registry = load_registry(base);
    if let Some(pos) = registry.folders.iter().position(|s| s.id == id) {
        let removed = registry.folders.remove(pos);
        save_registry(base, &registry)?;
        return Ok(removed.name);
    }
    if all_frame_sets(base).iter().any(|name| name == id) {
        if !registry.forgotten_frame_sets.iter().any(|n| n == id) {
            registry.forgotten_frame_sets.push(id.to_string());
            save_registry(base, &registry)?;
        }
        return Ok(id.to_string());
    }
    Err("Shape set not found / Набор картинок не найден".into())
}

fn owned_directory(base: &Path, name: &str) -> Result<PathBuf, String> {
    let base = base.canonicalize().map_err(|e| e.to_string())?;
    let folder = base.join(name);
    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    let actual = folder.canonicalize().map_err(|e| e.to_string())?;
    if actual != folder {
        return Err(
            "Library directory must not redirect outside the app / Папка библиотеки перенаправлена"
                .into(),
        );
    }
    Ok(actual)
}

fn owned_file(base: &Path, path: &Path) -> Result<(String, PathBuf), String> {
    if !std::fs::symlink_metadata(path)
        .map_err(|e| e.to_string())?
        .file_type()
        .is_file()
    {
        return Err(
            "Only regular library files can be deleted / Можно удалять только файлы библиотеки"
                .into(),
        );
    }
    let actual = path.canonicalize().map_err(|e| e.to_string())?;
    for library in LIBRARIES {
        if actual.parent() == Some(owned_directory(base, library)?.as_path()) {
            return Ok((library.into(), actual));
        }
    }
    Err("File is outside the application library / Файл находится вне библиотеки приложения".into())
}

/// Move a batch, with rollback on failure, into the app's recoverable trash.
pub fn delete(base: &Path, paths: &[PathBuf]) -> Result<(), String> {
    let mut unique = HashSet::new();
    let files: Vec<_> = paths
        .iter()
        .map(|p| owned_file(base, p))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|(_, p)| unique.insert(p.clone()))
        .collect();
    if files.is_empty() {
        return Ok(());
    }
    let trash = owned_directory(base, ".library_trash")?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let batch = trash.join(format!("{stamp:032}"));
    std::fs::create_dir(&batch).map_err(|e| e.to_string())?;
    let pairs: Vec<_> = files
        .into_iter()
        .map(|(library, original)| {
            let target = batch.join(library).join(original.file_name().unwrap());
            (original, target)
        })
        .collect();
    for (_, target) in &pairs {
        std::fs::create_dir_all(target.parent().unwrap()).map_err(|e| e.to_string())?;
    }
    move_batch(&pairs)
}

fn move_batch(pairs: &[(PathBuf, PathBuf)]) -> Result<(), String> {
    for (index, (source, target)) in pairs.iter().enumerate() {
        let result = if target.exists() {
            Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "File already exists / Файл уже существует: {}",
                    target.display()
                ),
            ))
        } else {
            std::fs::rename(source, target)
        };
        if let Err(e) = result {
            let mut rollback_errors = Vec::new();
            for (old, new) in pairs[..index].iter().rev() {
                if let Err(err) = std::fs::rename(new, old) {
                    rollback_errors.push(err.to_string());
                }
            }
            return Err(format!("{e}. {}", rollback_errors.join("; ")));
        }
    }
    Ok(())
}

pub fn last_deleted(base: &Path) -> Option<PathBuf> {
    let mut batches: Vec<_> = std::fs::read_dir(base.join(".library_trash"))
        .ok()?
        .filter_map(Result::ok)
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .map(|e| e.path())
        .filter(|p| {
            LIBRARIES.iter().any(|name| {
                std::fs::read_dir(p.join(name))
                    .map(|mut r| r.next().is_some())
                    .unwrap_or(false)
            })
        })
        .collect();
    batches.sort();
    batches.pop()
}

pub fn undo_delete(base: &Path) -> Result<(), String> {
    let batch = last_deleted(base)
        .ok_or("Nothing to restore / Нечего восстанавливать")?
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let trash = owned_directory(base, ".library_trash")?;
    if batch.canonicalize().map_err(|e| e.to_string())?.parent() != Some(trash.as_path()) {
        return Err("Invalid trash path / Неверный путь корзины".into());
    }
    let mut pairs = Vec::new();
    for library in LIBRARIES {
        let dest = owned_directory(base, library)?;
        let source = batch.join(library);
        if !source.exists() {
            continue;
        }
        if source.canonicalize().map_err(|e| e.to_string())? != source {
            return Err("Invalid trash directory".into());
        }
        for entry in std::fs::read_dir(&source).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            if !entry.file_type().map_err(|e| e.to_string())?.is_file() {
                return Err("Invalid trash item".into());
            }
            let target = dest.join(entry.file_name());
            if target.exists() {
                return Err(format!(
                    "Restore would overwrite / Восстановление заменит файл: {}",
                    target.display()
                ));
            }
            pairs.push((entry.path(), target));
        }
    }
    move_batch(&pairs)?;
    for library in LIBRARIES {
        let _ = std::fs::remove_dir(batch.join(library));
    }
    let _ = std::fs::remove_dir(batch);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deleting_from_a_video_set_preserves_the_main_library() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        std::fs::create_dir(&base).unwrap();
        let source = temp.path().join("кадр.png");
        image::RgbImage::from_pixel(4, 4, image::Rgb([20, 30, 40]))
            .save(&source)
            .unwrap();
        assert_eq!(import(&base, &[source.clone()], true, 4).imported, 1);
        let set = shape_root(&base, Some("clip-123"));
        assert_eq!(import(&set, &[source.clone()], true, 4).imported, 1);
        assert_eq!(shape_sets(&base), vec!["clip-123"]);
        delete(&set, &shapes(&set)[0].files()).unwrap();
        assert!(shapes(&set).is_empty());
        assert_eq!(shapes(&base).len(), 1);
        assert!(source.is_file());
        undo_delete(&set).unwrap();
        assert_eq!(shapes(&set).len(), 1);
        for name in ["../escape", "C:\\outside", ".hidden"] {
            assert_eq!(shape_root(&base, Some(name)), base);
        }
    }
    #[test]
    fn importing_never_replaces_an_existing_prepared_only_asset() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        let ready = base.join("input_shapes");
        std::fs::create_dir_all(&ready).unwrap();
        let original = ready.join("photo.png");
        image::RgbImage::new(2, 2).save(&original).unwrap();
        let before = std::fs::read(&original).unwrap();
        let incoming = temp.path().join("photo.jpg");
        image::RgbImage::from_pixel(2, 2, image::Rgb([255, 255, 255]))
            .save(&incoming)
            .unwrap();
        let report = import(&base, &[incoming], true, 2);
        assert_eq!(report.imported, 1);
        assert_eq!(std::fs::read(original).unwrap(), before);
        assert_eq!(shapes(&base).len(), 2);
    }

    #[test]
    fn import_pair_delete_and_restore_preserve_external_originals() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        std::fs::create_dir(&base).unwrap();
        let source = temp.path().join("фото.png");
        image::RgbaImage::from_pixel(4, 4, image::Rgba([10, 20, 30, 255]))
            .save(&source)
            .unwrap();
        let bytes = std::fs::read(&source).unwrap();
        let report = import(&base, &[source.clone()], true, 4);
        assert_eq!(report.imported, 1);
        assert!(report.errors.is_empty());
        let photos = shapes(&base);
        assert_eq!(photos.len(), 1);
        assert_eq!(
            image::open(photos[0].prepared.as_ref().unwrap())
                .unwrap()
                .to_rgba8()
                .get_pixel(0, 0)[3],
            255
        );
        delete(&base, &photos[0].files()).unwrap();
        assert!(shapes(&base).is_empty());
        assert_eq!(std::fs::read(&source).unwrap(), bytes);
        undo_delete(&base).unwrap();
        assert_eq!(shapes(&base).len(), 1);
        assert!(delete(&base, &[source]).is_err());
    }

    #[test]
    fn same_stem_imports_stay_distinct_and_bad_files_are_reported() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        std::fs::create_dir(&base).unwrap();
        let png = temp.path().join("photo.png");
        let jpg = temp.path().join("photo.jpg");
        image::RgbImage::new(2, 2).save(&png).unwrap();
        image::RgbImage::new(2, 2).save(&jpg).unwrap();
        let bad = temp.path().join("bad.png");
        std::fs::write(&bad, "not an image").unwrap();
        let report = import(&base, &[png, bad, jpg], true, 2);
        assert_eq!(report.imported, 2);
        assert_eq!(report.errors.len(), 1);
        let photos = shapes(&base);
        assert_eq!(photos.len(), 2);
        assert_ne!(photos[0].prepared, photos[1].prepared);
        shape_conversion::convert_folder(&base.join("raw_shapes"), &base.join("input_shapes"), 2)
            .unwrap();
        assert_eq!(shapes(&base).len(), 2);
        delete(&base, &photos[0].files()).unwrap();
        assert_eq!(shapes(&base).len(), 1);
        assert!(photos[1].prepared.as_ref().unwrap().exists());
    }

    #[test]
    fn undo_never_overwrites_and_legacy_prepared_assets_are_visible() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let ready = base.join("input_shapes");
        std::fs::create_dir(&ready).unwrap();
        let path = ready.join("legacy.png");
        std::fs::write(&path, b"original").unwrap();
        let photos = shapes(base);
        assert_eq!(photos.len(), 1);
        delete(base, &photos[0].files()).unwrap();
        std::fs::write(&path, b"new").unwrap();
        assert!(undo_delete(base).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        std::fs::remove_file(&path).unwrap();
        undo_delete(base).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"original");
    }

    #[test]
    fn builtin_shape_sets_resolve_and_stay_separate_from_frame_sets() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        assert!(builtin_shape_sets(base).is_empty());
        assert!(is_builtin_shape_set(Some(BUILTIN_MOB_SET_ID)));
        assert!(!is_builtin_shape_set(Some("custom_clip")));
        assert!(!is_builtin_shape_set(None));

        let builtin_dir = base.join("builtin_shapes").join(BUILTIN_MOB_SET_ID);
        std::fs::create_dir_all(builtin_dir.join("raw_shapes")).unwrap();
        let found = builtin_shape_sets(base);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, BUILTIN_MOB_SET_ID);
        assert_eq!(shape_root(base, Some(BUILTIN_MOB_SET_ID)), builtin_dir);
        assert!(shape_sets(base).is_empty());
    }

    #[test]
    fn folder_shape_set_add_resolve_and_forget_keeps_folder_intact() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        std::fs::create_dir(&base).unwrap();

        let empty_dir = temp.path().join("empty");
        std::fs::create_dir(&empty_dir).unwrap();
        assert!(add_folder_shape_set(&base, &empty_dir).is_err());

        let dir_a = temp.path().join("one").join("Котики");
        std::fs::create_dir_all(&dir_a).unwrap();
        let img1 = dir_a.join("cat1.png");
        let img2 = dir_a.join("cat2.jpg");
        image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 100, 50, 255]))
            .save(&img1)
            .unwrap();
        image::RgbImage::from_pixel(4, 4, image::Rgb([10, 20, 30]))
            .save(&img2)
            .unwrap();
        let img1_bytes = std::fs::read(&img1).unwrap();

        let added = add_folder_shape_set(&base, &dir_a).unwrap();
        assert!(!added.already_exists);
        assert_eq!(added.name, "Котики");
        assert_eq!(added.image_count, 2);
        let id = added.id.clone().unwrap();

        // Generated ID must be accepted by Settings::validate().
        let settings = crate::settings::Settings {
            shape_set: Some(id.clone()),
            ..Default::default()
        };
        assert!(settings.validate().is_ok());

        // Resolves directly in both original-color and grayscale modes.
        assert_eq!(shape_root(&base, Some(&id)), dir_a);
        assert_eq!(shape_dir(&base, Some(&id), true), dir_a);
        assert_eq!(shape_dir(&base, Some(&id), false), dir_a);
        assert!(find_folder_shape_set(&base, &id).is_some());
        let photos = shapes_for_set(&base, Some(&id));
        assert_eq!(photos.len(), 2);
        assert!(photos.iter().all(|p| p.prepared.is_some()));

        // Re-adding the same folder selects it without duplicating.
        let again = add_folder_shape_set(&base, &dir_a).unwrap();
        assert!(again.already_exists);
        assert_eq!(again.id, Some(id.clone()));
        assert_eq!(folder_shape_sets(&base).len(), 1);

        // Adding another folder with the same leaf name disambiguates both ID and display name.
        let dir_b = temp.path().join("two").join("Котики");
        std::fs::create_dir_all(&dir_b).unwrap();
        image::RgbImage::new(2, 2).save(dir_b.join("x.png")).unwrap();
        let added_b = add_folder_shape_set(&base, &dir_b).unwrap();
        assert!(!added_b.already_exists);
        assert_ne!(added_b.id, Some(id.clone()));
        assert_eq!(added_b.name, "Котики (2)");
        assert_eq!(folder_shape_sets(&base).len(), 2);

        // Built-in sets cannot be forgotten.
        assert!(forget_shape_set(&base, BUILTIN_MOB_SET_ID).is_err());

        // Forgetting removes the set from the registry while keeping folder & files untouched.
        let forgotten_name = forget_shape_set(&base, &id).unwrap();
        assert_eq!(forgotten_name, "Котики");
        assert_eq!(folder_shape_sets(&base).len(), 1);
        assert!(find_folder_shape_set(&base, &id).is_none());
        assert!(dir_a.is_dir());
        assert_eq!(std::fs::read(&img1).unwrap(), img1_bytes);
        assert!(img2.is_file());
    }

    #[test]
    fn forgetting_a_frame_set_hides_it_without_deleting_files_and_readding_restores_it() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        let frame_set_dir = base.join("frame_sets").join("clip-1");
        std::fs::create_dir_all(frame_set_dir.join("raw_shapes")).unwrap();
        let frame_img = frame_set_dir.join("raw_shapes").join("frame_001.png");
        image::RgbImage::new(4, 4).save(&frame_img).unwrap();

        assert_eq!(shape_sets(&base), vec!["clip-1"]);
        let name = forget_shape_set(&base, "clip-1").unwrap();
        assert_eq!(name, "clip-1");
        assert!(shape_sets(&base).is_empty());
        assert!(is_forgotten_frame_set(&base, "clip-1"));
        assert!(frame_img.is_file());

        // Picking the forgotten frame_sets folder again restores it without creating a folder entry.
        let restored = add_folder_shape_set(&base, &frame_set_dir).unwrap();
        assert_eq!(restored.id.as_deref(), Some("clip-1"));
        assert!(!restored.already_exists);
        assert_eq!(shape_sets(&base), vec!["clip-1"]);
        assert!(folder_shape_sets(&base).is_empty());
    }

    #[test]
    fn structured_external_folder_resolves_raw_and_prepared_dirs() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().join("app");
        std::fs::create_dir(&base).unwrap();

        let ext = temp.path().join("external_pack");
        std::fs::create_dir_all(ext.join("raw_shapes")).unwrap();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([40, 50, 60, 255]))
            .save(ext.join("raw_shapes").join("a.png"))
            .unwrap();

        let added = add_folder_shape_set(&base, &ext).unwrap();
        let id = added.id.unwrap();
        assert_eq!(shape_dir(&base, Some(&id), true), ext.join("raw_shapes"));
        // Without input_shapes/, grayscale mode falls back to raw_shapes/.
        assert_eq!(shape_dir(&base, Some(&id), false), ext.join("raw_shapes"));
        assert_eq!(shapes_for_set(&base, Some(&id)).len(), 1);
        assert!(shapes_for_set(&base, Some(&id))[0].prepared.is_some());

        // Once input_shapes/ exists, grayscale mode prefers it.
        std::fs::create_dir_all(ext.join("input_shapes")).unwrap();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([50, 50, 50, 255]))
            .save(ext.join("input_shapes").join("a.png.png"))
            .unwrap();
        assert_eq!(shape_dir(&base, Some(&id), false), ext.join("input_shapes"));
    }

    #[test]
    fn flat_builtin_shape_set_overchess_resolves_for_both_color_modes() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let overchess_dir = base.join("builtin_shapes").join(BUILTIN_OVERCHESS_SET_ID);
        std::fs::create_dir_all(&overchess_dir).unwrap();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 50, 50, 255]))
            .save(overchess_dir.join("piece.png"))
            .unwrap();

        let builtins = builtin_shape_sets(base);
        assert!(builtins.iter().any(|s| s.id == BUILTIN_OVERCHESS_SET_ID));
        assert_eq!(
            shape_dir(base, Some(BUILTIN_OVERCHESS_SET_ID), true),
            overchess_dir
        );
        assert_eq!(
            shape_dir(base, Some(BUILTIN_OVERCHESS_SET_ID), false),
            overchess_dir
        );
        let photos = shapes_for_set(base, Some(BUILTIN_OVERCHESS_SET_ID));
        assert_eq!(photos.len(), 1);
        assert_eq!(photos[0].prepared.as_ref(), Some(&overchess_dir.join("piece.png")));
        assert!(forget_shape_set(base, BUILTIN_OVERCHESS_SET_ID).is_err());
    }
}
