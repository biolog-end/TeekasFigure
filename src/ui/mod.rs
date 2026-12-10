// User-facing configuration UI (Settings screen, i18n).

pub mod i18n;
pub mod settings_screen;
mod start_form;

pub use i18n::Language;
pub use settings_screen::{ScreenAction, SettingsScreen};
pub(crate) mod frame_set_form;
mod native_dialog;
mod thumbnails;
