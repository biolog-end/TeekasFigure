//! Where a video run starts: the beginning, a time or the last ready frame.
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::i18n::Language;
use crate::io::resume::{StartPoint, StartRequest};

#[derive(Default)]
pub struct StartForm {
    /// 0 beginning, 1 time, 2 frame.
    kind: u8,
    time_text: String,
    frame_text: String,
    new_part_only: bool,
    /// The video the form was filled for; another one resets it.
    media: Option<PathBuf>,
    /// The remembered scene this video would continue, refreshed now and then.
    scene_note: Option<(Instant, Option<String>)>,
}

/// `ss`, `mm:ss` or `hh:mm:ss`, each part may carry a fraction.
pub fn parse_time(text: &str) -> Option<f64> {
    let mut seconds = 0.0;
    let parts: Vec<&str> = text.trim().split(':').collect();
    if parts.len() > 3 {
        return None;
    }
    for part in parts {
        let value: f64 = part.trim().replace(',', ".").parse().ok()?;
        if !value.is_finite() || value < 0.0 {
            return None;
        }
        seconds = seconds * 60.0 + value;
    }
    Some(seconds)
}

impl StartForm {
    pub fn request(&self) -> Result<StartRequest, (&'static str, &'static str)> {
        let point = match self.kind {
            1 => StartPoint::Time(
                parse_time(&self.time_text).ok_or(("Start time: use mm:ss", "Время старта: формат мм:сс"))?,
            ),
            2 => StartPoint::Frame(
                self.frame_text
                    .trim()
                    .parse()
                    .map_err(|_| ("Start frame: enter a frame number", "Кадр старта: введите номер кадра"))?,
            ),
            _ => StartPoint::Beginning,
        };
        Ok(StartRequest {
            point,
            new_part_only: self.new_part_only && point != StartPoint::Beginning,
        })
    }

    pub fn show(&mut self, ui: &mut egui::Ui, lang: Language, media: Option<&Path>, base_dir: &Path, export_scene: bool) {
        if self.media.as_deref() != media {
            *self = Self {
                media: media.map(Path::to_path_buf),
                ..Self::default()
            };
        }
        let enabled = media.is_some();
        ui.add_enabled_ui(enabled, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Start from:", "Начать с:"));
                ui.radio_value(&mut self.kind, 0, lang.t("beginning", "начала"));
                ui.radio_value(&mut self.kind, 1, lang.t("time", "времени"));
                ui.add_enabled(
                    self.kind == 1,
                    egui::TextEdit::singleline(&mut self.time_text).hint_text("05:00").desired_width(64.0),
                );
                ui.radio_value(&mut self.kind, 2, lang.t("frame", "кадра"));
                ui.add_enabled(
                    self.kind == 2,
                    egui::TextEdit::singleline(&mut self.frame_text).hint_text("12345").desired_width(64.0),
                );
            });
            if self.kind == 0 {
                return;
            }
            ui.small(lang.t(
                "Frame = the number in output/frame_XXXXX.png you have ready. Frames after the start are deleted and made again.",
                "Кадр — номер готового output/frame_XXXXX.png. Кадры после точки старта удаляются и делаются заново.",
            ));
            ui.checkbox(
                &mut self.new_part_only,
                lang.t(
                    "Final video: only the new part (otherwise from the first frame in output/)",
                    "Итоговое видео: только новая часть (иначе с первого кадра в output/)",
                ),
            );
            if export_scene {
                let stale = self.scene_note.as_ref().is_none_or(|(at, _)| at.elapsed() > Duration::from_secs(2));
                if stale {
                    self.scene_note = Some((Instant::now(), self.continued_scene(base_dir)));
                }
                match self.scene_note.as_ref().and_then(|(_, n)| n.as_deref()) {
                    Some(name) => ui.small(format!("{} {name}", lang.t("Continues scene:", "Продолжу сцену:"))),
                    None => ui.small(lang.t(
                        "No scene of this video to continue: a new scene starts at this point.",
                        "Сцены этого видео нет: с этой точки начнётся новая сцена.",
                    )),
                };
            }
        });
    }

    #[cfg(test)]
    pub fn preview_time(&mut self, media: &Path, text: &str) {
        self.media = Some(media.to_path_buf());
        self.kind = 1;
        self.time_text = text.into();
        self.new_part_only = true;
    }

    fn continued_scene(&self, base_dir: &Path) -> Option<String> {
        let folder = super::settings_screen::last_scene_folder(base_dir)?;
        let manifest = crate::io::scene::read_manifest(&folder).ok()?;
        let name = self.media.as_ref()?.file_name()?.to_string_lossy().into_owned();
        (manifest.is_video && manifest.source_name == name)
            .then(|| folder.file_name().unwrap_or_default().to_string_lossy().into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_parse() {
        assert_eq!(parse_time("300"), Some(300.0));
        assert_eq!(parse_time("05:00"), Some(300.0));
        assert_eq!(parse_time("1:02:03.5"), Some(3723.5));
        assert_eq!(parse_time("0:2,5"), Some(2.5));
        assert_eq!(parse_time("a:00"), None);
        assert_eq!(parse_time("-1"), None);
        assert_eq!(parse_time("1:2:3:4"), None);
    }

    #[test]
    fn request_reads_the_chosen_point() {
        let mut form = StartForm::default();
        assert_eq!(form.request().unwrap().point, StartPoint::Beginning);
        form.kind = 1;
        form.time_text = "5:00".into();
        form.new_part_only = true;
        assert_eq!(form.request().unwrap(), StartRequest { point: StartPoint::Time(300.0), new_part_only: true });
        form.kind = 2;
        form.frame_text = "x".into();
        assert!(form.request().is_err());
        form.frame_text = " 42 ".into();
        assert_eq!(form.request().unwrap().point, StartPoint::Frame(42));
    }
}
