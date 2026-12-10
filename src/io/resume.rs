//! Where a resumed video run starts, and which output frames it keeps.
use std::path::Path;

use super::scene::Manifest;

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum StartPoint {
    #[default]
    Beginning,
    /// Source time in seconds.
    Time(f64),
    /// The last ready output frame (`frame_XXXXX.png`).
    Frame(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct StartRequest {
    pub point: StartPoint,
    /// The final MP4 holds only the frames this run made.
    pub new_part_only: bool,
}

/// The keyframe (an output frame that is a multiple of `stride`) at or before the point.
pub fn resume_keyframe(point: StartPoint, output_fps: f64, stride: u64) -> u64 {
    let stride = stride.max(1);
    let frame = match point {
        StartPoint::Beginning => 0,
        StartPoint::Time(seconds) => (seconds.max(0.0) * output_fps).floor() as u64,
        StartPoint::Frame(n) => n,
    };
    frame / stride * stride
}

fn frame_index(name: &str) -> Option<u64> {
    let digits = name.strip_prefix("frame_")?.strip_suffix(".png")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn frame_indices(folder: &Path) -> impl Iterator<Item = (u64, std::path::PathBuf)> {
    std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let index = frame_index(e.file_name().to_str()?)?;
            Some((index, e.path()))
        })
}

/// Deletes `frame_*.png` numbered `first` and above.
pub fn delete_frames_from(folder: &Path, first: u64) -> usize {
    frame_indices(folder)
        .filter(|(i, path)| *i >= first && std::fs::remove_file(path).is_ok())
        .count()
}

pub fn lowest_frame_index(folder: &Path) -> Option<u64> {
    frame_indices(folder).map(|(i, _)| i).min()
}

/// Why `manifest` can't be continued at output frame `keyframe`, if it can't.
pub fn check_scene_match(
    m: &Manifest,
    source_name: &str,
    canvas: (u32, u32),
    brush_names: &[String],
    interpolation_steps: u32,
    output_fps: f64,
    keyframe: u64,
) -> Result<(), String> {
    if !m.is_video || m.source_name != source_name {
        return Err(format!("the last scene is of another video ({})", m.source_name));
    }
    if m.canvas_px != [canvas.0, canvas.1] {
        return Err(format!(
            "the last scene is {}×{}, this run is {}×{}",
            m.canvas_px[0], m.canvas_px[1], canvas.0, canvas.1
        ));
    }
    if m.brushes.len() != brush_names.len()
        || m.brushes.iter().zip(brush_names).any(|(b, n)| &b.source_name != n)
    {
        return Err("the last scene used another brush set".into());
    }
    if m.settings.interpolation_steps != interpolation_steps {
        return Err(format!(
            "the last scene has {} interpolated frames per keyframe, this run {}",
            m.settings.interpolation_steps, interpolation_steps
        ));
    }
    if (m.fps - output_fps).abs() > 1e-6 {
        return Err(format!("the last scene runs at {} fps, this run at {output_fps} fps", m.fps));
    }
    let Some(scene_frame) = keyframe.checked_sub(m.first_output_frame) else {
        return Err(format!("the last scene starts at frame {}", m.first_output_frame));
    };
    if scene_frame >= m.frame_count {
        return Err(format!(
            "the last scene has frames up to {} only",
            (m.first_output_frame + m.frame_count).saturating_sub(1)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyframe_math() {
        assert_eq!(resume_keyframe(StartPoint::Beginning, 30.0, 1), 0);
        assert_eq!(resume_keyframe(StartPoint::Time(300.0), 30.0, 1), 9000);
        assert_eq!(resume_keyframe(StartPoint::Frame(10), 90.0, 3), 9);
        assert_eq!(resume_keyframe(StartPoint::Frame(9), 90.0, 3), 9);
        // 2.5 s at 24 output fps = frame 60, a keyframe for stride 2; 2.53 s → 60.
        assert_eq!(resume_keyframe(StartPoint::Time(2.53), 24.0, 2), 60);
        assert_eq!(resume_keyframe(StartPoint::Time(2.55), 24.0, 2), 60);
    }

    #[test]
    fn delete_keeps_lower_frames_and_lowest_is_found() {
        let tmp = tempfile::tempdir().unwrap();
        for i in [3u64, 4, 5, 6, 100000] {
            std::fs::write(tmp.path().join(format!("frame_{i:05}.png")), b"x").unwrap();
        }
        std::fs::write(tmp.path().join("frame_notes.png"), b"x").unwrap();
        assert_eq!(lowest_frame_index(tmp.path()), Some(3));
        assert_eq!(delete_frames_from(tmp.path(), 5), 3);
        assert!(tmp.path().join("frame_00004.png").exists());
        assert!(!tmp.path().join("frame_00005.png").exists());
        assert!(tmp.path().join("frame_notes.png").exists());
        assert_eq!(lowest_frame_index(Path::new("no/such/folder")), None);
    }

    fn manifest() -> Manifest {
        serde_json::from_value(serde_json::json!({
            "schema_version": 2, "source_name": "a.mp4", "canvas_px": [64, 48],
            "brush_resolution": 16, "fps": 24.0, "is_video": true, "complete": false,
            "frame_count": 10, "coordinates": "", "layer_order": "", "first_output_frame": 0,
            "brushes": [{"index": 0, "source_name": "cow.png", "texture": "brushes/0000.png"}],
            "settings": crate::settings::Settings::default(),
        }))
        .unwrap()
    }

    #[test]
    fn scene_match_reports_each_mismatch() {
        let m = manifest();
        let names = ["cow.png".to_string()];
        let steps = m.settings.interpolation_steps;
        assert!(check_scene_match(&m, "a.mp4", (64, 48), &names, steps, 24.0, 9).is_ok());
        let err = |r: Result<(), String>| r.unwrap_err();
        assert!(err(check_scene_match(&m, "b.mp4", (64, 48), &names, steps, 24.0, 9)).contains("another video"));
        assert!(err(check_scene_match(&m, "a.mp4", (64, 40), &names, steps, 24.0, 9)).contains("64×48"));
        assert!(err(check_scene_match(&m, "a.mp4", (64, 48), &["pig.png".into()], steps, 24.0, 9)).contains("brush set"));
        assert!(err(check_scene_match(&m, "a.mp4", (64, 48), &names, steps + 1, 24.0, 9)).contains("interpolated"));
        assert!(err(check_scene_match(&m, "a.mp4", (64, 48), &names, steps, 24.0, 10)).contains("up to 9"));
        let mut other_fps = manifest();
        other_fps.fps = 30.0;
        assert!(err(check_scene_match(&other_fps, "a.mp4", (64, 48), &names, steps, 24.0, 9)).contains("fps"));
    }
}
