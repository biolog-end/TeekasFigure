// Where `motion.rs` from this folder plugged into the app. Not compiled.

// ---- src/algorithm/video_pipeline.rs ----------------------------------------

// VideoPipeline fields (false / None in `new`):
/// Riding along also follows the scale change and turn under a shape.
pub track_affine: bool,
/// Motion for the next keyframe in place of block matching.
#[cfg(test)]
pub external_motion: Option<Motion>,

// adapt_to_new_frame, choosing the motion:
#[cfg(test)]
let external = self.external_motion.take();
#[cfg(not(test))]
let external = None;
let motion = match &self.previous_target {
    Some(previous) if self.use_flow && lost <= SCENE_CUT_LOST_SHARE => {
        Some(external.unwrap_or_else(|| Motion::between(previous, &target)))
    }
    _ => None,
};

// adapt_to_new_frame, anchors:
motion
    .as_ref()
    .and_then(|m| m.under(&current, masks.get(current.shape_index as usize)?, self.track_affine))
    .map_or(current, |track| CandidateParams {
        x: (current.x + track.dx).clamp(0.0, gpu.canvas_size.0 as f32 - 1.0),
        y: (current.y + track.dy).clamp(0.0, gpu.canvas_size.1 as f32 - 1.0),
        scale: current.scale * track.scale,
        scale_y: current.scale_y * track.scale,
        rotation: current.rotation + if settings.evolve_rotation { track.turn } else { 0.0 },
        ..current
    })

// adapt_to_new_frame, candidates: keep where the shape stood if riding moved it.
if (anchor.x, anchor.y, anchor.scale, anchor.scale_y, anchor.rotation)
    != (current.x, current.y, current.scale, current.scale_y, current.rotation)
{
    candidates.push(current);
}

// adapt_reach: mutations start from the anchor, which the motion may have grown.
let scale_x = current.scale.max(anchor.scale).max(settings.scale_min) * grow;
let scale_y = if settings.evolve_non_uniform_scale {
    current.scale_y.max(anchor.scale_y).max(settings.scale_min) * (1.0 + RESCALE).powi(ADAPT_ROUNDS as i32)
} else {
    current.scale_y.max(anchor.scale_y).max(scale_x)
};

// adapt_reach_covers_every_candidate: half the anchors also scale and turn.
let (grow, turn) = if rng.gen_bool(0.5) {
    (rng.gen_range(0.8..1.25), rng.gen_range(-0.35..0.35))
} else {
    (1.0, 0.0)
};
let anchor = CandidateParams {
    x: (current.x + rng.gen_range(-15.0..15.0)).clamp(0.0, w as f32 - 1.0),
    y: (current.y + rng.gen_range(-15.0..15.0)).clamp(0.0, h as f32 - 1.0),
    scale: current.scale * grow,
    scale_y: current.scale_y * grow,
    rotation: current.rotation + turn,
    ..current
};

// ---- src/bench_video.rs -------------------------------------------------------

// Stage::open:
stage.pipeline.track_affine = env_number("BENCH_AFFINE", 0) == 1;

// Stage::load_next_frame, after the generator: self.load_dense_flow();

/// BENCH_FLOW_DIR: `flow_<keyframe>.f32` holds the forward then the
/// backward flow from the previous keyframe (x and y planes each) and
/// replaces block matching. BENCH_OCCLUSION=0 ignores the backward flow.
fn load_dense_flow(&mut self) {
    let Ok(dir) = std::env::var("BENCH_FLOW_DIR") else {
        return;
    };
    let path = PathBuf::from(dir).join(format!("flow_{:05}.f32", self.keyframe));
    let planes: Vec<f32> = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let n = (self.size.0 * self.size.1) as usize;
    assert_eq!(planes.len(), 4 * n, "{}", path.display());
    let backward = (env_number("BENCH_OCCLUSION", 1) == 1).then(|| &planes[2 * n..]);
    self.pipeline.external_motion =
        Some(crate::algorithm::motion::Motion::dense(self.size, &planes[..2 * n], backward));
}
