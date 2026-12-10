// Multi-frame static-screen evaluation compute shaders.
//
// Entrypoints:
//   - eval_ab:      (num_candidates, ceil(num_frames / FRAME_TILE), 1) -> per-(candidate, frame) quadratic
//                   error-delta coefficients (A, B) so delta(alpha) = A * alpha^2 - 2 * B * alpha.
//   - solve_tint:   (1, num_frames, 1) -> per-frame (num_r, num_g, num_b, denom) for exact
//                   closed-form constant RGB tint refinement across active frames.
//   - frame_errors: (1, num_frames, 1) -> per-frame total weighted error into ab_out[frame].x.
//   - score_viterbi: (ceil(num_candidates / 64), 1, 1) -> each candidate's optimal timeline cost
//                   over its eval_ab coefficients into scores_out.
//   - backfit_ab:   (G, frame tiles, 1) -> (A, B) of placed shape backfit_index under and over
//                   all other placed shapes, per frame and pixel group: ab_out[frame * G + group].

struct CandidateParams {
    shape_index: u32,
    x: f32,
    y: f32,
    rotation: f32,
    scale: f32,
    r: f32,
    g: f32,
    b: f32,
    alpha: f32,
    scale_y: f32,
    use_original_color: f32,
    hue_shift: f32,
    saturation_scale: f32,
    brightness_scale: f32,
    cover_layer: f32,
    pattern_color: u32,
}

struct StaticEvalUniforms {
    canvas_width: u32,
    canvas_height: u32,
    num_candidates: u32,
    num_frames: u32,
    shape_resolution: u32,
    importance_enabled: u32,
    solve_alpha: u32,
    oklab: u32,
    luma_weight: f32,
    // Pixels eval_ab samples per large candidate box; 0 scores every pixel.
    sample_target: u32,
    // eval_ab scores every frame_stride-th frame; its output holds ceil(num_frames / frame_stride) per candidate.
    frame_stride: u32,
    // score_viterbi: opacity levels i / (num_levels - 1) and the cost of one switch.
    num_levels: u32,
    switch_cost: f32,
    // backfit_ab: the placed shape being re-solved and the first frame tile of this dispatch.
    backfit_index: u32,
    backfit_tile_offset: u32,
}

@group(0) @binding(0) var<storage, read> targets: array<u32>;
@group(0) @binding(1) var<storage, read> canvases: array<u32>;
@group(0) @binding(2) var shapes: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read> candidates: array<CandidateParams>;
@group(0) @binding(4) var<storage, read_write> ab_out: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> uniforms: StaticEvalUniforms;
@group(0) @binding(6) var<storage, read> importance: array<f32>;
@group(0) @binding(7) var<storage, read> frame_alphas: array<f32>;
@group(0) @binding(8) var<storage, read_write> tint_out: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> scores_out: array<f32>;
// backfit_ab: per-frame opacity of each placed shape (`candidates`), num_frames per shape.
@group(0) @binding(10) var<storage, read> placed_alphas: array<f32>;

// Bilinear inner product matching mse_eval.wgsl's color_error(u - v).
fn color_dot(u: vec3<f32>, v: vec3<f32>) -> f32 {
    if uniforms.luma_weight <= 0.0 {
        return dot(u, v);
    }
    let luma_c = vec3<f32>(0.2126, 0.7152, 0.0722);
    let yu = dot(u, luma_c);
    let cbu = (u.b - yu) / 1.8556;
    let cru = (u.r - yu) / 1.5748;
    let yv = dot(v, luma_c);
    let cbv = (v.b - yv) / 1.8556;
    let crv = (v.r - yv) / 1.5748;
    let inv = 1.0 / (uniforms.luma_weight + 2.0);
    return 3.0 * ((uniforms.luma_weight * inv) * (yu * yv) + inv * (cbu * cbv + cru * crv));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let e = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(e / 12.92, pow((e + 0.055) / 1.055, vec3<f32>(2.4)), e > vec3<f32>(0.04045));
}

fn oklab(rgb: vec3<f32>) -> vec3<f32> {
    let lin = srgb_to_linear(rgb);
    let lms = vec3<f32>(
        dot(vec3<f32>(0.4122214708, 0.5363325363, 0.0514459929), lin),
        dot(vec3<f32>(0.2119034982, 0.6806995451, 0.1073969566), lin),
        dot(vec3<f32>(0.0883024619, 0.2817188376, 0.6299787005), lin),
    );
    let root = pow(max(lms, vec3<f32>(1.0e-12)), vec3<f32>(1.0 / 3.0));
    return vec3<f32>(
        dot(vec3<f32>(0.2104542553, 0.7936177850, -0.0040720468), root),
        dot(vec3<f32>(1.9779984951, -2.4285922050, 0.4505937099), root),
        dot(vec3<f32>(0.0259040371, 0.7827717662, -0.8086757660), root),
    );
}

fn lab_error(d: vec3<f32>) -> f32 {
    let inv = 1.0 / (uniforms.luma_weight + 2.0);
    return 6.0 * ((uniforms.luma_weight * inv) * d.x * d.x + inv * (d.y * d.y + d.z * d.z));
}

fn rgb2hsv(c: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    let p = mix(vec4<f32>(c.bg, K.wz), vec4<f32>(c.gb, K.xy), step(c.b, c.g));
    let q = mix(vec4<f32>(p.xyw, c.r), vec4<f32>(c.r, p.yzx), step(p.x, c.r));
    let d = q.x - min(q.w, q.y);
    let e = 1.0e-10;
    return vec3<f32>(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

fn hsv2rgb(c: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(vec3<f32>(c.x) + K.xyz) * 6.0 - vec3<f32>(K.w));
    return c.z * mix(vec3<f32>(K.x), clamp(p - vec3<f32>(K.x), vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

fn evolve_original_color(rgb: vec3<f32>, hue_shift: f32, saturation_scale: f32, brightness_scale: f32) -> vec3<f32> {
    if (hue_shift == 0.0 && saturation_scale == 1.0 && brightness_scale == 1.0) {
        return rgb;
    }
    var hsv = rgb2hsv(rgb);
    hsv.x = fract(hsv.x + hue_shift);
    hsv.y = clamp(hsv.y * saturation_scale, 0.0, 1.0);
    hsv.z = clamp(hsv.z * brightness_scale, 0.0, 1.0);
    return hsv2rgb(hsv);
}

fn resolve_shape_color(candidate: CandidateParams, shape_texel: vec4<f32>) -> vec3<f32> {
    if candidate.use_original_color > 1.5 {
        return shape_texel.r * vec3<f32>(candidate.r, candidate.g, candidate.b)
            + shape_texel.g * unpack4x8unorm(candidate.pattern_color).zyx;
    } else if candidate.use_original_color > 0.5 {
        return evolve_original_color(
            shape_texel.rgb,
            candidate.hue_shift,
            candidate.saturation_scale,
            candidate.brightness_scale,
        );
    } else {
        return vec3<f32>(candidate.r, candidate.g, candidate.b) * shape_texel.r;
    }
}

fn importance_weight(flat_idx: u32) -> f32 {
    if uniforms.importance_enabled == 0u {
        return 1.0;
    }
    return importance[flat_idx];
}

// (A, B) of one pixel when the shape moves it from `base` (alpha 0) to `base + d` (alpha 1).
fn ab_terms(base: vec3<f32>, d: vec3<f32>, target_rgb: vec3<f32>, w: f32) -> vec2<f32> {
    if uniforms.oklab != 0u {
        let t_lab = oklab(target_rgb);
        let base_err = lab_error(oklab(base) - t_lab);
        let d1 = w * (lab_error(oklab(base + d) - t_lab) - base_err);
        if uniforms.solve_alpha != 0u {
            let dh = w * (lab_error(oklab(base + 0.5 * d) - t_lab) - base_err);
            return vec2<f32>(2.0 * d1 - 4.0 * dh, 0.5 * d1 - 2.0 * dh);
        }
        return vec2<f32>(0.0, -0.5 * d1);
    }
    return w * vec2<f32>(color_dot(d, d), color_dot(target_rgb - base, d));
}

// Frames one eval_ab workgroup scores: the brush lookup of a pixel is shared by all of them.
const FRAME_TILE: u32 = 8u;
const EVAL_THREADS: u32 = 64u;

var<workgroup> shared_a: array<f32, 128>;
var<workgroup> shared_ab: array<vec2<f32>, 512>;

@compute @workgroup_size(64)
fn eval_ab(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let candidate_idx = wg_id.x;
    let frame0 = wg_id.y * FRAME_TILE;
    let thread_idx = local_id.x;
    let stride = max(uniforms.frame_stride, 1u);
    let scored_frames = (uniforms.num_frames + stride - 1u) / stride;

    if candidate_idx >= uniforms.num_candidates || frame0 >= scored_frames {
        return;
    }
    let tile = min(FRAME_TILE, scored_frames - frame0);

    let candidate = candidates[candidate_idx];
    let shape_res = f32(uniforms.shape_resolution);
    let shape_size_x = candidate.scale * shape_res;
    let shape_size_y = candidate.scale_y * shape_res;
    let half_size_x = shape_size_x * 0.5;
    let half_size_y = shape_size_y * 0.5;
    let center = vec2<f32>(candidate.x, candidate.y);

    let cos_r = cos(candidate.rotation);
    let sin_r = sin(candidate.rotation);
    let extent_x = half_size_x * abs(cos_r) + half_size_y * abs(sin_r);
    let extent_y = half_size_x * abs(sin_r) + half_size_y * abs(cos_r);

    let bb_min_x = max(0, i32(floor(center.x - extent_x)));
    let bb_min_y = max(0, i32(floor(center.y - extent_y)));
    let bb_max_x = min(i32(uniforms.canvas_width), i32(ceil(center.x + extent_x)));
    let bb_max_y = min(i32(uniforms.canvas_height), i32(ceil(center.y + extent_y)));

    let bb_width = bb_max_x - bb_min_x;
    let bb_height = bb_max_y - bb_min_y;
    let total_pixels = bb_width * bb_height;

    var acc: array<vec2<f32>, 8>;
    for (var k = 0u; k < FRAME_TILE; k++) {
        acc[k] = vec2<f32>(0.0);
    }

    if total_pixels > 0 {
        let inv_cos = cos(-candidate.rotation);
        let inv_sin = sin(-candidate.rotation);
        let frame_pixels = uniforms.canvas_width * uniforms.canvas_height;
        // A sampled search visits every s-th pixel of a large box on both axes, so each
        // candidate costs about sample_target pixels; the sums are scaled back by s^2.
        var s = 1;
        if uniforms.sample_target > 0u {
            s = max(1, i32(sqrt(f32(total_pixels) / f32(uniforms.sample_target))));
        }
        let off_x = min(s / 2, bb_width - 1);
        let off_y = min(s / 2, bb_height - 1);
        let grid_w = (bb_width - off_x + s - 1) / s;
        let grid_h = (bb_height - off_y + s - 1) / s;
        // Walk the grid in row-major steps of EVAL_THREADS without a division per pixel.
        let step_y = i32(EVAL_THREADS) / grid_w;
        let step_x = i32(EVAL_THREADS) % grid_w;
        var local_x = i32(thread_idx) % grid_w;
        var local_y = i32(thread_idx) / grid_w;

        while local_y < grid_h {
            let px = bb_min_x + off_x + local_x * s;
            let py = bb_min_y + off_y + local_y * s;

            let dx = f32(px) + 0.5 - center.x;
            let dy = f32(py) + 0.5 - center.y;
            let slx = dx * inv_cos - dy * inv_sin;
            let sly = dx * inv_sin + dy * inv_cos;

            let u = (slx / shape_size_x) + 0.5;
            let v = (sly / shape_size_y) + 0.5;

            if u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0 {
                let tx = clamp(i32(u * shape_res), 0, i32(uniforms.shape_resolution) - 1);
                let ty = clamp(i32(v * shape_res), 0, i32(uniforms.shape_resolution) - 1);
                let shape_texel = textureLoad(shapes, vec2<i32>(tx, ty), i32(candidate.shape_index), 0);
                let m = shape_texel.a;

                if m > 0.0 {
                    let shape_color = resolve_shape_color(candidate, shape_texel);
                    let pixel = u32(py) * uniforms.canvas_width + u32(px);
                    for (var k = 0u; k < tile; k++) {
                        let flat = (frame0 + k) * stride * frame_pixels + pixel;
                        let canvas_rgb = unpack4x8unorm(canvases[flat]).rgb;
                        let target_rgb = unpack4x8unorm(targets[flat]).rgb;
                        let w = importance_weight(flat);
                        acc[k] += ab_terms(canvas_rgb, m * (shape_color - canvas_rgb), target_rgb, w);
                    }
                }
            }

            local_x += step_x;
            local_y += step_y;
            if local_x >= grid_w {
                local_x -= grid_w;
                local_y += 1;
            }
        }
        let area = f32(s * s);
        for (var k = 0u; k < FRAME_TILE; k++) {
            acc[k] *= area;
        }
    }

    for (var k = 0u; k < FRAME_TILE; k++) {
        shared_ab[k * EVAL_THREADS + thread_idx] = acc[k];
    }
    workgroupBarrier();

    var half: u32 = EVAL_THREADS / 2u;
    while half > 0u {
        if thread_idx < half {
            for (var k = 0u; k < FRAME_TILE; k++) {
                shared_ab[k * EVAL_THREADS + thread_idx] += shared_ab[k * EVAL_THREADS + thread_idx + half];
            }
        }
        workgroupBarrier();
        half = half >> 1u;
    }

    if thread_idx < tile {
        ab_out[candidate_idx * scored_frames + frame0 + thread_idx] = shared_ab[thread_idx * EVAL_THREADS];
    }
}

var<workgroup> shared_tint: array<vec4<f32>, 128>;

@compute @workgroup_size(128)
fn solve_tint(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let frame_idx = wg_id.y;
    let thread_idx = local_id.x;
    if frame_idx >= uniforms.num_frames {
        return;
    }

    let frame_alpha = frame_alphas[frame_idx];
    if frame_alpha <= 0.0 {
        if thread_idx == 0u {
            tint_out[frame_idx] = vec4<f32>(0.0);
        }
        return;
    }

    let candidate = candidates[0];
    let shape_res = f32(uniforms.shape_resolution);
    let shape_size_x = candidate.scale * shape_res;
    let shape_size_y = candidate.scale_y * shape_res;
    let half_size_x = shape_size_x * 0.5;
    let half_size_y = shape_size_y * 0.5;
    let center = vec2<f32>(candidate.x, candidate.y);

    let cos_r = cos(candidate.rotation);
    let sin_r = sin(candidate.rotation);
    let extent_x = half_size_x * abs(cos_r) + half_size_y * abs(sin_r);
    let extent_y = half_size_x * abs(sin_r) + half_size_y * abs(cos_r);

    let bb_min_x = max(0, i32(floor(center.x - extent_x)));
    let bb_min_y = max(0, i32(floor(center.y - extent_y)));
    let bb_max_x = min(i32(uniforms.canvas_width), i32(ceil(center.x + extent_x)));
    let bb_max_y = min(i32(uniforms.canvas_height), i32(ceil(center.y + extent_y)));

    let bb_width = bb_max_x - bb_min_x;
    let bb_height = bb_max_y - bb_min_y;
    let total_pixels = bb_width * bb_height;

    if total_pixels <= 0 {
        if thread_idx == 0u {
            tint_out[frame_idx] = vec4<f32>(0.0);
        }
        return;
    }

    let inv_cos = cos(-candidate.rotation);
    let inv_sin = sin(-candidate.rotation);
    let frame_pixels = uniforms.canvas_width * uniforms.canvas_height;
    let frame_base = frame_idx * frame_pixels;

    var acc_num = vec3<f32>(0.0);
    var acc_den: f32 = 0.0;
    var pixel_idx = i32(thread_idx);

    while pixel_idx < total_pixels {
        let local_x = pixel_idx % bb_width;
        let local_y = pixel_idx / bb_width;
        let px = bb_min_x + local_x;
        let py = bb_min_y + local_y;

        let dx = f32(px) + 0.5 - center.x;
        let dy = f32(py) + 0.5 - center.y;
        let slx = dx * inv_cos - dy * inv_sin;
        let sly = dx * inv_sin + dy * inv_cos;

        let u = (slx / shape_size_x) + 0.5;
        let v = (sly / shape_size_y) + 0.5;

        if u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0 {
            let tx = clamp(i32(u * shape_res), 0, i32(uniforms.shape_resolution) - 1);
            let ty = clamp(i32(v * shape_res), 0, i32(uniforms.shape_resolution) - 1);
            let shape_texel = textureLoad(shapes, vec2<i32>(tx, ty), i32(candidate.shape_index), 0);
            let k = shape_texel.a * frame_alpha;
            let s = k * shape_texel.r;

            if s > 0.0 {
                let flat = frame_base + u32(py) * uniforms.canvas_width + u32(px);
                let canvas_rgb = unpack4x8unorm(canvases[flat]).rgb;
                let target_rgb = unpack4x8unorm(targets[flat]).rgb;
                let w = importance_weight(flat);
                acc_num += w * s * (target_rgb - (1.0 - k) * canvas_rgb);
                acc_den += w * s * s;
            }
        }

        pixel_idx += 128;
    }

    shared_tint[thread_idx] = vec4<f32>(acc_num, acc_den);
    workgroupBarrier();

    var stride: u32 = 64u;
    while stride > 0u {
        if thread_idx < stride {
            shared_tint[thread_idx] += shared_tint[thread_idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if thread_idx == 0u {
        tint_out[frame_idx] = shared_tint[0];
    }
}

@compute @workgroup_size(128)
fn frame_errors(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let frame_idx = wg_id.y;
    let thread_idx = local_id.x;
    if frame_idx >= uniforms.num_frames {
        return;
    }

    let frame_pixels = uniforms.canvas_width * uniforms.canvas_height;
    let frame_base = frame_idx * frame_pixels;

    var acc: f32 = 0.0;
    var p = thread_idx;
    while p < frame_pixels {
        let flat = frame_base + p;
        let canvas_rgb = unpack4x8unorm(canvases[flat]).rgb;
        let target_rgb = unpack4x8unorm(targets[flat]).rgb;
        let w = importance_weight(flat);
        if uniforms.oklab != 0u {
            acc += w * lab_error(oklab(canvas_rgb) - oklab(target_rgb));
        } else {
            let diff = canvas_rgb - target_rgb;
            acc += w * color_dot(diff, diff);
        }
        p += 128u;
    }

    shared_a[thread_idx] = acc;
    workgroupBarrier();

    var stride: u32 = 64u;
    while stride > 0u {
        if thread_idx < stride {
            shared_a[thread_idx] += shared_a[thread_idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if thread_idx == 0u {
        ab_out[frame_idx] = vec2<f32>(shared_a[0], 0.0);
    }
}

// Mirrors score_timeline_viterbi in static_screen.rs; settings cap the level count at 101.
@compute @workgroup_size(64)
fn score_viterbi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if c >= uniforms.num_candidates {
        return;
    }
    let scored_frames = (uniforms.num_frames + uniforms.frame_stride - 1u) / uniforms.frame_stride;
    let n = uniforms.num_levels;
    let last = f32(n - 1u);
    let base = c * scored_frames;

    var dp: array<f32, 101>;
    let ab0 = ab_out[base];
    var best = 0.0;
    for (var l = 0u; l < n; l++) {
        let alpha = f32(l) / last;
        dp[l] = alpha * alpha * ab0.x - 2.0 * alpha * ab0.y;
        best = min(best, dp[l]);
    }
    for (var t = 1u; t < scored_frames; t++) {
        let ab = ab_out[base + t];
        let switched = best + uniforms.switch_cost;
        dp[0] = min(dp[0], switched);
        best = dp[0];
        for (var l = 1u; l < n; l++) {
            let alpha = f32(l) / last;
            dp[l] = min(dp[l], switched) + alpha * alpha * ab.x - 2.0 * alpha * ab.y;
            best = min(best, dp[l]);
        }
    }
    scores_out[c] = best;
}

// Brush texel of placed shape `c` at pixel (px, py), or zero outside its box.
fn shape_texel_at(c: CandidateParams, px: i32, py: i32) -> vec4<f32> {
    let shape_res = f32(uniforms.shape_resolution);
    let dx = f32(px) + 0.5 - c.x;
    let dy = f32(py) + 0.5 - c.y;
    let inv_cos = cos(-c.rotation);
    let inv_sin = sin(-c.rotation);
    let u = (dx * inv_cos - dy * inv_sin) / (c.scale * shape_res) + 0.5;
    let v = (dx * inv_sin + dy * inv_cos) / (c.scale_y * shape_res) + 0.5;
    if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
        return vec4<f32>(0.0);
    }
    let tx = clamp(i32(u * shape_res), 0, i32(uniforms.shape_resolution) - 1);
    let ty = clamp(i32(v * shape_res), 0, i32(uniforms.shape_resolution) - 1);
    return textureLoad(shapes, vec2<i32>(tx, ty), i32(c.shape_index), 0);
}

// With every other placed shape fixed, a pixel is affine in the opacity of shape k:
// final = above + through * (below + alpha * m * (color - below)), where `below` is the
// composite under k (8-bit like the canvases) and `above`/`through` fold the shapes over it.
@compute @workgroup_size(64)
fn backfit_ab(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let thread_idx = local_id.x;
    let frame0 = (uniforms.backfit_tile_offset + wg_id.y) * FRAME_TILE;
    let nf = uniforms.num_frames;
    let tile = min(FRAME_TILE, nf - min(frame0, nf));
    let k_idx = uniforms.backfit_index;
    let shape = candidates[k_idx];

    let shape_res = f32(uniforms.shape_resolution);
    let half_x = shape.scale * shape_res * 0.5;
    let half_y = shape.scale_y * shape_res * 0.5;
    let cos_r = cos(shape.rotation);
    let sin_r = sin(shape.rotation);
    let extent_x = half_x * abs(cos_r) + half_y * abs(sin_r);
    let extent_y = half_x * abs(sin_r) + half_y * abs(cos_r);
    let bb_min_x = max(0, i32(floor(shape.x - extent_x)));
    let bb_min_y = max(0, i32(floor(shape.y - extent_y)));
    let bb_w = min(i32(uniforms.canvas_width), i32(ceil(shape.x + extent_x))) - bb_min_x;
    let bb_h = min(i32(uniforms.canvas_height), i32(ceil(shape.y + extent_y))) - bb_min_y;
    let total = u32(max(bb_w, 0) * max(bb_h, 0));
    let frame_pixels = uniforms.canvas_width * uniforms.canvas_height;

    var acc: array<vec2<f32>, 8>;
    for (var t = 0u; t < FRAME_TILE; t++) {
        acc[t] = vec2<f32>(0.0);
    }

    var idx = wg_id.x * EVAL_THREADS + thread_idx;
    while tile > 0u && idx < total {
        let px = bb_min_x + i32(idx % u32(bb_w));
        let py = bb_min_y + i32(idx / u32(bb_w));
        idx += num_wg.x * EVAL_THREADS;

        let texel_k = shape_texel_at(shape, px, py);
        let m_k = texel_k.a;
        if m_k <= 0.0 {
            continue;
        }
        let color_k = resolve_shape_color(shape, texel_k);

        var below: array<vec3<f32>, 8>;
        var above: array<vec3<f32>, 8>;
        var through: array<f32, 8>;
        for (var t = 0u; t < FRAME_TILE; t++) {
            below[t] = vec3<f32>(0.0);
            above[t] = vec3<f32>(0.0);
            through[t] = 1.0;
        }
        for (var j = 0u; j < uniforms.num_candidates; j++) {
            if j == k_idx {
                continue;
            }
            let c = candidates[j];
            let texel = shape_texel_at(c, px, py);
            if texel.a <= 0.0 {
                continue;
            }
            let color = resolve_shape_color(c, texel);
            for (var t = 0u; t < tile; t++) {
                let a = texel.a * placed_alphas[j * nf + frame0 + t];
                if a <= 0.0 {
                    continue;
                }
                if j < k_idx {
                    let mixed = clamp(color * a + below[t] * (1.0 - a), vec3<f32>(0.0), vec3<f32>(1.0));
                    below[t] = floor(mixed * 255.0 + 0.5) / 255.0;
                } else {
                    above[t] = color * a + above[t] * (1.0 - a);
                    through[t] *= 1.0 - a;
                }
            }
        }

        let pixel = u32(py) * uniforms.canvas_width + u32(px);
        for (var t = 0u; t < tile; t++) {
            let flat = (frame0 + t) * frame_pixels + pixel;
            let target_rgb = unpack4x8unorm(targets[flat]).rgb;
            let base = above[t] + through[t] * below[t];
            let d = through[t] * m_k * (color_k - below[t]);
            acc[t] += ab_terms(base, d, target_rgb, importance_weight(flat));
        }
    }

    for (var t = 0u; t < FRAME_TILE; t++) {
        shared_ab[t * EVAL_THREADS + thread_idx] = acc[t];
    }
    workgroupBarrier();
    var half: u32 = EVAL_THREADS / 2u;
    while half > 0u {
        if thread_idx < half {
            for (var t = 0u; t < FRAME_TILE; t++) {
                shared_ab[t * EVAL_THREADS + thread_idx] += shared_ab[t * EVAL_THREADS + thread_idx + half];
            }
        }
        workgroupBarrier();
        half = half >> 1u;
    }
    if thread_idx < tile {
        ab_out[(frame0 + thread_idx) * num_wg.x + wg_id.x] = shared_ab[thread_idx * EVAL_THREADS];
    }
}
