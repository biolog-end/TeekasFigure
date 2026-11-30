// MSE evaluation compute shader
// One workgroup per candidate, workgroup_size(256) threads per workgroup.
// Each workgroup computes the MSE for a single candidate shape placement.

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
    // 1-based layer of the shape being scored; pixels covered by a higher
    // layer then count as zero. 0 scores every pixel.
    cover_layer: f32,
    // Two-tone brushes: pattern layer color, 0xRRGGBB.
    pattern_color: u32,
}

struct EvalUniforms {
    canvas_width: u32,
    canvas_height: u32,
    num_candidates: u32,
    shape_resolution: u32,
    displacement_weight: f32,
    luma_weight: f32,
    solve_alpha: u32,
    oklab: u32,
}

// Textures are Rgba8Unorm: these are encoded R'G'B', so this computes
// BT.709 luma Y', not physical linear-light luminance. All image/video
// fitness comparisons use this function unless `oklab` is set.
fn color_error(diff: vec3<f32>) -> f32 {
    if uniforms.luma_weight <= 0.0 {
        return dot(diff, diff);
    }
    let y = dot(diff, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cb = (diff.b - y) / 1.8556;
    let cr = (diff.r - y) / 1.5748;
    // Keep nominal error range comparable to RGB (three channels). Divide
    // the weight first to stay finite even with very large manual weights.
    let inverse_weight = 1.0 / (uniforms.luma_weight + 2.0);
    return 3.0 * ((uniforms.luma_weight * inverse_weight) * y * y
        + inverse_weight * (cb * cb + cr * cr));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let e = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(e / 12.92, pow((e + 0.055) / 1.055, vec3<f32>(2.4)), e > vec3<f32>(0.04045));
}

// OKLab (Björn Ottosson, 2020) of an encoded sRGB color.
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

// The Y'CbCr branch of color_error with L as luma, doubled: OKLab distances
// run about half as large for the same colors, and the tolerances on scores
// keep their meaning.
fn lab_error(d: vec3<f32>) -> f32 {
    let inverse_weight = 1.0 / (uniforms.luma_weight + 2.0);
    return 6.0 * ((uniforms.luma_weight * inverse_weight) * d.x * d.x
        + inverse_weight * (d.y * d.y + d.z * d.z));
}

@group(0) @binding(0) var canvas: texture_2d<f32>;
@group(0) @binding(1) var target_tex: texture_2d<f32>;
@group(0) @binding(2) var shapes: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read> candidates: array<CandidateParams>;
@group(0) @binding(4) var<storage, read_write> fitness: array<f32>;
@group(0) @binding(5) var<uniform> uniforms: EvalUniforms;
// Per pixel: 1-based layer of the topmost shape covering it, 0 = none.
@group(0) @binding(6) var<storage, read> cover: array<u32>;
// eval_solve output: the color and opacity each candidate was scored with.
@group(0) @binding(7) var<storage, read_write> solved: array<vec4<f32>>;
// Per pixel: how much its error counts (1 = plain error).
@group(0) @binding(8) var<storage, read> importance: array<f32>;
// OKLab mode, per pixel: OKLab of the target and lab_error of the canvas
// against it. Written by prepare_lab before each evaluation.
@group(0) @binding(9) var<storage, read_write> lab_cache: array<vec4<f32>>;

fn lab_cache_at(px: i32, py: i32) -> vec4<f32> {
    return lab_cache[u32(py) * uniforms.canvas_width + u32(px)];
}

@compute @workgroup_size(16, 16)
fn prepare_lab(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= uniforms.canvas_width || id.y >= uniforms.canvas_height {
        return;
    }
    let p = vec2<i32>(id.xy);
    let target_lab = oklab(textureLoad(target_tex, p, 0).rgb);
    let canvas_lab = oklab(textureLoad(canvas, p, 0).rgb);
    lab_cache[id.y * uniforms.canvas_width + id.x] = vec4<f32>(target_lab, lab_error(canvas_lab - target_lab));
}

fn importance_at(px: i32, py: i32) -> f32 {
    return importance[u32(py) * uniforms.canvas_width + u32(px)];
}

fn hidden_above(layer: f32, px: i32, py: i32) -> bool {
    return layer > 0.0
        && f32(cover[u32(py) * uniforms.canvas_width + u32(px)]) > layer;
}

var<workgroup> partial_sums: array<f32, 256>;

// Convert RGB (0..1) to HSV (h,s,v in 0..1). Branchless (IQ-style).
fn rgb2hsv(c: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    let p = mix(vec4<f32>(c.bg, K.wz), vec4<f32>(c.gb, K.xy), step(c.b, c.g));
    let q = mix(vec4<f32>(p.xyw, c.r), vec4<f32>(c.r, p.yzx), step(p.x, c.r));
    let d = q.x - min(q.w, q.y);
    let e = 1.0e-10;
    return vec3<f32>(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

// Convert HSV (0..1) back to RGB (0..1).
fn hsv2rgb(c: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(vec3<f32>(c.x) + K.xyz) * 6.0 - vec3<f32>(K.w));
    return c.z * mix(vec3<f32>(K.x), clamp(p - vec3<f32>(K.x), vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

// Apply hue rotation + saturation scaling to an original shape color. Skips the
// HSV round-trip entirely when both are neutral (the common case).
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

@compute @workgroup_size(256)
fn eval_mse(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let candidate_idx = wg_id.x;
    let thread_idx = local_id.x;

    // Load candidate parameters
    let candidate = candidates[candidate_idx];

    // Compute bounding box from candidate position and scale (per axis)
    let shape_res = f32(uniforms.shape_resolution);
    let shape_size_x = candidate.scale * shape_res;
    let shape_size_y = candidate.scale_y * shape_res;
    let half_size_x = shape_size_x * 0.5;
    let half_size_y = shape_size_y * 0.5;

    let center = vec2<f32>(candidate.x, candidate.y);

    // Axis-aligned bounding box for a (possibly non-square) rectangle of half
    // extents (half_size_x, half_size_y) rotated by `rotation`:
    //   extent_x = hx*|cos| + hy*|sin|
    //   extent_y = hx*|sin| + hy*|cos|
    let cos_r = cos(candidate.rotation);
    let sin_r = sin(candidate.rotation);
    let abs_cos = abs(cos_r);
    let abs_sin = abs(sin_r);
    let extent_x = half_size_x * abs_cos + half_size_y * abs_sin;
    let extent_y = half_size_x * abs_sin + half_size_y * abs_cos;

    let bb_min_x = max(0, i32(floor(center.x - extent_x)));
    let bb_min_y = max(0, i32(floor(center.y - extent_y)));
    let bb_max_x = min(i32(uniforms.canvas_width), i32(ceil(center.x + extent_x)));
    let bb_max_y = min(i32(uniforms.canvas_height), i32(ceil(center.y + extent_y)));

    let bb_width = bb_max_x - bb_min_x;
    let bb_height = bb_max_y - bb_min_y;
    let total_pixels = bb_width * bb_height;

    // Edge case: if bounding box has 0 pixels, write max fitness
    if total_pixels <= 0 {
        partial_sums[thread_idx] = 0.0;
        workgroupBarrier();
        if thread_idx == 0u {
            fitness[candidate_idx] = 3.40282347e+38; // f32 max approximation
        }
        return;
    }

    // Each thread accumulates squared error for its assigned pixels
    var thread_error: f32 = 0.0;

    // Distribute pixels across 256 threads: thread processes pixel indices
    // thread_idx, thread_idx + 256, thread_idx + 512, ...
    var pixel_idx = i32(thread_idx);
    let total_pixels_i = total_pixels;

    // Precompute inverse rotation for shape-local coordinate transform
    let inv_cos = cos(-candidate.rotation);
    let inv_sin = sin(-candidate.rotation);

    while pixel_idx < total_pixels_i {
        // Convert linear pixel index to 2D coordinates within bounding box
        let local_x = pixel_idx % bb_width;
        let local_y = pixel_idx / bb_width;

        let px = bb_min_x + local_x;
        let py = bb_min_y + local_y;

        // Vector from candidate center to this pixel
        let delta_x = f32(px) + 0.5 - center.x;
        let delta_y = f32(py) + 0.5 - center.y;

        // Apply inverse rotation to get shape-local coordinates
        let shape_local_x = delta_x * inv_cos - delta_y * inv_sin;
        let shape_local_y = delta_x * inv_sin + delta_y * inv_cos;

        // Convert to UV in shape texture space [0, 1] using per-axis sizes
        let u = (shape_local_x / shape_size_x) + 0.5;
        let v = (shape_local_y / shape_size_y) + 0.5;

        // A pixel the sprite does not touch keeps its canvas colour, so its
        // error delta is exactly zero: skip it before any canvas/target load.
        if u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0 {
            // Sample shape texture at integer coordinates
            let tex_x = i32(u * shape_res);
            let tex_y = i32(v * shape_res);
            // Clamp to valid texture coordinates
            let clamped_x = clamp(tex_x, 0, i32(uniforms.shape_resolution) - 1);
            let clamped_y = clamp(tex_y, 0, i32(uniforms.shape_resolution) - 1);

            let shape_texel = textureLoad(shapes, vec2<i32>(clamped_x, clamped_y), i32(candidate.shape_index), 0);

            // Shape is grayscale+alpha (classic) or full color (original mode).
            let shape_alpha = shape_texel.a * candidate.alpha;

            if shape_alpha > 0.0 && !hidden_above(candidate.cover_layer, px, py) {
                let canvas_pixel = textureLoad(canvas, vec2<i32>(px, py), 0);


                // Color: keep the shape's ORIGINAL texture color, or tint the
                // candidate color by the grayscale luminance (classic mode).
                var shape_color: vec3<f32>;
                if candidate.use_original_color > 1.5 {
                    // Two-tone: red = body shade, green = pattern shade.
                    shape_color = shape_texel.r * vec3<f32>(candidate.r, candidate.g, candidate.b)
                        + shape_texel.g * unpack4x8unorm(candidate.pattern_color).zyx;
                } else if candidate.use_original_color > 0.5 {
                    shape_color = evolve_original_color(shape_texel.rgb, candidate.hue_shift, candidate.saturation_scale, candidate.brightness_scale);
                } else {
                    let luminance = shape_texel.r;
                    shape_color = vec3<f32>(candidate.r, candidate.g, candidate.b) * luminance;
                }

                // Alpha-blend shape over canvas, then the error against the target.
                let composited = shape_color * shape_alpha + canvas_pixel.rgb * (1.0 - shape_alpha);
                var current_error: f32;
                var new_error: f32;
                if uniforms.oklab != 0u {
                    let cached = lab_cache_at(px, py);
                    current_error = cached.w;
                    new_error = lab_error(oklab(composited) - cached.xyz);
                } else {
                    let target_pixel = textureLoad(target_tex, vec2<i32>(px, py), 0);
                    current_error = color_error(canvas_pixel.rgb - target_pixel.rgb);
                    new_error = color_error(composited - target_pixel.rgb);
                }

                // Accumulate the IMPROVEMENT (negative = better)
                thread_error += importance_at(px, py) * (new_error - current_error);
            }
        }

        pixel_idx += 256;
    }

    // Store this thread's accumulated error
    partial_sums[thread_idx] = thread_error;
    workgroupBarrier();

    // Parallel reduction: sum all partial_sums into partial_sums[0]
    var stride: u32 = 128u;
    while stride > 0u {
        if thread_idx < stride {
            partial_sums[thread_idx] += partial_sums[thread_idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    // Thread 0 writes final fitness = total delta error (negative = improvement)
    if thread_idx == 0u {
        fitness[candidate_idx] = partial_sums[0];
    }
}

// color_error(d) == dot(d, weighted(d)): the error is a quadratic form, which
// is what lets eval_solve pick the best color in closed form.
fn weighted(d: vec3<f32>) -> vec3<f32> {
    if uniforms.luma_weight <= 0.0 {
        return d;
    }
    let l = vec3<f32>(0.2126, 0.7152, 0.0722);
    let cb = (vec3<f32>(0.0, 0.0, 1.0) - l) / 1.8556;
    let cr = (vec3<f32>(1.0, 0.0, 0.0) - l) / 1.5748;
    let inverse_weight = 1.0 / (uniforms.luma_weight + 2.0);
    return 3.0 * inverse_weight
        * (uniforms.luma_weight * l * dot(l, d) + cb * dot(cb, d) + cr * dot(cr, d));
}

// Per thread: (Σ m²·CᵀWC, Σ m·CᵀW(C−T), Σ m²L², -), Σ m²L·C, Σ mL·(C−T).
var<workgroup> solve_sums: array<vec4<f32>, 256>;
var<workgroup> solve_canvas: array<vec4<f32>, 256>;
var<workgroup> solve_residual: array<vec4<f32>, 256>;
var<workgroup> solve_paint_shared: vec4<f32>;

// Tinted brushes only. Blending is linear in (alpha, alpha·color):
//   new − T = (C − T) − alpha·m·C + m·L·(alpha·color)
// so the error is quadratic in them and its minimum has a closed form. Scores
// each candidate with its best color (and opacity when solve_alpha is set)
// and writes them to `solved`. In OKLab the error is not quadratic: the color
// is solved under the Y'CbCr error and then scored exactly in OKLab.
@compute @workgroup_size(256)
fn eval_solve(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let candidate_idx = wg_id.x;
    let thread_idx = local_id.x;
    let candidate = candidates[candidate_idx];

    let shape_res = f32(uniforms.shape_resolution);
    let shape_size = vec2<f32>(candidate.scale, candidate.scale_y) * shape_res;
    let center = vec2<f32>(candidate.x, candidate.y);
    let cos_r = cos(candidate.rotation);
    let sin_r = sin(candidate.rotation);
    let half_size = shape_size * 0.5;
    let extent = vec2<f32>(
        half_size.x * abs(cos_r) + half_size.y * abs(sin_r),
        half_size.x * abs(sin_r) + half_size.y * abs(cos_r),
    );
    let bb_min_x = max(0, i32(floor(center.x - extent.x)));
    let bb_min_y = max(0, i32(floor(center.y - extent.y)));
    let bb_width = min(i32(uniforms.canvas_width), i32(ceil(center.x + extent.x))) - bb_min_x;
    let bb_height = min(i32(uniforms.canvas_height), i32(ceil(center.y + extent.y))) - bb_min_y;
    let total_pixels = bb_width * bb_height;
    if total_pixels <= 0 || bb_width <= 0 {
        if thread_idx == 0u {
            fitness[candidate_idx] = 3.40282347e+38;
            solved[candidate_idx] = vec4<f32>(candidate.r, candidate.g, candidate.b, candidate.alpha);
        }
        return;
    }

    let inv_cos = cos(-candidate.rotation);
    let inv_sin = sin(-candidate.rotation);
    var sums = vec4<f32>(0.0);
    var canvas_sum = vec3<f32>(0.0);
    var residual_sum = vec3<f32>(0.0);
    var pixel_idx = i32(thread_idx);
    while pixel_idx < total_pixels {
        let px = bb_min_x + pixel_idx % bb_width;
        let py = bb_min_y + pixel_idx / bb_width;
        let delta_x = f32(px) + 0.5 - center.x;
        let delta_y = f32(py) + 0.5 - center.y;
        let u = (delta_x * inv_cos - delta_y * inv_sin) / shape_size.x + 0.5;
        let v = (delta_x * inv_sin + delta_y * inv_cos) / shape_size.y + 0.5;
        if u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0 {
            let texel = textureLoad(
                shapes,
                vec2<i32>(
                    clamp(i32(u * shape_res), 0, i32(uniforms.shape_resolution) - 1),
                    clamp(i32(v * shape_res), 0, i32(uniforms.shape_resolution) - 1),
                ),
                i32(candidate.shape_index),
                0,
            );
            let m = texel.a;
            if m > 0.0 && !hidden_above(candidate.cover_layer, px, py) {
                let c = textureLoad(canvas, vec2<i32>(px, py), 0).rgb;
                let residual = c - textureLoad(target_tex, vec2<i32>(px, py), 0).rgb;
                let shade = texel.r;
                let weighted_canvas = weighted(c);
                // Every term of the error is scaled by the pixel's importance,
                // so the solve minimizes the importance-weighted error.
                let w = importance_at(px, py);
                sums += w * vec4<f32>(
                    m * m * dot(c, weighted_canvas),
                    m * dot(residual, weighted_canvas),
                    m * m * shade * shade,
                    0.0,
                );
                canvas_sum += w * m * m * shade * c;
                residual_sum += w * m * shade * residual;
            }
        }
        pixel_idx += 256;
    }

    solve_sums[thread_idx] = sums;
    solve_canvas[thread_idx] = vec4<f32>(canvas_sum, 0.0);
    solve_residual[thread_idx] = vec4<f32>(residual_sum, 0.0);
    workgroupBarrier();
    var stride: u32 = 128u;
    while stride > 0u {
        if thread_idx < stride {
            solve_sums[thread_idx] += solve_sums[thread_idx + stride];
            solve_canvas[thread_idx] += solve_canvas[thread_idx + stride];
            solve_residual[thread_idx] += solve_residual[thread_idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if thread_idx == 0u {
        let s_canvas = solve_sums[0].x;
        let cross = solve_sums[0].y;
        let s_shade = solve_sums[0].z;
        let p = solve_canvas[0].xyz;
        let r = solve_residual[0].xyz;
        var paint = vec4<f32>(candidate.r, candidate.g, candidate.b, candidate.alpha);
        var score = 0.0;
        if s_shade > 1.0e-6 {
            paint = solve_paint(candidate.alpha, s_canvas, cross, s_shade, p, r);
            score = solved_score(paint.rgb, paint.a, s_canvas, cross, s_shade, weighted(p), weighted(r));
        }
        fitness[candidate_idx] = score;
        solved[candidate_idx] = paint;
        solve_paint_shared = paint;
    }
    if uniforms.oklab == 0u {
        return;
    }

    workgroupBarrier();
    let paint = solve_paint_shared;
    var thread_error = 0.0;
    pixel_idx = i32(thread_idx);
    while pixel_idx < total_pixels {
        let px = bb_min_x + pixel_idx % bb_width;
        let py = bb_min_y + pixel_idx / bb_width;
        let delta_x = f32(px) + 0.5 - center.x;
        let delta_y = f32(py) + 0.5 - center.y;
        let u = (delta_x * inv_cos - delta_y * inv_sin) / shape_size.x + 0.5;
        let v = (delta_x * inv_sin + delta_y * inv_cos) / shape_size.y + 0.5;
        if u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0 {
            let texel = textureLoad(
                shapes,
                vec2<i32>(
                    clamp(i32(u * shape_res), 0, i32(uniforms.shape_resolution) - 1),
                    clamp(i32(v * shape_res), 0, i32(uniforms.shape_resolution) - 1),
                ),
                i32(candidate.shape_index),
                0,
            );
            let m = texel.a * paint.a;
            if m > 0.0 && !hidden_above(candidate.cover_layer, px, py) {
                let c = textureLoad(canvas, vec2<i32>(px, py), 0).rgb;
                let cached = lab_cache_at(px, py);
                let composited = paint.rgb * texel.r * m + c * (1.0 - m);
                thread_error += importance_at(px, py) * (lab_error(oklab(composited) - cached.xyz) - cached.w);
            }
        }
        pixel_idx += 256;
    }
    partial_sums[thread_idx] = thread_error;
    workgroupBarrier();
    stride = 128u;
    while stride > 0u {
        if thread_idx < stride {
            partial_sums[thread_idx] += partial_sums[thread_idx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if thread_idx == 0u {
        fitness[candidate_idx] = partial_sums[0];
    }
}

// Error change of painting `color` at `alpha`, from eval_solve's sums.
fn solved_score(
    color: vec3<f32>,
    alpha: f32,
    s_canvas: f32,
    cross: f32,
    s_shade: f32,
    wp: vec3<f32>,
    wr: vec3<f32>,
) -> f32 {
    let k = color * alpha;
    return 2.0 * (dot(k, wr) - alpha * cross)
        + alpha * alpha * s_canvas
        - 2.0 * alpha * dot(k, wp)
        + s_shade * dot(k, weighted(k));
}

fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
    let a = cross(m[1], m[2]);
    let b = cross(m[2], m[0]);
    let c = cross(m[0], m[1]);
    return transpose(mat3x3<f32>(a, b, c)) * (1.0 / dot(m[0], a));
}

// Best (color, alpha) from eval_solve's sums. The error is quadratic in alpha
// and k = alpha·color, under the linear box 0 <= k <= alpha. For a set of
// channels pinned to a bound, the free channels of k are affine in alpha
// (k = alpha·d + u) and alpha has a closed form; a channel that leaves [0, 1]
// gets pinned to the bound it crossed, one whose gradient points back inside
// is released, and the rest is solved again.
fn solve_paint(
    fixed_alpha: f32,
    s_canvas: f32,
    cross: f32,
    s_shade: f32,
    p: vec3<f32>,
    r: vec3<f32>,
) -> vec4<f32> {
    let wp = weighted(p);
    let wr = weighted(r);
    let ex = vec3<f32>(1.0, 0.0, 0.0);
    let ey = vec3<f32>(0.0, 1.0, 0.0);
    let ez = vec3<f32>(0.0, 0.0, 1.0);
    var pinned = vec3<bool>(false);
    var bound = vec3<f32>(0.0);
    var alpha = fixed_alpha;
    var color = vec3<f32>(0.0);
    for (var round = 0; round < 6; round++) {
        let free = select(vec3<f32>(1.0), vec3<f32>(0.0), pinned);
        // W on the free channels, identity on the pinned ones.
        let inverse = inverse3(mat3x3<f32>(
            select(free * weighted(ex), ex, pinned.x),
            select(free * weighted(ey), ey, pinned.y),
            select(free * weighted(ez), ez, pinned.z),
        ));
        let beta = select(vec3<f32>(0.0), bound, pinned);
        let d = beta + inverse * (free * (wp - s_shade * weighted(beta))) / s_shade;
        let u = -(inverse * (free * wr)) / s_shade;
        if uniforms.solve_alpha != 0u {
            // A flat canvas under a flat brush leaves opacity undetermined;
            // full opacity then leaves the color the most room.
            let curvature = s_canvas - 2.0 * dot(d, wp) + s_shade * dot(d, weighted(d));
            let slope = dot(d, wr) - cross - dot(u, wp) + s_shade * dot(d, weighted(u));
            alpha = 1.0;
            if curvature > 1.0e-6 * (s_canvas + s_shade) {
                alpha = -slope / curvature;
            }
            alpha = clamp(alpha, 0.1, 1.0);
        }
        color = (alpha * d + u) / alpha;
        let outside = (color < vec3<f32>(0.0) | color > vec3<f32>(1.0)) & !pinned;
        if any(outside) {
            bound = select(bound, select(vec3<f32>(0.0), vec3<f32>(1.0), color > vec3<f32>(1.0)), outside);
            pinned = pinned | outside;
            continue;
        }
        let gradient = wr - alpha * wp + s_shade * weighted(alpha * color);
        let release = pinned
            & select(gradient < vec3<f32>(0.0), gradient > vec3<f32>(0.0), bound > vec3<f32>(0.5));
        if !any(release) {
            break;
        }
        pinned = pinned & !release;
    }
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
