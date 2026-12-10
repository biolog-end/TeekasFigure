// Multi-frame static-screen compositing & live preview shaders.
//
// Entrypoints:
//   - composite_frames: compute shader blending one shape onto every frame where frame_alphas[t] > 0.
//   - vs_preview / fs_preview: fullscreen blit from canvases[preview_frame] to GpuContext::canvas.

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

struct CompositeUniforms {
    canvas_width: u32,
    canvas_height: u32,
    num_frames: u32,
    shape_resolution: u32,
    bb_min_x: i32,
    bb_min_y: i32,
    bb_width: u32,
    bb_height: u32,
    preview_frame: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read_write> canvases: array<u32>;
@group(0) @binding(1) var shapes: texture_2d_array<f32>;
@group(0) @binding(2) var<uniform> candidate: CandidateParams;
@group(0) @binding(3) var<uniform> uniforms: CompositeUniforms;
@group(0) @binding(4) var<storage, read> frame_alphas: array<f32>;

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

fn resolve_shape_color(shape_texel: vec4<f32>) -> vec3<f32> {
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

@compute @workgroup_size(16, 16, 1)
fn composite_frames(@builtin(global_invocation_id) gid: vec3<u32>) {
    let frame_idx = gid.z;
    if gid.x >= uniforms.bb_width || gid.y >= uniforms.bb_height || frame_idx >= uniforms.num_frames {
        return;
    }

    let frame_alpha = frame_alphas[frame_idx];
    if frame_alpha <= 0.0 {
        return;
    }

    let px = uniforms.bb_min_x + i32(gid.x);
    let py = uniforms.bb_min_y + i32(gid.y);
    if px < 0 || py < 0 || px >= i32(uniforms.canvas_width) || py >= i32(uniforms.canvas_height) {
        return;
    }

    let shape_res = f32(uniforms.shape_resolution);
    let shape_size_x = candidate.scale * shape_res;
    let shape_size_y = candidate.scale_y * shape_res;
    let center = vec2<f32>(candidate.x, candidate.y);
    let inv_cos = cos(-candidate.rotation);
    let inv_sin = sin(-candidate.rotation);

    let dx = f32(px) + 0.5 - center.x;
    let dy = f32(py) + 0.5 - center.y;
    let slx = dx * inv_cos - dy * inv_sin;
    let sly = dx * inv_sin + dy * inv_cos;

    let u = (slx / shape_size_x) + 0.5;
    let v = (sly / shape_size_y) + 0.5;
    if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
        return;
    }

    let tx = clamp(i32(u * shape_res), 0, i32(uniforms.shape_resolution) - 1);
    let ty = clamp(i32(v * shape_res), 0, i32(uniforms.shape_resolution) - 1);
    let shape_texel = textureLoad(shapes, vec2<i32>(tx, ty), i32(candidate.shape_index), 0);
    let eff_alpha = shape_texel.a * frame_alpha;
    if eff_alpha <= 0.0 {
        return;
    }

    let shape_color = resolve_shape_color(shape_texel);
    let flat = frame_idx * (uniforms.canvas_width * uniforms.canvas_height)
        + u32(py) * uniforms.canvas_width
        + u32(px);
    let canvas_rgb = unpack4x8unorm(canvases[flat]).rgb;
    let composited = clamp(shape_color * eff_alpha + canvas_rgb * (1.0 - eff_alpha), vec3<f32>(0.0), vec3<f32>(1.0));
    canvases[flat] = pack4x8unorm(vec4<f32>(composited, 1.0));
}
