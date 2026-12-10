// Fullscreen preview blit from static-screen canvases storage buffer to GpuContext::canvas.

struct PreviewUniforms {
    canvas_width: u32,
    canvas_height: u32,
    preview_frame: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> preview_canvases: array<u32>;
@group(0) @binding(1) var<uniform> preview_uniforms: PreviewUniforms;

@vertex
fn vs_preview(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[vi], 0.0, 1.0);
}

@fragment
fn fs_preview(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = clamp(u32(frag_pos.x), 0u, preview_uniforms.canvas_width - 1u);
    let py = clamp(u32(frag_pos.y), 0u, preview_uniforms.canvas_height - 1u);
    let frame_pixels = preview_uniforms.canvas_width * preview_uniforms.canvas_height;
    let flat = preview_uniforms.preview_frame * frame_pixels + py * preview_uniforms.canvas_width + px;
    let rgba = unpack4x8unorm(preview_canvases[flat]);
    return vec4<f32>(rgba.rgb, 1.0);
}
