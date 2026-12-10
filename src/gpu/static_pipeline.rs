// Multi-frame GPU pipeline for Static Screen video mode.
//
// Holds a chunk of `num_frames` target frames and live canvases in packed RGBA8
// storage buffers (bypassing the 2048-layer texture_2d_array hardware limit),
// evaluates per-(candidate, frame) quadratic error coefficients (A, B) in parallel,
// solves exact optimal RGB tint across active frames, composites winning shapes,
// and blits any frame to `GpuContext::canvas` for live looping preview.

use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::error::AppError;
use crate::settings::Settings;
use crate::types::CandidateParams;

use super::context::GpuContext;

/// Maximum `(candidate, frame)` pairs evaluated in a single GPU dispatch (~8 MiB buffer).
const MAX_AB_ENTRIES: usize = 1_048_576;
/// Frames one `eval_ab` workgroup scores; matches `FRAME_TILE` in static_eval.wgsl.
const EVAL_FRAME_TILE: u32 = 8;
/// Pixel-evaluation cap per GPU submission to keep Windows TDR safe and pause responsive.
const MAX_PIXEL_OPS_PER_SUBMIT: u64 = 128_000_000;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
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
    sample_target: u32,
    frame_stride: u32,
    num_levels: u32,
    switch_cost: f32,
    backfit_index: u32,
    backfit_tile_offset: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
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

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PreviewUniforms {
    canvas_width: u32,
    canvas_height: u32,
    preview_frame: u32,
    _pad: u32,
}

/// GPU bytes needed per video frame in static-screen mode (targets + canvases + optional importance).
pub fn bytes_per_frame(canvas_size: (u32, u32), importance_enabled: bool) -> u64 {
    let pixels = u64::from(canvas_size.0) * u64::from(canvas_size.1);
    pixels.saturating_mul(if importance_enabled { 12 } else { 8 })
}

/// Maximum number of frames that fit safely in one GPU chunk given VRAM budget and device limits.
pub fn max_chunk_frames(
    canvas_size: (u32, u32),
    vram_budget_mb: u32,
    max_storage_binding: u32,
    max_workgroups_per_dim: u32,
    importance_enabled: bool,
) -> usize {
    let pixels = (u64::from(canvas_size.0) * u64::from(canvas_size.1)).max(1);
    let single_buf_frame = pixels * 4;
    let by_binding = u64::from(max_storage_binding) / single_buf_frame.max(1);
    // Reserve ~30% of VRAM budget for brushes, staging, and working buffers.
    let usable_vram = (u64::from(vram_budget_mb) * 1024 * 1024) * 7 / 10;
    let per_frame = bytes_per_frame(canvas_size, importance_enabled).max(1);
    let by_vram = usable_vram / per_frame;
    let by_dispatch = u64::from(max_workgroups_per_dim).min(65_535);
    by_binding.min(by_vram).min(by_dispatch).max(1) as usize
}

/// GPU resources for optimizing one chunk of `num_frames` video frames in static-screen mode.
pub struct StaticGpuContext {
    pub canvas_size: (u32, u32),
    pub num_frames: u32,
    pub shape_resolution: u32,
    importance_enabled: bool,
    solve_alpha: bool,
    oklab: bool,
    luma_weight: f32,
    max_candidates_per_dispatch: usize,

    _targets_buf: wgpu::Buffer,
    canvases_buf: wgpu::Buffer,
    _importance_buf: wgpu::Buffer,
    candidates_buf: wgpu::Buffer,
    ab_buf: wgpu::Buffer,
    ab_staging: wgpu::Buffer,
    scores_buf: wgpu::Buffer,
    scores_staging: wgpu::Buffer,
    placed_alphas_buf: wgpu::Buffer,
    /// Placed shapes `backfit_ab` can hold: 0 when backfitting is off.
    backfit_capacity: usize,
    frame_alphas_buf: wgpu::Buffer,
    tint_buf: wgpu::Buffer,
    tint_staging: wgpu::Buffer,
    eval_uniform_buf: wgpu::Buffer,

    composite_candidate_buf: wgpu::Buffer,
    composite_uniform_buf: wgpu::Buffer,
    preview_uniform_buf: wgpu::Buffer,
    frame_readback_staging: wgpu::Buffer,

    eval_ab_pipeline: wgpu::ComputePipeline,
    solve_tint_pipeline: wgpu::ComputePipeline,
    frame_errors_pipeline: wgpu::ComputePipeline,
    score_viterbi_pipeline: wgpu::ComputePipeline,
    backfit_pipeline: wgpu::ComputePipeline,
    backfit_bind_group: wgpu::BindGroup,
    eval_bind_group: wgpu::BindGroup,

    composite_pipeline: wgpu::ComputePipeline,
    composite_bind_group: wgpu::BindGroup,

    preview_pipeline: wgpu::RenderPipeline,
    preview_bind_group: wgpu::BindGroup,
}

impl StaticGpuContext {
    /// Allocate and upload a chunk of `targets` (each RGBA8 of `gpu.canvas_size`) onto GPU.
    pub fn new(
        gpu: &GpuContext,
        targets: &[Vec<u8>],
        importance: Option<&[Vec<f32>]>,
        settings: &Settings,
    ) -> Result<Self, AppError> {
        let num_frames = targets.len() as u32;
        if num_frames == 0 {
            return Err(AppError::GpuInit("Static screen chunk has 0 frames".into()));
        }
        let (width, height) = gpu.canvas_size;
        let frame_pixels = (width as usize) * (height as usize);
        let frame_bytes = frame_pixels * 4;
        let total_frame_bytes = (frame_bytes as u64) * u64::from(num_frames);

        let limits = gpu.device.limits();
        if total_frame_bytes > u64::from(limits.max_storage_buffer_binding_size) {
            return Err(AppError::GpuInit(format!(
                "Chunk buffer ({} MiB) exceeds GPU storage binding limit ({} MiB); reduce chunk size or resolution",
                total_frame_bytes / (1024 * 1024),
                limits.max_storage_buffer_binding_size / (1024 * 1024),
            )));
        }

        let device = &gpu.device;
        let queue = &gpu.queue;

        // Pack all target frames tightly into one RGBA8 storage buffer.
        let targets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Targets Buffer"),
            size: total_frame_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (i, frame) in targets.iter().enumerate() {
            debug_assert_eq!(frame.len(), frame_bytes);
            queue.write_buffer(&targets_buf, (i * frame_bytes) as u64, frame);
        }

        // Canvases start opaque black (0xFF000000 per pixel).
        let canvases_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Canvases Buffer"),
            size: total_frame_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let black_frame = vec![0xFF00_0000u32; frame_pixels];
        let black_bytes: &[u8] = bytemuck::cast_slice(&black_frame);
        for i in 0..targets.len() {
            queue.write_buffer(&canvases_buf, (i * frame_bytes) as u64, black_bytes);
        }

        // Importance buffer (dummy 4 bytes when disabled).
        let importance_enabled = importance.is_some();
        let importance_buf = if let Some(maps) = importance {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Static Importance Buffer"),
                size: total_frame_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            for (i, map) in maps.iter().enumerate() {
                debug_assert_eq!(map.len(), frame_pixels);
                queue.write_buffer(
                    &buf,
                    (i * frame_bytes) as u64,
                    bytemuck::cast_slice(map),
                );
            }
            buf
        } else {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Static Importance Placeholder"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytemuck::bytes_of(&1.0f32));
            buf
        };

        // The pixel budget is checked per dispatch from each candidate's footprint.
        let max_by_ab = (MAX_AB_ENTRIES / num_frames as usize).max(1);
        let max_candidates_per_dispatch = max_by_ab
            .min(limits.max_compute_workgroups_per_dimension as usize)
            .min(65_535)
            .max(1);

        let candidates_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Candidates Buffer"),
            size: (max_candidates_per_dispatch * std::mem::size_of::<CandidateParams>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ab_entries = (max_candidates_per_dispatch * num_frames as usize).max(num_frames as usize);
        let ab_bytes = (ab_entries * 8) as u64;
        let ab_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static AB Buffer"),
            size: ab_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ab_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static AB Staging"),
            size: ab_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scores_bytes = (max_candidates_per_dispatch * 4) as u64;
        let scores_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Scores Buffer"),
            size: scores_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scores_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Scores Staging"),
            size: scores_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let backfit_capacity = if settings.static_backfit {
            (settings.max_shapes as usize).min(max_candidates_per_dispatch)
        } else {
            0
        };
        let placed_alphas_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Placed Alphas Buffer"),
            size: (backfit_capacity.max(1) * num_frames as usize * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let frame_alphas_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Frame Alphas Buffer"),
            size: (num_frames as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tint_bytes = (num_frames as u64) * 16;
        let tint_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Tint Buffer"),
            size: tint_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let tint_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Tint Staging"),
            size: tint_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let eval_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Eval Uniforms"),
            size: std::mem::size_of::<StaticEvalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let composite_candidate_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Composite Candidate"),
            size: std::mem::size_of::<CandidateParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let composite_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Composite Uniforms"),
            size: std::mem::size_of::<CompositeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let preview_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Preview Uniforms"),
            size: std::mem::size_of::<PreviewUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_readback_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Static Frame Readback Staging"),
            size: frame_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Eval pipelines ---
        let eval_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Static Eval BGL"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(3, true),
                storage_entry(4, false),
                uniform_entry(5, wgpu::ShaderStages::COMPUTE),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
                storage_entry(9, false),
            ],
        });
        let eval_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Static Eval Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/static_eval.wgsl").into()),
        });
        let eval_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Static Eval PL"),
            bind_group_layouts: &[&eval_bgl],
            push_constant_ranges: &[],
        });
        let eval_ab_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Static Eval AB Pipeline"),
            layout: Some(&eval_pl),
            module: &eval_shader,
            entry_point: Some("eval_ab"),
            compilation_options: Default::default(),
            cache: None,
        });
        let solve_tint_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Static Solve Tint Pipeline"),
            layout: Some(&eval_pl),
            module: &eval_shader,
            entry_point: Some("solve_tint"),
            compilation_options: Default::default(),
            cache: None,
        });
        let frame_errors_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Static Frame Errors Pipeline"),
                layout: Some(&eval_pl),
                module: &eval_shader,
                entry_point: Some("frame_errors"),
                compilation_options: Default::default(),
                cache: None,
            });
        let score_viterbi_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Static Score Viterbi Pipeline"),
                layout: Some(&eval_pl),
                module: &eval_shader,
                entry_point: Some("score_viterbi"),
                compilation_options: Default::default(),
                cache: None,
            });
        let eval_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Static Eval BG"),
            layout: &eval_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: targets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: canvases_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&gpu.shape_array_view),
                },
                wgpu::BindGroupEntry { binding: 3, resource: candidates_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: eval_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: importance_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: frame_alphas_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: tint_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: scores_buf.as_entire_binding() },
            ],
        });

        // backfit_ab gets its own layout: it binds fewer storage buffers than the eval
        // entry points, staying within the 8-per-stage default limit.
        let backfit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Static Backfit BGL"),
            entries: &[
                storage_entry(0, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(3, true),
                storage_entry(4, false),
                uniform_entry(5, wgpu::ShaderStages::COMPUTE),
                storage_entry(6, true),
                storage_entry(10, true),
            ],
        });
        let backfit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Static Backfit PL"),
            bind_group_layouts: &[&backfit_bgl],
            push_constant_ranges: &[],
        });
        let backfit_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Static Backfit Pipeline"),
            layout: Some(&backfit_pl),
            module: &eval_shader,
            entry_point: Some("backfit_ab"),
            compilation_options: Default::default(),
            cache: None,
        });
        let backfit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Static Backfit BG"),
            layout: &backfit_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: targets_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&gpu.shape_array_view),
                },
                wgpu::BindGroupEntry { binding: 3, resource: candidates_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: eval_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: importance_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: placed_alphas_buf.as_entire_binding() },
            ],
        });

        // --- Composite pipeline ---
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Static Composite BGL"),
            entries: &[
                storage_entry(0, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(2, wgpu::ShaderStages::COMPUTE),
                uniform_entry(3, wgpu::ShaderStages::COMPUTE),
                storage_entry(4, true),
            ],
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Static Composite Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/static_composite.wgsl").into()),
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Static Composite PL"),
            bind_group_layouts: &[&comp_bgl],
            push_constant_ranges: &[],
        });
        let composite_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Static Composite Pipeline"),
            layout: Some(&comp_pl),
            module: &comp_shader,
            entry_point: Some("composite_frames"),
            compilation_options: Default::default(),
            cache: None,
        });
        let composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Static Composite BG"),
            layout: &comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: canvases_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&gpu.shape_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: composite_candidate_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: composite_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry { binding: 4, resource: frame_alphas_buf.as_entire_binding() },
            ],
        });

        // --- Preview render pipeline ---
        let prev_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Static Preview BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let prev_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Static Preview Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/static_preview.wgsl").into()),
        });
        let prev_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Static Preview PL"),
            bind_group_layouts: &[&prev_bgl],
            push_constant_ranges: &[],
        });
        let preview_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Static Preview Render Pipeline"),
            layout: Some(&prev_pl),
            vertex: wgpu::VertexState {
                module: &prev_shader,
                entry_point: Some("vs_preview"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &prev_shader,
                entry_point: Some("fs_preview"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let preview_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Static Preview BG"),
            layout: &prev_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: canvases_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: preview_uniform_buf.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            canvas_size: gpu.canvas_size,
            num_frames,
            shape_resolution: gpu.shape_resolution,
            importance_enabled,
            solve_alpha: settings.evolve_opacity,
            oklab: settings.oklab_scoring,
            luma_weight: settings.scoring_luma_weight(),
            max_candidates_per_dispatch,
            _targets_buf: targets_buf,
            canvases_buf,
            _importance_buf: importance_buf,
            candidates_buf,
            ab_buf,
            ab_staging,
            scores_buf,
            scores_staging,
            placed_alphas_buf,
            backfit_capacity,
            frame_alphas_buf,
            tint_buf,
            tint_staging,
            eval_uniform_buf,
            composite_candidate_buf,
            composite_uniform_buf,
            preview_uniform_buf,
            frame_readback_staging,
            eval_ab_pipeline,
            solve_tint_pipeline,
            frame_errors_pipeline,
            score_viterbi_pipeline,
            backfit_pipeline,
            backfit_bind_group,
            eval_bind_group,
            composite_pipeline,
            composite_bind_group,
            preview_pipeline,
            preview_bind_group,
        })
    }

    fn eval_uniforms(&self, num_candidates: u32, sample_target: u32) -> StaticEvalUniforms {
        StaticEvalUniforms {
            canvas_width: self.canvas_size.0,
            canvas_height: self.canvas_size.1,
            num_candidates,
            num_frames: self.num_frames,
            shape_resolution: self.shape_resolution,
            importance_enabled: u32::from(self.importance_enabled),
            solve_alpha: u32::from(self.solve_alpha),
            oklab: u32::from(self.oklab),
            luma_weight: self.luma_weight,
            sample_target,
            frame_stride: 1,
            num_levels: 0,
            switch_cost: 0.0,
            backfit_index: 0,
            backfit_tile_offset: 0,
        }
    }

    /// Evaluate `(A, B)` quadratic coefficients for every `(candidate, frame)` pair.
    /// `sample_target` > 0 estimates large boxes from about that many pixels each.
    /// Returns empty Vec if cancelled during evaluation.
    pub fn evaluate_ab(
        &self,
        gpu: &GpuContext,
        candidates: &[CandidateParams],
        sample_target: u32,
    ) -> Vec<[f32; 2]> {
        self.evaluate(gpu, candidates, sample_target, 1, None)
            .chunks_exact(2)
            .map(|p| [p[0], p[1]])
            .collect()
    }

    /// Each candidate's optimal timeline cost (`score_timeline_viterbi`) over every
    /// `frame_stride`-th frame, with opacity levels `i / (num_levels - 1)`.
    /// Returns empty Vec if cancelled during evaluation.
    pub fn score_timelines_strided(
        &self,
        gpu: &GpuContext,
        candidates: &[CandidateParams],
        sample_target: u32,
        frame_stride: u32,
        num_levels: u32,
        switch_cost: f32,
    ) -> Vec<f32> {
        self.evaluate(gpu, candidates, sample_target, frame_stride, Some((num_levels, switch_cost)))
    }

    /// Flat `(A, B)` pairs per `(candidate, scored frame)`, or one timeline score per
    /// candidate when `viterbi` gives `(num_levels, switch_cost)`.
    fn evaluate(
        &self,
        gpu: &GpuContext,
        candidates: &[CandidateParams],
        sample_target: u32,
        frame_stride: u32,
        viterbi: Option<(u32, f32)>,
    ) -> Vec<f32> {
        let frame_stride = frame_stride.max(1);
        let scored_frames = self.num_frames.div_ceil(frame_stride);
        let nf = scored_frames as usize;
        let per_candidate = if viterbi.is_some() { 1 } else { nf * 2 };
        let mut out = Vec::with_capacity(candidates.len() * per_candidate);
        let mut rest = candidates;
        while !rest.is_empty() {
            let mut take = 0;
            let mut ops = 0u64;
            for c in rest.iter().take(self.max_candidates_per_dispatch) {
                let cost = sampled_pixels(self.footprint(c), sample_target) * nf as u64;
                if take > 0 && ops + cost > MAX_PIXEL_OPS_PER_SUBMIT {
                    break;
                }
                ops += cost;
                take += 1;
            }
            let (chunk, tail) = rest.split_at(take);
            rest = tail;
            if !gpu.control.checkpoint() {
                return Vec::new();
            }
            let started = Instant::now();
            let count = chunk.len() as u32;
            gpu.queue
                .write_buffer(&self.candidates_buf, 0, bytemuck::cast_slice(chunk));
            let (num_levels, switch_cost) = viterbi.unwrap_or((0, 0.0));
            let uniforms = StaticEvalUniforms {
                frame_stride,
                num_levels,
                switch_cost,
                ..self.eval_uniforms(count, sample_target)
            };
            gpu.queue
                .write_buffer(&self.eval_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let copy_bytes = (chunk.len() * per_candidate * 4) as u64;
            let (result_buf, staging) = if viterbi.is_some() {
                (&self.scores_buf, &self.scores_staging)
            } else {
                (&self.ab_buf, &self.ab_staging)
            };
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Static Eval AB Encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Static Eval AB Pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.eval_ab_pipeline);
                pass.set_bind_group(0, &self.eval_bind_group, &[]);
                pass.dispatch_workgroups(count, scored_frames.div_ceil(EVAL_FRAME_TILE), 1);
                if viterbi.is_some() {
                    pass.set_pipeline(&self.score_viterbi_pipeline);
                    pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
                }
            }
            encoder.copy_buffer_to_buffer(result_buf, 0, staging, 0, copy_bytes);
            let sub = gpu.queue.submit(std::iter::once(encoder.finish()));

            let slice = staging.slice(..copy_bytes);
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            gpu.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
            rx.recv()
                .expect("GPU readback channel closed")
                .expect("Static AB readback failed");
            let mapped = slice.get_mapped_range();
            out.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&mapped));
            drop(mapped);
            staging.unmap();

            gpu.control
                .evaluated
                .fetch_add(u64::from(count), Ordering::Relaxed);
            gpu.control
                .evaluation_ns
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        out
    }

    /// Canvas pixels the shaders visit for `c` on one frame: its rotated box, clipped.
    fn footprint(&self, c: &CandidateParams) -> u64 {
        let res = self.shape_resolution as f32;
        let (hx, hy) = (c.scale * res * 0.5, c.scale_y * res * 0.5);
        let (sin, cos) = (c.rotation.sin().abs(), c.rotation.cos().abs());
        let (ex, ey) = (hx * cos + hy * sin, hx * sin + hy * cos);
        let (w, h) = (self.canvas_size.0 as f32, self.canvas_size.1 as f32);
        let span_x = ((c.x + ex).ceil().min(w) - (c.x - ex).floor().max(0.0)).max(0.0);
        let span_y = ((c.y + ey).ceil().min(h) - (c.y - ey).floor().max(0.0)).max(0.0);
        (span_x * span_y) as u64
    }

    /// Analytically solve the optimal constant RGB tint for `candidate` across active frames.
    pub fn solve_tint(
        &self,
        gpu: &GpuContext,
        candidate: &CandidateParams,
        frame_alphas: &[f32],
    ) -> Option<[f32; 3]> {
        debug_assert_eq!(frame_alphas.len(), self.num_frames as usize);
        gpu.queue
            .write_buffer(&self.candidates_buf, 0, bytemuck::bytes_of(candidate));
        gpu.queue
            .write_buffer(&self.frame_alphas_buf, 0, bytemuck::cast_slice(frame_alphas));
        let uniforms = self.eval_uniforms(1, 0);
        gpu.queue
            .write_buffer(&self.eval_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let copy_bytes = u64::from(self.num_frames) * 16;
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Static Solve Tint Encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Static Solve Tint Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.solve_tint_pipeline);
            pass.set_bind_group(0, &self.eval_bind_group, &[]);
            pass.dispatch_workgroups(1, self.num_frames, 1);
        }
        encoder.copy_buffer_to_buffer(&self.tint_buf, 0, &self.tint_staging, 0, copy_bytes);
        let sub = gpu.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.tint_staging.slice(..copy_bytes);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
        rx.recv()
            .expect("GPU readback channel closed")
            .expect("Static tint readback failed");
        let mapped = slice.get_mapped_range();
        let rows: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
        let mut num = [0.0f64; 3];
        let mut denom = 0.0f64;
        for row in rows {
            num[0] += f64::from(row[0]);
            num[1] += f64::from(row[1]);
            num[2] += f64::from(row[2]);
            denom += f64::from(row[3]);
        }
        drop(mapped);
        self.tint_staging.unmap();

        if denom <= 1e-8 {
            return None;
        }
        Some([
            (num[0] / denom).clamp(0.0, 1.0) as f32,
            (num[1] / denom).clamp(0.0, 1.0) as f32,
            (num[2] / denom).clamp(0.0, 1.0) as f32,
        ])
    }

    /// Compute total weighted canvas-vs-target error for every frame in the chunk.
    pub fn compute_frame_errors(&self, gpu: &GpuContext) -> Vec<f32> {
        let uniforms = self.eval_uniforms(0, 0);
        gpu.queue
            .write_buffer(&self.eval_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let copy_bytes = u64::from(self.num_frames) * 8;
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Static Frame Errors Encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Static Frame Errors Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.frame_errors_pipeline);
            pass.set_bind_group(0, &self.eval_bind_group, &[]);
            pass.dispatch_workgroups(1, self.num_frames, 1);
        }
        encoder.copy_buffer_to_buffer(&self.ab_buf, 0, &self.ab_staging, 0, copy_bytes);
        let sub = gpu.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.ab_staging.slice(..copy_bytes);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
        rx.recv()
            .expect("GPU readback channel closed")
            .expect("Frame errors readback failed");
        let mapped = slice.get_mapped_range();
        let pairs: &[[f32; 2]] = bytemuck::cast_slice(&mapped);
        let errors = pairs.iter().map(|p| p[0]).collect();
        drop(mapped);
        self.ab_staging.unmap();
        errors
    }

    /// Placed shapes `backfit_ab` can take; 0 when backfitting is off.
    pub fn backfit_capacity(&self) -> usize {
        self.backfit_capacity
    }

    /// Upload placed shapes (bottom to top) and their timelines, `num_frames` each, for `backfit_ab`.
    pub fn upload_placed(&self, gpu: &GpuContext, params: &[CandidateParams], alphas: &[f32]) {
        debug_assert!(params.len() <= self.backfit_capacity);
        debug_assert_eq!(alphas.len(), params.len() * self.num_frames as usize);
        gpu.queue
            .write_buffer(&self.candidates_buf, 0, bytemuck::cast_slice(params));
        gpu.queue
            .write_buffer(&self.placed_alphas_buf, 0, bytemuck::cast_slice(alphas));
    }

    /// Replace the uploaded timeline of placed shape `index`.
    pub fn set_placed_alphas(&self, gpu: &GpuContext, index: usize, alphas: &[f32]) {
        let offset = (index * self.num_frames as usize * 4) as u64;
        gpu.queue
            .write_buffer(&self.placed_alphas_buf, offset, bytemuck::cast_slice(alphas));
    }

    /// Per-frame `(A, B)` of uploaded shape `index` (`shape`) with the other `num_placed`
    /// shapes fixed under and over it, on every pixel. Empty if cancelled.
    pub fn backfit_ab(
        &self,
        gpu: &GpuContext,
        num_placed: usize,
        index: usize,
        shape: &CandidateParams,
    ) -> Vec<[f32; 2]> {
        let nf = self.num_frames as usize;
        let footprint = self.footprint(shape).max(1);
        let groups = footprint
            .div_ceil(64)
            .min(self.max_candidates_per_dispatch as u64) as u32;
        let tiles = self.num_frames.div_ceil(EVAL_FRAME_TILE);
        // Each pixel walks every placed shape once per tile of frames.
        let tile_cost = footprint * num_placed.max(1) as u64 * u64::from(EVAL_FRAME_TILE);
        let tiles_per_submit = (MAX_PIXEL_OPS_PER_SUBMIT * 8 / tile_cost).clamp(1, u64::from(tiles)) as u32;

        let started = Instant::now();
        let mut sub = None;
        let mut offset = 0;
        while offset < tiles {
            if !gpu.control.checkpoint() {
                return Vec::new();
            }
            let count = tiles_per_submit.min(tiles - offset);
            let uniforms = StaticEvalUniforms {
                backfit_index: index as u32,
                backfit_tile_offset: offset,
                ..self.eval_uniforms(num_placed as u32, 0)
            };
            gpu.queue
                .write_buffer(&self.eval_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Static Backfit Encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Static Backfit Pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.backfit_pipeline);
                pass.set_bind_group(0, &self.backfit_bind_group, &[]);
                pass.dispatch_workgroups(groups, count, 1);
            }
            offset += count;
            if offset >= tiles {
                let bytes = (nf * groups as usize * 8) as u64;
                encoder.copy_buffer_to_buffer(&self.ab_buf, 0, &self.ab_staging, 0, bytes);
            }
            sub = Some(gpu.queue.submit(std::iter::once(encoder.finish())));
        }

        let bytes = (nf * groups as usize * 8) as u64;
        let slice = self.ab_staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        if let Some(sub) = sub {
            gpu.device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
        }
        rx.recv()
            .expect("GPU readback channel closed")
            .expect("Static backfit readback failed");
        let mapped = slice.get_mapped_range();
        let partial: &[[f32; 2]] = bytemuck::cast_slice(&mapped);
        let out = partial
            .chunks_exact(groups as usize)
            .map(|g| {
                let (a, b) = g
                    .iter()
                    .fold((0.0f64, 0.0f64), |(a, b), p| (a + f64::from(p[0]), b + f64::from(p[1])));
                [a as f32, b as f32]
            })
            .collect();
        drop(mapped);
        self.ab_staging.unmap();
        gpu.control
            .evaluation_ns
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    /// Clear every canvas back to opaque black, as at chunk start.
    pub fn reset_canvases(&self, gpu: &GpuContext) {
        let frame_pixels = (self.canvas_size.0 * self.canvas_size.1) as usize;
        let black = vec![0xFF00_0000u32; frame_pixels];
        for i in 0..self.num_frames as usize {
            gpu.queue.write_buffer(
                &self.canvases_buf,
                (i * frame_pixels * 4) as u64,
                bytemuck::cast_slice(&black),
            );
        }
    }

    /// Composite one winning shape onto every frame where `frame_alphas[t] > 0.0`.
    pub fn composite_shape(
        &self,
        gpu: &GpuContext,
        candidate: &CandidateParams,
        frame_alphas: &[f32],
    ) {
        debug_assert_eq!(frame_alphas.len(), self.num_frames as usize);
        let shape_res = self.shape_resolution as f32;
        let hx = candidate.scale * shape_res * 0.5;
        let hy = candidate.scale_y * shape_res * 0.5;
        let cos_r = candidate.rotation.cos().abs();
        let sin_r = candidate.rotation.sin().abs();
        let ex = hx * cos_r + hy * sin_r;
        let ey = hx * sin_r + hy * cos_r;
        let bb_min_x = (candidate.x - ex).floor().max(0.0) as i32;
        let bb_min_y = (candidate.y - ey).floor().max(0.0) as i32;
        let bb_max_x = (candidate.x + ex)
            .ceil()
            .min(self.canvas_size.0 as f32) as i32;
        let bb_max_y = (candidate.y + ey)
            .ceil()
            .min(self.canvas_size.1 as f32) as i32;
        let bb_w = (bb_max_x - bb_min_x).max(0) as u32;
        let bb_h = (bb_max_y - bb_min_y).max(0) as u32;
        if bb_w == 0 || bb_h == 0 {
            return;
        }

        gpu.queue
            .write_buffer(&self.composite_candidate_buf, 0, bytemuck::bytes_of(candidate));
        gpu.queue
            .write_buffer(&self.frame_alphas_buf, 0, bytemuck::cast_slice(frame_alphas));
        let uniforms = CompositeUniforms {
            canvas_width: self.canvas_size.0,
            canvas_height: self.canvas_size.1,
            num_frames: self.num_frames,
            shape_resolution: self.shape_resolution,
            bb_min_x,
            bb_min_y,
            bb_width: bb_w,
            bb_height: bb_h,
            preview_frame: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        gpu.queue
            .write_buffer(&self.composite_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Static Composite Encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Static Composite Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.composite_bind_group, &[]);
            pass.dispatch_workgroups(bb_w.div_ceil(16), bb_h.div_ceil(16), self.num_frames);
        }
        gpu.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Blit `canvases[frame_idx]` into `gpu.canvas_view` for live preview display.
    pub fn copy_frame_to_preview(&self, gpu: &GpuContext, frame_idx: u32) {
        let frame_idx = frame_idx.min(self.num_frames.saturating_sub(1));
        let uniforms = PreviewUniforms {
            canvas_width: self.canvas_size.0,
            canvas_height: self.canvas_size.1,
            preview_frame: frame_idx,
            _pad: 0,
        };
        gpu.queue
            .write_buffer(&self.preview_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Static Preview Blit Encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Static Preview Blit Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.canvas_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.preview_pipeline);
            pass.set_bind_group(0, &self.preview_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Read one rendered canvas frame back to CPU as packed RGBA8 bytes.
    pub fn read_frame_rgba(&self, gpu: &GpuContext, frame_idx: u32) -> Vec<u8> {
        let frame_bytes = (self.canvas_size.0 as u64) * (self.canvas_size.1 as u64) * 4;
        let offset = u64::from(frame_idx) * frame_bytes;
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Static Frame Readback Encoder"),
            });
        encoder.copy_buffer_to_buffer(
            &self.canvases_buf,
            offset,
            &self.frame_readback_staging,
            0,
            frame_bytes,
        );
        let sub = gpu.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.frame_readback_staging.slice(..frame_bytes);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
        rx.recv()
            .expect("GPU readback channel closed")
            .expect("Static frame readback failed");
        let mapped = slice.get_mapped_range();
        let bytes = mapped.to_vec();
        drop(mapped);
        self.frame_readback_staging.unmap();
        bytes
    }
}

/// Pixels `eval_ab` visits in a box of `footprint` pixels at `sample_target`.
fn sampled_pixels(footprint: u64, sample_target: u32) -> u64 {
    if sample_target == 0 {
        return footprint;
    }
    let s = ((footprint as f64 / f64::from(sample_target)).sqrt() as u64).max(1);
    footprint / (s * s)
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
