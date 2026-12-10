// GPU context: device, queue, textures, buffers, pipelines, and dispatch/readback functions

use crate::error::AppError;
use crate::settings::Settings;
use crate::types::{CandidateParams, EvalUniforms, ShapeLayer};

use std::sync::Arc;

use super::pipelines::{CompositePipeline, MsePipeline};

/// Holds all GPU resources needed for the image approximation pipeline.
pub struct GpuContext {
    pub control: Arc<super::control::WorkControl>,
    active_candidates: std::sync::atomic::AtomicU32,
    evaluation_submission: std::sync::Mutex<Option<wgpu::SubmissionIndex>>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub canvas: wgpu::Texture,
    pub canvas_view: wgpu::TextureView,
    pub target: wgpu::Texture,
    pub target_view: wgpu::TextureView,
    pub shape_array: wgpu::Texture,
    pub shape_array_view: wgpu::TextureView,
    pub candidate_buffer: wgpu::Buffer,
    pub fitness_buffer: wgpu::Buffer,
    pub fitness_staging: wgpu::Buffer,
    pub uniform_buffer: wgpu::Buffer,
    pub cover_buffer: wgpu::Buffer,
    /// Per canvas pixel, how much its error counts; ones until uploaded.
    pub importance_buffer: wgpu::Buffer,
    /// OKLab mode: per-pixel target OKLab and canvas error, refreshed by
    /// every evaluation. A placeholder otherwise.
    pub lab_buffer: wgpu::Buffer,
    pub solved_buffer: wgpu::Buffer,
    solved_staging: wgpu::Buffer,
    /// `evaluate_and_solve` scores tinted brushes with their best color
    /// (and opacity, when it evolves) instead of the color they carry.
    pub solve_colors: bool,
    solve_alpha: bool,
    pub canvas_size: (u32, u32),
    pub batch_size: u32,
    pub num_shapes: u32,
    pub shape_resolution: u32,
    luma_weight: f32,
    oklab: bool,
    // Pipeline resources
    pub mse_pipeline: MsePipeline,
    pub composite_pipeline: CompositePipeline,
    pub mse_bind_group: wgpu::BindGroup,
    pub composite_sampler: wgpu::Sampler,
    pub composite_uniform_buffer: wgpu::Buffer,
    pub surface_format: wgpu::TextureFormat,
    pub blit_pipeline: wgpu::RenderPipeline,
    pub blit_bind_group_layout: wgpu::BindGroupLayout,
    pub blit_sampler: wgpu::Sampler,
}

impl GpuContext {
    /// Initialize the GPU context with all required resources.
    ///
    /// Creates the WGPU device and queue, then allocates textures and buffers
    /// for the canvas, target image, shape array, candidates, fitness scores,
    /// and uniforms. Also creates pipelines and bind groups.
    ///
    /// # Arguments
    /// * `target_data` - RGBA8 pixel data of the target image
    /// * `target_size` - (width, height) of the target image in pixels
    /// * `shapes` - Preprocessed shape layers to upload as a 2D texture array
    /// * `settings` - Application settings controlling batch size and shape resolution
    ///
    /// # Errors
    /// Returns `AppError::GpuInit` if adapter/device request fails or allocation fails.
    pub fn new(
        target_data: &[u8],
        target_size: (u32, u32),
        shapes: &[ShapeLayer],
        settings: &Settings,
    ) -> Result<Self, AppError> {
        let (device, queue) = pollster::block_on(Self::init_device())?;
        Self::new_from_device(
            Arc::new(device),
            Arc::new(queue),
            wgpu::TextureFormat::Bgra8Unorm,
            target_data,
            target_size,
            shapes,
            settings,
        )
    }

    /// Write candidate params to GPU buffer, update uniforms, dispatch compute shader.
    ///
    /// Submits a compute pass that evaluates MSE for all candidates in parallel.
    /// Each candidate gets one workgroup of 256 threads.
    pub fn dispatch_mse_evaluation(&self, candidates: &[CandidateParams]) {
        self.dispatch(candidates, false);
    }

    fn dispatch(&self, candidates: &[CandidateParams], solve: bool) {
        let num_candidates = candidates.len() as u32;
        assert!(num_candidates <= self.batch_size);
        self.active_candidates
            .store(num_candidates, std::sync::atomic::Ordering::Relaxed);
        if num_candidates == 0 {
            return;
        }

        // Write candidate data to the GPU buffer
        self.queue
            .write_buffer(&self.candidate_buffer, 0, bytemuck::cast_slice(candidates));

        // Write EvalUniforms to the uniform buffer
        let uniforms = EvalUniforms {
            canvas_width: self.canvas_size.0,
            canvas_height: self.canvas_size.1,
            num_candidates,
            shape_resolution: self.shape_resolution,
            displacement_weight: 0.0, // Set by caller if needed for video mode
            luma_weight: self.luma_weight,
            solve_alpha: u32::from(self.solve_alpha),
            oklab: u32::from(self.oklab),
        };
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // Create command encoder and dispatch compute pass
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("MSE Dispatch Encoder"),
            });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("MSE Compute Pass"),
                timestamp_writes: None,
            });
            if self.oklab {
                compute_pass.set_pipeline(&self.mse_pipeline.lab_pipeline);
                compute_pass.set_bind_group(0, &self.mse_bind_group, &[]);
                compute_pass.dispatch_workgroups(
                    self.canvas_size.0.div_ceil(16),
                    self.canvas_size.1.div_ceil(16),
                    1,
                );
            }
            compute_pass.set_pipeline(if solve {
                &self.mse_pipeline.solve_pipeline
            } else {
                &self.mse_pipeline.pipeline
            });
            compute_pass.set_bind_group(0, &self.mse_bind_group, &[]);
            // Dispatch one workgroup per candidate
            compute_pass.dispatch_workgroups(num_candidates, 1, 1);
        }

        // Copy scores in the same submission as compute so presentation work
        // cannot slip between evaluation and its readback.
        encoder.copy_buffer_to_buffer(
            &self.fitness_buffer,
            0,
            &self.fitness_staging,
            0,
            u64::from(num_candidates) * 4,
        );
        if solve {
            encoder.copy_buffer_to_buffer(
                &self.solved_buffer,
                0,
                &self.solved_staging,
                0,
                u64::from(num_candidates) * 16,
            );
        }
        let submission = self.queue.submit(std::iter::once(encoder.finish()));
        *self.evaluation_submission.lock().unwrap() = Some(submission);
    }

    /// Read fitness scores back from GPU to CPU.
    ///
    /// Maps the scores copied by the evaluation submission and reads the f32 array.
    /// The worker waits for that submission's completion event.
    pub fn read_fitness_scores(&self) -> Vec<f32> {
        let buffer_size = 4 * u64::from(
            self.active_candidates
                .load(std::sync::atomic::Ordering::Relaxed),
        );

        if buffer_size == 0 {
            return Vec::new();
        }
        let submission = self
            .evaluation_submission
            .lock()
            .unwrap()
            .take()
            .expect("Dispatch before reading scores");

        // Map the staging buffer for reading
        let buffer_slice = self.fitness_staging.slice(..buffer_size);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });

        // Only the worker waits, and only for this bounded compute submission.
        // No timer sleeps and no wait for newer presentation submissions.
        self.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
        receiver
            .recv()
            .expect("GPU readback disconnected")
            .expect("GPU readback failed");

        // Read the mapped data
        let data = buffer_slice.get_mapped_range();
        let scores: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);

        // Unmap the staging buffer so it can be reused
        self.fitness_staging.unmap();

        scores
    }

    /// Upload the cover map read by candidates that name their layer
    /// (`CandidateParams::cover_layer`): one 1-based layer index per canvas
    /// pixel, row-major, 0 where no shape covers it.
    pub fn upload_cover(&self, cover: &[u32]) {
        self.queue
            .write_buffer(&self.cover_buffer, 0, bytemuck::cast_slice(cover));
    }

    /// Upload how much each canvas pixel's error counts, row-major; all ones
    /// scores every pixel alike.
    pub fn upload_importance(&self, weights: &[f32]) {
        self.queue
            .write_buffer(&self.importance_buffer, 0, bytemuck::cast_slice(weights));
    }

    /// Evaluate any population in bounded submissions; only used by the generation worker.
    pub fn evaluate_candidates(&self, candidates: &[CandidateParams]) -> Vec<f32> {
        let mut scores = Vec::with_capacity(candidates.len());
        // Bound pixel work per submission to avoid submitting a massive long-running shader.
        let pixels = u64::from(self.canvas_size.0) * u64::from(self.canvas_size.1);
        let chunk =
            ((256 * 1024 * 1024 / pixels.max(1)) as usize).clamp(1, self.batch_size as usize);
        for part in candidates.chunks(chunk) {
            if !self.control.checkpoint() {
                return Vec::new();
            }
            let start = std::time::Instant::now();
            self.dispatch_mse_evaluation(part);
            scores.extend(self.read_fitness_scores());
            self.control
                .evaluated
                .fetch_add(part.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.control.evaluation_ns.fetch_add(
                start.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        scores
    }

    /// Like `evaluate_candidates`, but with `solve_colors` set each tinted
    /// candidate is scored with, and given, its best color and opacity.
    pub fn evaluate_and_solve(&self, candidates: &mut [CandidateParams]) -> Vec<f32> {
        if !self.solve_colors {
            return self.evaluate_candidates(candidates);
        }
        let mut scores = Vec::with_capacity(candidates.len());
        let pixels = u64::from(self.canvas_size.0) * u64::from(self.canvas_size.1);
        let chunk =
            ((256 * 1024 * 1024 / pixels.max(1)) as usize).clamp(1, self.batch_size as usize);
        for part in candidates.chunks_mut(chunk) {
            if !self.control.checkpoint() {
                return Vec::new();
            }
            let start = std::time::Instant::now();
            self.dispatch(part, true);
            scores.extend(self.read_fitness_scores());
            let slice = self.solved_staging.slice(..part.len() as u64 * 16);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::Maintain::Wait);
            {
                let data = slice.get_mapped_range();
                let solved: &[[f32; 4]] = bytemuck::cast_slice(&data);
                for (candidate, &[r, g, b, alpha]) in part.iter_mut().zip(solved) {
                    (candidate.r, candidate.g, candidate.b, candidate.alpha) = (r, g, b, alpha);
                }
            }
            self.solved_staging.unmap();
            self.control
                .evaluated
                .fetch_add(part.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.control.evaluation_ns.fetch_add(
                start.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        scores
    }

    /// Composite a single winning shape onto the canvas using the render pipeline.
    ///
    /// Writes the candidate params to the composite uniform buffer, creates a bind group,
    /// and executes a render pass that draws a fullscreen quad with alpha blending.
    pub fn composite_shape(&self, candidate: &CandidateParams) {
        // Write candidate params to the composite uniform buffer
        self.queue.write_buffer(
            &self.composite_uniform_buffer,
            0,
            bytemuck::bytes_of(candidate),
        );

        // Create bind group for the composite pipeline
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Composite Bind Group"),
            layout: &self.composite_pipeline.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.shape_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.composite_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.composite_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        // Create encoder and begin render pass targeting the canvas
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Composite Encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Composite Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.canvas_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // Load existing canvas content (we're blending on top)
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            render_pass.set_pipeline(&self.composite_pipeline.pipeline);
            render_pass.set_bind_group(0, &bind_group, &[]);
            // Draw 6 vertices (fullscreen quad: 2 triangles)
            render_pass.draw(0..6, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Swaps in brushes with a full mip chain, sampled trilinearly, for
    /// rendering at another size. `levels[l][i]` is brush `i` at
    /// `resolution >> l`. Evaluation keeps reading the original array.
    pub fn set_mipmapped_brushes(&mut self, levels: &[Vec<Vec<u8>>], resolution: u32) {
        let layers = levels[0].len() as u32;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Mipmapped Shape Array"),
            size: wgpu::Extent3d { width: resolution, height: resolution, depth_or_array_layers: layers },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, brushes) in levels.iter().enumerate() {
            let size = (resolution >> level).max(1);
            for (i, pixels) in brushes.iter().enumerate() {
                self.queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d { x: 0, y: 0, z: i as u32 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    pixels,
                    wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(4 * size), rows_per_image: Some(size) },
                    wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                );
            }
        }
        self.shape_array_view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        self.shape_array = texture;
        self.num_shapes = layers;
        self.shape_resolution = resolution;
        self.composite_sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Render Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
    }

    /// Clear the canvas to black.
    pub fn clear_canvas(&self) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Canvas Clear"),
            });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Canvas Clear Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.canvas_view,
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
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Blit the canvas texture to the window surface via a render pass.
    ///
    /// Uses a fullscreen quad shader to copy the canvas content to the surface,
    /// handling format conversion (e.g., Rgba8Unorm → Bgra8Unorm) automatically.
    pub fn blit_canvas_to_surface(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        surface_view: &wgpu::TextureView,
        viewport: [f32; 4],
    ) {
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Blit Bind Group"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.canvas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Blit Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface_view,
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
        render_pass.set_pipeline(&self.blit_pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        let [x, y, width, height] = viewport;
        if width < 1.0 || height < 1.0 || !width.is_finite() || !height.is_finite() {
            return;
        }
        let scale = (width / self.canvas_size.0 as f32).min(height / self.canvas_size.1 as f32);
        let w = (self.canvas_size.0 as f32 * scale).clamp(1.0, width);
        let h = (self.canvas_size.1 as f32 * scale).clamp(1.0, height);
        let vx = (x + (width - w) * 0.5).max(0.0);
        let vy = (y + (height - h) * 0.5).max(0.0);
        render_pass.set_viewport(vx, vy, w, h, 0.0, 1.0);
        render_pass.draw(0..6, 0..1);
    }

    /// Create a surface configuration for presenting the canvas to a window.
    ///
    /// Uses the provided format (should come from surface capabilities).
    /// Includes `COPY_DST` usage to allow `copy_texture_to_texture` from canvas.
    pub fn create_surface_config(
        &self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> wgpu::SurfaceConfiguration {
        wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
        }
    }

    /// Initialize the GPU context with an externally-created instance and surface.
    ///
    /// This variant requests an adapter compatible with the given surface, ensuring
    /// that the device can present to the window.
    ///
    /// # Arguments
    /// * `instance` - The wgpu instance (created externally for surface compatibility)
    /// * `surface` - The window surface to ensure adapter compatibility
    /// * `target_data` - RGBA8 pixel data of the target image
    /// * `target_size` - (width, height) of the target image in pixels
    /// * `shapes` - Preprocessed shape layers to upload as a 2D texture array
    /// * `settings` - Application settings controlling batch size and shape resolution
    pub fn new_with_surface(
        instance: &wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        target_data: &[u8],
        target_size: (u32, u32),
        shapes: &[ShapeLayer],
        settings: &Settings,
    ) -> Result<Self, AppError> {
        let (device, queue, surface_format, _, _) =
            pollster::block_on(Self::init_device_with_surface(instance, surface, None))?;
        Self::new_from_device(
            Arc::new(device),
            Arc::new(queue),
            surface_format,
            target_data,
            target_size,
            shapes,
            settings,
        )
    }

    /// Build all image-specific GPU resources on top of an already-created
    /// device/queue (typically shared with the egui renderer).
    ///
    /// This allows the window, surface and egui to be created up-front for the
    /// Settings screen, deferring the heavy per-media GPU allocation until the
    /// user presses "Start". `Arc<wgpu::Device>`/`Arc<wgpu::Queue>` are cheap to
    /// clone, so the same device keeps backing the egui renderer.
    pub fn new_from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface_format: wgpu::TextureFormat,
        target_data: &[u8],
        target_size: (u32, u32),
        shapes: &[ShapeLayer],
        settings: &Settings,
    ) -> Result<Self, AppError> {
        let (width, height) = target_size;
        let num_shapes = shapes.len() as u32;
        let shape_resolution = settings.shape_resolution;
        // App preflight accounts for mode-specific GIF/video storage. This constructor
        // validates the common GPU working set without charging inactive GIF settings.
        let resource_settings = Settings {
            save_progress_gif: false,
            ..settings.clone()
        };
        super::safety::validate(
            &resource_settings,
            &device.limits(),
            target_size,
            num_shapes,
            false,
        )?;
        let batch_size = settings
            .batch_size
            .min(4096)
            .min(device.limits().max_compute_workgroups_per_dimension);
        if target_data.len() != width as usize * height as usize * 4
            || shapes.iter().any(|s| {
                s.pixels.len() != shape_resolution as usize * shape_resolution as usize * 4
            })
        {
            return Err(AppError::GpuInit("Invalid texture data length".into()));
        }

        // Canvas texture
        let canvas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Canvas Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let canvas_view = canvas.create_view(&wgpu::TextureViewDescriptor::default());

        // Clear canvas to black so it starts in a known state
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Canvas Clear Encoder"),
            });
            {
                let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Canvas Clear Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &canvas_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            queue.submit(std::iter::once(encoder.finish()));
        }

        // Target texture
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Target Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            target_data,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        // Shape array texture
        let shape_array = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Shape Array Texture"),
            size: wgpu::Extent3d {
                width: shape_resolution,
                height: shape_resolution,
                depth_or_array_layers: num_shapes,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let shape_array_view = shape_array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        for (i, layer) in shapes.iter().enumerate() {
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &shape_array,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: i as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &layer.pixels,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * shape_resolution),
                    rows_per_image: Some(shape_resolution),
                },
                wgpu::Extent3d {
                    width: shape_resolution,
                    height: shape_resolution,
                    depth_or_array_layers: 1,
                },
            );
        }

        // Buffers
        let candidate_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Candidate Buffer"),
            size: (std::mem::size_of::<CandidateParams>() as u32 * batch_size) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fitness_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fitness Buffer"),
            size: (4 * batch_size) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let fitness_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fitness Staging Buffer"),
            size: (4 * batch_size) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Uniform Buffer"),
            size: std::mem::size_of::<EvalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let solved_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Solved Colors Buffer"),
            size: (16 * batch_size) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let solved_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Solved Colors Staging Buffer"),
            size: (16 * batch_size) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cover_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cover Buffer"),
            size: 4 * u64::from(target_size.0) * u64::from(target_size.1),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let importance_buffer = wgpu::util::DeviceExt::create_buffer_init(&*device, &wgpu::util::BufferInitDescriptor {
            label: Some("Importance Buffer"),
            contents: bytemuck::cast_slice(&vec![1.0f32; target_size.0 as usize * target_size.1 as usize]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let lab_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("OKLab Cache Buffer"),
            size: if settings.oklab_scoring {
                16 * u64::from(target_size.0) * u64::from(target_size.1)
            } else {
                16
            },
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Pipelines
        let mse_pipeline = MsePipeline::new(&device);
        let composite_pipeline = CompositePipeline::new(&device);

        let mse_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MSE Eval Bind Group"),
            layout: &mse_pipeline.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&canvas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&target_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shape_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: candidate_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: fitness_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: cover_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: solved_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: importance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: lab_buffer.as_entire_binding(),
                },
            ],
        });

        // Nearest, as the evaluation reads brushes: filtering blends in the
        // transparent texels, and the dark fringes it paints were never scored.
        let composite_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Composite Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let composite_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Composite Uniform Buffer"),
            size: std::mem::size_of::<CandidateParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Blit pipeline: renders canvas texture to surface via fullscreen quad
        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Blit Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Blit Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });

        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Blit Pipeline Layout"),
            bind_group_layouts: &[&blit_bind_group_layout],
            push_constant_ranges: &[],
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Blit Render Pipeline"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview: None,
            cache: None,
        });

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Blit Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Ok(Self {
            control: Arc::new(super::control::WorkControl::default()),
            active_candidates: std::sync::atomic::AtomicU32::new(0),
            evaluation_submission: std::sync::Mutex::new(None),
            device,
            queue,
            canvas,
            canvas_view,
            target,
            target_view,
            shape_array,
            shape_array_view,
            candidate_buffer,
            fitness_buffer,
            fitness_staging,
            uniform_buffer,
            cover_buffer,
            importance_buffer,
            lab_buffer,
            solved_buffer,
            solved_staging,
            solve_colors: false,
            solve_alpha: settings.evolve_opacity,
            canvas_size: target_size,
            batch_size,
            num_shapes,
            shape_resolution,
            mse_pipeline,
            luma_weight: settings.scoring_luma_weight(),
            oklab: settings.oklab_scoring,
            composite_pipeline,
            mse_bind_group,
            composite_sampler,
            composite_uniform_buffer,
            surface_format,
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
        })
    }

    /// Request a WGPU adapter and device with default limits.
    async fn init_device() -> Result<(wgpu::Device, wgpu::Queue), AppError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| {
                AppError::GpuInit(
                    "Failed to find a compatible GPU adapter. \
                     Ensure a Vulkan, DX12, or Metal capable GPU is available."
                        .to_string(),
                )
            })?;

        // Request the adapter's full capabilities (instead of the conservative
        // `Limits::default()`), so that `max_texture_array_layers` reflects what
        // the GPU actually supports. The default caps array layers at 256, which
        // in turn caps the number of shape brushes; real desktop GPUs support
        // 2048, enabling much larger shape sets (e.g. one brush per video frame).
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("GPU Image Approximator Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| {
                AppError::GpuInit(format!(
                    "Failed to create GPU device: {}. \
                     Try reducing batch_size or max_texture_size in settings.toml.",
                    e
                ))
            })?;

        Ok((device, queue))
    }

    /// Request a WGPU adapter compatible with the given surface, then create a device.
    /// Explicitly enumerates adapters and prefers discrete GPUs to avoid using integrated graphics.
    pub async fn init_device_with_surface(
        instance: &wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        requested: Option<&str>,
    ) -> Result<
        (
            wgpu::Device,
            wgpu::Queue,
            wgpu::TextureFormat,
            String,
            Vec<String>,
        ),
        AppError,
    > {
        let preferred = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(surface),
                force_fallback_adapter: false,
            })
            .await
            .map(|a| a.get_info());
        let mut adapters: Vec<_> = instance
            .enumerate_adapters(wgpu::Backends::all())
            .into_iter()
            .filter(|a| a.is_surface_supported(surface))
            .collect();
        let labels: Vec<_> = adapters
            .iter()
            .map(|a| adapter_label(&a.get_info()))
            .collect();
        adapters.sort_by_key(|a| {
            let i = a.get_info();
            let explicit = requested.map(|s| s == adapter_label(&i)).unwrap_or(false);
            let kind = match i.device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Other => 3,
                wgpu::DeviceType::Cpu => 4,
            };
            let preferred_match = preferred
                .as_ref()
                .map(|p| p.name == i.name && p.device == i.device && p.backend == i.backend)
                .unwrap_or(false);
            let backend = match i.backend {
                wgpu::Backend::Vulkan => 0,
                wgpu::Backend::Dx12 => 1,
                wgpu::Backend::Metal => 2,
                _ => 3,
            };
            (!explicit, kind, !preferred_match, backend)
        });
        let adapter = adapters
            .into_iter()
            .next()
            .ok_or_else(|| AppError::GpuInit("No compatible GPU found".into()))?;
        let info = adapter.get_info();
        log::info!("Using GPU: '{}' ({:?})", info.name, info.device_type);

        // Query surface format
        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .find(|f| !f.is_srgb())
            .copied()
            .unwrap_or(caps.formats[0]);
        log::info!("Surface format: {:?}", surface_format);

        // Request the adapter's full capabilities so `max_texture_array_layers`
        // reflects the real GPU limit (default caps it at 256). This raises the
        // ceiling on how many shape brushes can be uploaded as array layers.
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("GPU Image Approximator Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| {
                AppError::GpuInit(format!(
                    "Failed to create GPU device: {}. \
                     Try reducing batch_size or max_texture_size in settings.toml.",
                    e
                ))
            })?;

        Ok((device, queue, surface_format, adapter_label(&info), labels))
    }
}

fn adapter_label(info: &wgpu::AdapterInfo) -> String {
    format!("{} ({:?}, {:?})", info.name, info.device_type, info.backend)
}

#[cfg(test)]
mod hardware_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    #[ignore = "requires GPU; checks that pixels covered by a higher layer do not count"]
    fn covered_pixels_do_not_count_for_a_named_layer() {
        let settings = Settings {
            shape_resolution: 16,
            max_texture_size: 32,
            ..Settings::default()
        };
        let gpu = GpuContext::new(
            &vec![255; 32 * 32 * 4],
            (32, 32),
            &[ShapeLayer {
                pixels: vec![255; 16 * 16 * 4],
            }],
            &settings,
        )
        .unwrap();
        gpu.clear_canvas();
        let mut candidate = CandidateParams {
            shape_index: 0,
            x: 8.0,
            y: 8.0,
            rotation: 0.0,
            scale: 1.0,
            scale_y: 1.0,
            r: 1.0,
            g: 1.0,
            b: 1.0,
            alpha: 1.0,
            use_original_color: 1.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        };
        // Layer 2 covers the left half of the 16 px candidate.
        let cover: Vec<u32> = (0..32 * 32).map(|p| if p % 32 < 8 { 2 } else { 0 }).collect();
        gpu.upload_cover(&cover);
        let unnamed = gpu.evaluate_candidates(&[candidate])[0];
        candidate.cover_layer = 2.0;
        let on_top = gpu.evaluate_candidates(&[candidate])[0];
        candidate.cover_layer = 1.0;
        let below = gpu.evaluate_candidates(&[candidate])[0];
        assert!(unnamed < 0.0);
        assert_eq!(on_top, unnamed);
        assert!((below - unnamed / 2.0).abs() < 1e-3 * unnamed.abs(), "{below} vs {unnamed}");
    }

    #[test]
    #[ignore = "requires GPU; a placed brush changes the canvas error by exactly its score"]
    fn compositing_realizes_the_predicted_score() {
        let settings = Settings {
            shape_resolution: 16,
            max_texture_size: 64,
            ..Settings::default()
        };
        // White disc on transparent black texels; each one lands on the last.
        let disc = ShapeLayer {
            pixels: (0..16 * 16)
                .flat_map(|p| {
                    let (x, y) = ((p % 16) as f32 - 7.5, (p / 16) as f32 - 7.5);
                    if x * x + y * y < 36.0 { [255, 255, 255, 255] } else { [0, 0, 0, 0] }
                })
                .collect(),
        };
        let target = vec![250; 64 * 64 * 4];
        let gpu = GpuContext::new(&target, (64, 64), &[disc], &settings).unwrap();
        gpu.clear_canvas();
        let total = |gpu: &GpuContext| {
            let canvas = crate::io::output::read_canvas_image(gpu).unwrap();
            crate::algorithm::canvas_error::total_error(canvas.as_raw(), &target, settings.scoring_luma_weight(), false)
        };
        for (x, y, scale, rotation) in [(32.0, 32.0, 5.0, 0.0), (30.0, 34.0, 2.2, 0.4), (35.5, 29.0, 1.3, 1.0)] {
            let candidate = CandidateParams {
                shape_index: 0,
                x,
                y,
                rotation,
                scale,
                scale_y: scale,
                r: 1.0,
                g: 1.0,
                b: 1.0,
                alpha: 1.0,
                use_original_color: 1.0,
                hue_shift: 0.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                cover_layer: 0.0,
                pattern_color: 0,
            };
            let before = total(&gpu);
            let predicted = f64::from(gpu.evaluate_candidates(&[candidate])[0]);
            gpu.composite_shape(&candidate);
            let realized = total(&gpu) - before;
            assert!((realized - predicted).abs() < 0.01 * predicted.abs() + 0.5, "{realized} vs {predicted}");
        }
    }

    #[test]
    #[ignore = "requires GPU; checks the closed-form color and opacity of tinted brushes"]
    fn solved_colors_score_what_they_paint_and_beat_nearby_colors() {
        for (perceptual_scoring, oklab_scoring) in [(false, false), (true, false), (false, true)] {
            check_solved_colors(perceptual_scoring, oklab_scoring);
        }
    }

    #[test]
    #[ignore = "requires GPU; OKLab scores match a CPU reference"]
    fn oklab_scores_match_cpu_reference() {
        let side = 32u32;
        let settings = Settings {
            shape_resolution: 16,
            max_texture_size: side,
            oklab_scoring: true,
            luma_weight: 2.0,
            ..Settings::default()
        };
        let target: Vec<u8> = (0..side * side)
            .flat_map(|p| [(p % side * 8) as u8, (p / side * 8) as u8, 200 - (p % 97) as u8, 255])
            .collect();
        let square = ShapeLayer { pixels: vec![255; 16 * 16 * 4] };
        let gpu = GpuContext::new(&target, (side, side), &[square], &settings).unwrap();
        let whole = CandidateParams {
            shape_index: 0,
            x: 16.0,
            y: 16.0,
            rotation: 0.0,
            scale: 2.0,
            scale_y: 2.0,
            r: 0.2,
            g: 0.6,
            b: 0.4,
            alpha: 1.0,
            use_original_color: 0.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        };
        gpu.clear_canvas();
        // Scoring before the canvas changes must not leave stale cached errors.
        gpu.evaluate_candidates(&[whole]);
        gpu.composite_shape(&whole);
        let canvas = crate::io::output::read_canvas_image(&gpu).unwrap().into_raw();
        let score = gpu.evaluate_candidates(&[CandidateParams { r: 0.8, g: 0.4, b: 0.2, ..whole }])[0];

        let error = |c: [u8; 3], t: &[u8]| {
            let (a, b) = (crate::bench_image::oklab(c), crate::bench_image::oklab([t[0], t[1], t[2]]));
            let d = [0, 1, 2].map(|i| a[i] - b[i]);
            6.0 * (2.0 * d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / 4.0
        };
        let expected: f64 = canvas
            .chunks_exact(4)
            .zip(target.chunks_exact(4))
            .map(|(c, t)| error([204, 102, 51], t) - error([c[0], c[1], c[2]], t))
            .sum();
        assert!(expected.abs() > 1.0, "{expected}");
        assert!((f64::from(score) - expected).abs() <= 1e-3 * expected.abs(), "GPU {score} vs CPU {expected}");
    }

    #[test]
    #[ignore = "requires GPU; importance scales each pixel's error in both evaluation passes"]
    fn importance_weights_scores_and_solved_colors() {
        let side = 32u32;
        let settings = Settings {
            shape_resolution: 16,
            max_texture_size: side,
            evolve_opacity: false,
            ..Settings::default()
        };
        // Left half red, right half blue.
        let target: Vec<u8> = (0..side * side)
            .flat_map(|p| if p % side < side / 2 { [220, 30, 30, 255] } else { [30, 30, 220, 255] })
            .collect();
        let square = ShapeLayer { pixels: vec![255; 16 * 16 * 4] };
        let mut gpu = GpuContext::new(&target, (side, side), &[square], &settings).unwrap();
        let candidate = CandidateParams {
            shape_index: 0,
            x: 16.0,
            y: 16.0,
            rotation: 0.0,
            scale: 1.5,
            scale_y: 1.5,
            r: 0.5,
            g: 0.5,
            b: 0.5,
            alpha: 1.0,
            use_original_color: 0.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        };
        let plain = gpu.evaluate_candidates(&[candidate])[0];
        gpu.upload_importance(&vec![2.0; (side * side) as usize]);
        let doubled = gpu.evaluate_candidates(&[candidate])[0];
        assert!((doubled - 2.0 * plain).abs() <= 1e-3 * plain.abs(), "{doubled} vs 2 × {plain}");

        gpu.solve_colors = true;
        for (left, expected) in [(true, [220.0, 30.0, 30.0]), (false, [30.0, 30.0, 220.0])] {
            let weights: Vec<f32> = (0..side * side)
                .map(|p| if (p % side < side / 2) == left { 1.0 } else { 0.0 })
                .collect();
            gpu.upload_importance(&weights);
            let mut solved = [candidate];
            gpu.evaluate_and_solve(&mut solved);
            let got = [solved[0].r, solved[0].g, solved[0].b].map(|c| c * 255.0);
            assert!(
                got.iter().zip(expected).all(|(g, e)| (g - e).abs() < 3.0),
                "only the {} half counts: {got:?}",
                if left { "left" } else { "right" }
            );
        }
    }

    fn check_solved_colors(perceptual_scoring: bool, oklab_scoring: bool) {
        let side = 64u32;
        let res = 16u32;
        let settings = Settings {
            shape_resolution: res,
            max_texture_size: side,
            evolve_opacity: true,
            perceptual_scoring,
            oklab_scoring,
            luma_weight: 2.0,
            ..Settings::default()
        };
        // Mid-range target and canvas keep the best colors away from the clamps.
        let target: Vec<u8> = (0..side * side)
            .flat_map(|p| {
                let (x, y) = (p % side, p / side);
                [60 + (x * 2) as u8, 70 + (y * 2) as u8, 180 - ((x + y) % 97) as u8, 255]
            })
            .collect();
        let shape: Vec<u8> = (0..res * res)
            .flat_map(|p| {
                let (x, y) = (p % res, p / res);
                let shade = 120 + (x * 8) as u8;
                [shade, shade, shade, if y < 2 { 0 } else { 100 + (y * 9) as u8 }]
            })
            .collect();
        let mut gpu =
            GpuContext::new(&target, (side, side), &[ShapeLayer { pixels: shape }], &settings).unwrap();
        gpu.solve_colors = true;
        let base = CandidateParams {
            shape_index: 0,
            x: 32.0,
            y: 32.0,
            rotation: 0.0,
            scale: 4.0,
            scale_y: 4.0,
            r: 0.4,
            g: 0.5,
            b: 0.6,
            alpha: 1.0,
            use_original_color: 0.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0,
        };
        gpu.composite_shape(&base);
        gpu.composite_shape(&CandidateParams { x: 20.0, y: 40.0, scale: 2.0, scale_y: 2.0, r: 0.7, g: 0.3, b: 0.5, rotation: 0.7, ..base });

        let mut rng = <rand::rngs::SmallRng as rand::SeedableRng>::seed_from_u64(3);
        let mut solved: Vec<CandidateParams> = (0..20)
            .map(|_| {
                let scale = rand::Rng::gen_range(&mut rng, 0.6..3.0);
                CandidateParams {
                    x: rand::Rng::gen_range(&mut rng, 0.0..64.0),
                    y: rand::Rng::gen_range(&mut rng, 0.0..64.0),
                    scale,
                    scale_y: scale,
                    rotation: rand::Rng::gen_range(&mut rng, 0.0..6.3),
                    alpha: 0.5,
                    ..base
                }
            })
            .collect();
        let scores = gpu.evaluate_and_solve(&mut solved);
        let repainted = gpu.evaluate_candidates(&solved);
        for ((candidate, &score), &check) in solved.iter().zip(&scores).zip(&repainted) {
            assert!(score < 0.0, "{score}");
            assert!((score - check).abs() <= 1e-3 * score.abs(), "solved {score} vs painted {check}");
            // OKLab colors are solved under the Y'CbCr error, so they need not be optimal.
            if oklab_scoring {
                continue;
            }
            let mut nearby = Vec::new();
            let color = 0.0..=1.0_f32;
            for step in [-0.04_f32, 0.04] {
                for channel in 0..3 {
                    let mut rgb = [candidate.r, candidate.g, candidate.b];
                    rgb[channel] += step;
                    if color.contains(&rgb[channel]) {
                        nearby.push(CandidateParams { r: rgb[0], g: rgb[1], b: rgb[2], ..*candidate });
                    }
                }
                if (0.1..=1.0).contains(&(candidate.alpha + step)) {
                    nearby.push(CandidateParams { alpha: candidate.alpha + step, ..*candidate });
                }
            }
            assert!(!nearby.is_empty());
            for (other, nearby_score) in nearby.iter().zip(gpu.evaluate_candidates(&nearby)) {
                assert!(
                    nearby_score >= score - 1e-3 * score.abs(),
                    "{other:?} scores {nearby_score}, solved {candidate:?} only {score}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires GPU; checks that two-tone brushes paint body and pattern dyes"]
    fn two_tone_brush_paints_body_and_pattern_dyes() {
        let settings = Settings {
            shape_resolution: 16,
            max_texture_size: 32,
            use_original_colors: true,
            ..Settings::default()
        };
        // Body shade (red channel) on the left half, pattern shade (green) on the right.
        let brush: Vec<u8> = (0..16 * 16)
            .flat_map(|i| if i % 16 < 8 { [255, 0, 0, 255] } else { [0, 128, 0, 255] })
            .collect();
        let target: Vec<u8> = (0..32 * 32)
            .flat_map(|i| if i % 32 < 16 { [249, 128, 29, 255] } else { [30, 34, 85, 255] })
            .collect();
        let gpu = GpuContext::new(&target, (32, 32), &[ShapeLayer { pixels: brush }], &settings).unwrap();
        gpu.clear_canvas();
        let fish = CandidateParams {
            shape_index: 0,
            x: 16.0,
            y: 16.0,
            rotation: 0.0,
            scale: 2.0,
            scale_y: 2.0,
            r: 249.0 / 255.0,
            g: 128.0 / 255.0,
            b: 29.0 / 255.0,
            alpha: 1.0,
            use_original_color: 2.0,
            hue_shift: 0.0,
            saturation_scale: 1.0,
            brightness_scale: 1.0,
            cover_layer: 0.0,
            pattern_color: 0x3C44AA,
        };
        let swapped = CandidateParams {
            r: 60.0 / 255.0,
            g: 68.0 / 255.0,
            b: 170.0 / 255.0,
            pattern_color: 0xF9801D,
            ..fish
        };
        let scores = gpu.evaluate_candidates(&[fish, swapped]);
        assert!(scores[0] < scores[1], "{scores:?}");

        gpu.composite_shape(&fish);
        let canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
        let near = |a: &[u8], b: [u8; 3]| a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 2);
        assert!(near(&canvas.get_pixel(4, 16).0[..3], [249, 128, 29]), "{:?}", canvas.get_pixel(4, 16));
        assert!(near(&canvas.get_pixel(27, 16).0[..3], [30, 34, 85]), "{:?}", canvas.get_pixel(27, 16));
    }

    #[test]
    #[ignore = "requires GPU; validates scene export against exact rendered pixels"]
    fn exported_scene_reconstructs_keyframes_and_interpolated_frames() {
        let settings = Settings {
            shape_resolution: 16,
            batch_size: 8,
            use_original_colors: true,
            evolve_opacity: false,
            scale_min: 0.5,
            scale_max: 1.0,
            export_scene: true,
            ..Settings::default()
        };
        let layers = [
            ShapeLayer {
                pixels: [90, 200, 160, 255].repeat(256),
            },
            ShapeLayer {
                pixels: [200, 70, 130, 180].repeat(256),
            },
        ];
        let gpu = GpuContext::new(
            &[128, 128, 128, 255].repeat(32 * 32),
            (32, 32),
            &layers,
            &settings,
        )
        .unwrap();
        let mut generator = crate::algorithm::CandidateGenerator::new(
            settings.clone(),
            [128, 128, 128, 255].repeat(32 * 32),
            (32, 32),
        );
        let candidates = generator.generate_batch(3, (32, 32), 2);
        let mut pipeline = crate::algorithm::VideoPipeline::new();
        pipeline.record_placed_shape(candidates[0]);
        pipeline.record_placed_shape(candidates[1]);
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = crate::io::scene::SceneWriter::new(
            tmp.path(),
            std::path::Path::new("mobs.mp4"),
            (32, 32),
            24.0,
            true,
            &settings,
            &layers,
            &["creeper.png".into(), "rabbit.png".into()],
            &crate::io::scene::SceneMeta::default(),
        )
        .unwrap();
        let mut reference = Vec::new();
        pipeline.rebuild_canvas(&gpu);
        reference.push(crate::io::output::read_canvas_image(&gpu).unwrap());
        writer
            .write_frame(pipeline.shapes.iter().map(|s| (s.id, s.params)))
            .unwrap();
        pipeline.frame_index = 1;
        for s in &mut pipeline.shapes {
            s.prev_params = s.params;
            s.params.x = (s.params.x + 5.0).min(31.0);
            s.params.rotation += 0.1;
        }
        pipeline.record_placed_shape(candidates[2]);
        pipeline.render_interpolated_frame(&gpu, 0.5);
        reference.push(crate::io::output::read_canvas_image(&gpu).unwrap());
        writer
            .write_frame(pipeline.interpolated_shapes(0.5))
            .unwrap();
        pipeline.rebuild_canvas(&gpu);
        reference.push(crate::io::output::read_canvas_image(&gpu).unwrap());
        writer
            .write_frame(pipeline.shapes.iter().map(|s| (s.id, s.params)))
            .unwrap();
        let folder = writer.finish().unwrap();
        let (_, mut reader) = crate::io::scene::SceneReader::open(&folder).unwrap();
        let mut index = 0;
        while let Some(frame) = reader.next_frame() {
            gpu.clear_canvas();
            for (_, shape) in frame.unwrap() {
                gpu.composite_shape(&shape);
            }
            let canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
            // Positions are stored to 1/64 px, so edge texels may differ.
            let differing = canvas
                .pixels()
                .zip(reference[index].pixels())
                .filter(|(a, b)| a.0.iter().zip(b.0).any(|(x, y)| x.abs_diff(y) > 2))
                .count();
            assert!(differing <= 8, "frame {index}: {differing} pixels differ");
            index += 1;
        }
        assert_eq!(index, reference.len());
    }

    #[test]
    #[ignore = "requires GPU; creates a settings UI preview in target/"]
    fn render_settings_preview() {
        let temp = tempfile::tempdir().unwrap();
        crate::io::media_loader::ensure_directories(temp.path()).unwrap();
        let icon =
            image::load_from_memory(include_bytes!("../../assets/teekasfigure.png")).unwrap();
        icon.save(temp.path().join("input_media/Мозаика.png"))
            .unwrap();
        icon.save(temp.path().join("raw_shapes/Пейзаж.png"))
            .unwrap();
        for index in 0..5 {
            let img = image::RgbImage::from_fn(144, 96, |x, y| {
                image::Rgb([
                    (x + index * 35) as u8,
                    (y * 2 + index * 15) as u8,
                    (190 - index * 25) as u8,
                ])
            });
            img.save(
                temp.path()
                    .join(format!("raw_shapes/Фото {}.png", index + 1)),
            )
            .unwrap();
        }
        crate::io::shape_conversion::convert_folder(
            &temp.path().join("raw_shapes"),
            &temp.path().join("input_shapes"),
            128,
        )
        .unwrap();
        let settings = Settings {
            batch_size: 5000,
            num_generations: 5_000_000,
            max_texture_size: 1200,
            ..Settings::default()
        };
        let mut screen = crate::ui::SettingsScreen::new(
            temp.path(),
            settings.clone(),
            crate::ui::Language::Russian,
        );
        screen.active_gpu = "GPU selected by WGPU · Vulkan / DX12".into();
        let gpu = GpuContext::new(
            &vec![0; 1000 * 1000 * 4],
            (1000, 1000),
            &[ShapeLayer {
                pixels: vec![255; 128 * 128 * 4],
            }],
            &settings,
        )
        .unwrap();
        let ctx = egui::Context::default();
        let mut renderer =
            egui_wgpu::Renderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm, None, 1, false);
        let mut form = crate::ui::frame_set_form::FrameSetForm::default();
        form.open = true;
        form.video = Some(temp.path().join("Видео для набора.mp4"));
        for iteration in 0..12 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1000.0, 1000.0),
                )),
                ..Default::default()
            };
            let output = ctx.run(input, |ctx| {
                screen.render(ctx);
                if iteration >= 8 {
                    form.show(ctx, crate::ui::Language::Russian, false, temp.path(), 128);
                }
            });
            let jobs = ctx.tessellate(output.shapes, 1.0);
            let descriptor = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [1000, 1000],
                pixels_per_point: 1.0,
            };
            for (id, delta) in &output.textures_delta.set {
                renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
            }
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.update_buffers(&gpu.device, &gpu.queue, &mut encoder, &jobs, &descriptor);
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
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
                renderer.render(&mut pass.forget_lifetime(), &jobs, &descriptor);
            }
            gpu.queue.submit(Some(encoder.finish()));
            std::thread::sleep(std::time::Duration::from_millis(40));
            if iteration == 7 {
                crate::io::output::read_canvas_image(&gpu)
                    .unwrap()
                    .save("target/settings-preview.png")
                    .unwrap();
            }
        }
        crate::io::output::read_canvas_image(&gpu)
            .unwrap()
            .save("target/frame-set-preview.png")
            .unwrap();
        assert_eq!(screen.settings.batch_size, 5000);
        assert_eq!(screen.settings.num_generations, 5_000_000);
    }

    #[test]
    #[ignore = "requires a real GPU; run explicitly"]
    fn gpu_chunked_evaluation_and_long_run_cancellation() {
        let settings = Settings {
            batch_size: 1100,
            shape_resolution: 16,
            max_texture_size: 32,
            num_generations: 5_000_000,
            use_min_improvement: false,
            ..Settings::default()
        };
        let gpu = Arc::new(
            GpuContext::new(
                &vec![255; 32 * 32 * 4],
                (32, 32),
                &[ShapeLayer {
                    pixels: vec![255; 16 * 16 * 4],
                }],
                &settings,
            )
            .unwrap(),
        );
        let mut generator = crate::algorithm::CandidateGenerator::new(
            settings.clone(),
            vec![255; 32 * 32 * 4],
            (32, 32),
        );
        let candidates = generator.generate_batch(2300, (32, 32), 1);
        let scores = gpu.evaluate_candidates(&candidates);
        assert_eq!(scores.len(), candidates.len());
        assert!(scores.iter().all(|s| s.is_finite()));
        for index in [0, 1099, 1100, 2299] {
            let single = gpu.evaluate_candidates(&candidates[index..index + 1]);
            assert!((single[0] - scores[index]).abs() < 0.01);
        }
        gpu.composite_shape(&candidates[0]);
        assert!(crate::io::output::read_canvas_image(&gpu)
            .unwrap()
            .pixels()
            .all(|p| p[3] == 255));
        let video_settings = Settings {
            batch_size: 8,
            num_generations: 2,
            mutations_per_shape: 1100,
            max_shapes: 2,
            ..settings.clone()
        };
        let mut pipeline = crate::algorithm::VideoPipeline::new();
        pipeline.record_placed_shape(candidates[0]);
        pipeline.adapt_to_new_frame(&gpu, &mut generator, &video_settings, &[]);
        pipeline.grow_population(&gpu, &mut generator, &video_settings);
        pipeline.render_interpolated_frame(&gpu, 0.5);
        let control = gpu.control.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let work_gpu = gpu.clone();
        let worker = std::thread::spawn(move || {
            let mut climber = crate::algorithm::HillClimber::new();
            climber.step(&work_gpu, &mut generator, &settings);
            tx.send(()).unwrap();
        });
        let deadline = std::time::Instant::now();
        while control.generations.load(Ordering::Relaxed) == 0 {
            assert!(deadline.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        control.paused.store(true, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(100));
        let paused = control.generations.load(Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(paused, control.generations.load(Ordering::Relaxed));
        control.cancelled.store(true, Ordering::Relaxed);
        rx.recv_timeout(std::time::Duration::from_secs(3))
            .expect("Cancellation should interrupt millions of generations, even while paused");
        worker.join().unwrap();
    }
    #[test]
    #[ignore = "GPU diagnostic benchmark; run in release mode"]
    fn benchmark_evaluation_readback() {
        let settings = Settings {
            batch_size: 2000,
            shape_resolution: 128,
            max_texture_size: 512,
            scale_min: 0.15,
            scale_max: 8.0,
            use_original_colors: true,
            num_generations: 10,
            ..Settings::default()
        };
        let gpu = GpuContext::new(
            &vec![220; 512 * 512 * 4],
            (512, 512),
            &[ShapeLayer {
                pixels: vec![255; 128 * 128 * 4],
            }],
            &settings,
        )
        .unwrap();
        let mut generator = crate::algorithm::CandidateGenerator::new(
            settings.clone(),
            vec![220; 512 * 512 * 4],
            (512, 512),
        );
        let candidates = generator.generate_batch(2000, (512, 512), 1);
        let reference = gpu.evaluate_candidates(&candidates);
        for (label, chunk) in [
            ("256-candidate chunks", 256),
            ("Full buffer", gpu.batch_size as usize),
        ] {
            let start = std::time::Instant::now();
            let mut scores = Vec::new();
            for _ in 0..4 {
                scores.clear();
                for part in candidates.chunks(chunk) {
                    gpu.dispatch_mse_evaluation(part);
                    scores.extend(gpu.read_fitness_scores());
                }
            }
            eprintln!(
                "{label}: {:.1} ms / 2000 candidates, {:.0} candidates/s",
                start.elapsed().as_secs_f64() * 250.0,
                8000.0 / start.elapsed().as_secs_f64()
            );
            for (a, b) in scores.iter().zip(&reference) {
                assert!((a - b).abs() < 0.1);
            }
        }
        let mut climber = crate::algorithm::HillClimber::new();
        let start = std::time::Instant::now();
        for _ in 0..4 {
            gpu.evaluate_candidates(&candidates);
        }
        eprintln!(
            "Optimized evaluation: {:.1} ms / 2000 candidates, {:.0} candidates/s",
            start.elapsed().as_secs_f64() * 250.0,
            8000.0 / start.elapsed().as_secs_f64()
        );
        for _ in 0..3 {
            climber.step(&gpu, &mut generator, &settings);
        }
        assert!(climber.placed_shapes > 0);
        let canvas = crate::io::output::read_canvas_image(&gpu).unwrap();
        assert!(canvas.pixels().any(|p| p[0] > 20));
        eprintln!("Visible shapes verified: {}", climber.placed_shapes);
    }

    #[test]
    #[ignore = "requires GPU; dumps composite.wgsl and mse_eval.wgsl reference fixture for ml/tests/test_wgsl_parity.py"]
    fn dump_wgsl_parity_fixture() {
        use std::path::PathBuf;

        let out_dir = PathBuf::from(
            std::env::var("MOBPAINTER_PARITY_DIR")
                .unwrap_or_else(|_| "ml/artifacts/wgsl_parity".to_string()),
        );
        std::fs::create_dir_all(&out_dir).unwrap();

        let raw_dir = PathBuf::from(
            "minecraft/mob-exporter/run/teekasfigure_exports/mobs_top_20261120_195419_277/raw_shapes",
        );
        let shape_res = 128u32;
        let (layers, sources) =
            crate::io::shape_preprocessor::load_with_sources(&raw_dir, shape_res, true, 2048)
                .expect("load 275 mob set");
        assert_eq!(layers.len(), 275, "expected 275 mob brushes");

        // Pick diverse brushes: plain, dyed, natural variant, two-tone tropical fish
        let find = |pred: fn(&str) -> bool| -> usize {
            sources
                .iter()
                .position(|p| pred(p.file_stem().and_then(|s| s.to_str()).unwrap_or("")))
                .expect("matching brush")
        };
        let idx_plain = find(|s| !s.contains("__dye_") && !s.contains("__variant_") && !s.contains("__pattern_"));
        let idx_dyed = find(|s| s.contains("__dye_"));
        let idx_variant = find(|s| s.contains("__variant_") && !s.contains("__dye_"));
        let idx_fish = find(|s| s.contains("__pattern_"));

        // Save exact preprocessed RGBA8 of these 4 brushes (to verify loader + isolate shader parity)
        let selected_indices = [idx_plain, idx_dyed, idx_variant, idx_fish];
        for &idx in &selected_indices {
            let img = image::RgbaImage::from_raw(shape_res, shape_res, layers[idx].pixels.clone())
                .unwrap();
            img.save(out_dir.join(format!("brush_{idx}.png"))).unwrap();
        }

        // Deterministic colorful 160x128 target
        let (w, h) = (160u32, 128u32);
        let mut target = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                target[i] = ((x * 255) / (w - 1)) as u8;
                target[i + 1] = ((y * 255) / (h - 1)) as u8;
                target[i + 2] = (((x + y * 2) * 3) % 256) as u8;
                target[i + 3] = 255;
            }
        }
        image::RgbaImage::from_raw(w, h, target.clone())
            .unwrap()
            .save(out_dir.join("target.png"))
            .unwrap();

        let candidates = vec![
            // 0: plain mob, original color, rotated, sub-pixel center
            CandidateParams {
                shape_index: idx_plain as u32,
                x: 52.3,
                y: 48.7,
                rotation: 0.73,
                scale: 0.55,
                scale_y: 0.55,
                r: 1.0,
                g: 1.0,
                b: 1.0,
                alpha: 1.0,
                use_original_color: 1.0,
                hue_shift: 0.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                cover_layer: 0.0,
                pattern_color: 0,
            },
            // 1: dyed mob, partial opacity, negative rotation, non-uniform scale
            CandidateParams {
                shape_index: idx_dyed as u32,
                x: 108.6,
                y: 66.2,
                rotation: -1.42,
                scale: 0.65,
                scale_y: 0.45,
                r: 1.0,
                g: 1.0,
                b: 1.0,
                alpha: 0.72,
                use_original_color: 1.0,
                hue_shift: 0.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                cover_layer: 0.0,
                pattern_color: 0,
            },
            // 2: two-tone tropical fish (orange body 0xF9801D, blue pattern 0x3C44AA)
            CandidateParams {
                shape_index: idx_fish as u32,
                x: 80.5,
                y: 84.5,
                rotation: 2.15,
                scale: 0.70,
                scale_y: 0.70,
                r: 249.0 / 255.0,
                g: 128.0 / 255.0,
                b: 29.0 / 255.0,
                alpha: 1.0,
                use_original_color: 2.0,
                hue_shift: 0.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                cover_layer: 0.0,
                pattern_color: 0x3C44AA,
            },
            // 3: natural variant with non-neutral HSV evolution, partially out of bounds
            CandidateParams {
                shape_index: idx_variant as u32,
                x: 18.2,
                y: 102.8,
                rotation: -0.35,
                scale: 0.80,
                scale_y: 0.80,
                r: 1.0,
                g: 1.0,
                b: 1.0,
                alpha: 0.85,
                use_original_color: 1.0,
                hue_shift: 0.25,
                saturation_scale: 1.25,
                brightness_scale: 0.85,
                cover_layer: 0.0,
                pattern_color: 0,
            },
            // 4: tinted mode (use_original_color = 0.0)
            CandidateParams {
                shape_index: idx_plain as u32,
                x: 132.0,
                y: 30.0,
                rotation: 1.05,
                scale: 0.50,
                scale_y: 0.50,
                r: 0.25,
                g: 0.75,
                b: 0.55,
                alpha: 0.90,
                use_original_color: 0.0,
                hue_shift: 0.0,
                saturation_scale: 1.0,
                brightness_scale: 1.0,
                cover_layer: 0.0,
                pattern_color: 0,
            },
        ];

        // Evaluate mse_eval.wgsl under all 4 scoring modes on an initial canvas with 1 shape placed
        let scoring_modes = [
            ("rgb", false, false, 1.0f32),
            ("ycbcr_w1", true, false, 1.0f32),
            ("ycbcr_w6", true, false, 6.0f32),
            ("oklab_w2", false, true, 2.0f32),
        ];

        let mut fitness_by_mode = serde_json::Map::new();
        for (mode_name, perceptual, oklab, luma_w) in scoring_modes {
            let settings = Settings {
                batch_size: 64,
                shape_resolution: shape_res,
                max_texture_size: w.max(h),
                use_original_colors: true,
                perceptual_scoring: perceptual,
                oklab_scoring: oklab,
                luma_weight: luma_w,
                ..Settings::default()
            };
            let gpu = GpuContext::new(&target, (w, h), &layers, &settings).unwrap();
            gpu.clear_canvas();
            // Place candidate 0 first so canvas is non-black when scoring all candidates
            gpu.composite_shape(&candidates[0]);
            if mode_name == "ycbcr_w1" {
                let c0 = crate::io::output::read_canvas_image(&gpu).unwrap();
                c0.save(out_dir.join("canvas_after_0.png")).unwrap();
            }
            let scores = gpu.evaluate_candidates(&candidates);
            fitness_by_mode.insert(
                mode_name.to_string(),
                serde_json::json!({
                    "perceptual_scoring": perceptual,
                    "oklab_scoring": oklab,
                    "luma_weight": luma_w,
                    "scores": scores,
                }),
            );

            // Composite remaining candidates sequentially on the primary mode to verify multi-step compositing
            if mode_name == "ycbcr_w1" {
                for (step, c) in candidates.iter().enumerate().skip(1) {
                    gpu.composite_shape(c);
                    let img = crate::io::output::read_canvas_image(&gpu).unwrap();
                    img.save(out_dir.join(format!("canvas_after_{step}.png"))).unwrap();
                }
            }
        }

        let cand_json: Vec<serde_json::Value> = candidates
            .iter()
            .map(|c| {
                serde_json::json!({
                    "shape_index": c.shape_index,
                    "x": c.x,
                    "y": c.y,
                    "rotation": c.rotation,
                    "scale": c.scale,
                    "scale_y": c.scale_y,
                    "r": c.r,
                    "g": c.g,
                    "b": c.b,
                    "alpha": c.alpha,
                    "use_original_color": c.use_original_color,
                    "hue_shift": c.hue_shift,
                    "saturation_scale": c.saturation_scale,
                    "brightness_scale": c.brightness_scale,
                    "pattern_color": c.pattern_color,
                })
            })
            .collect();

        let source_stems: Vec<String> = sources
            .iter()
            .map(|p| p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string())
            .collect();

        let bv_settings = Settings {
            use_original_colors: true,
            ..Settings::default()
        };
        let rust_group_count =
            crate::algorithm::brush_variants::BrushVariants::load(&sources, &layers, &bv_settings)
                .map(|v| v.group_count())
                .unwrap_or(layers.len());

        let manifest = serde_json::json!({
            "canvas_width": w,
            "canvas_height": h,
            "shape_resolution": shape_res,
            "num_brushes": layers.len(),
            "num_groups": rust_group_count,
            "selected_indices": selected_indices,
            "source_stems": source_stems,
            "candidates": cand_json,
            "fitness_by_mode": fitness_by_mode,
        });
        std::fs::write(
            out_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
        eprintln!("Wrote WGSL parity fixture to {}", out_dir.display());
    }
}
