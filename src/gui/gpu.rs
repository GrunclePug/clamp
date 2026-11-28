//! Pure-safe Vulkan `wgpu` context supporting both windowed `winit` surfaces and headless
//! `lavapipe` offscreen PNG snapshots for automated GUI verification.

use std::fs::File;
use std::future::Future;
use std::io::BufWriter;
use std::path::Path;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use anyhow::{Context as _, Result};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};

/// Zero-dependency pure-safe `block_on` for synchronous `wgpu` initialization.
pub fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWaker(Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => thread::park(),
        }
    }
}

/// Shared Vulkan `wgpu` runtime objects.
pub struct GpuContext {
    /// Vulkan instance.
    pub instance: wgpu::Instance,
    /// Selected Vulkan adapter.
    pub adapter: wgpu::Adapter,
    /// Logical GPU device.
    pub device: wgpu::Device,
    /// Command queue.
    pub queue: wgpu::Queue,
    /// Adapter description (hardware GPU or lavapipe).
    pub adapter_info: wgpu::AdapterInfo,
}

impl GpuContext {
    /// Create a headless Vulkan context (`force_fallback = true` selects software `lavapipe`).
    pub fn new_headless(force_fallback: bool) -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        Self::from_instance(instance, None, force_fallback)
    }

    /// Create a Vulkan context compatible with an existing `winit` window surface.
    pub fn new_for_surface(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
        force_fallback: bool,
    ) -> Result<Self> {
        Self::from_instance(instance, Some(surface), force_fallback)
    }

    fn from_instance(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
        force_fallback: bool,
    ) -> Result<Self> {
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: if force_fallback {
                wgpu::PowerPreference::LowPower
            } else {
                wgpu::PowerPreference::HighPerformance
            },
            force_fallback_adapter: force_fallback,
            compatible_surface,
            apply_limit_buckets: false,
        }))
        .with_context(|| {
            if force_fallback {
                "request software Vulkan adapter (lavapipe)"
            } else {
                "request Vulkan GPU adapter"
            }
        })?;

        let adapter_info = adapter.get_info();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("clamp-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .context("request wgpu device")?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
        })
    }

    /// Block until all submitted GPU commands complete.
    pub fn wait_idle(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll wgpu device")?;
        Ok(())
    }
}

/// Offscreen `egui-wgpu` renderer for headless UI snapshot testing on `lavapipe`.
pub struct HeadlessEguiRenderer {
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_renderer: EguiRenderer,
    texture: wgpu::Texture,
    width: u32,
    height: u32,
}

impl HeadlessEguiRenderer {
    /// Initialize an offscreen `egui-wgpu` renderer targeting a `width x height` RGBA8 texture.
    pub fn new(width: u32, height: u32, force_fallback: bool) -> Result<Self> {
        let gpu = GpuContext::new_headless(force_fallback)?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("clamp-headless-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let egui_ctx = egui::Context::default();
        super::apply_theme(&egui_ctx);
        let egui_renderer = EguiRenderer::new(&gpu.device, format, RendererOptions::default());

        Ok(Self {
            gpu,
            egui_ctx,
            egui_renderer,
            texture,
            width,
            height,
        })
    }

    /// Adapter name reported by Vulkan (e.g. `llvmpipe` on lavapipe).
    pub fn adapter_name(&self) -> &str {
        &self.gpu.adapter_info.name
    }

    /// Borrow the underlying [`egui::Context`].
    pub fn egui_ctx(&self) -> &egui::Context {
        &self.egui_ctx
    }

    /// Run `ui_fn` for `steps` frames and read back the final RGBA8 pixels.
    pub fn render_steps<F>(&mut self, steps: usize, mut ui_fn: F) -> Result<Vec<u8>>
    where
        F: FnMut(&mut egui::Ui),
    {
        let total = steps.max(1);
        for step in 0..total {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(self.width as f32, self.height as f32),
                )),
                time: Some(step as f64 / 60.0),
                ..Default::default()
            };
            let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
                ui_fn(ui);
            });

            let view = self
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut enc = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("clamp-headless-enc"),
                });

            let screen_desc = ScreenDescriptor {
                size_in_pixels: [self.width, self.height],
                pixels_per_point: full_output.pixels_per_point,
            };
            for (id, deltas) in full_output.textures_delta.set.drain() {
                for delta in &deltas {
                    self.egui_renderer
                        .update_texture(&self.gpu.device, &self.gpu.queue, id, delta);
                }
            }
            let paint_jobs = self
                .egui_ctx
                .tessellate(full_output.shapes, full_output.pixels_per_point);
            let extra_cmds = self.egui_renderer.update_buffers(
                &self.gpu.device,
                &self.gpu.queue,
                &mut enc,
                &paint_jobs,
                &screen_desc,
            );
            {
                let mut rpass = enc
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clamp-headless-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.055,
                                    g: 0.062,
                                    b: 0.082,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    })
                    .forget_lifetime();
                self.egui_renderer
                    .render(&mut rpass, &paint_jobs, &screen_desc);
            }
            for id in full_output.textures_delta.free.drain() {
                self.egui_renderer.free_texture(&id);
            }
            let mut submits = extra_cmds;
            submits.push(enc.finish());
            self.gpu.queue.submit(submits);
        }

        readback_rgba8_texture(&self.gpu, &self.texture, self.width, self.height)
    }
}

/// Read back an RGBA8 `wgpu::Texture` into tightly packed bytes.
pub fn readback_rgba8_texture(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let bpp = 4_u32;
    let unpadded_bpr = width * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let buf_size = u64::from(padded_bpr) * u64::from(height);

    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("clamp-readback-staging"),
        size: buf_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("clamp-readback-enc"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    gpu.wait_idle()?;
    rx.recv()
        .context("receive readback map")?
        .context("map readback staging buffer")?;

    let mapped = slice
        .get_mapped_range()
        .context("get mapped readback range")?;
    let mut out = Vec::with_capacity((unpadded_bpr * height) as usize);
    for row in 0..height as usize {
        let start = row * (padded_bpr as usize);
        let end = start + (unpadded_bpr as usize);
        out.extend_from_slice(&mapped[start..end]);
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}

/// Write tightly packed RGBA8 pixels to a PNG file.
pub fn write_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path).with_context(|| format!("create PNG {}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().context("write PNG header")?;
    writer.write_image_data(rgba).context("write PNG data")?;
    Ok(())
}
