//! Offscreen GUI rendering on lavapipe for the command line and integration tests.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use anyhow::{Context, Result};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};

use crate::config::Config;
use crate::gui::gpu::GpuContext;
use crate::gui::{App, apply_theme};

/// An offscreen renderer using Mesa's lavapipe Vulkan adapter.
pub struct HeadlessRenderer {
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_renderer: EguiRenderer,
    texture: wgpu::Texture,
    width: u32,
    height: u32,
    step: u64,
}

impl HeadlessRenderer {
    /// Create an offscreen target. Returns an error if lavapipe is unavailable or the size is invalid.
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let gpu = GpuContext::new_headless()?;
        let max = gpu.device.limits().max_texture_dimension_2d;
        anyhow::ensure!(
            (1..=max).contains(&width) && (1..=max).contains(&height),
            "headless render dimensions must be in 1..={max}"
        );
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
        apply_theme(&egui_ctx);
        let egui_renderer = EguiRenderer::new(&gpu.device, format, RendererOptions::default());

        Ok(Self {
            gpu,
            egui_ctx,
            egui_renderer,
            texture,
            width,
            height,
            step: 0,
        })
    }

    /// Borrow the context for polling background work between render steps.
    pub fn egui_ctx(&self) -> &egui::Context {
        &self.egui_ctx
    }

    /// Step the headless app at 60 Hz and return the last frame as packed RGBA8 pixels.
    ///
    /// Returns an error if the app is windowed or the GPU readback fails.
    pub fn render_steps(&mut self, steps: u32, app: &mut App) -> Result<Vec<u8>> {
        anyhow::ensure!(app.headless, "offscreen rendering requires a headless app");
        for _ in 0..steps.max(1) {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(self.width as f32, self.height as f32),
                )),
                time: Some(self.step as f64 / 60.0),
                ..Default::default()
            };
            self.step += 1;
            let mut full_output = app.frame(&self.egui_ctx, raw_input);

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

fn readback_rgba8_texture(
    gpu: &GpuContext,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("clamp-readback-staging"),
        size: u64::from(padded_bpr) * u64::from(height),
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
        out.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}

/// Write a packed RGBA8 frame to a PNG file. Returns an error if creation or encoding fails.
pub fn write_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let file = File::create_new(path).with_context(|| format!("create PNG {}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().context("write PNG header")?;
    writer.write_image_data(rgba).context("write PNG data")?;
    writer.finish().context("finish PNG")
}

/// Render the initial GUI offscreen and return its state dump, optionally writing a PNG.
pub fn run(cfg: Config, steps: u32, png_path: Option<&Path>) -> Result<String> {
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 800;

    let mut app = App::new(cfg, true);
    let mut renderer = HeadlessRenderer::new(WIDTH, HEIGHT)?;
    let pixels = renderer.render_steps(steps, &mut app)?;
    if let Some(path) = png_path {
        write_rgba8_png(path, WIDTH, HEIGHT, &pixels)?;
    }
    Ok(app.state_dump())
}
