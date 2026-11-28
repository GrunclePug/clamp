//! Headless `egui-wgpu` verification on software Vulkan (`lavapipe`) covering all workspace
//! modes, interactive timeline rendering, and live preview frame decoding.

#![cfg(feature = "gui")]

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use image::{DynamicImage, ImageFormat as ImgFmt, Rgba, RgbaImage};
use tempfile::TempDir;

use clamp::archive::pack_archive;
use clamp::config::{ArchiveFormat, Config, ImageFormat};
use clamp::gui::gpu::GpuContext;
use clamp::gui::{ClampApp, WorkspaceMode, apply_theme};

struct HeadlessEguiRenderer {
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_renderer: EguiRenderer,
    texture: wgpu::Texture,
    width: u32,
    height: u32,
}

impl HeadlessEguiRenderer {
    fn new(width: u32, height: u32, force_fallback: bool) -> Result<Self> {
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
        apply_theme(&egui_ctx);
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

    fn egui_ctx(&self) -> &egui::Context {
        &self.egui_ctx
    }

    fn render_steps<F>(&mut self, steps: usize, mut ui_fn: F) -> Result<Vec<u8>>
    where
        F: FnMut(&mut egui::Ui),
    {
        for step in 0..steps.max(1) {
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

fn write_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let file = File::create(path).with_context(|| format!("create PNG {}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().context("write PNG header")?;
    writer.write_image_data(rgba).context("write PNG data")?;
    Ok(())
}

fn gen_video(path: &Path) {
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
        ])
        .arg(path)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success());
}

fn pixel_checksum(rgba: &[u8]) -> u64 {
    let mut acc = 0_u64;
    for (i, &b) in rgba.iter().enumerate() {
        acc = acc.wrapping_add(u64::from(b).wrapping_mul((i as u64 & 0xFF) + 1));
    }
    acc
}

#[test]
fn headless_lavapipe_renders_all_workspace_modes_and_preview_timeline() {
    let dir = TempDir::new().unwrap();
    let video_path = dir.path().join("sample.mp4");
    gen_video(&video_path);

    // Prepare a small zip archive for Extract mode and a folder for Pack mode.
    let pack_dir = dir.path().join("bundle");
    fs::create_dir_all(&pack_dir).unwrap();
    fs::write(pack_dir.join("notes.txt"), b"clamp headless gui test\n").unwrap();
    let archive_path = dir.path().join("bundle.zip");
    let cancel = Arc::new(AtomicBool::new(false));
    pack_archive(
        std::slice::from_ref(&pack_dir),
        &archive_path,
        ArchiveFormat::Zip,
        6,
        false,
        &cancel,
        |_| {},
    )
    .unwrap();

    let mut renderer = HeadlessEguiRenderer::new(1280, 800, true).expect("init lavapipe renderer");
    let mut app = ClampApp::new(Config::default(), true);

    // 1. Empty initial Media workspace.
    let px_empty = renderer
        .render_steps(3, |ui| app.build_ui(ui))
        .expect("render empty workspace");
    let png_empty = dir.path().join("01_empty.png");
    write_rgba8_png(&png_empty, 1280, 800, &px_empty).unwrap();
    assert!(fs::metadata(&png_empty).unwrap().len() > 2_000);

    // 2. Loaded Media workspace with timeline filmstrip + waveform + scrub frame + live trim recalculation.
    app.open_path(video_path.clone());
    let deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < deadline {
        let ctx = renderer.egui_ctx().clone();
        app.poll_background(&ctx);
        if app.media.preview_texture.is_some()
            && !app.media.timeline.waveform.is_empty()
            && app.media.timeline.filmstrip.iter().any(Option::is_some)
        {
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }
    assert!(
        app.media.preview_texture.is_some(),
        "expected initial scrub frame texture"
    );
    assert!(
        !app.media.timeline.waveform.is_empty(),
        "expected extracted waveform buckets"
    );

    // Verify live trim recalculation + playback frames in headless monotonic clock mode.
    app.media.timeline.trim_start = 1.0;
    app.media.timeline.trim_end = 3.0;
    app.media.plan_dirty = true;
    app.toggle_playback();
    thread::sleep(Duration::from_millis(200));
    {
        let ctx = renderer.egui_ctx().clone();
        app.poll_background(&ctx);
    }
    app.preview.stop_playback();

    let px_media = renderer
        .render_steps(3, |ui| app.build_ui(ui))
        .expect("render media workspace");
    let png_media = dir.path().join("02_media.png");
    write_rgba8_png(&png_media, 1280, 800, &px_media).unwrap();
    let dump_media = app.state_dump();
    assert!(dump_media.contains("media_loaded=true"));
    assert!(dump_media.contains("media_plan_ok=true"));

    // 3. Archive Pack workspace.
    app.open_path(pack_dir.clone());
    assert_eq!(app.mode, WorkspaceMode::ArchivePack);
    let px_pack = renderer
        .render_steps(3, |ui| app.build_ui(ui))
        .expect("render pack workspace");
    let png_pack = dir.path().join("03_pack.png");
    write_rgba8_png(&png_pack, 1280, 800, &px_pack).unwrap();

    // 4. Archive Extract workspace.
    app.open_path(archive_path.clone());
    assert_eq!(app.mode, WorkspaceMode::ArchiveExtract);
    let px_extract = renderer
        .render_steps(3, |ui| app.build_ui(ui))
        .expect("render extract workspace");
    let png_extract = dir.path().join("04_extract.png");
    write_rgba8_png(&png_extract, 1280, 800, &px_extract).unwrap();

    // Ensure all 4 rendered frames are distinct, non-blank renders.
    let c1 = pixel_checksum(&px_empty);
    let c2 = pixel_checksum(&px_media);
    let c3 = pixel_checksum(&px_pack);
    let c4 = pixel_checksum(&px_extract);
    assert_ne!(c1, c2, "empty and media renders must differ");
    assert_ne!(c2, c3, "media and pack renders must differ");
    assert_ne!(c3, c4, "pack and extract renders must differ");

    app.shutdown();
}

#[test]
fn gui_auto_output_path_tracks_format_and_wake_callback_fires() {
    let dir = TempDir::new().unwrap();
    let jpg_path = dir.path().join("photo.jpg");
    let mut img = RgbaImage::new(64, 64);
    for p in img.pixels_mut() {
        *p = Rgba([120, 180, 220, 255]);
    }
    DynamicImage::ImageRgba8(img)
        .to_rgb8()
        .save_with_format(&jpg_path, ImgFmt::Jpeg)
        .unwrap();

    let cfg = Config::default();
    let mut app = ClampApp::new(cfg.clone(), true);
    let wakes = Arc::new(AtomicUsize::new(0));
    let wakes_cb = Arc::clone(&wakes);
    app.set_wake_callback(Arc::new(move || {
        wakes_cb.fetch_add(1, Ordering::Relaxed);
    }));

    app.open_path(jpg_path);
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && wakes.load(Ordering::Relaxed) == 0 {
        thread::sleep(Duration::from_millis(15));
    }
    assert!(
        wakes.load(Ordering::Relaxed) > 0,
        "background still-image preview load must fire the wake callback"
    );
    assert!(
        app.media.output_path_text.ends_with(".jpg"),
        "initial auto output path should end with .jpg, got {}",
        app.media.output_path_text
    );

    // Changing format updates the auto-derived output path extension.
    app.media.image_format = Some(ImageFormat::Webp);
    app.media.recompute_plan(&cfg);
    assert!(
        app.media.output_path_text.ends_with(".webp"),
        "switching image format should update auto output path to .webp, got {}",
        app.media.output_path_text
    );

    // Pinning a custom path keeps it untouched across further format changes.
    let custom = dir.path().join("custom_name.webp");
    app.media.output_path_text = custom.to_string_lossy().into_owned();
    app.media.output_path_custom = true;
    app.media.image_format = Some(ImageFormat::Png);
    app.media.recompute_plan(&cfg);
    assert_eq!(app.media.output_path_text, custom.to_string_lossy());

    app.shutdown();
}
