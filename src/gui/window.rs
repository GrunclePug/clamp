//! `winit 0.30` windowed application host for `clamp` using `egui-wgpu` and idle-friendly scheduling.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use egui::ViewportId;
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::config::Config;
use crate::gui::gpu::GpuContext;
use crate::gui::{ClampApp, apply_theme};

struct WindowGfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: EguiRenderer,
}

struct WindowHost {
    app: ClampApp,
    gfx: Option<WindowGfx>,
    init_error: Option<anyhow::Error>,
    force_fallback: bool,
}

impl WindowHost {
    fn render_frame(&mut self) {
        let Some(gfx) = &mut self.gfx else { return };
        let w = gfx.surface_config.width.max(1);
        let h = gfx.surface_config.height.max(1);

        let ctx = gfx.egui_ctx.clone();
        self.app.poll_background(&ctx);

        let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
        let mut full_output = ctx.run_ui(raw_input, |ui| {
            self.app.build_ui(ui);
        });

        gfx.egui_state
            .handle_platform_output(&gfx.window, full_output.platform_output);

        // Apply texture uploads unconditionally before surface acquisition so epaint's
        // TexturesDelta is never dropped unapplied if a swapchain frame is skipped.
        for (id, deltas) in full_output.textures_delta.set.drain() {
            for delta in &deltas {
                gfx.egui_renderer
                    .update_texture(&gfx.gpu.device, &gfx.gpu.queue, id, delta);
            }
        }
        let textures_to_free: Vec<_> = full_output.textures_delta.free.drain().collect();

        let frame = match gfx.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gfx.surface.configure(&gfx.gpu.device, &gfx.surface_config);
                for id in &textures_to_free {
                    gfx.egui_renderer.free_texture(id);
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => {
                for id in &textures_to_free {
                    gfx.egui_renderer.free_texture(id);
                }
                return;
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = gfx
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clamp-frame-enc"),
            });

        let screen_desc = ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: full_output.pixels_per_point,
        };
        let paint_jobs = gfx
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let extra_cmds = gfx.egui_renderer.update_buffers(
            &gfx.gpu.device,
            &gfx.gpu.queue,
            &mut enc,
            &paint_jobs,
            &screen_desc,
        );
        {
            let mut rpass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clamp-egui-pass"),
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
            gfx.egui_renderer
                .render(&mut rpass, &paint_jobs, &screen_desc);
        }
        for id in &textures_to_free {
            gfx.egui_renderer.free_texture(id);
        }

        let mut submits = extra_cmds;
        submits.push(enc.finish());
        gfx.gpu.queue.submit(submits);
        gfx.gpu.queue.present(frame);
    }
}

impl ApplicationHandler<()> for WindowHost {
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: ()) {
        if let Some(gfx) = &self.gfx {
            gfx.window.request_redraw();
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let init_res = (|| -> Result<WindowGfx> {
            let attrs = Window::default_attributes()
                .with_title("clamp")
                .with_inner_size(LogicalSize::new(1240_u32, 780_u32));
            let window = Arc::new(
                event_loop
                    .create_window(attrs)
                    .context("create clamp window")?,
            );

            let display = event_loop.owned_display_handle();
            let mut inst_desc =
                wgpu::InstanceDescriptor::new_with_display_handle(Box::new(display));
            inst_desc.backends = wgpu::Backends::VULKAN;
            let instance = wgpu::Instance::new(inst_desc);
            let surface = instance
                .create_surface(Arc::clone(&window))
                .context("create wgpu surface")?;
            let gpu = match GpuContext::new_for_surface(
                instance.clone(),
                &surface,
                self.force_fallback,
            ) {
                Ok(g) => g,
                Err(_) if !self.force_fallback => {
                    GpuContext::new_for_surface(instance, &surface, true)?
                }
                Err(e) => return Err(e),
            };

            let size = window.inner_size();
            let w = size.width.max(1);
            let h = size.height.max(1);
            let caps = surface.get_capabilities(&gpu.adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(wgpu::TextureFormat::is_srgb)
                .unwrap_or(caps.formats[0]);
            let surface_config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                width: w,
                height: h,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
            };
            surface.configure(&gpu.device, &surface_config);

            let egui_ctx = egui::Context::default();
            apply_theme(&egui_ctx);
            let egui_state = egui_winit::State::new(
                egui_ctx.clone(),
                ViewportId::ROOT,
                event_loop,
                Some(window.scale_factor() as f32),
                None,
                None,
            );
            let egui_renderer = EguiRenderer::new(&gpu.device, format, RendererOptions::default());

            Ok(WindowGfx {
                window,
                surface,
                surface_config,
                gpu,
                egui_ctx,
                egui_state,
                egui_renderer,
            })
        })();

        match init_res {
            Ok(gfx) => {
                gfx.window.request_redraw();
                self.gfx = Some(gfx);
            }
            Err(e) => {
                self.init_error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let mut wants_kb = false;
        let mut request_redraw = false;

        if let Some(gfx) = &mut self.gfx {
            let resp = gfx.egui_state.on_window_event(&gfx.window, &event);
            if resp.repaint {
                request_redraw = true;
            }
            wants_kb = gfx.egui_ctx.egui_wants_keyboard_input();
        }

        match event {
            WindowEvent::CloseRequested => {
                self.app.shutdown();
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gfx) = &mut self.gfx
                    && new_size.width > 0
                    && new_size.height > 0
                {
                    gfx.surface_config.width = new_size.width;
                    gfx.surface_config.height = new_size.height;
                    gfx.surface.configure(&gfx.gpu.device, &gfx.surface_config);
                    request_redraw = true;
                }
            }
            WindowEvent::DroppedFile(path) => {
                self.app.open_path(path);
                request_redraw = true;
            }
            WindowEvent::KeyboardInput { event, .. }
                if !wants_kb
                    && event.state == ElementState::Pressed
                    && let PhysicalKey::Code(code) = event.physical_key =>
            {
                match code {
                    KeyCode::Space => {
                        self.app.toggle_playback();
                        request_redraw = true;
                    }
                    KeyCode::KeyI => {
                        self.app.set_trim_in_at_playhead();
                        request_redraw = true;
                    }
                    KeyCode::KeyO => {
                        self.app.set_trim_out_at_playhead();
                        request_redraw = true;
                    }
                    KeyCode::ArrowLeft => {
                        self.app.step_playhead(-1.0);
                        request_redraw = true;
                    }
                    KeyCode::ArrowRight => {
                        self.app.step_playhead(1.0);
                        request_redraw = true;
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }

        if request_redraw && let Some(gfx) = &self.gfx {
            gfx.window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.app.needs_active_poll() {
            // Active playback / background job: wake at ~60 Hz without busy spinning.
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(16),
            ));
            if let Some(gfx) = &self.gfx {
                gfx.window.request_redraw();
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

/// Launch the interactive `clamp` desktop window.
pub fn run_gui(cfg: Config, initial_path: Option<PathBuf>) -> Result<()> {
    let force_fallback = std::env::var("CLAMP_FORCE_FALLBACK")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let event_loop = EventLoop::<()>::with_user_event()
        .build()
        .context("create winit event loop")?;
    let proxy = event_loop.create_proxy();

    let mut app = ClampApp::new(cfg, false);
    app.set_wake_callback(Arc::new(move || {
        let _ = proxy.send_event(());
    }));
    if let Some(path) = initial_path {
        app.open_path(path);
    }

    let mut host = WindowHost {
        app,
        gfx: None,
        init_error: None,
        force_fallback,
    };
    event_loop
        .run_app(&mut host)
        .context("run winit event loop")?;
    if let Some(err) = host.init_error {
        return Err(err);
    }
    Ok(())
}
