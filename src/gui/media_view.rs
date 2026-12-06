//! Media workspace panel: preview canvas, timeline, presets, overrides, live plan readout, and job bar.

use std::path::PathBuf;
use std::time::Instant;

use egui::{Color32, CornerRadius, Frame, Margin, RichText, Stroke, TextureHandle, Vec2};

use crate::config::{AudioCodec, Config, HwBackend, ImageFormat, VideoCodec};
use crate::gui::timeline::{TimelineEvents, TimelineState};
use crate::plan::{CompressRequest, MediaPlan, format_plan_summary, plan_media};
use crate::probe::{MediaKind, ProbeResult, nearest_keyframe_before, probe_hw_encoder};
use crate::units::{BitsPerSec, Bytes, Fps, ResolutionSpec, Seconds};

/// Actions bubbled from the media panel up to [`crate::gui::App`].
#[derive(Debug, Default, PartialEq)]
pub struct MediaUiActions {
    /// Toggle play/pause.
    pub toggle_play: bool,
    /// Timeline positions and scrub intent for this frame.
    pub timeline: Option<TimelineEvents>,
    /// Edited workspace options.
    pub settings: Option<MediaSettings>,
    /// Whether a planning option changed.
    pub plan_changed: bool,
    /// Start encoding job with current plan and output path.
    pub start_encode: bool,
    /// Cancel active encoding job.
    pub cancel_job: bool,
    /// Open save-file dialog for output path.
    pub browse_output: bool,
    /// Open file dialog for media input.
    pub browse_input: bool,
    /// Volume or mute changed.
    pub audio_controls_changed: bool,
}

/// Interactive state for the Media workspace.
pub struct MediaWorkspace {
    /// Probed metadata of the currently loaded media file.
    pub probe: Option<ProbeResult>,
    /// Reusable GPU texture for preview playback / scrubbed frame / still image.
    pub preview_texture: Option<TextureHandle>,
    /// Pixel dimensions of the current preview texture.
    pub preview_dims: (u32, u32),
    /// Timeline state (filmstrip, waveform, trim handles, playhead).
    pub timeline: TimelineState,
    /// Pending debounced scrub timestamp + wall-clock deadline.
    pub pending_scrub: Option<(f64, Instant)>,

    /// Editable encoding and playback settings.
    pub settings: MediaSettings,

    /// Cached live plan computed from current controls.
    pub live_plan: Option<Result<MediaPlan, String>>,
    /// True when plan needs recomputation.
    pub plan_dirty: bool,
}

/// Editable Media workspace options.
#[derive(Clone, Debug, PartialEq)]
pub struct MediaSettings {
    /// Target size text input (e.g. `10MB`, `20MB`, or empty for unbudgeted).
    pub target_size_text: String,
    /// Output path text input.
    pub output_path_text: String,
    /// True once the user has manually edited or picked the output path.
    pub output_path_custom: bool,
    /// Allow overwriting existing destination file.
    pub overwrite_output: bool,
    /// Re-encode even if input already fits.
    pub force_encode: bool,
    /// Lossless `-c copy` toggle.
    pub lossless_copy: bool,
    /// Video codec override (`None` = use default).
    pub video_codec: Option<VideoCodec>,
    /// Resolution override text (e.g. `720p`, `1920x1080`, or empty = Auto).
    pub resolution_text: String,
    /// FPS pin text (empty = Auto).
    pub fps_text: String,
    /// Max FPS cap text (empty = Auto).
    pub max_fps_text: String,
    /// Enable hardware encoding.
    pub hw_encode: bool,
    /// Hardware backend preference.
    pub hw_backend: HwBackend,
    /// Audio codec override (`None` = default).
    pub audio_codec: Option<AudioCodec>,
    /// Audio bitrate override text (e.g. `96k`).
    pub audio_bitrate_text: String,
    /// Force mono audio.
    pub mono: bool,
    /// Strip audio stream.
    pub no_audio: bool,
    /// Image output format override.
    pub image_format: Option<ImageFormat>,
    /// Opt-in `--auto-format` for PNGs.
    pub auto_format: bool,
    /// Image quality floor (`10..=95`).
    pub quality_floor: u8,
    /// Keep EXIF/GPS metadata.
    pub keep_metadata: bool,
    /// Playback loop toggle.
    pub loop_trim: bool,
    /// Playback muted toggle.
    pub muted: bool,
    /// Playback volume (`0.0..=2.0`).
    pub volume: f32,
}

impl MediaWorkspace {
    /// Initialize empty media workspace from persisted config defaults.
    pub fn new(cfg: &Config) -> Self {
        Self {
            probe: None,
            preview_texture: None,
            preview_dims: (0, 0),
            timeline: TimelineState::default(),
            pending_scrub: None,
            settings: MediaSettings {
                target_size_text: "20MB".to_owned(),
                output_path_text: String::new(),
                output_path_custom: false,
                overwrite_output: false,
                force_encode: false,
                lossless_copy: false,
                video_codec: None,
                resolution_text: String::new(),
                fps_text: String::new(),
                max_fps_text: String::new(),
                hw_encode: cfg.defaults.hw_encode,
                hw_backend: cfg.defaults.hw_backend,
                audio_codec: None,
                audio_bitrate_text: String::new(),
                mono: false,
                no_audio: false,
                image_format: None,
                auto_format: false,
                quality_floor: cfg.defaults.image_quality_floor,
                keep_metadata: !cfg.defaults.strip_metadata,
                loop_trim: cfg.preview.loop_trim,
                muted: false,
                volume: cfg.preview.volume,
            },
            live_plan: None,
            plan_dirty: false,
        }
    }

    /// Populate state for a newly probed media file.
    pub fn set_loaded_probe(&mut self, probe: ProbeResult, cfg: &Config) {
        self.preview_texture = None;
        self.preview_dims = (0, 0);
        self.pending_scrub = None;
        self.settings.lossless_copy = false;
        self.settings.image_format = None;
        if let Some(dur) = probe.duration_secs {
            self.timeline.reset(dur, cfg.preview.filmstrip_frames);
        } else {
            self.timeline = TimelineState::default();
        }
        self.probe = Some(probe);
        self.settings.output_path_custom = false;
        self.settings.output_path_text.clear();
        self.plan_dirty = true;
        self.recompute_plan(cfg);
    }

    /// Build a [`CompressRequest`] from the current UI fields.
    pub fn build_request(&self) -> Result<CompressRequest, String> {
        let target_size = if self.settings.target_size_text.trim().is_empty() {
            None
        } else {
            Some(
                Bytes::parse(&self.settings.target_size_text)
                    .map_err(|e| format!("target size: {e}"))?,
            )
        };
        let resolution = if self.settings.resolution_text.trim().is_empty() {
            None
        } else {
            Some(
                ResolutionSpec::parse(&self.settings.resolution_text)
                    .map_err(|e| format!("resolution: {e}"))?,
            )
        };
        let fps = if self.settings.fps_text.trim().is_empty() {
            None
        } else {
            Some(
                self.settings
                    .fps_text
                    .parse::<Fps>()
                    .map_err(|e| format!("fps: {e}"))?,
            )
        };
        let max_fps = if self.settings.max_fps_text.trim().is_empty() {
            None
        } else {
            Some(
                self.settings
                    .max_fps_text
                    .parse::<Fps>()
                    .map_err(|e| format!("max fps: {e}"))?,
            )
        };
        let audio_bitrate = if self.settings.audio_bitrate_text.trim().is_empty() {
            None
        } else {
            Some(
                BitsPerSec::parse(&self.settings.audio_bitrate_text)
                    .map_err(|e| format!("audio bitrate: {e}"))?,
            )
        };

        let (start, end) = if self.probe.as_ref().and_then(|p| p.duration_secs).is_some()
            && self.timeline.is_trimmed()
        {
            (
                Some(Seconds(self.timeline.edit.trim_start)),
                Some(Seconds(self.timeline.edit.trim_end)),
            )
        } else {
            (None, None)
        };

        Ok(CompressRequest {
            target_size,
            start,
            end,
            copy: self.settings.lossless_copy,
            force: self.settings.force_encode,
            video_codec: self.settings.video_codec,
            resolution,
            fps,
            max_fps,
            hw_encode: Some(self.settings.hw_encode),
            hw_backend: Some(self.settings.hw_backend),
            audio_codec: self.settings.audio_codec,
            audio_bitrate,
            mono: self.settings.mono,
            sample_rate: None,
            no_audio: self.settings.no_audio,
            image_format: self.settings.image_format,
            auto_format: self.settings.auto_format,
            quality_floor: Some(self.settings.quality_floor),
            keep_metadata: self.settings.keep_metadata,
        })
    }

    /// Recompute the live compression plan immediately (pure math, safe to run every drag frame).
    pub fn recompute_plan(&mut self, cfg: &Config) {
        self.plan_dirty = false;
        let Some(probe) = &self.probe else {
            self.live_plan = None;
            return;
        };
        let req = match self.build_request() {
            Ok(r) => r,
            Err(e) => {
                self.live_plan = Some(Err(e));
                return;
            }
        };
        let hw = if self.settings.hw_encode && probe.kind == MediaKind::Video {
            let codec = self
                .settings
                .video_codec
                .unwrap_or(cfg.defaults.video_codec);
            probe_hw_encoder(codec, self.settings.hw_backend)
        } else {
            None
        };
        let snapped = if self.settings.lossless_copy && !self.timeline.keyframes.is_empty() {
            nearest_keyframe_before(&self.timeline.keyframes, self.timeline.edit.trim_start)
                .map(Seconds)
        } else {
            None
        };
        let res = plan_media(probe, &req, cfg, hw, snapped).map_err(|e| e.to_string());
        // Always derive automatic output path from the active plan unless the user pinned one.
        if let Ok(plan) = &res
            && (!self.settings.output_path_custom
                || self.settings.output_path_text.trim().is_empty())
        {
            self.settings.output_path_text = plan
                .default_output_path(&probe.path)
                .to_string_lossy()
                .into_owned();
            self.settings.output_path_custom = false;
        }
        self.live_plan = Some(res);
    }

    /// Render the Media workspace UI (preview stage + timeline + right control sidebar).
    pub fn ui(
        &self,
        ui: &mut egui::Ui,
        cfg: &Config,
        is_playing: bool,
        job_progress: Option<(f32, &str)>,
    ) -> MediaUiActions {
        let mut actions = MediaUiActions::default();

        if self.probe.is_none() {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(60.0);
                    ui.label(
                        RichText::new("Open a video, audio, or image file to begin")
                            .size(16.0)
                            .color(Color32::from_rgb(190, 200, 218)),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new("Use the Open button or enter a path in the bar above.")
                            .size(12.0)
                            .color(Color32::from_rgb(132, 144, 164)),
                    );
                    ui.add_space(14.0);
                    if ui.button("Open Media File...").clicked() {
                        actions.browse_input = true;
                    }
                });
            });
            return actions;
        }

        let mut settings = self.settings.clone();
        let probe_kind = self
            .probe
            .as_ref()
            .map(|p| p.kind)
            .unwrap_or(MediaKind::Unknown);
        let has_duration = self.probe.as_ref().and_then(|p| p.duration_secs).is_some();

        egui::Panel::right("clamp_media_sidebar")
            .resizable(true)
            .default_size(340.0)
            .size_range(290.0..=480.0)
            .show(ui, |ui| {
                // Keep output path + Clamp CTA permanently visible at the bottom of the sidebar.
                let footer_h = if job_progress.is_some() { 152.0 } else { 146.0 };
                let scroll_h = (ui.available_height() - footer_h).max(160.0);
                egui::ScrollArea::vertical()
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        self.render_sidebar_top(
                            ui,
                            cfg,
                            probe_kind,
                            &mut settings,
                            &mut actions.plan_changed,
                        );
                    });
                ui.separator();
                self.render_sidebar_footer(ui, job_progress, &mut settings, &mut actions);
            });

        egui::CentralPanel::default().show(ui, |ui| {
            self.render_stage(
                ui,
                probe_kind,
                has_duration,
                is_playing,
                &mut settings,
                &mut actions,
            );
        });

        if settings != self.settings {
            actions.settings = Some(settings);
        }
        actions
    }

    fn render_stage(
        &self,
        ui: &mut egui::Ui,
        kind: MediaKind,
        has_duration: bool,
        is_playing: bool,
        settings: &mut MediaSettings,
        actions: &mut MediaUiActions,
    ) {
        let total_avail_h = ui.available_height();
        let timeline_reserve = if has_duration { 156.0 } else { 0.0 };
        let stage_h = (total_avail_h - timeline_reserve).max(160.0);
        let stage_w = ui.available_width().max(200.0);

        // Strictly bounded preview box so transport controls and timeline always stay visible below.
        ui.allocate_ui(Vec2::new(stage_w, stage_h), |ui| {
            Frame::new()
                .fill(Color32::from_rgb(12, 14, 20))
                .stroke(Stroke::new(1.0, Color32::from_rgb(38, 44, 58)))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    let inner_w = (stage_w - 18.0).max(64.0);
                    let inner_h = (stage_h - 18.0).max(64.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(inner_w, inner_h),
                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                        |ui| {
                            if let Some(tex) = &self.preview_texture {
                                let (tw, th) = (
                                    self.preview_dims.0.max(1) as f32,
                                    self.preview_dims.1.max(1) as f32,
                                );
                                let scale = (inner_w / tw).min(inner_h / th);
                                ui.image((tex.id(), Vec2::new(tw * scale, th * scale)));
                            } else if kind == MediaKind::Audio {
                                ui.label(
                                    RichText::new(
                                        "Audio File — use the waveform timeline below to preview & trim",
                                    )
                                    .size(13.0)
                                    .color(Color32::from_rgb(156, 170, 192)),
                                );
                            } else {
                                ui.label(
                                    RichText::new("Loading preview frame...")
                                        .size(13.0)
                                        .color(Color32::from_rgb(142, 154, 174)),
                                );
                            }
                        },
                    );
                });
        });

        if has_duration {
            ui.add_space(6.0);
            // Transport controls.
            ui.horizontal(|ui| {
                let play_label = if is_playing {
                    "Pause [Space]"
                } else {
                    "Play [Space]"
                };
                if ui.button(play_label).clicked() {
                    actions.toggle_play = true;
                }
                ui.checkbox(&mut settings.loop_trim, "Loop trim");
                if ui.checkbox(&mut settings.muted, "Mute").changed() {
                    actions.audio_controls_changed = true;
                }
                ui.label("Vol");
                if ui
                    .add(egui::Slider::new(&mut settings.volume, 0.0..=1.5).show_value(false))
                    .changed()
                {
                    actions.audio_controls_changed = true;
                }
            });

            ui.add_space(4.0);
            let snapped = if settings.lossless_copy && !self.timeline.keyframes.is_empty() {
                nearest_keyframe_before(&self.timeline.keyframes, self.timeline.edit.trim_start)
            } else {
                None
            };
            let tl_ev = self.timeline.ui(ui, settings.lossless_copy, snapped);
            if tl_ev.edit != self.timeline.edit || tl_ev.trim_changed || tl_ev.scrub_to.is_some() {
                actions.timeline = Some(tl_ev);
            }
        }
    }

    fn render_sidebar_top(
        &self,
        ui: &mut egui::Ui,
        cfg: &Config,
        kind: MediaKind,
        settings: &mut MediaSettings,
        plan_changed: &mut bool,
    ) {
        ui.label(
            RichText::new("TARGET SIZE")
                .size(10.5)
                .color(Color32::from_rgb(130, 146, 170)),
        );
        ui.horizontal(|ui| {
            let resp = ui.add(
                egui::TextEdit::singleline(&mut settings.target_size_text)
                    .hint_text("e.g. 10MB, 20MB, 8MiB (blank = trim/default)")
                    .desired_width(170.0),
            );
            if resp.changed() {
                *plan_changed = true;
            }
            if ui.small_button("Clear").clicked() {
                settings.target_size_text.clear();
                *plan_changed = true;
            }
        });

        // Quick preset chips from config.toml.
        ui.horizontal_wrapped(|ui| {
            for (name, preset) in &cfg.presets {
                if ui
                    .small_button(format!("{name} ({})", preset.size))
                    .clicked()
                {
                    settings.target_size_text = preset.size.clone();
                    if let Some(vc) = preset.video_codec {
                        settings.video_codec = Some(vc);
                    }
                    if let Some(ac) = preset.audio_codec {
                        settings.audio_codec = Some(ac);
                    }
                    if let Some(h) = preset.max_height {
                        settings.resolution_text = format!("{h}p");
                    }
                    if let Some(f) = preset.max_fps {
                        settings.max_fps_text = format!("{f:.0}");
                    }
                    *plan_changed = true;
                }
            }
        });

        ui.add_space(8.0);
        // Live Plan Card right below target/presets so planned specs stay visible without scrolling.
        Frame::new()
            .fill(Color32::from_rgb(17, 21, 30))
            .stroke(Stroke::new(1.0, Color32::from_rgb(56, 86, 130)))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("PLANNED OUTPUT")
                        .size(10.5)
                        .color(Color32::from_rgb(122, 186, 255)),
                );
                ui.add_space(4.0);
                match (&self.probe, &self.live_plan) {
                    (Some(probe), Some(Ok(plan))) => {
                        let out_p = if settings.output_path_text.trim().is_empty() {
                            plan.default_output_path(&probe.path)
                        } else {
                            PathBuf::from(&settings.output_path_text)
                        };
                        let summary =
                            format_plan_summary(probe, plan, &out_p, settings.output_path_custom);
                        ui.label(RichText::new(summary).monospace().size(11.0));
                    }
                    (_, Some(Err(msg))) => {
                        ui.label(
                            RichText::new(format!("Plan error: {msg}"))
                                .color(Color32::from_rgb(255, 130, 120))
                                .size(11.5),
                        );
                    }
                    _ => {
                        ui.label("No active plan.");
                    }
                }
            });

        ui.add_space(8.0);
        egui::CollapsingHeader::new("Overrides")
            .default_open(true)
            .show(ui, |ui| {
                if (kind == MediaKind::Video || kind == MediaKind::Audio)
                    && ui
                        .checkbox(&mut settings.lossless_copy, "Lossless trim only (-c copy)")
                        .changed()
                {
                    *plan_changed = true;
                }
                if kind == MediaKind::Video && !settings.lossless_copy {
                    ui.horizontal(|ui| {
                        ui.label("Codec:");
                        let cur = settings.video_codec.unwrap_or(cfg.defaults.video_codec);
                        egui::ComboBox::from_id_salt("video_codec_combo")
                            .selected_text(cur.label())
                            .show_ui(ui, |ui| {
                                for c in [
                                    VideoCodec::H264,
                                    VideoCodec::Hevc,
                                    VideoCodec::Av1,
                                    VideoCodec::Vp9,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut settings.video_codec,
                                            Some(c),
                                            c.label(),
                                        )
                                        .changed()
                                    {
                                        *plan_changed = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label("Resolution:");
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut settings.resolution_text)
                                    .hint_text("Auto (e.g. 720p)")
                                    .desired_width(110.0),
                            )
                            .changed()
                        {
                            *plan_changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pin FPS:");
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut settings.fps_text)
                                    .hint_text("Auto")
                                    .desired_width(52.0),
                            )
                            .changed()
                        {
                            *plan_changed = true;
                        }
                        ui.label("Max:");
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut settings.max_fps_text)
                                    .hint_text("Auto")
                                    .desired_width(52.0),
                            )
                            .changed()
                        {
                            *plan_changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut settings.hw_encode, "HW encode").changed() {
                            *plan_changed = true;
                        }
                        if settings.hw_encode {
                            egui::ComboBox::from_id_salt("hw_backend_combo")
                                .selected_text(settings.hw_backend.label())
                                .show_ui(ui, |ui| {
                                    for b in [
                                        HwBackend::Auto,
                                        HwBackend::Nvenc,
                                        HwBackend::Vaapi,
                                        HwBackend::Qsv,
                                        HwBackend::Amf,
                                        HwBackend::Vulkan,
                                    ] {
                                        if ui
                                            .selectable_value(
                                                &mut settings.hw_backend,
                                                b,
                                                b.label(),
                                            )
                                            .changed()
                                        {
                                            *plan_changed = true;
                                        }
                                    }
                                });
                        }
                    });
                }

                if (kind == MediaKind::Video || kind == MediaKind::Audio) && !settings.lossless_copy
                {
                    if kind == MediaKind::Video
                        && ui.checkbox(&mut settings.no_audio, "Strip audio").changed()
                    {
                        *plan_changed = true;
                    }
                    if !settings.no_audio {
                        ui.horizontal(|ui| {
                            ui.label("Audio:");
                            let cur = settings.audio_codec.unwrap_or(cfg.defaults.audio_codec);
                            egui::ComboBox::from_id_salt("audio_codec_combo")
                                .selected_text(cur.label())
                                .show_ui(ui, |ui| {
                                    for c in [AudioCodec::Aac, AudioCodec::Opus, AudioCodec::Mp3] {
                                        if ui
                                            .selectable_value(
                                                &mut settings.audio_codec,
                                                Some(c),
                                                c.label(),
                                            )
                                            .changed()
                                        {
                                            *plan_changed = true;
                                        }
                                    }
                                });
                            if ui
                                .add(
                                    egui::TextEdit::singleline(&mut settings.audio_bitrate_text)
                                        .hint_text("Auto")
                                        .desired_width(64.0),
                                )
                                .changed()
                            {
                                *plan_changed = true;
                            }
                        });
                        if ui.checkbox(&mut settings.mono, "Mono downmix").changed() {
                            *plan_changed = true;
                        }
                    }
                }

                if kind == MediaKind::Image {
                    ui.horizontal(|ui| {
                        ui.label("Format:");
                        let label = settings
                            .image_format
                            .map_or("Keep source", ImageFormat::extension);
                        egui::ComboBox::from_id_salt("img_fmt_combo")
                            .selected_text(label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_value(
                                        &mut settings.image_format,
                                        None,
                                        "Keep source",
                                    )
                                    .changed()
                                {
                                    *plan_changed = true;
                                }
                                for f in [
                                    ImageFormat::Png,
                                    ImageFormat::Jpg,
                                    ImageFormat::Webp,
                                    ImageFormat::Avif,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut settings.image_format,
                                            Some(f),
                                            f.extension(),
                                        )
                                        .changed()
                                    {
                                        *plan_changed = true;
                                    }
                                }
                            });
                    });
                    if ui
                        .checkbox(
                            &mut settings.auto_format,
                            "Allow auto-format (PNG -> WebP/JPEG)",
                        )
                        .changed()
                    {
                        *plan_changed = true;
                    }
                    ui.horizontal(|ui| {
                        ui.label("Quality floor:");
                        if ui
                            .add(egui::Slider::new(&mut settings.quality_floor, 15..=95))
                            .changed()
                        {
                            *plan_changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Max size:");
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut settings.resolution_text)
                                    .hint_text("Auto (e.g. 1920x1080)")
                                    .desired_width(130.0),
                            )
                            .changed()
                        {
                            *plan_changed = true;
                        }
                    });
                }

                if ui
                    .checkbox(&mut settings.keep_metadata, "Keep EXIF/metadata")
                    .changed()
                {
                    *plan_changed = true;
                }
                if ui
                    .checkbox(
                        &mut settings.force_encode,
                        "Force encode even if under target",
                    )
                    .changed()
                {
                    *plan_changed = true;
                }
            });
    }

    fn render_sidebar_footer(
        &self,
        ui: &mut egui::Ui,
        job_progress: Option<(f32, &str)>,
        settings: &mut MediaSettings,
        actions: &mut MediaUiActions,
    ) {
        ui.add_space(4.0);
        ui.label(
            RichText::new("OUTPUT PATH")
                .size(10.5)
                .color(Color32::from_rgb(130, 146, 170)),
        );
        ui.horizontal(|ui| {
            if ui
                .add(
                    egui::TextEdit::singleline(&mut settings.output_path_text)
                        .desired_width((ui.available_width() - 68.0).max(120.0)),
                )
                .changed()
            {
                settings.output_path_custom = !settings.output_path_text.trim().is_empty();
            }
            if ui.button("Save...").clicked() {
                actions.browse_output = true;
            }
        });
        ui.checkbox(
            &mut settings.overwrite_output,
            "Allow overwriting destination",
        );

        ui.add_space(6.0);
        if let Some((frac, label)) = job_progress {
            ui.add(egui::ProgressBar::new(frac).text(label));
            ui.add_space(4.0);
            if ui.button("Cancel").clicked() {
                actions.cancel_job = true;
            }
        } else {
            let can_run = matches!(&self.live_plan, Some(Ok(_)));
            if ui
                .add_enabled(
                    can_run,
                    egui::Button::new(RichText::new("Clamp").size(14.0).strong())
                        .min_size(Vec2::new(ui.available_width(), 34.0)),
                )
                .clicked()
            {
                actions.start_encode = true;
            }
        }
    }
}
