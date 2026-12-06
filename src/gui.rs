//! `egui` application state, mode switching, settings drawer, and background worker orchestration.

pub mod archive_view;
pub mod gpu;
pub mod headless;
pub mod media_view;
pub mod timeline;
pub mod window;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use egui::{
    Color32, ColorImage, CornerRadius, FontId, RichText, Stroke, TextStyle, TextureOptions, Vec2,
};

use crate::archive::{extract_archive, list_archive, pack_archive};
use crate::config::{
    ArchiveFormat, Config, DefaultsConfig, HwBackend, PresetConfig, PreviewConfig, VideoCodec,
};
use crate::encode::execute_av_plan;
use crate::ffmpeg::CancelToken;
use crate::gui::archive_view::{
    ArchiveExtractWorkspace, ArchivePackWorkspace, ExtractUiActions, PackUiActions,
};
use crate::gui::media_view::{MediaUiActions, MediaWorkspace};
use crate::image::execute_image_plan;
use crate::plan::MediaPlan;
use crate::preview::{
    DecodedFrame, PlaybackRequest, PreviewEngine, PreviewEvent, TimelineExtractRequest, WakeFn,
    WakeSender,
};
use crate::probe::{MediaKind, probe_path};
use crate::units::Bytes;

/// Top-level GUI workspace tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceMode {
    /// Video, audio, and image compression/trimming workspace.
    Media,
    /// Multi-file/folder archive creation workspace.
    ArchivePack,
    /// Archive inspection and safe extraction workspace.
    ArchiveExtract,
}

enum WorkerEvent {
    Progress { fraction: f32, label: String },
    Finished(Result<String, String>),
}

struct RunningJob {
    cancel: CancelToken,
    rx: Receiver<WorkerEvent>,
    fraction: f32,
    label: String,
}

enum DialogResponse {
    OpenAny(PathBuf),
    MediaSave(PathBuf),
    PackAddFiles(Vec<PathBuf>),
    PackAddFolder(PathBuf),
    PackSave(PathBuf),
    ExtractOpenArchive(PathBuf),
    ExtractPickDest(PathBuf),
}

/// User or host input to the GUI application.
pub enum Msg {
    /// Select a workspace.
    SelectMode(WorkspaceMode),
    /// Edit the path in the top bar.
    EditPath(String),
    /// Open a file or directory.
    OpenPath(PathBuf),
    /// Show the native input file picker.
    BrowseInput,
    /// Show or hide the settings window.
    ShowSettings(bool),
    /// Apply Media workspace edits and actions.
    Media(MediaUiActions),
    /// Apply Archive Pack workspace edits and actions.
    Pack(PackUiActions),
    /// Apply Archive Extract workspace edits and actions.
    Extract(ExtractUiActions),
    /// Edit the encoder defaults.
    EditDefaults(DefaultsConfig),
    /// Edit the preview defaults.
    EditPreview(PreviewConfig),
    /// Edit the new preset fields.
    EditPresetDraft { name: String, size: String },
    /// Add the preset in the draft fields.
    AddPreset,
    /// Remove a named preset.
    RemovePreset(String),
    /// Save the current preferences.
    SaveSettings,
    /// Toggle preview playback.
    TogglePlayback,
    /// Set trim start at the current playhead position.
    SetTrimIn,
    /// Set trim end at the current playhead position.
    SetTrimOut,
    /// Move the playhead by the given number of seconds.
    StepPlayhead(f64),
    /// Consume pending preview, dialog, and job results.
    PollBackground(egui::Context),
}

/// Complete `clamp` GUI state shared by the windowed and headless hosts.
pub struct App {
    config: Config,
    mode: WorkspaceMode,
    top_path_text: String,
    media: MediaWorkspace,
    pack: ArchivePackWorkspace,
    extract: ArchiveExtractWorkspace,
    preview: PreviewEngine,
    status_message: Option<(String, bool)>,
    settings_open: bool,
    new_preset_name: String,
    new_preset_size: String,
    running_job: Option<RunningJob>,
    dialog_rx: Option<Receiver<Option<DialogResponse>>>,
    wake: Option<WakeFn>,
    headless: bool,
}

impl App {
    /// Create a new GUI application instance (`headless = true` skips `cpal` audio init).
    pub fn new(config: Config, headless: bool) -> Self {
        let media = MediaWorkspace::new(&config);
        let pack = ArchivePackWorkspace::new(&config);
        let extract = ArchiveExtractWorkspace::new(&config);
        Self {
            config,
            mode: WorkspaceMode::Media,
            top_path_text: String::new(),
            media,
            pack,
            extract,
            preview: PreviewEngine::new(headless),
            status_message: None,
            settings_open: false,
            new_preset_name: String::new(),
            new_preset_size: "10MB".to_owned(),
            running_job: None,
            dialog_rx: None,
            wake: None,
            headless,
        }
    }

    /// Install a wake callback so background preview, worker, and dialog threads wake an idle window.
    pub fn set_wake_callback(&mut self, wake: WakeFn) {
        self.preview.set_wake_callback(Arc::clone(&wake));
        self.wake = Some(wake);
    }

    /// Stop background playback and cancel running jobs cleanly.
    pub fn shutdown(&mut self) {
        self.preview.stop_playback();
        if let Some(job) = &self.running_job {
            job.cancel.store(true, Ordering::Release);
        }
    }

    /// True if the window should keep a 60 Hz poll timer (active playback or pending scrub debounce).
    /// All other background work (filmstrip, waveform, scrub results, jobs, dialogs) wakes the
    /// event loop immediately via [`Self::set_wake_callback`].
    pub fn needs_active_poll(&self) -> bool {
        self.preview.is_playing() || self.media.pending_scrub.is_some()
    }

    /// Open any file or folder, auto-selecting Media, Archive Extract, or Archive Pack.
    fn open_path(&mut self, path: PathBuf) {
        self.top_path_text = path.to_string_lossy().into_owned();
        if path.is_dir() {
            self.mode = WorkspaceMode::ArchivePack;
            self.pack.add_paths([path]);
            self.set_ok("Loaded folder into Archive Pack.");
            return;
        }
        if ArchiveFormat::from_path(&path).is_some() {
            match list_archive(&path) {
                Ok(listing) => {
                    self.mode = WorkspaceMode::ArchiveExtract;
                    self.extract.set_listing(path, listing);
                    self.set_ok("Archive inspected.");
                }
                Err(e) => self.set_err(format!("Failed to read archive: {e}")),
            }
            return;
        }

        match probe_path(&path) {
            Ok(probe)
                if matches!(
                    probe.kind,
                    MediaKind::Video | MediaKind::Audio | MediaKind::Image
                ) =>
            {
                self.mode = WorkspaceMode::Media;
                let file_gen = self.preview.reset_for_new_file();
                let kind = probe.kind;
                let dur = probe.duration_secs.unwrap_or(0.0);
                let video_idx = probe.video.as_ref().map(|v| v.index);
                let audio_idx = probe.audio.as_ref().map(|a| a.index);
                self.media.set_loaded_probe(probe, &self.config);

                if kind == MediaKind::Image {
                    self.preview
                        .load_still_image(file_gen, path, self.config.preview.max_height);
                } else {
                    self.preview
                        .start_timeline_extraction(TimelineExtractRequest {
                            file_gen,
                            path: path.clone(),
                            duration_secs: dur,
                            video_stream_index: video_idx,
                            audio_stream_index: audio_idx,
                            filmstrip_frames: self.config.preview.filmstrip_frames,
                            waveform_buckets: self.config.preview.waveform_buckets,
                        });
                    if let Some(v_idx) = video_idx {
                        self.preview.request_scrub_frame(
                            file_gen,
                            path,
                            v_idx,
                            0.0,
                            self.config.preview.max_height,
                        );
                    }
                }
                self.set_ok("Loaded media file.");
            }
            Ok(other) => {
                self.set_err(format!("Unsupported media kind {:?}", other.kind));
            }
            Err(e) => self.set_err(format!("Failed to probe file: {e}")),
        }
    }

    /// Toggle preview playback of the current trim window.
    fn toggle_playback(&mut self) {
        if self.preview.is_playing() {
            self.preview.stop_playback();
            return;
        }
        let Some(probe) = &self.media.probe else {
            return;
        };
        if probe.duration_secs.is_none() {
            return;
        }
        let start_pos =
            if self.media.timeline.edit.playhead >= self.media.timeline.edit.trim_end - 0.05 {
                self.media.timeline.edit.trim_start
            } else {
                self.media.timeline.edit.playhead.clamp(
                    self.media.timeline.edit.trim_start,
                    self.media.timeline.edit.trim_end,
                )
            };
        let src_dims = probe
            .video
            .as_ref()
            .map_or((640, 360), |v| (v.display_width, v.display_height));
        let src_fps = probe.video.as_ref().map_or(30.0, |v| v.fps);
        self.preview.set_volume(self.media.settings.volume);
        self.preview.set_muted(self.media.settings.muted);
        if let Err(e) = self.preview.start_playback(PlaybackRequest {
            path: probe.path.clone(),
            start_pos,
            trim_start: self.media.timeline.edit.trim_start,
            trim_end: self.media.timeline.edit.trim_end,
            video_stream_index: probe.video.as_ref().map(|v| v.index),
            audio_stream_index: probe.audio.as_ref().map(|a| a.index),
            src_dims,
            src_fps,
            max_height: self.config.preview.max_height,
            max_fps: self.config.preview.max_fps,
        }) {
            self.set_err(format!("Playback failed: {e}"));
        }
    }

    /// Set trim start to current playhead (`I` shortcut).
    fn set_trim_in_at_playhead(&mut self) {
        let dur = self.media.timeline.duration;
        self.media.timeline.edit.trim_start = self
            .media
            .timeline
            .edit
            .playhead
            .min((self.media.timeline.edit.trim_end - 0.1).max(0.0))
            .clamp(0.0, dur);
        self.media.plan_dirty = true;
    }

    /// Set trim end to current playhead (`O` shortcut).
    fn set_trim_out_at_playhead(&mut self) {
        let dur = self.media.timeline.duration;
        self.media.timeline.edit.trim_end = self
            .media
            .timeline
            .edit
            .playhead
            .max((self.media.timeline.edit.trim_start + 0.1).min(dur))
            .clamp(0.0, dur);
        self.media.plan_dirty = true;
    }

    /// Step the playhead by `delta_secs` and request an accurate preview frame.
    fn step_playhead(&mut self, delta_secs: f64) {
        let next = (self.media.timeline.edit.playhead + delta_secs).clamp(
            self.media.timeline.edit.trim_start,
            self.media.timeline.edit.trim_end,
        );
        self.media.timeline.edit.playhead = next;
        self.request_scrub_frame(next);
    }

    fn request_scrub_frame(&mut self, ts: f64) {
        self.preview.stop_playback();
        let Some(probe) = &self.media.probe else {
            return;
        };
        if let Some(v) = &probe.video {
            let file_gen = self.preview.current_gen();
            self.preview.request_scrub_frame(
                file_gen,
                probe.path.clone(),
                v.index,
                ts,
                self.config.preview.max_height,
            );
        }
    }

    /// Poll all background channels (preview events, playback frames, worker progress, file dialogs).
    fn poll_background(&mut self, ctx: &egui::Context) {
        // 1. Debounced scrub trigger (~100 ms after last drag motion).
        if let Some((ts, when)) = self.media.pending_scrub {
            if when.elapsed() >= Duration::from_millis(100) {
                self.media.pending_scrub = None;
                self.request_scrub_frame(ts);
            } else if let Some(tex) = self.nearest_filmstrip_thumb(ts) {
                // Immediate zero-latency filmstrip feedback while dragging.
                let size = tex.size();
                self.media.preview_texture = Some(tex);
                self.media.preview_dims = (size[0] as u32, size[1] as u32);
            }
        }

        // 2. Preview/asset events.
        let cur_gen = self.preview.current_gen();
        for ev in self.preview.poll_events() {
            match ev {
                PreviewEvent::FilmstripThumb {
                    file_gen,
                    index,
                    frame,
                } if file_gen == cur_gen => {
                    if index < self.media.timeline.filmstrip.len() {
                        let tex = upload_texture(ctx, &format!("thumb_{file_gen}_{index}"), &frame);
                        self.media.timeline.filmstrip[index] = Some(tex);
                    }
                }
                PreviewEvent::WaveformReady { file_gen, buckets } if file_gen == cur_gen => {
                    self.media.timeline.waveform = buckets;
                }
                PreviewEvent::KeyframesReady {
                    file_gen,
                    keyframes,
                } if file_gen == cur_gen => {
                    self.media.timeline.keyframes = keyframes;
                    self.media.plan_dirty = true;
                }
                PreviewEvent::ScrubFrameReady { file_gen, frame }
                | PreviewEvent::StillImageReady { file_gen, frame }
                    if file_gen == cur_gen =>
                {
                    self.update_preview_texture(ctx, &frame);
                }
                PreviewEvent::Error { file_gen, message } if file_gen == cur_gen => {
                    self.set_err(message);
                }
                _ => {}
            }
        }

        // 3. Active playback poll + looping.
        if let Some((pos, frame_opt, reached_end)) = self.preview.poll_playback() {
            self.media.timeline.edit.playhead = pos;
            if let Some(frame) = frame_opt {
                self.update_preview_texture(ctx, &frame);
            }
            if reached_end {
                if self.media.settings.loop_trim {
                    self.media.timeline.edit.playhead = self.media.timeline.edit.trim_start;
                    self.preview.stop_playback();
                    self.toggle_playback();
                } else {
                    self.preview.stop_playback();
                }
            }
        }

        // 4. Running encode/pack/extract job updates.
        let mut finished: Option<Result<String, String>> = None;
        if let Some(job) = &mut self.running_job {
            while let Ok(ev) = job.rx.try_recv() {
                match ev {
                    WorkerEvent::Progress { fraction, label } => {
                        job.fraction = fraction;
                        job.label = label;
                    }
                    WorkerEvent::Finished(res) => {
                        finished = Some(res);
                    }
                }
            }
        }
        if let Some(res) = finished {
            self.running_job = None;
            match res {
                Ok(msg) => self.set_ok(msg),
                Err(err) => self.set_err(err),
            }
        }

        // 5. Async file dialog response.
        if let Some(rx) = &self.dialog_rx
            && let Ok(resp) = rx.try_recv()
        {
            self.dialog_rx = None;
            if let Some(action) = resp {
                match action {
                    DialogResponse::OpenAny(p) => self.open_path(p),
                    DialogResponse::MediaSave(p) => {
                        self.media.settings.output_path_text = p.to_string_lossy().into_owned();
                        self.media.settings.output_path_custom = true;
                    }
                    DialogResponse::PackAddFiles(paths) => self.pack.add_paths(paths),
                    DialogResponse::PackAddFolder(p) => self.pack.add_paths([p]),
                    DialogResponse::PackSave(p) => {
                        self.pack.output_path_text = p.to_string_lossy().into_owned();
                    }
                    DialogResponse::ExtractOpenArchive(p) => self.open_path(p),
                    DialogResponse::ExtractPickDest(p) => {
                        self.extract.dest_dir_text = p.to_string_lossy().into_owned();
                    }
                }
            }
        }
    }

    fn nearest_filmstrip_thumb(&self, ts: f64) -> Option<egui::TextureHandle> {
        let n = self.media.timeline.filmstrip.len();
        if n == 0 || self.media.timeline.duration <= 0.0 {
            return None;
        }
        let idx = ((ts / self.media.timeline.duration) * (n as f64)).floor() as usize;
        let idx = idx.min(n - 1);
        self.media.timeline.filmstrip[idx].clone()
    }

    fn update_preview_texture(&mut self, ctx: &egui::Context, frame: &DecodedFrame) {
        let img = ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            &frame.rgba,
        );
        if let Some(tex) = &mut self.media.preview_texture
            && self.media.preview_dims == (frame.width, frame.height)
        {
            tex.set(img, TextureOptions::LINEAR);
        } else {
            let tex = ctx.load_texture("clamp_preview_frame", img, TextureOptions::LINEAR);
            self.media.preview_texture = Some(tex);
            self.media.preview_dims = (frame.width, frame.height);
        }
    }

    /// Apply a user or host message to the application.
    pub fn update(&mut self, msg: Msg) {
        match msg {
            Msg::SelectMode(mode) => self.mode = mode,
            Msg::EditPath(path) => self.top_path_text = path,
            Msg::OpenPath(path) => self.open_path(path),
            Msg::BrowseInput => self.browse_input(),
            Msg::ShowSettings(open) => self.settings_open = open,
            Msg::Media(actions) => self.update_media(actions),
            Msg::Pack(actions) => self.update_pack(actions),
            Msg::Extract(actions) => self.update_extract(actions),
            Msg::EditDefaults(defaults) => self.config.defaults = defaults,
            Msg::EditPreview(preview) => self.config.preview = preview,
            Msg::EditPresetDraft { name, size } => {
                self.new_preset_name = name;
                self.new_preset_size = size;
            }
            Msg::AddPreset => self.add_preset(),
            Msg::RemovePreset(name) => {
                self.config.presets.remove(&name);
            }
            Msg::SaveSettings if !self.headless => match self.config.save_default() {
                Ok(path) => {
                    self.media.plan_dirty = true;
                    self.set_ok(format!("Saved config to {}", path.display()));
                }
                Err(e) => self.set_err(format!("Failed to save config: {e}")),
            },
            Msg::SaveSettings => {}
            Msg::TogglePlayback => self.toggle_playback(),
            Msg::SetTrimIn => self.set_trim_in_at_playhead(),
            Msg::SetTrimOut => self.set_trim_out_at_playhead(),
            Msg::StepPlayhead(seconds) => self.step_playhead(seconds),
            Msg::PollBackground(ctx) => {
                self.poll_background(&ctx);
                if self.mode == WorkspaceMode::Media && self.media.plan_dirty {
                    self.media.recompute_plan(&self.config);
                }
            }
        }
    }

    /// Poll background work, render the view, and apply input once per frame.
    pub fn frame(&mut self, ctx: &egui::Context, input: egui::RawInput) -> egui::FullOutput {
        self.update(Msg::PollBackground(ctx.clone()));
        let mut messages = None;
        let output = ctx.run_ui(input, |ui| {
            let pass_messages = self.view(ui);
            // The first pass receives input events. Later passes can measure widgets again.
            messages.get_or_insert(pass_messages);
        });
        if let Some(messages) = messages
            && !messages.is_empty()
        {
            for message in messages {
                self.update(message);
            }
            if let Some(wake) = &self.wake {
                wake();
            }
        }
        output
    }

    /// Return the current workspace mode.
    pub fn mode(&self) -> WorkspaceMode {
        self.mode
    }

    /// Inspect Media workspace state.
    pub fn media(&self) -> &MediaWorkspace {
        &self.media
    }

    fn update_media(&mut self, actions: MediaUiActions) {
        if let Some(settings) = actions.settings {
            self.media.settings = settings;
        }
        self.media.plan_dirty |= actions.plan_changed;
        if actions.browse_input {
            self.browse_input();
        }
        if actions.browse_output {
            self.spawn_dialog(|| {
                rfd::FileDialog::new()
                    .save_file()
                    .map(DialogResponse::MediaSave)
            });
        }
        if actions.toggle_play {
            self.toggle_playback();
        }
        if let Some(timeline) = actions.timeline {
            self.media.timeline.edit = timeline.edit;
            self.media.plan_dirty |= timeline.trim_changed;
            if let Some(ts) = timeline.scrub_to {
                if timeline.is_dragging {
                    self.media.pending_scrub = Some((ts, Instant::now()));
                } else {
                    self.media.pending_scrub = None;
                    self.request_scrub_frame(ts);
                }
            }
        }
        if actions.audio_controls_changed {
            self.preview.set_volume(self.media.settings.volume);
            self.preview.set_muted(self.media.settings.muted);
        }
        if self.media.plan_dirty {
            self.media.recompute_plan(&self.config);
        }
        if actions.cancel_job {
            self.cancel_running_job();
        }
        if actions.start_encode {
            self.start_media_job();
        }
    }

    fn update_pack(&mut self, actions: PackUiActions) {
        if let Some(format) = actions.format {
            self.pack.format = format;
        }
        if let Some(level) = actions.level {
            self.pack.level = level;
        }
        if let Some(path) = actions.output_path_text {
            self.pack.output_path_text = path;
        }
        if let Some(overwrite) = actions.overwrite {
            self.pack.overwrite = overwrite;
        }
        if let Some(path) = actions.add_path_text {
            self.pack.add_path_text = path;
        }
        if actions.start_pack {
            self.start_pack_job();
        }
        if actions.clear_inputs {
            self.pack.inputs.clear();
            self.pack.refresh_totals();
        }
        if let Some(idx) = actions.remove_input
            && idx < self.pack.inputs.len()
        {
            self.pack.inputs.remove(idx);
            self.pack.refresh_totals();
        }
        if let Some(path) = actions.manual_input {
            self.pack.add_paths([path]);
        }
        if actions.add_files {
            self.spawn_dialog(|| {
                rfd::FileDialog::new()
                    .pick_files()
                    .map(DialogResponse::PackAddFiles)
            });
        }
        if actions.add_folder {
            self.spawn_dialog(|| {
                rfd::FileDialog::new()
                    .pick_folder()
                    .map(DialogResponse::PackAddFolder)
            });
        }
        if actions.browse_output {
            self.spawn_dialog(|| {
                rfd::FileDialog::new()
                    .save_file()
                    .map(DialogResponse::PackSave)
            });
        }
        if actions.cancel_job {
            self.cancel_running_job();
        }
    }

    fn update_extract(&mut self, actions: ExtractUiActions) {
        if let Some(path) = actions.dest_dir_text {
            self.extract.dest_dir_text = path;
        }
        if let Some(size) = actions.max_size_text {
            self.extract.max_size_text = size;
        }
        if let Some(overwrite) = actions.overwrite {
            self.extract.overwrite = overwrite;
        }
        if actions.browse_archive {
            self.spawn_dialog(|| {
                rfd::FileDialog::new()
                    .add_filter("Archives", &["zip", "gz", "tgz"])
                    .pick_file()
                    .map(DialogResponse::ExtractOpenArchive)
            });
        }
        if actions.browse_dest {
            self.spawn_dialog(|| {
                rfd::FileDialog::new()
                    .pick_folder()
                    .map(DialogResponse::ExtractPickDest)
            });
        }
        if actions.cancel_job {
            self.cancel_running_job();
        }
        if actions.start_extract {
            self.start_extract_job();
        }
    }

    fn browse_input(&mut self) {
        self.spawn_dialog(|| {
            rfd::FileDialog::new()
                .pick_file()
                .map(DialogResponse::OpenAny)
        });
    }

    fn add_preset(&mut self) {
        let name = self.new_preset_name.trim();
        let size = self.new_preset_size.trim();
        if !name.is_empty() && Bytes::parse(size).is_ok() {
            self.config.presets.insert(
                name.to_owned(),
                PresetConfig {
                    size: size.to_owned(),
                    video_codec: Some(self.config.defaults.video_codec),
                    audio_codec: Some(self.config.defaults.audio_codec),
                    max_height: None,
                    max_fps: None,
                },
            );
            self.new_preset_name.clear();
        }
    }

    fn view(&self, ui: &mut egui::Ui) -> Vec<Msg> {
        let mut messages = Vec::new();
        let mut mode = self.mode;
        let mut path_text = self.top_path_text.clone();
        // Top navigation & file bar.
        egui::Panel::top("clamp_top_bar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("clamp")
                        .strong()
                        .size(15.0)
                        .color(Color32::from_rgb(138, 196, 255)),
                );
                ui.separator();
                ui.selectable_value(&mut mode, WorkspaceMode::Media, "Media");
                ui.selectable_value(&mut mode, WorkspaceMode::ArchivePack, "Archive Pack");
                ui.selectable_value(&mut mode, WorkspaceMode::ArchiveExtract, "Archive Extract");
                ui.separator();

                if mode != self.mode {
                    messages.push(Msg::SelectMode(mode));
                }
                if ui.button("Open...").clicked() {
                    messages.push(Msg::BrowseInput);
                }
                let edit_w = (ui.available_width() - 150.0).max(160.0);
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut path_text)
                        .hint_text("Type or paste file/folder path...")
                        .desired_width(edit_w),
                );
                if resp.changed() {
                    messages.push(Msg::EditPath(path_text.clone()));
                }
                let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.button("Load").clicked() || enter) && !path_text.trim().is_empty() {
                    messages.push(Msg::OpenPath(PathBuf::from(path_text.trim())));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .selectable_label(self.settings_open, "Settings")
                        .clicked()
                    {
                        messages.push(Msg::ShowSettings(!self.settings_open));
                    }
                });
            });
            ui.add_space(4.0);
        });

        // Bottom status bar.
        egui::Panel::bottom("clamp_status_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some((msg, is_err)) = &self.status_message {
                    let color = if *is_err {
                        Color32::from_rgb(255, 130, 120)
                    } else {
                        Color32::from_rgb(142, 220, 168)
                    };
                    ui.label(RichText::new(msg).color(color).size(11.5));
                } else {
                    ui.label(
                        RichText::new(format!(
                            "Preview cap: {}p @ {} fps   |   Config: config.toml",
                            self.config.preview.max_height, self.config.preview.max_fps
                        ))
                        .size(11.0)
                        .color(Color32::from_rgb(126, 138, 158)),
                    );
                }
            });
        });

        // Active workspace body.
        let job_progress = self
            .running_job
            .as_ref()
            .map(|j| (j.fraction, j.label.as_str()));

        match mode {
            WorkspaceMode::Media => {
                let actions =
                    self.media
                        .ui(ui, &self.config, self.preview.is_playing(), job_progress);
                if actions != MediaUiActions::default() {
                    messages.push(Msg::Media(actions));
                }
            }
            WorkspaceMode::ArchivePack => {
                let actions = self.pack.ui(ui, job_progress);
                if actions != PackUiActions::default() {
                    messages.push(Msg::Pack(actions));
                }
            }
            WorkspaceMode::ArchiveExtract => {
                let actions = self.extract.ui(ui, job_progress);
                if actions != ExtractUiActions::default() {
                    messages.push(Msg::Extract(actions));
                }
            }
        }

        if self.settings_open {
            self.render_settings_window(ui.ctx(), &mut messages);
        }
        messages
    }

    fn render_settings_window(&self, ctx: &egui::Context, messages: &mut Vec<Msg>) {
        let mut open = self.settings_open;
        let mut defaults = self.config.defaults.clone();
        let mut preview = self.config.preview.clone();
        let mut name = self.new_preset_name.clone();
        let mut size = self.new_preset_size.clone();
        egui::Window::new("Settings & Presets")
            .open(&mut open)
            .resizable(true)
            .default_width(420.0)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("PREVIEW")
                        .size(10.5)
                        .color(Color32::from_rgb(130, 146, 170)),
                );
                ui.horizontal(|ui| {
                    ui.label("Resolution cap:");
                    for (label, h) in [
                        ("360p", 360),
                        ("480p", 480),
                        ("720p", 720),
                        ("1080p", 1080),
                        ("Native", 0),
                    ] {
                        ui.selectable_value(&mut preview.max_height, h, label);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Max preview FPS:");
                    ui.add(egui::Slider::new(&mut preview.max_fps, 15..=60));
                });

                ui.separator();
                ui.label(
                    RichText::new("DEFAULTS")
                        .size(10.5)
                        .color(Color32::from_rgb(130, 146, 170)),
                );
                ui.horizontal(|ui| {
                    ui.label("Video codec:");
                    for c in [
                        VideoCodec::H264,
                        VideoCodec::Hevc,
                        VideoCodec::Av1,
                        VideoCodec::Vp9,
                    ] {
                        ui.selectable_value(&mut defaults.video_codec, c, c.label());
                    }
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut defaults.hw_encode, "Prefer HW encode");
                    ui.label("Backend:");
                    egui::ComboBox::from_id_salt("cfg_hw_backend")
                        .selected_text(defaults.hw_backend.label())
                        .show_ui(ui, |ui| {
                            for b in [
                                HwBackend::Auto,
                                HwBackend::Nvenc,
                                HwBackend::Vaapi,
                                HwBackend::Qsv,
                                HwBackend::Amf,
                                HwBackend::Vulkan,
                            ] {
                                ui.selectable_value(&mut defaults.hw_backend, b, b.label());
                            }
                        });
                });
                ui.checkbox(
                    &mut defaults.strip_metadata,
                    "Strip EXIF/GPS metadata by default",
                );

                ui.separator();
                ui.label(
                    RichText::new("PRESETS")
                        .size(10.5)
                        .color(Color32::from_rgb(130, 146, 170)),
                );
                for (name, preset) in &self.config.presets {
                    ui.horizontal(|ui| {
                        ui.label(format!("{name}: {}", preset.size));
                        if ui.small_button("Delete").clicked() {
                            messages.push(Msg::RemovePreset(name.clone()));
                        }
                    });
                }
                let add_clicked = ui
                    .horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut name)
                                .hint_text("name")
                                .desired_width(110.0),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut size)
                                .hint_text("15MB")
                                .desired_width(80.0),
                        );
                        ui.button("Add Preset").clicked()
                    })
                    .inner;

                if defaults != self.config.defaults {
                    messages.push(Msg::EditDefaults(defaults));
                }
                if preview != self.config.preview {
                    messages.push(Msg::EditPreview(preview));
                }
                if name != self.new_preset_name || size != self.new_preset_size {
                    messages.push(Msg::EditPresetDraft { name, size });
                }
                if add_clicked {
                    messages.push(Msg::AddPreset);
                }
                ui.add_space(8.0);
                if ui
                    .add_enabled(!self.headless, egui::Button::new("Save to config.toml"))
                    .clicked()
                {
                    messages.push(Msg::SaveSettings);
                }
            });
        if open != self.settings_open {
            messages.push(Msg::ShowSettings(open));
        }
    }

    fn wake_channel<T>(&self) -> (WakeSender<T>, Receiver<T>) {
        let (tx, rx) = mpsc::channel();
        (WakeSender::new(tx, self.wake.clone()), rx)
    }

    fn spawn_dialog<F>(&mut self, f: F)
    where
        F: FnOnce() -> Option<DialogResponse> + Send + 'static,
    {
        if self.headless || self.dialog_rx.is_some() {
            return;
        }
        let (tx, rx) = self.wake_channel();
        self.dialog_rx = Some(rx);
        thread::spawn(move || {
            tx.send(f());
        });
    }

    fn cancel_running_job(&mut self) {
        if let Some(job) = &self.running_job {
            job.cancel.store(true, Ordering::Release);
            self.set_ok("Cancelling operation...");
        }
    }

    fn start_media_job(&mut self) {
        self.preview.stop_playback();
        let Some(probe) = self.media.probe.clone() else {
            return;
        };
        let Some(Ok(plan)) = self.media.live_plan.clone() else {
            return;
        };
        let copy_if_already_fits = self.media.settings.output_path_custom;
        let output_path = if self.media.settings.output_path_text.trim().is_empty() {
            plan.default_output_path(&probe.path)
        } else {
            PathBuf::from(self.media.settings.output_path_text.trim())
        };
        let overwrite = self.media.settings.overwrite_output;
        let cancel: CancelToken = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = self.wake_channel();

        thread::spawn(move || {
            let res = match &plan {
                MediaPlan::Image(_) => execute_image_plan(
                    &probe,
                    &plan,
                    &output_path,
                    overwrite,
                    &cancel_worker,
                    |p| {
                        tx.send(WorkerEvent::Progress {
                            fraction: p.fraction,
                            label: format!("Optimizing image: {:.0}%", p.fraction * 100.0),
                        });
                    },
                ),
                _ => execute_av_plan(
                    &probe,
                    &plan,
                    &output_path,
                    overwrite,
                    copy_if_already_fits,
                    &cancel_worker,
                    |p| {
                        tx.send(WorkerEvent::Progress {
                            fraction: p.fraction,
                            label: format!(
                                "Pass {}/{}: {:.0}%",
                                p.pass,
                                p.total_passes,
                                p.fraction * 100.0
                            ),
                        });
                    },
                ),
            };
            let msg = match res {
                Ok(out) if out.skipped_already_fits && copy_if_already_fits => Ok(format!(
                    "Copied: {} ({}) already fits target.",
                    out.output_path.display(),
                    out.output_bytes.format_detailed()
                )),
                Ok(out) if out.skipped_already_fits => Ok(format!(
                    "Skipped: {} ({}) already fits target.",
                    out.output_path.display(),
                    out.output_bytes.format_detailed()
                )),
                Ok(out) => Ok(format!(
                    "Saved {} ({} -> {})",
                    out.output_path.display(),
                    out.input_bytes.format_decimal(),
                    out.output_bytes.format_detailed()
                )),
                Err(e) => Err(format!("{e}")),
            };
            tx.send(WorkerEvent::Finished(msg));
        });

        self.running_job = Some(RunningJob {
            cancel,
            rx,
            fraction: 0.0,
            label: "Starting...".to_owned(),
        });
    }

    fn start_pack_job(&mut self) {
        let inputs = self.pack.inputs.clone();
        let output = PathBuf::from(self.pack.output_path_text.trim());
        let format = self.pack.format;
        let level = self.pack.level;
        let overwrite = self.pack.overwrite;
        let cancel: CancelToken = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = self.wake_channel();

        thread::spawn(move || {
            let res = pack_archive(
                &inputs,
                &output,
                format,
                level,
                overwrite,
                &cancel_worker,
                |p| {
                    let frac = p
                        .entries_total
                        .map_or(0.5, |t| p.entries_done as f32 / t.max(1) as f32);
                    tx.send(WorkerEvent::Progress {
                        fraction: frac,
                        label: format!("Packing {}", p.current_entry),
                    });
                },
            );
            let msg = match res {
                Ok(out) => Ok(format!(
                    "Packed {} file(s) -> {} ({})",
                    out.files_packed,
                    out.output_path.display(),
                    out.output_bytes.format_detailed()
                )),
                Err(e) => Err(format!("{e}")),
            };
            tx.send(WorkerEvent::Finished(msg));
        });

        self.running_job = Some(RunningJob {
            cancel,
            rx,
            fraction: 0.0,
            label: "Packing...".to_owned(),
        });
    }

    fn start_extract_job(&mut self) {
        let Some(archive) = self.extract.archive_path.clone() else {
            return;
        };
        let dest = PathBuf::from(self.extract.dest_dir_text.trim());
        let max_size = match Bytes::parse(&self.extract.max_size_text) {
            Ok(b) => b,
            Err(e) => {
                self.set_err(format!("Invalid max unpacked limit: {e}"));
                return;
            }
        };
        let overwrite = self.extract.overwrite;
        let cancel: CancelToken = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = self.wake_channel();

        thread::spawn(move || {
            let res = extract_archive(&archive, &dest, max_size, overwrite, &cancel_worker, |p| {
                let frac = p
                    .entries_total
                    .map_or(0.5, |t| p.entries_done as f32 / t.max(1) as f32);
                tx.send(WorkerEvent::Progress {
                    fraction: frac,
                    label: format!("Extracting {}", p.current_entry),
                });
            });
            let msg = match res {
                Ok(out) => Ok(format!(
                    "Extracted {} file(s) ({}) into {}",
                    out.files_extracted,
                    out.bytes_written.format_detailed(),
                    out.dest_dir.display()
                )),
                Err(e) => Err(format!("{e}")),
            };
            tx.send(WorkerEvent::Finished(msg));
        });

        self.running_job = Some(RunningJob {
            cancel,
            rx,
            fraction: 0.0,
            label: "Extracting...".to_owned(),
        });
    }

    fn set_ok(&mut self, msg: impl Into<String>) {
        self.status_message = Some((msg.into(), false));
    }

    fn set_err(&mut self, msg: impl Into<String>) {
        self.status_message = Some((msg.into(), true));
    }

    /// Return a deterministic structured state dump for headless UI verification tests.
    pub fn state_dump(&self) -> String {
        format!(
            "mode={:?}\ntop_path={}\nmedia_loaded={}\nmedia_plan_ok={}\ntrim={:.2}..{:.2}\npack_inputs={}\nextract_entries={}\nsettings_open={}\n",
            self.mode,
            self.top_path_text,
            self.media.probe.is_some(),
            matches!(self.media.live_plan, Some(Ok(_))),
            self.media.timeline.edit.trim_start,
            self.media.timeline.edit.trim_end,
            self.pack.inputs.len(),
            self.extract.listing.as_ref().map_or(0, |l| l.entries.len()),
            self.settings_open
        )
    }
}

fn upload_texture(ctx: &egui::Context, name: &str, frame: &DecodedFrame) -> egui::TextureHandle {
    let img = ColorImage::from_rgba_unmultiplied(
        [frame.width as usize, frame.height as usize],
        &frame.rgba,
    );
    ctx.load_texture(name, img, TextureOptions::LINEAR)
}

/// Apply the unified dark `clamp` theme to an [`egui::Context`].
pub fn apply_theme(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    style.spacing.item_spacing = Vec2::new(6.0, 6.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.5);
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = Color32::from_rgb(14, 16, 22);
    style.visuals.window_fill = Color32::from_rgb(18, 21, 28);
    style.visuals.window_stroke = Stroke::new(1.0, Color32::from_rgb(48, 58, 76));
    style.visuals.widgets.inactive.corner_radius = CornerRadius::same(6);
    style.visuals.widgets.hovered.corner_radius = CornerRadius::same(6);
    style.visuals.widgets.active.corner_radius = CornerRadius::same(6);
    style.visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(98, 174, 255, 64);
    style.visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(122, 186, 255));
    style
        .text_styles
        .insert(TextStyle::Body, FontId::proportional(12.5));
    style
        .text_styles
        .insert(TextStyle::Button, FontId::proportional(12.0));
    ctx.set_global_style(style);
}

#[cfg(test)]
mod tests {
    use egui::{Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape};
    use tempfile::TempDir;

    use super::*;

    fn frame(app: &mut App, ctx: &egui::Context, events: Vec<Event>) -> FullOutput {
        let mut output = app.frame(
            ctx,
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
                events,
                ..Default::default()
            },
        );
        output.textures_delta.clear();
        output
    }

    fn click(app: &mut App, ctx: &egui::Context, label: &str) {
        let output = frame(app, ctx, Vec::new());
        let pos = output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                Shape::Text(text) if text.galley.text() == label => {
                    Some(text.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("could not find {label:?} in the rendered GUI"));
        frame(app, ctx, vec![Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            frame(
                app,
                ctx,
                vec![Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            );
        }
    }

    #[test]
    fn workspace_widgets_update_app_state() {
        let mut app = App::new(Config::default(), true);
        let ctx = egui::Context::default();
        apply_theme(&ctx);

        for (tab, mode) in [
            ("Archive Pack", WorkspaceMode::ArchivePack),
            ("Archive Extract", WorkspaceMode::ArchiveExtract),
        ] {
            click(&mut app, &ctx, tab);
            assert_eq!(app.mode, mode);
        }

        click(&mut app, &ctx, "Type or paste file/folder path...");
        frame(&mut app, &ctx, vec![Event::Text("clip.mp4".to_owned())]);
        assert_eq!(app.top_path_text, "clip.mp4");

        let dir = TempDir::new().unwrap();
        app.update(Msg::OpenPath(dir.path().to_owned()));
        assert_eq!(app.pack.inputs.len(), 1);
        click(&mut app, &ctx, "Remove");
        assert!(app.pack.inputs.is_empty());
    }
}
