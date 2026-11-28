//! In-app media preview decoding, timeline filmstrip/waveform extraction, safe lock-free PCM
//! ring buffer, and latency-corrected `cpal` audio-master playback clock with `Instant` fallback.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

use crate::ffmpeg::ChildGuard;
use crate::probe::{probe_keyframes, probe_path};

/// Safe, lock-free single-producer / single-consumer ring buffer for `f32` PCM samples.
///
/// Built on `Box<[AtomicU32]>` storing `f32::to_bits()` so it requires zero `unsafe` code
/// and never blocks the real-time `cpal` audio callback.
pub struct PcmRingBuffer {
    slots: Box<[AtomicU32]>,
    capacity: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
    active_epoch: AtomicU64,
    volume_bits: AtomicU32,
    muted: AtomicBool,
}

impl PcmRingBuffer {
    /// Allocate a ring buffer holding up to `capacity` interleaved `f32` samples.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1024);
        let slots = (0..cap)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            slots,
            capacity: cap,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            active_epoch: AtomicU64::new(1),
            volume_bits: AtomicU32::new(1.0_f32.to_bits()),
            muted: AtomicBool::new(false),
        }
    }

    /// Increment the generation epoch and drop any buffered stale samples immediately.
    pub fn bump_epoch(&self) -> u64 {
        let next = self.active_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let head = self.head.load(Ordering::Acquire);
        self.tail.store(head, Ordering::Release);
        next
    }

    /// Return the current generation epoch.
    pub fn epoch(&self) -> u64 {
        self.active_epoch.load(Ordering::Acquire)
    }

    /// Update linear playback volume (`0.0..=2.0`).
    pub fn set_volume(&self, vol: f32) {
        self.volume_bits
            .store(vol.clamp(0.0, 2.0).to_bits(), Ordering::Relaxed);
    }

    /// Update mute state.
    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Relaxed);
    }

    /// Effective volume gain (`0.0` when muted).
    pub fn effective_gain(&self) -> f32 {
        if self.muted.load(Ordering::Relaxed) {
            0.0
        } else {
            f32::from_bits(self.volume_bits.load(Ordering::Relaxed))
        }
    }

    /// Push samples tagged with `epoch`. Returns the number of samples written (0 if stale or full).
    pub fn push_slice(&self, epoch: u64, samples: &[f32]) -> usize {
        if self.active_epoch.load(Ordering::Acquire) != epoch {
            return 0;
        }
        let mut head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let free = self.capacity.saturating_sub(head.wrapping_sub(tail));
        let to_write = samples.len().min(free);
        for &s in &samples[..to_write] {
            self.slots[head % self.capacity].store(s.to_bits(), Ordering::Relaxed);
            head = head.wrapping_add(1);
        }
        self.head.store(head, Ordering::Release);
        to_write
    }

    /// Pop a single sample for the current epoch. Returns `None` on underrun.
    pub fn pop_sample(&self) -> Option<f32> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let bits = self.slots[tail % self.capacity].load(Ordering::Relaxed);
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(f32::from_bits(bits))
    }

    /// Current buffered sample count.
    pub fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        head.wrapping_sub(tail).min(self.capacity)
    }

    /// True if no samples are buffered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Optional wake callback invoked by background threads when new events arrive.
pub type WakeFn = Arc<dyn Fn() + Send + Sync>;

/// Channel sender paired with an optional UI wake callback invoked after each send.
pub struct WakeSender<T> {
    tx: Sender<T>,
    wake: Option<WakeFn>,
}

impl<T> Clone for WakeSender<T> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            wake: self.wake.clone(),
        }
    }
}

impl<T> WakeSender<T> {
    /// Pair a channel sender with an optional wake callback.
    pub const fn new(tx: Sender<T>, wake: Option<WakeFn>) -> Self {
        Self { tx, wake }
    }

    /// Send a message and wake the UI event loop if a callback is installed.
    pub fn send(&self, msg: T) {
        if self.tx.send(msg).is_ok()
            && let Some(cb) = &self.wake
        {
            cb();
        }
    }
}

/// Shared atomics updated from the real-time `cpal` callback for A/V sync.
pub struct AudioClockState {
    origin: Instant,
    sample_rate: u32,
    channels: u32,
    start_pos_bits: AtomicU64,
    /// Media frames already consumed BEFORE the start of the most recent callback buffer.
    anchor_frames: AtomicU64,
    /// Cumulative non-underrun media frames consumed across all callbacks in this epoch.
    consumed_frames: AtomicU64,
    latency_us: AtomicU64,
    last_callback_ns: AtomicU64,
    active_epoch: AtomicU64,
    alive: AtomicBool,
}

impl AudioClockState {
    /// Create a new shared audio clock state.
    pub fn new(sample_rate: u32, channels: u32) -> Self {
        Self {
            origin: Instant::now(),
            sample_rate: sample_rate.max(8_000),
            channels: channels.max(1),
            start_pos_bits: AtomicU64::new(0.0_f64.to_bits()),
            anchor_frames: AtomicU64::new(0),
            consumed_frames: AtomicU64::new(0),
            latency_us: AtomicU64::new(0),
            last_callback_ns: AtomicU64::new(0),
            active_epoch: AtomicU64::new(0),
            alive: AtomicBool::new(false),
        }
    }

    /// Reset audio clock for a new playback segment starting at `start_pos_secs`.
    pub fn reset(&self, epoch: u64, start_pos_secs: f64) {
        self.active_epoch.store(epoch, Ordering::Release);
        self.start_pos_bits
            .store(start_pos_secs.to_bits(), Ordering::Release);
        self.anchor_frames.store(0, Ordering::Release);
        self.consumed_frames.store(0, Ordering::Release);
        self.last_callback_ns
            .store(self.origin.elapsed().as_nanos() as u64, Ordering::Release);
        self.alive.store(true, Ordering::Release);
    }

    /// Mark audio stream as inactive or errored so [`PlaybackClock`] switches to monotonic fallback.
    pub fn mark_dead(&self) {
        self.alive.store(false, Ordering::Release);
    }

    /// Record consumed (non-underrun) PCM frames for a callback whose first sample plays after `latency`.
    pub fn record_callback(&self, epoch: u64, consumed_frames: u64, latency: Duration) {
        if consumed_frames == 0 || self.active_epoch.load(Ordering::Acquire) != epoch {
            return;
        }
        // Anchor to the media position of the FIRST sample in this buffer (before adding consumed_frames),
        // because `info.timestamp().playback` is the predicted output time for sample 0 of this buffer.
        let prev_total = self
            .consumed_frames
            .fetch_add(consumed_frames, Ordering::AcqRel);
        self.anchor_frames.store(prev_total, Ordering::Release);
        let lat_us = latency.as_micros().min(500_000) as u64;
        self.latency_us.store(lat_us, Ordering::Relaxed);
        self.last_callback_ns
            .store(self.origin.elapsed().as_nanos() as u64, Ordering::Release);
    }

    /// Compute latency-corrected, `Instant`-interpolated playback position in seconds,
    /// or `None` if audio is inactive or stalled.
    pub fn position_secs(&self) -> Option<f64> {
        let now_ns = self.origin.elapsed().as_nanos() as u64;
        let last_ns = self.last_callback_ns.load(Ordering::Acquire);
        let since_cb_secs = now_ns.saturating_sub(last_ns) as f64 / 1_000_000_000.0;
        self.position_secs_at_elapsed(since_cb_secs)
    }

    /// Compute latency-corrected playback position given an explicit elapsed time since the last callback.
    pub fn position_secs_at_elapsed(&self, since_cb_secs: f64) -> Option<f64> {
        if !self.alive.load(Ordering::Acquire) || since_cb_secs > 0.35 {
            return None;
        }
        let start = f64::from_bits(self.start_pos_bits.load(Ordering::Acquire));
        let anchor_frames = self.anchor_frames.load(Ordering::Acquire);
        let anchor_media = anchor_frames as f64 / f64::from(self.sample_rate);
        let latency = self.latency_us.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        // Clamp interpolation to 85 ms so we advance smoothly between callbacks without runaway.
        let interp = since_cb_secs.clamp(0.0, 0.085);
        // Apply elapsed time and output latency before clamping so startup latency holds at `start`.
        let media_offset = (anchor_media + interp - latency).max(0.0);
        Some(start + media_offset)
    }

    /// Device sample rate in Hz.
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Device channel count.
    pub const fn channels(&self) -> u32 {
        self.channels
    }
}

/// Playback timing clock supporting audio-master sync and seamless `Instant` fallback.
pub enum PlaybackClock {
    /// Synchronized to the `cpal` audio stream with latency compensation and fallback anchor.
    AudioMaster {
        /// Shared audio clock updated in `cpal` callback.
        audio: Arc<AudioClockState>,
        /// Last reported position used to anchor fallback cleanly if audio stops early.
        last_pos: f64,
        /// Wall-clock time of `last_pos`.
        last_instant: Instant,
    },
    /// Pure monotonic wall-clock timer (silent video, headless mode, or no audio device).
    Monotonic {
        /// Anchor playback position in seconds.
        anchor_pos: f64,
        /// Wall-clock instant of `anchor_pos`.
        anchor_instant: Instant,
    },
}

impl PlaybackClock {
    /// Construct a monotonic clock starting at `start_pos`.
    pub fn monotonic(start_pos: f64) -> Self {
        Self::Monotonic {
            anchor_pos: start_pos,
            anchor_instant: Instant::now(),
        }
    }

    /// Construct an audio-master clock starting at `start_pos`.
    pub fn audio_master(audio: Arc<AudioClockState>, start_pos: f64) -> Self {
        Self::AudioMaster {
            audio,
            last_pos: start_pos,
            last_instant: Instant::now(),
        }
    }

    /// Current playback timestamp in seconds; transitions smoothly to monotonic if audio dies.
    pub fn position_secs(&mut self) -> f64 {
        match self {
            Self::Monotonic {
                anchor_pos,
                anchor_instant,
            } => *anchor_pos + anchor_instant.elapsed().as_secs_f64(),
            Self::AudioMaster {
                audio,
                last_pos,
                last_instant,
            } => {
                if let Some(pos) = audio.position_secs() {
                    let monotonic_pos = pos.max(*last_pos);
                    *last_pos = monotonic_pos;
                    *last_instant = Instant::now();
                    monotonic_pos
                } else {
                    // Seamless handoff to monotonic clock on device error or short audio stream.
                    let anchor = *last_pos + last_instant.elapsed().as_secs_f64();
                    *self = Self::Monotonic {
                        anchor_pos: anchor,
                        anchor_instant: Instant::now(),
                    };
                    anchor
                }
            }
        }
    }
}

/// A decoded RGBA video frame for the preview canvas or timeline filmstrip.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    /// Presentation timestamp in seconds.
    pub timestamp_secs: f64,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Tightly packed RGBA8 pixel bytes (`width * height * 4`).
    pub rgba: Vec<u8>,
}

/// Asynchronous messages pushed from preview/asset threads into the GUI.
pub enum PreviewEvent {
    /// A single filmstrip thumbnail arrived.
    FilmstripThumb {
        /// File-load generation token.
        file_gen: u64,
        /// Thumbnail index (`0..total`).
        index: usize,
        /// Decoded thumbnail frame.
        frame: DecodedFrame,
    },
    /// Audio waveform peak buckets `(min, max)` are ready.
    WaveformReady {
        /// File-load generation token.
        file_gen: u64,
        /// Peak buckets normalized in `-1.0..=1.0`.
        buckets: Vec<(f32, f32)>,
    },
    /// Probed keyframe timestamps are ready.
    KeyframesReady {
        /// File-load generation token.
        file_gen: u64,
        /// Sorted keyframe timestamps in seconds.
        keyframes: Vec<f64>,
    },
    /// Exact single-frame scrub decode completed.
    ScrubFrameReady {
        /// File-load generation token.
        file_gen: u64,
        /// Decoded frame.
        frame: DecodedFrame,
    },
    /// Still image decoded for preview canvas.
    StillImageReady {
        /// File-load generation token.
        file_gen: u64,
        /// Decoded image frame.
        frame: DecodedFrame,
    },
    /// Non-fatal preview error message.
    Error {
        /// File-load generation token.
        file_gen: u64,
        /// Human-readable error detail.
        message: String,
    },
}

struct ActiveAudioDevice {
    _stream: Stream,
    ring: Arc<PcmRingBuffer>,
    clock: Arc<AudioClockState>,
}

/// Active playback session holding bounded video frame channel and cancellation flag.
struct ActivePlayback {
    epoch: u64,
    stop_flag: Arc<AtomicBool>,
    frame_rx: Receiver<DecodedFrame>,
    pending_frame: Option<DecodedFrame>,
    clock: PlaybackClock,
    trim_start: f64,
    trim_end: f64,
}

/// Controller for background timeline extraction, debounced scrubbing, and synced A/V preview playback.
pub struct PreviewEngine {
    tx: Sender<PreviewEvent>,
    rx: Receiver<PreviewEvent>,
    wake: Option<WakeFn>,
    file_gen: Arc<AtomicU64>,
    scrub_gen: Arc<AtomicU64>,
    audio_device: Option<ActiveAudioDevice>,
    playback: Option<ActivePlayback>,
    headless: bool,
    volume: f32,
    muted: bool,
}

/// Parameters for starting a preview playback session.
#[derive(Debug, Clone)]
pub struct PlaybackRequest {
    /// Source media path.
    pub path: PathBuf,
    /// Initial playback position in seconds.
    pub start_pos: f64,
    /// Trim start boundary in seconds.
    pub trim_start: f64,
    /// Trim end boundary in seconds.
    pub trim_end: f64,
    /// Selected video stream index (`0:<idx>`), if present.
    pub video_stream_index: Option<usize>,
    /// Selected audio stream index (`0:<idx>`), if present.
    pub audio_stream_index: Option<usize>,
    /// Display dimensions `(width, height)` of the video stream.
    pub src_dims: (u32, u32),
    /// Source effective FPS.
    pub src_fps: f64,
    /// Preview vertical resolution cap (`0` = native).
    pub max_height: u32,
    /// Preview FPS cap.
    pub max_fps: u32,
}

/// Parameters for background filmstrip, waveform, and keyframe extraction.
#[derive(Debug, Clone)]
pub struct TimelineExtractRequest {
    /// File-load generation token.
    pub file_gen: u64,
    /// Media file path.
    pub path: PathBuf,
    /// Media duration in seconds.
    pub duration_secs: f64,
    /// Selected video stream index (`0:<idx>`), if present.
    pub video_stream_index: Option<usize>,
    /// Selected audio stream index (`0:<idx>`), if present.
    pub audio_stream_index: Option<usize>,
    /// Number of filmstrip thumbnails to extract.
    pub filmstrip_frames: usize,
    /// Number of waveform peak buckets to compute.
    pub waveform_buckets: usize,
}

impl PreviewEngine {
    /// Create a preview engine. Pass `headless = true` in tests/offscreen mode to skip `cpal` init.
    pub fn new(headless: bool) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            tx,
            rx,
            wake: None,
            file_gen: Arc::new(AtomicU64::new(0)),
            scrub_gen: Arc::new(AtomicU64::new(0)),
            audio_device: None,
            playback: None,
            headless,
            volume: 1.0,
            muted: false,
        }
    }

    /// Install a UI wake callback invoked whenever a background preview event is sent.
    pub fn set_wake_callback(&mut self, wake: WakeFn) {
        self.wake = Some(wake);
    }

    /// Current file generation token.
    pub fn current_gen(&self) -> u64 {
        self.file_gen.load(Ordering::Acquire)
    }

    /// True if playback is currently active.
    pub fn is_playing(&self) -> bool {
        self.playback.is_some()
    }

    /// Update playback volume (`0.0..=2.0`).
    pub fn set_volume(&mut self, vol: f32) {
        self.volume = vol.clamp(0.0, 2.0);
        if let Some(dev) = &self.audio_device {
            dev.ring.set_volume(self.volume);
        }
    }

    /// Update mute state.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if let Some(dev) = &self.audio_device {
            dev.ring.set_muted(muted);
        }
    }

    /// Stop active playback and invalidate any in-flight asset extraction for the previous file.
    pub fn reset_for_new_file(&mut self) -> u64 {
        self.stop_playback();
        self.scrub_gen.fetch_add(1, Ordering::AcqRel);
        self.file_gen.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn wake_tx(&self) -> WakeSender<PreviewEvent> {
        WakeSender::new(self.tx.clone(), self.wake.clone())
    }

    /// Spawn background extraction for filmstrip thumbnails, waveform peaks, and keyframes.
    pub fn start_timeline_extraction(&self, req: TimelineExtractRequest) {
        if let Some(v_idx) = req.video_stream_index
            && req.duration_secs > 0.0
        {
            let tx = self.wake_tx();
            let gen_ref = Arc::clone(&self.file_gen);
            let p = req.path.clone();
            let file_gen = req.file_gen;
            let dur = req.duration_secs;
            let frames = req.filmstrip_frames;
            thread::spawn(move || {
                extract_filmstrip(
                    FilmstripParams {
                        file_gen,
                        path: &p,
                        duration_secs: dur,
                        count: frames,
                        video_stream_index: v_idx,
                    },
                    &gen_ref,
                    &tx,
                );
            });

            let tx_kf = self.wake_tx();
            let gen_kf = Arc::clone(&self.file_gen);
            let p_kf = req.path.clone();
            thread::spawn(move || {
                if let Ok(kfs) = probe_keyframes(&p_kf, Some(v_idx))
                    && gen_kf.load(Ordering::Acquire) == file_gen
                {
                    tx_kf.send(PreviewEvent::KeyframesReady {
                        file_gen,
                        keyframes: kfs,
                    });
                }
            });
        }

        if let Some(a_idx) = req.audio_stream_index
            && req.duration_secs > 0.0
        {
            let tx = self.wake_tx();
            let gen_ref = Arc::clone(&self.file_gen);
            let p = req.path;
            let file_gen = req.file_gen;
            let buckets = req.waveform_buckets;
            thread::spawn(move || {
                extract_waveform(file_gen, &gen_ref, &p, a_idx, buckets, &tx);
            });
        }
    }

    /// Decode a still image on a background thread for the preview canvas.
    pub fn load_still_image(&self, file_gen: u64, path: PathBuf, max_height: u32) {
        let tx = self.wake_tx();
        let gen_ref = Arc::clone(&self.file_gen);
        thread::spawn(move || match decode_still_preview(&path, max_height) {
            Ok(frame) if gen_ref.load(Ordering::Acquire) == file_gen => {
                tx.send(PreviewEvent::StillImageReady { file_gen, frame });
            }
            Err(e) if gen_ref.load(Ordering::Acquire) == file_gen => {
                tx.send(PreviewEvent::Error {
                    file_gen,
                    message: format!("preview image load failed: {e}"),
                });
            }
            _ => {}
        });
    }

    /// Decode a single accurate frame at `timestamp_secs` (cancels any earlier in-flight scrub).
    pub fn request_scrub_frame(
        &self,
        file_gen: u64,
        path: PathBuf,
        video_stream_index: usize,
        timestamp_secs: f64,
        max_height: u32,
    ) {
        let my_scrub = self.scrub_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let scrub_ref = Arc::clone(&self.scrub_gen);
        let gen_ref = Arc::clone(&self.file_gen);
        let tx = self.wake_tx();

        thread::spawn(move || {
            if scrub_ref.load(Ordering::Acquire) != my_scrub
                || gen_ref.load(Ordering::Acquire) != file_gen
            {
                return;
            }
            if let Ok(frame) =
                decode_single_video_frame(&path, video_stream_index, timestamp_secs, max_height)
                && scrub_ref.load(Ordering::Acquire) == my_scrub
                && gen_ref.load(Ordering::Acquire) == file_gen
            {
                tx.send(PreviewEvent::ScrubFrameReady { file_gen, frame });
            }
        });
    }

    /// Start live playback over `[req.start_pos, req.trim_end]` with preview resolution/FPS caps.
    pub fn start_playback(&mut self, req: PlaybackRequest) -> Result<()> {
        self.stop_playback();
        let dur = (req.trim_end - req.start_pos).max(0.05);

        let stop_flag = Arc::new(AtomicBool::new(false));
        let (frame_tx, frame_rx) = mpsc::sync_channel::<DecodedFrame>(4);

        let (epoch, clock) = if let Some(a_idx) = req.audio_stream_index
            && !self.headless
        {
            self.ensure_audio_device();
            if let Some(dev) = &self.audio_device {
                let epoch = dev.ring.bump_epoch();
                dev.clock.reset(epoch, req.start_pos);
                let ring = Arc::clone(&dev.ring);
                let clock_state = Arc::clone(&dev.clock);
                let stop_a = Arc::clone(&stop_flag);
                let params = AudioStreamParams {
                    path: req.path.clone(),
                    audio_stream_index: a_idx,
                    start_pos: req.start_pos,
                    duration: dur,
                    sample_rate: dev.clock.sample_rate(),
                    channels: dev.clock.channels(),
                    epoch,
                };
                thread::spawn(move || {
                    stream_audio_pcm(&params, &ring, &stop_a);
                });
                (
                    epoch,
                    PlaybackClock::audio_master(clock_state, req.start_pos),
                )
            } else {
                (1, PlaybackClock::monotonic(req.start_pos))
            }
        } else {
            (1, PlaybackClock::monotonic(req.start_pos))
        };

        if let Some(v_idx) = req.video_stream_index {
            let (pw, ph) = compute_preview_dims(req.src_dims.0, req.src_dims.1, req.max_height);
            let pfps = req
                .src_fps
                .min(f64::from(req.max_fps.max(1)))
                .clamp(1.0, 60.0);
            let stop_v = Arc::clone(&stop_flag);
            let vparams = VideoStreamParams {
                path: req.path,
                video_stream_index: v_idx,
                start_pos: req.start_pos,
                duration: dur,
                width: pw,
                height: ph,
                fps: pfps,
            };
            thread::spawn(move || {
                stream_video_frames(&vparams, &frame_tx, &stop_v);
            });
        }

        self.playback = Some(ActivePlayback {
            epoch,
            stop_flag,
            frame_rx,
            pending_frame: None,
            clock,
            trim_start: req.trim_start,
            trim_end: req.trim_end,
        });
        Ok(())
    }

    /// Stop active playback cleanly (kills child streams and flushes audio ring buffer).
    pub fn stop_playback(&mut self) {
        if let Some(pb) = self.playback.take() {
            pb.stop_flag.store(true, Ordering::Release);
            let _ = pb.epoch;
        }
        if let Some(dev) = &self.audio_device {
            dev.ring.bump_epoch();
            dev.clock.mark_dead();
        }
    }

    /// Drain all pending background preview events (filmstrip, waveform, scrub frames).
    pub fn poll_events(&self) -> Vec<PreviewEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    /// Poll active playback: returns `(current_playhead_secs, latest_due_frame, reached_trim_end)`.
    pub fn poll_playback(&mut self) -> Option<(f64, Option<DecodedFrame>, bool)> {
        let pb = self.playback.as_mut()?;
        let now_pos = pb.clock.position_secs();
        let reached_end = now_pos >= pb.trim_end - 0.015;

        let mut frame_to_show: Option<DecodedFrame> = None;

        // First check if a previously peeked frame is now due.
        if let Some(pending) = pb.pending_frame.take() {
            if pending.timestamp_secs <= now_pos + 0.012 {
                frame_to_show = Some(pending);
            } else {
                pb.pending_frame = Some(pending);
            }
        }

        // Pull newer frames up to the current clock position, dropping late ones to stay in sync.
        if pb.pending_frame.is_none() {
            while let Ok(f) = pb.frame_rx.try_recv() {
                if f.timestamp_secs <= now_pos + 0.012 {
                    frame_to_show = Some(f);
                } else {
                    pb.pending_frame = Some(f);
                    break;
                }
            }
        }

        let clamped_pos = now_pos.clamp(pb.trim_start, pb.trim_end);
        Some((clamped_pos, frame_to_show, reached_end))
    }

    fn ensure_audio_device(&mut self) {
        if self.audio_device.is_some() || self.headless {
            return;
        }
        match init_cpal_output(self.volume, self.muted) {
            Ok(dev) => self.audio_device = Some(dev),
            Err(e) => {
                log::warn!("cpal audio output unavailable (using silent clock fallback): {e}");
            }
        }
    }
}

impl Drop for PreviewEngine {
    fn drop(&mut self) {
        self.stop_playback();
    }
}

fn init_cpal_output(volume: f32, muted: bool) -> Result<ActiveAudioDevice> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .context("no default audio output device")?;
    let supported = device
        .default_output_config()
        .context("query default audio output config")?;
    let sample_format = supported.sample_format();
    let channels = supported.channels().clamp(1, 2);
    let sample_rate = supported.sample_rate();
    let config = StreamConfig {
        channels,
        sample_rate,
        buffer_size: cpal::BufferSize::Default,
    };

    // ~250 ms ring capacity
    let ring_cap = ((sample_rate as usize) * (channels as usize) / 4).max(8192);
    let ring = Arc::new(PcmRingBuffer::new(ring_cap));
    ring.set_volume(volume);
    ring.set_muted(muted);
    let clock = Arc::new(AudioClockState::new(sample_rate, u32::from(channels)));

    let err_clock = Arc::clone(&clock);
    let err_fn = move |err| {
        log::warn!("cpal output stream error: {err}");
        err_clock.mark_dead();
    };

    let cb_ctx = Arc::new(AudioCallbackCtx {
        channels: usize::from(channels),
        ramp_frames: ((sample_rate as usize) / 200).max(64),
        ring: Arc::clone(&ring),
        clock: Arc::clone(&clock),
        ramp_state: Mutex::new((0_u64, 0_usize)),
    });

    let stream = match sample_format {
        SampleFormat::F32 => {
            let ctx = Arc::clone(&cb_ctx);
            device.build_output_stream(
                config,
                move |data: &mut [f32], info: &cpal::OutputCallbackInfo| {
                    fill_audio_buffer(data, info, &ctx, |s| s);
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::I16 => {
            let ctx = Arc::clone(&cb_ctx);
            device.build_output_stream(
                config,
                move |data: &mut [i16], info: &cpal::OutputCallbackInfo| {
                    fill_audio_buffer(data, info, &ctx, |s| {
                        (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16
                    });
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::U16 => {
            let ctx = Arc::clone(&cb_ctx);
            device.build_output_stream(
                config,
                move |data: &mut [u16], info: &cpal::OutputCallbackInfo| {
                    fill_audio_buffer(data, info, &ctx, |s| {
                        (((s.clamp(-1.0, 1.0) * 0.5) + 0.5) * f32::from(u16::MAX)) as u16
                    });
                },
                err_fn,
                None,
            )?
        }
        other => bail!("unsupported cpal sample format {other:?}"),
    };

    stream.play().context("start cpal output stream")?;
    Ok(ActiveAudioDevice {
        _stream: stream,
        ring,
        clock,
    })
}

struct AudioCallbackCtx {
    channels: usize,
    ramp_frames: usize,
    ring: Arc<PcmRingBuffer>,
    clock: Arc<AudioClockState>,
    ramp_state: Mutex<(u64, usize)>,
}

fn fill_audio_buffer<T, F>(
    data: &mut [T],
    info: &cpal::OutputCallbackInfo,
    ctx: &AudioCallbackCtx,
    convert: F,
) where
    F: Fn(f32) -> T,
{
    let cur_epoch = ctx.ring.epoch();
    let gain = ctx.ring.effective_gain();
    let mut ramp_pos = ctx.ramp_frames;
    if let Ok(mut guard) = ctx.ramp_state.try_lock() {
        if guard.0 != cur_epoch {
            *guard = (cur_epoch, 0);
        }
        ramp_pos = guard.1;
    }

    let mut consumed_samples = 0_usize;
    let ch = ctx.channels.max(1);
    for (idx, slot) in data.iter_mut().enumerate() {
        let frame_idx = idx / ch;
        let ramp = if ramp_pos + frame_idx < ctx.ramp_frames {
            (ramp_pos + frame_idx) as f32 / ctx.ramp_frames as f32
        } else {
            1.0
        };
        let sample = match ctx.ring.pop_sample() {
            Some(s) => {
                consumed_samples += 1;
                s * gain * ramp
            }
            None => 0.0,
        };
        *slot = convert(sample);
    }

    let consumed_frames = (consumed_samples / ch) as u64;
    if let Ok(mut guard) = ctx.ramp_state.try_lock() {
        guard.1 = guard
            .1
            .saturating_add(consumed_frames as usize)
            .min(ctx.ramp_frames);
    }
    if consumed_frames > 0 {
        let ts = info.timestamp();
        let latency = ts.playback.duration_since(ts.callback);
        ctx.clock
            .record_callback(cur_epoch, consumed_frames, latency);
    }
}

/// Compute even-aligned preview dimensions capped at `max_height` (`0` = native).
pub fn compute_preview_dims(src_w: u32, src_h: u32, max_height: u32) -> (u32, u32) {
    let w = src_w.max(2);
    let h = src_h.max(2);
    if max_height == 0 || h <= max_height {
        return ((w & !1).max(2), (h & !1).max(2));
    }
    let ratio = f64::from(w) / f64::from(h);
    let new_h = (max_height & !1).max(2);
    let new_w = ((f64::from(new_h) * ratio).round() as u32 & !1).max(2);
    (new_w, new_h)
}

struct VideoStreamParams {
    path: PathBuf,
    video_stream_index: usize,
    start_pos: f64,
    duration: f64,
    width: u32,
    height: u32,
    fps: f64,
}

fn stream_video_frames(
    params: &VideoStreamParams,
    tx: &SyncSender<DecodedFrame>,
    stop: &AtomicBool,
) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if params.start_pos > 0.0 {
        cmd.args(["-ss", &format!("{:.6}", params.start_pos)]);
    }
    cmd.arg("-i")
        .arg(&params.path)
        .args([
            "-t",
            &format!("{:.6}", params.duration),
            "-map",
            &format!("0:{}", params.video_stream_index),
            "-an",
            "-vf",
            &format!(
                "fps={:.4},scale={}:{}:flags=bilinear,setsar=1",
                params.fps, params.width, params.height
            ),
            "-fps_mode",
            "cfr",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let Ok(child) = cmd.spawn() else { return };
    let mut guard = ChildGuard::new(child);
    let Some(mut stdout) = guard.as_mut().and_then(|c| c.stdout.take()) else {
        return;
    };

    let frame_len = (params.width as usize) * (params.height as usize) * 4;
    let mut frame_idx = 0_u64;
    while !stop.load(Ordering::Acquire) {
        let mut buf = vec![0_u8; frame_len];
        if stdout.read_exact(&mut buf).is_err() {
            break;
        }
        let pts = params.start_pos + (frame_idx as f64 / params.fps);
        frame_idx += 1;
        let frame = DecodedFrame {
            timestamp_secs: pts,
            width: params.width,
            height: params.height,
            rgba: buf,
        };
        if tx.send(frame).is_err() {
            break;
        }
    }
}

struct AudioStreamParams {
    path: PathBuf,
    audio_stream_index: usize,
    start_pos: f64,
    duration: f64,
    sample_rate: u32,
    channels: u32,
    epoch: u64,
}

fn stream_audio_pcm(params: &AudioStreamParams, ring: &PcmRingBuffer, stop: &AtomicBool) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if params.start_pos > 0.0 {
        cmd.args(["-ss", &format!("{:.6}", params.start_pos)]);
    }
    cmd.arg("-i")
        .arg(&params.path)
        .args([
            "-t",
            &format!("{:.6}", params.duration),
            "-map",
            &format!("0:{}", params.audio_stream_index),
            "-vn",
            "-ar",
            &params.sample_rate.to_string(),
            "-ac",
            &params.channels.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let Ok(child) = cmd.spawn() else { return };
    let mut guard = ChildGuard::new(child);
    let Some(mut stdout) = guard.as_mut().and_then(|c| c.stdout.take()) else {
        return;
    };

    let mut raw = vec![0_u8; 4096 * 4];
    let mut samples = Vec::with_capacity(4096);
    while !stop.load(Ordering::Acquire) && ring.epoch() == params.epoch {
        let Ok(n) = stdout.read(&mut raw) else { break };
        if n == 0 {
            break;
        }
        samples.clear();
        for chunk in raw[..n].as_chunks::<4>().0 {
            samples.push(f32::from_le_bytes(*chunk));
        }
        let mut offset = 0_usize;
        while offset < samples.len()
            && !stop.load(Ordering::Acquire)
            && ring.epoch() == params.epoch
        {
            let written = ring.push_slice(params.epoch, &samples[offset..]);
            if written == 0 {
                thread::sleep(Duration::from_millis(5));
            } else {
                offset += written;
            }
        }
    }
}

struct FilmstripParams<'a> {
    file_gen: u64,
    path: &'a Path,
    duration_secs: f64,
    count: usize,
    video_stream_index: usize,
}

fn extract_filmstrip(
    params: FilmstripParams<'_>,
    gen_ref: &AtomicU64,
    tx: &WakeSender<PreviewEvent>,
) {
    let n = params.count.clamp(4, 120);
    let thumb_h = 56_u32;
    let thumb_w = probe_path(params.path)
        .ok()
        .and_then(|p| p.video)
        .map(|v| {
            let ratio = f64::from(v.display_width.max(2)) / f64::from(v.display_height.max(2));
            ((f64::from(thumb_h) * ratio).round() as u32 & !1).clamp(32, 160)
        })
        .unwrap_or(96);

    let rate = (n as f64 / params.duration_secs.max(0.5)).clamp(0.05, 30.0);
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(params.path)
        .args([
            "-map",
            &format!("0:{}", params.video_stream_index),
            "-an",
            "-vf",
            &format!("fps={rate:.6},scale={thumb_w}:{thumb_h}:flags=fast_bilinear,setsar=1"),
            "-frames:v",
            &n.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let Ok(child) = cmd.spawn() else { return };
    let mut guard = ChildGuard::new(child);
    let Some(mut stdout) = guard.as_mut().and_then(|c| c.stdout.take()) else {
        return;
    };

    let frame_len = (thumb_w as usize) * (thumb_h as usize) * 4;
    for idx in 0..n {
        if gen_ref.load(Ordering::Acquire) != params.file_gen {
            break;
        }
        let mut buf = vec![0_u8; frame_len];
        if stdout.read_exact(&mut buf).is_err() {
            break;
        }
        let ts = (idx as f64 / n as f64) * params.duration_secs;
        tx.send(PreviewEvent::FilmstripThumb {
            file_gen: params.file_gen,
            index: idx,
            frame: DecodedFrame {
                timestamp_secs: ts,
                width: thumb_w,
                height: thumb_h,
                rgba: buf,
            },
        });
    }
}

fn extract_waveform(
    file_gen: u64,
    gen_ref: &AtomicU64,
    path: &Path,
    audio_stream_index: usize,
    bucket_count: usize,
    tx: &WakeSender<PreviewEvent>,
) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-map",
            &format!("0:{audio_stream_index}"),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "4000",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let Ok(child) = cmd.spawn() else { return };
    let mut guard = ChildGuard::new(child);
    let Some(mut stdout) = guard.as_mut().and_then(|c| c.stdout.take()) else {
        return;
    };

    // Stream raw low-rate PCM and reduce into fixed buckets (downsampling in chunks for low RAM).
    let mut all_peaks: Vec<(f32, f32)> = Vec::with_capacity(bucket_count * 4);
    let mut raw = vec![0_u8; 4096 * 4];
    while gen_ref.load(Ordering::Acquire) == file_gen {
        let Ok(n) = stdout.read(&mut raw) else { break };
        if n == 0 {
            break;
        }
        let mut lo = 0.0_f32;
        let mut hi = 0.0_f32;
        let mut cnt = 0_usize;
        for chunk in raw[..n].as_chunks::<4>().0 {
            let s = f32::from_le_bytes(*chunk).clamp(-1.0, 1.0);
            lo = lo.min(s);
            hi = hi.max(s);
            cnt += 1;
            if cnt >= 64 {
                all_peaks.push((lo, hi));
                lo = 0.0;
                hi = 0.0;
                cnt = 0;
            }
        }
        if cnt > 0 {
            all_peaks.push((lo, hi));
        }
    }

    if gen_ref.load(Ordering::Acquire) != file_gen || all_peaks.is_empty() {
        return;
    }

    let target = bucket_count.clamp(32, 4096);
    let mut buckets = Vec::with_capacity(target);
    let len = all_peaks.len();
    for i in 0..target {
        let start = i * len / target;
        let end = ((i + 1) * len / target).max(start + 1).min(len);
        let mut lo = 0.0_f32;
        let mut hi = 0.0_f32;
        for &(a, b) in &all_peaks[start..end] {
            lo = lo.min(a);
            hi = hi.max(b);
        }
        buckets.push((lo, hi));
    }

    tx.send(PreviewEvent::WaveformReady { file_gen, buckets });
}

fn decode_single_video_frame(
    path: &Path,
    video_stream_index: usize,
    timestamp_secs: f64,
    max_height: u32,
) -> Result<DecodedFrame> {
    let probe = probe_path(path)?;
    let v = probe.video.context("no video stream")?;
    let (w, h) = compute_preview_dims(v.display_width, v.display_height, max_height);

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        &format!("{:.6}", timestamp_secs.max(0.0)),
        "-i",
    ])
    .arg(path)
    .args([
        "-map",
        &format!("0:{video_stream_index}"),
        "-an",
        "-frames:v",
        "1",
        "-vf",
        &format!("scale={w}:{h}:flags=bilinear,setsar=1"),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "pipe:1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

    let mut guard = ChildGuard::new(cmd.spawn().context("spawn ffmpeg scrub frame")?);
    let mut stdout = guard
        .as_mut()
        .and_then(|c| c.stdout.take())
        .context("capture scrub stdout")?;
    let mut rgba = vec![0_u8; (w as usize) * (h as usize) * 4];
    stdout
        .read_exact(&mut rgba)
        .context("read single scrub frame")?;

    Ok(DecodedFrame {
        timestamp_secs,
        width: w,
        height: h,
        rgba,
    })
}

fn decode_still_preview(path: &Path, max_height: u32) -> Result<DecodedFrame> {
    use image::{DynamicImage, GenericImageView, ImageDecoder, ImageReader};

    let reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut decoder = reader.into_decoder()?;
    let orient = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder)?;
    if let Some(o) = orient {
        img.apply_orientation(o);
    }
    let (w, h) = img.dimensions();
    let (tw, th) = compute_preview_dims(w, h, max_height);
    let resized = if (tw, th) != (w, h) {
        crate::image::resize_image(
            &img,
            crate::units::Dimensions {
                width: tw,
                height: th,
            },
        )?
    } else {
        img
    };
    let rgba = resized.to_rgba8();
    let (rw, rh) = rgba.dimensions();
    Ok(DecodedFrame {
        timestamp_secs: 0.0,
        width: rw,
        height: rh,
        rgba: rgba.into_raw(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_ring_buffer_push_pop_wrap_and_epoch_flush() {
        let ring = PcmRingBuffer::new(1024);
        let ep1 = ring.epoch();
        let data: Vec<f32> = (0..600).map(|i| i as f32 * 0.001).collect();
        assert_eq!(ring.push_slice(ep1, &data), 600);
        assert_eq!(ring.len(), 600);

        for i in 0..400 {
            let s = ring.pop_sample().unwrap();
            assert!((s - i as f32 * 0.001).abs() < 1e-6);
        }
        assert_eq!(ring.len(), 200);

        // Wrap around capacity.
        let more: Vec<f32> = vec![0.5; 700];
        assert_eq!(ring.push_slice(ep1, &more), 700);
        assert_eq!(ring.len(), 900);

        // Bumping epoch immediately flushes stale buffered samples and rejects old pushes.
        let ep2 = ring.bump_epoch();
        assert!(ring.is_empty());
        assert_eq!(ring.push_slice(ep1, &[1.0, 2.0]), 0);
        assert_eq!(ring.push_slice(ep2, &[0.25, 0.75]), 2);
        assert_eq!(ring.pop_sample(), Some(0.25));
    }

    #[test]
    fn playback_clock_anchors_buffer_start_subtracts_latency_and_falls_back() {
        let audio = Arc::new(AudioClockState::new(48_000, 2));
        audio.reset(1, 10.0);
        // First buffer: starts at media offset 0.0s with 50 ms device latency.
        // Deterministically verify elapsed < 50 ms holds at 10.0s and elapsed = 60 ms advances by 10 ms.
        audio.record_callback(1, 48_000, Duration::from_millis(50));
        let p_before = audio.position_secs_at_elapsed(0.012).unwrap();
        assert!(
            (p_before - 10.0).abs() < 1e-6,
            "first callback must hold at start during 50ms startup latency, got {p_before}"
        );
        let p_after = audio.position_secs_at_elapsed(0.060).unwrap();
        assert!(
            (p_after - 10.010).abs() < 1e-6,
            "expected 10.010s at 60ms elapsed with 50ms latency, got {p_after}"
        );

        // Second buffer: starts at 1.0s -> with 50ms latency, heard position at elapsed=0 is 10.95s.
        audio.record_callback(1, 1024, Duration::from_millis(50));
        let p1 = audio.position_secs_at_elapsed(0.0).unwrap();
        assert!((p1 - 10.95).abs() < 1e-6, "unexpected p1={p1}");

        // Underrun callback with 0 consumed frames must NOT advance anchor or cause drift.
        audio.record_callback(1, 0, Duration::from_millis(50));
        let p_underrun = audio.position_secs_at_elapsed(0.0).unwrap();
        assert!((p_underrun - p1).abs() < 1e-6);

        // Kill audio -> seamless transition to monotonic fallback without jumping backward.
        let mut clock = PlaybackClock::audio_master(Arc::clone(&audio), 10.0);
        let before_fallback = clock.position_secs();
        audio.mark_dead();
        let p2 = clock.position_secs();
        assert!(
            p2 >= before_fallback,
            "clock jumped backward on fallback: {p2} < {before_fallback}"
        );
        assert!(matches!(clock, PlaybackClock::Monotonic { .. }));
    }
}
