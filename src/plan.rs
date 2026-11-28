//! Pure deterministic size-budget planner for video, audio, and images.

use std::fmt;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::config::{AudioCodec, Config, HwBackend, ImageFormat, VideoCodec};
use crate::probe::{DetectedHwEncoder, MediaKind, ProbeResult};
use crate::units::{BitsPerSec, Bytes, Dimensions, Fps, ResolutionSpec, Seconds};

/// Standard vertical resolution rungs for the BPP squeeze ladder.
const RESOLUTION_RUNGS: [u32; 8] = [2160, 1440, 1080, 720, 540, 480, 360, 240];

/// Errors produced during planning before any encoding starts.
#[derive(Debug, Error, PartialEq)]
pub enum PlanError {
    /// Trim start is not strictly before trim end.
    #[error("invalid trim range: start ({start}) must be less than end ({end})")]
    InvalidTrimRange {
        /// Trim start.
        start: Seconds,
        /// Trim end.
        end: Seconds,
    },
    /// Trim start exceeds media duration.
    #[error("trim start ({start}) exceeds media duration ({duration})")]
    TrimOutOfBounds {
        /// Trim start.
        start: Seconds,
        /// Media duration.
        duration: Seconds,
    },
    /// Target size is too small for container overhead and pinned audio bitrate.
    #[error("target size {target} is too small for {duration} (minimum needed: ~{minimum})")]
    TargetTooSmall {
        /// Requested target size.
        target: Bytes,
        /// Clipped duration.
        duration: Seconds,
        /// Minimum feasible size.
        minimum: Bytes,
    },
    /// Media lacks duration metadata needed for bitrate planning.
    #[error("cannot plan bitrate without media duration")]
    MissingDuration,
    /// Unsupported media kind passed to media planner.
    #[error("unsupported media kind {0:?} for media compression")]
    UnsupportedMediaKind(MediaKind),
    /// Lossless copy requires a video or audio input.
    #[error("stream copy (--copy) is only supported for video or audio")]
    CopyNotSupported,
    /// Animated images cannot be written to still-only formats without dropping frames.
    #[error(
        "animated image cannot be saved as {format:?} without dropping frames (use gif, webp, or png)"
    )]
    AnimatedFormatUnsupported {
        /// Requested output format.
        format: String,
    },
    /// Video/audio codecs are incompatible with the target container extension.
    #[error("codec combination ({detail}) is not supported in .{container} container")]
    IncompatibleContainer {
        /// Codec description.
        detail: String,
        /// Target container extension.
        container: String,
    },
}

/// Non-fatal warnings surfaced in dry-run output and the GUI plan card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanWarning {
    /// Video BPP fell below the codec floor (typically due to pinned resolution/FPS or extreme budget).
    LowBpp {
        /// Resulting bits per pixel.
        bpp_milli: u32,
        /// Recommended floor in milli-BPP.
        floor_milli: u32,
    },
    /// Stream copy (`-c copy`) snaps the start cut to the preceding keyframe.
    KeyframeSnap {
        /// Requested start time.
        requested: String,
        /// Actual preceding keyframe if known.
        snapped: Option<String>,
    },
    /// Stream copy was combined with a target size; exact size cannot be guaranteed without re-encoding.
    CopyWithTargetSize,
    /// Hardware encoding under a tight budget may look worse than software 2-pass.
    HwTightBudget,
    /// Hardware encoding requested but no working hardware encoder was found; using software.
    HwUnavailableFallback,
    /// Animated image routed through ffmpeg video/image pipeline so frames aren't dropped.
    AnimatedImageViaFfmpeg,
    /// Output resolution was scaled down to fit the size budget.
    Downscaled {
        /// Original dimensions.
        from: Dimensions,
        /// Planned dimensions.
        to: Dimensions,
    },
}

impl fmt::Display for PlanWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LowBpp {
                bpp_milli,
                floor_milli,
            } => write!(
                f,
                "very tight bitrate ({:.3} BPP < recommended {:.3} BPP); expect compression artifacts",
                f64::from(*bpp_milli) / 1000.0,
                f64::from(*floor_milli) / 1000.0
            ),
            Self::KeyframeSnap { requested, snapped } => match snapped {
                Some(s) => write!(
                    f,
                    "lossless copy snaps start {requested} to preceding keyframe {s} (re-encode for exact cut)"
                ),
                None => write!(
                    f,
                    "lossless copy (-c copy) snaps cuts to keyframes; re-encode for frame-accurate trim"
                ),
            },
            Self::CopyWithTargetSize => write!(
                f,
                "lossless copy cannot adjust bitrate; if output exceeds target size, re-encoding is required"
            ),
            Self::HwTightBudget => write!(
                f,
                "hardware encoder selected under a tight budget; software 2-pass yields higher quality"
            ),
            Self::HwUnavailableFallback => write!(
                f,
                "no working hardware encoder found for selected codec; falling back to software 2-pass"
            ),
            Self::AnimatedImageViaFfmpeg => write!(
                f,
                "animated image detected; routing through ffmpeg to preserve animation frames"
            ),
            Self::Downscaled { from, to } => {
                write!(
                    f,
                    "scaling down {from} -> {to} to preserve visual quality within budget"
                )
            }
        }
    }
}

/// User request parameters fed into the planner.
#[derive(Debug, Clone, Default)]
pub struct CompressRequest {
    /// Target file size budget (None = trim-only or default quality pass).
    pub target_size: Option<Bytes>,
    /// Trim start timestamp.
    pub start: Option<Seconds>,
    /// Trim end timestamp.
    pub end: Option<Seconds>,
    /// Request lossless stream copy (`-c copy`).
    pub copy: bool,
    /// Force re-encoding even when input already fits under `target_size`.
    pub force: bool,
    /// Explicit video codec override.
    pub video_codec: Option<VideoCodec>,
    /// Explicit resolution cap/pin override.
    pub resolution: Option<ResolutionSpec>,
    /// Pin exact FPS.
    pub fps: Option<Fps>,
    /// Cap maximum FPS without forcing upsampling.
    pub max_fps: Option<Fps>,
    /// Explicit hardware encoding toggle (`Some(true)` / `Some(false)`).
    pub hw_encode: Option<bool>,
    /// Hardware backend preference.
    pub hw_backend: Option<HwBackend>,
    /// Explicit audio codec override.
    pub audio_codec: Option<AudioCodec>,
    /// Explicit audio bitrate override.
    pub audio_bitrate: Option<BitsPerSec>,
    /// Downmix audio to mono.
    pub mono: bool,
    /// Cap or pin audio sample rate.
    pub sample_rate: Option<u32>,
    /// Strip audio stream completely.
    pub no_audio: bool,
    /// Explicit output image format.
    pub image_format: Option<ImageFormat>,
    /// Opt-in format switching for images when native format cannot fit cleanly.
    pub auto_format: bool,
    /// Minimum quality floor (`1..=100`) before downscaling images.
    pub quality_floor: Option<u8>,
    /// Keep EXIF/GPS metadata instead of stripping.
    pub keep_metadata: bool,
}

/// Planned audio track settings inside a video encode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedAudioTrack {
    /// Output audio codec.
    pub codec: AudioCodec,
    /// Target audio bitrate.
    pub bitrate: BitsPerSec,
    /// Output channel count (`1` or `2`).
    pub channels: u32,
    /// Optional sample-rate override.
    pub sample_rate: Option<u32>,
}

/// Plan for a lossless `-c copy` trim.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamCopyPlan {
    /// Selected video stream index (`0:<idx>`), if present.
    pub video_stream_index: Option<usize>,
    /// Selected audio stream index (`0:<idx>`), if present.
    pub audio_stream_index: Option<usize>,
    /// Probed video codec name (`h264`, `theora`, `vp9`, ...), if present.
    pub video_codec_name: Option<String>,
    /// Probed audio codec name (`aac`, `opus`, `vorbis`, ...), if present.
    pub audio_codec_name: Option<String>,
    /// Trim start.
    pub start: Seconds,
    /// Trim end.
    pub end: Seconds,
    /// Keyframe-snapped start if keyframes were probed.
    pub snapped_start: Option<Seconds>,
    /// Effective clipped duration.
    pub duration: Seconds,
    /// Optional size ceiling to verify after copy.
    pub target_size: Option<Bytes>,
    /// Estimated byte size (proportional to trimmed fraction).
    pub estimated_size: Bytes,
    /// Output container extension (matches source).
    pub container_ext: String,
    /// Warnings.
    pub warnings: Vec<PlanWarning>,
}

/// Plan for a video transcode.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoPlan {
    /// Selected source video stream index (`0:<idx>`).
    pub video_stream_index: usize,
    /// Selected source audio stream index (`0:<idx>`), if audio is retained.
    pub audio_stream_index: Option<usize>,
    /// Target size ceiling (if budgeted).
    pub target_size: Option<Bytes>,
    /// Output video codec.
    pub codec: VideoCodec,
    /// Container extension (`mp4` or `webm`).
    pub container_ext: String,
    /// Active hardware encoder if HW encode is selected and available.
    pub hw_encoder: Option<DetectedHwEncoder>,
    /// Whether to run 2-pass rate control.
    pub two_pass: bool,
    /// Planned output dimensions (always even-aligned).
    pub dimensions: Dimensions,
    /// Planned output FPS.
    pub fps: Fps,
    /// Planned video stream bitrate.
    pub video_bitrate: BitsPerSec,
    /// Planned audio track (`None` if stripped or sourceless).
    pub audio: Option<PlannedAudioTrack>,
    /// Trim start.
    pub start: Seconds,
    /// Trim end.
    pub end: Seconds,
    /// Effective trimmed duration.
    pub duration: Seconds,
    /// Estimated output size in bytes.
    pub estimated_size: Bytes,
    /// Resulting bits-per-pixel.
    pub bpp: f64,
    /// Convert HDR BT.2020/PQ/HLG to SDR `yuv420p`.
    pub needs_hdr_tonemap: bool,
    /// Convert 10-bit SDR to 8-bit `yuv420p`.
    pub needs_8bit_convert: bool,
    /// Strip container metadata tags.
    pub strip_metadata: bool,
    /// Warnings.
    pub warnings: Vec<PlanWarning>,
}

/// Plan for an audio-only transcode.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioPlan {
    /// Selected source audio stream index (`0:<idx>`).
    pub audio_stream_index: usize,
    /// Target size ceiling (if budgeted).
    pub target_size: Option<Bytes>,
    /// Output audio codec.
    pub codec: AudioCodec,
    /// Output file extension.
    pub container_ext: String,
    /// Target bitrate.
    pub bitrate: BitsPerSec,
    /// Channel count (`1` or `2`).
    pub channels: u32,
    /// Optional sample-rate override.
    pub sample_rate: Option<u32>,
    /// Trim start.
    pub start: Seconds,
    /// Trim end.
    pub end: Seconds,
    /// Effective duration.
    pub duration: Seconds,
    /// Estimated output size.
    pub estimated_size: Bytes,
    /// Strip metadata tags.
    pub strip_metadata: bool,
    /// Warnings.
    pub warnings: Vec<PlanWarning>,
}

/// Plan for an image optimization / size-budget encode.
#[derive(Debug, Clone, PartialEq)]
pub struct ImagePlan {
    /// Target size budget (if set).
    pub target_size: Option<Bytes>,
    /// Output image format.
    pub output_format: ImageFormat,
    /// Whether opt-in `--auto-format` is enabled.
    pub auto_format: bool,
    /// Source orientation-corrected dimensions.
    pub source_dimensions: Dimensions,
    /// Optional pinned max dimensions.
    pub pinned_dimensions: Option<Dimensions>,
    /// Quality floor (`1..=100`) before downscaling.
    pub quality_floor: u8,
    /// Keep EXIF/GPS metadata when true.
    pub keep_metadata: bool,
    /// True if image is animated (routed through ffmpeg).
    pub is_animated: bool,
    /// Output file extension.
    pub extension: String,
    /// Warnings.
    pub warnings: Vec<PlanWarning>,
}

/// Unified output of the planner.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaPlan {
    /// Input already fits within target with no trim/override requested.
    NoOpAlreadyFits {
        /// Input file size.
        input_size: Bytes,
        /// Target file size.
        target_size: Bytes,
    },
    /// Lossless `-c copy` trim.
    StreamCopy(StreamCopyPlan),
    /// Video transcode.
    Video(VideoPlan),
    /// Audio-only transcode.
    Audio(AudioPlan),
    /// Image compression/resize.
    Image(ImagePlan),
}

impl MediaPlan {
    /// Suggested output file extension for this plan.
    pub fn output_extension<'a>(&'a self, input_path: &'a Path) -> &'a str {
        match self {
            Self::NoOpAlreadyFits { .. } => input_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("bin"),
            Self::StreamCopy(p) => &p.container_ext,
            Self::Video(p) => &p.container_ext,
            Self::Audio(p) => &p.container_ext,
            Self::Image(p) => &p.extension,
        }
    }

    /// Derive default non-overwriting output path (`<stem>_clamped.<ext>` in source directory).
    pub fn default_output_path(&self, input_path: &Path) -> PathBuf {
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let ext = self.output_extension(input_path);
        let parent = input_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        parent.join(format!("{stem}_clamped.{ext}"))
    }

    /// Return any plan warnings.
    pub fn warnings(&self) -> &[PlanWarning] {
        match self {
            Self::NoOpAlreadyFits { .. } => &[],
            Self::StreamCopy(p) => &p.warnings,
            Self::Video(p) => &p.warnings,
            Self::Audio(p) => &p.warnings,
            Self::Image(p) => &p.warnings,
        }
    }
}

/// Build a deterministic compression/trimming plan from probe data, request overrides, and config.
///
/// `detected_hw` and `snapped_keyframe` are injected by callers so `plan_media` stays 100% pure
/// and side-effect-free for unit tests and live GUI slider drags.
pub fn plan_media(
    probe: &ProbeResult,
    req: &CompressRequest,
    cfg: &Config,
    detected_hw: Option<DetectedHwEncoder>,
    snapped_keyframe: Option<Seconds>,
) -> Result<MediaPlan, PlanError> {
    match probe.kind {
        MediaKind::Video => plan_video(probe, req, cfg, detected_hw, snapped_keyframe),
        MediaKind::Audio => plan_audio(probe, req, cfg, snapped_keyframe),
        MediaKind::Image => plan_image(probe, req, cfg),
        other => Err(PlanError::UnsupportedMediaKind(other)),
    }
}

fn resolve_trim(
    total_duration: f64,
    start: Option<Seconds>,
    end: Option<Seconds>,
) -> Result<(Seconds, Seconds, Seconds, bool), PlanError> {
    let s = start.map_or(0.0, Seconds::as_f64);
    let e = end
        .map_or(total_duration, Seconds::as_f64)
        .min(total_duration);
    if s >= total_duration {
        return Err(PlanError::TrimOutOfBounds {
            start: Seconds(s),
            duration: Seconds(total_duration),
        });
    }
    if s >= e {
        return Err(PlanError::InvalidTrimRange {
            start: Seconds(s),
            end: Seconds(e),
        });
    }
    let trimmed = s > 0.01 || (total_duration - e) > 0.01;
    let dur = e - s;
    Ok((Seconds(s), Seconds(e), Seconds(dur), trimmed))
}

/// Resolve an appropriate container extension for the selected video and optional audio codec.
fn resolve_video_container(video: VideoCodec, audio: Option<AudioCodec>) -> &'static str {
    match (video, audio) {
        (VideoCodec::Vp9, Some(AudioCodec::Aac | AudioCodec::Mp3)) => "mp4",
        (VideoCodec::Vp9, _) => "webm",
        _ => "mp4",
    }
}

/// Validate that an explicit output path extension is compatible with the FFmpeg muxer and codecs.
pub fn validate_output_container(plan: &MediaPlan, output_path: &Path) -> Result<(), PlanError> {
    let Some(ext) = output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
    else {
        return Ok(());
    };
    match plan {
        MediaPlan::Video(p) => match ext.as_str() {
            "mp4" | "m4v" | "mkv" => {}
            "mov" => {
                if !matches!(p.codec, VideoCodec::H264 | VideoCodec::Hevc) {
                    return Err(PlanError::IncompatibleContainer {
                        detail: format!("{} video", p.codec.label()),
                        container: ext,
                    });
                }
                if let Some(a) = &p.audio
                    && !matches!(a.codec, AudioCodec::Aac | AudioCodec::Mp3)
                {
                    return Err(PlanError::IncompatibleContainer {
                        detail: format!("{} audio", a.codec.label()),
                        container: ext,
                    });
                }
            }
            "webm" => {
                if !matches!(p.codec, VideoCodec::Vp9 | VideoCodec::Av1) {
                    return Err(PlanError::IncompatibleContainer {
                        detail: format!("{} video", p.codec.label()),
                        container: ext,
                    });
                }
                if let Some(a) = &p.audio
                    && a.codec != AudioCodec::Opus
                {
                    return Err(PlanError::IncompatibleContainer {
                        detail: format!("{} audio", a.codec.label()),
                        container: ext,
                    });
                }
            }
            _ => {
                return Err(PlanError::IncompatibleContainer {
                    detail: format!("{} video", p.codec.label()),
                    container: ext,
                });
            }
        },
        MediaPlan::Audio(p) => {
            let compatible = match p.codec {
                AudioCodec::Aac => {
                    matches!(
                        ext.as_str(),
                        "m4a" | "mp4" | "mov" | "aac" | "mkv" | "mka" | "ts"
                    )
                }
                AudioCodec::Opus => {
                    matches!(
                        ext.as_str(),
                        "opus" | "ogg" | "oga" | "webm" | "mka" | "mkv" | "mp4"
                    )
                }
                AudioCodec::Mp3 => matches!(ext.as_str(), "mp3" | "mkv" | "mka" | "mp4" | "mov"),
            };
            if !compatible {
                return Err(PlanError::IncompatibleContainer {
                    detail: format!("{} audio", p.codec.label()),
                    container: ext,
                });
            }
        }
        MediaPlan::StreamCopy(p) => {
            let vcodec = p.video_codec_name.as_deref();
            let acodec = p.audio_codec_name.as_deref();
            if p.video_stream_index.is_some()
                && matches!(
                    ext.as_str(),
                    "wav"
                        | "mp3"
                        | "m4a"
                        | "flac"
                        | "aac"
                        | "opus"
                        | "oga"
                        | "png"
                        | "apng"
                        | "jpg"
                        | "jpeg"
                        | "webp"
                        | "gif"
                        | "avif"
                        | "bmp"
                )
            {
                return Err(PlanError::IncompatibleContainer {
                    detail: "video stream copy".to_owned(),
                    container: ext,
                });
            }
            match ext.as_str() {
                "webm" => {
                    if let Some(vc) = vcodec
                        && !matches!(vc, "vp8" | "vp9" | "av1")
                    {
                        return Err(PlanError::IncompatibleContainer {
                            detail: format!("{vc} video stream copy"),
                            container: ext,
                        });
                    }
                    if let Some(ac) = acodec
                        && !matches!(ac, "opus" | "vorbis")
                    {
                        return Err(PlanError::IncompatibleContainer {
                            detail: format!("{ac} audio stream copy"),
                            container: ext,
                        });
                    }
                }
                "ogg" | "ogv" => {
                    if let Some(vc) = vcodec
                        && !matches!(vc, "theora" | "vp8")
                    {
                        return Err(PlanError::IncompatibleContainer {
                            detail: format!("{vc} video stream copy"),
                            container: ext,
                        });
                    }
                    if let Some(ac) = acodec
                        && !matches!(ac, "vorbis" | "opus" | "flac" | "speex")
                    {
                        return Err(PlanError::IncompatibleContainer {
                            detail: format!("{ac} audio stream copy"),
                            container: ext,
                        });
                    }
                }
                "mov" => {
                    if let Some(vc) = vcodec
                        && matches!(vc, "vp8" | "vp9" | "av1" | "theora")
                    {
                        return Err(PlanError::IncompatibleContainer {
                            detail: format!("{vc} video stream copy"),
                            container: ext,
                        });
                    }
                    if let Some(ac) = acodec
                        && matches!(ac, "opus" | "vorbis")
                    {
                        return Err(PlanError::IncompatibleContainer {
                            detail: format!("{ac} audio stream copy"),
                            container: ext,
                        });
                    }
                }
                "m4a" => {
                    if let Some(ac) = acodec
                        && !matches!(ac, "aac" | "alac" | "ac3")
                    {
                        return Err(PlanError::IncompatibleContainer {
                            detail: format!("{ac} audio stream copy"),
                            container: ext,
                        });
                    }
                }
                _ => {}
            }
        }
        MediaPlan::Image(p) if p.is_animated => {
            if !matches!(ext.as_str(), "gif" | "webp" | "png" | "apng") {
                return Err(PlanError::AnimatedFormatUnsupported { format: ext });
            }
        }
        MediaPlan::Image(p) => {
            let expected_ok = match p.output_format {
                ImageFormat::Jpg => matches!(ext.as_str(), "jpg" | "jpeg"),
                ImageFormat::Png => ext == "png",
                ImageFormat::Webp => ext == "webp",
                ImageFormat::Avif => ext == "avif",
            };
            if !expected_ok {
                return Err(PlanError::IncompatibleContainer {
                    detail: format!("{} image", p.output_format.extension().to_uppercase()),
                    container: ext,
                });
            }
        }
        MediaPlan::NoOpAlreadyFits { .. } => {}
    }
    Ok(())
}

/// Validate that an unchanged copy (`NoOpAlreadyFits` with an explicit output path) does not write
/// source bytes under a conflicting file extension.
pub fn validate_noop_copy_extension(src: &Path, dst: &Path) -> Result<(), PlanError> {
    let norm_ext = |p: &Path| {
        p.extension()
            .and_then(|e| e.to_str())
            .map(|s| match s.to_ascii_lowercase().as_str() {
                "jpeg" => "jpg".to_owned(),
                other => other.to_owned(),
            })
    };
    if let (Some(src_ext), Some(dst_ext)) = (norm_ext(src), norm_ext(dst))
        && src_ext != dst_ext
    {
        return Err(PlanError::IncompatibleContainer {
            detail: format!(
                "unchanged .{src_ext} copy (pass --force or --format/--codec to transcode)"
            ),
            container: dst_ext,
        });
    }
    Ok(())
}

fn has_video_transcode_override(req: &CompressRequest) -> bool {
    req.video_codec.is_some()
        || req.resolution.is_some()
        || req.fps.is_some()
        || req.max_fps.is_some()
        || req.audio_codec.is_some()
        || req.audio_bitrate.is_some()
        || req.mono
        || req.sample_rate.is_some()
        || req.no_audio
}

fn has_audio_transcode_override(req: &CompressRequest) -> bool {
    req.audio_codec.is_some()
        || req.audio_bitrate.is_some()
        || req.mono
        || req.sample_rate.is_some()
}

fn plan_video(
    probe: &ProbeResult,
    req: &CompressRequest,
    cfg: &Config,
    detected_hw: Option<DetectedHwEncoder>,
    snapped_keyframe: Option<Seconds>,
) -> Result<MediaPlan, PlanError> {
    let total_dur = probe.duration_secs.ok_or(PlanError::MissingDuration)?;
    let (start, end, duration, trimmed) = resolve_trim(total_dur, req.start, req.end)?;
    let vinfo = probe
        .video
        .as_ref()
        .ok_or(PlanError::UnsupportedMediaKind(probe.kind))?;

    // Fast path: input already fits and no trim/override requested.
    if let Some(target) = req.target_size
        && !trimmed
        && !req.force
        && !req.copy
        && !has_video_transcode_override(req)
        && probe.file_size_bytes <= target.as_u64()
    {
        return Ok(MediaPlan::NoOpAlreadyFits {
            input_size: probe.file_size(),
            target_size: target,
        });
    }

    // Lossless copy mode: explicit --copy, or trim-only with no target size and no transcode overrides.
    let implicit_copy =
        req.target_size.is_none() && trimmed && !req.force && !has_video_transcode_override(req);
    if req.copy || implicit_copy {
        let mut warnings = vec![PlanWarning::KeyframeSnap {
            requested: start.format_hms(),
            snapped: snapped_keyframe.map(Seconds::format_hms),
        }];
        if req.target_size.is_some() {
            warnings.push(PlanWarning::CopyWithTargetSize);
        }
        let frac = (duration.as_f64() / total_dur.max(0.1)).clamp(0.01, 1.0);
        let est = ((probe.file_size_bytes as f64) * frac).round() as u64;
        let container_ext = probe
            .path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("mp4")
            .to_ascii_lowercase();
        return Ok(MediaPlan::StreamCopy(StreamCopyPlan {
            video_stream_index: Some(vinfo.index),
            audio_stream_index: (!req.no_audio)
                .then(|| probe.audio.as_ref().map(|a| a.index))
                .flatten(),
            video_codec_name: Some(vinfo.codec_name.clone()),
            audio_codec_name: (!req.no_audio)
                .then(|| probe.audio.as_ref().map(|a| a.codec_name.clone()))
                .flatten(),
            start,
            end,
            snapped_start: snapped_keyframe,
            duration,
            target_size: req.target_size,
            estimated_size: Bytes(est.max(1)),
            container_ext,
            warnings,
        }));
    }

    let codec = req.video_codec.unwrap_or(cfg.defaults.video_codec);
    let audio_codec = req.audio_codec.unwrap_or(match codec {
        VideoCodec::Vp9 => AudioCodec::Opus,
        _ => cfg.defaults.audio_codec,
    });
    let want_hw = req.hw_encode.unwrap_or(cfg.defaults.hw_encode);
    let mut warnings = Vec::new();
    let hw_encoder = if want_hw {
        if detected_hw.is_none() {
            warnings.push(PlanWarning::HwUnavailableFallback);
        }
        detected_hw
    } else {
        None
    };

    let two_pass = hw_encoder.is_none() && !matches!(codec, VideoCodec::Av1);
    let src_dims = vinfo.display_dimensions().even_aligned();
    let src_fps = vinfo.effective_fps();

    let mut dims = req
        .resolution
        .map_or(src_dims, |spec| spec.resolve(src_dims, true));
    let mut fps = if let Some(pinned_fps) = req.fps {
        pinned_fps
    } else if let Some(cap) = req.max_fps {
        Fps(src_fps.as_f64().min(cap.as_f64()))
    } else {
        src_fps
    };

    let has_audio = !req.no_audio && probe.audio.is_some();
    let src_audio = probe.audio.as_ref();
    let audio_stream_index = if has_audio {
        src_audio.map(|a| a.index)
    } else {
        None
    };
    let src_audio_channels = src_audio.map_or(2, |a| a.channels.min(2));
    let src_audio_rate = src_audio.map_or(48_000, |a| a.sample_rate);
    let src_audio_bps = src_audio.and_then(|a| a.bitrate);

    let d_secs = duration.as_f64().max(0.1);
    let container_ext = resolve_video_container(codec, has_audio.then_some(audio_codec)).to_owned();

    // Unbudgeted transcode (no target size, e.g. codec switch or trim + re-encode).
    let Some(target) = req.target_size else {
        let video_bps = probe
            .overall_bitrate
            .map(|b| (b as f64 * 0.85) as u64)
            .unwrap_or_else(|| {
                ((dims.pixels() as f64) * fps.as_f64() * (codec.min_bpp() * 2.0)) as u64
            })
            .clamp(300_000, 20_000_000);
        let audio = if has_audio {
            let abps = req
                .audio_bitrate
                .unwrap_or_else(|| default_audio_bitrate(audio_codec, false));
            let ch = if req.mono { 1 } else { src_audio_channels };
            Some(PlannedAudioTrack {
                codec: audio_codec,
                bitrate: abps,
                channels: ch,
                sample_rate: req.sample_rate,
            })
        } else {
            None
        };
        let audio_bps = audio.as_ref().map_or(0, |a| a.bitrate.as_u64());
        let mux = estimate_mux_overhead_bytes(
            d_secs,
            fps.as_f64(),
            has_audio,
            src_audio_rate,
            audio_codec,
        );
        let est_bytes = (((video_bps + audio_bps) as f64 * d_secs) / 8.0).round() as u64 + mux;
        let bpp = video_bps as f64 / (dims.pixels() as f64 * fps.as_f64());
        return Ok(MediaPlan::Video(VideoPlan {
            video_stream_index: vinfo.index,
            audio_stream_index,
            target_size: None,
            codec,
            container_ext,
            hw_encoder,
            two_pass,
            dimensions: dims,
            fps,
            video_bitrate: BitsPerSec(video_bps),
            audio,
            start,
            end,
            duration,
            estimated_size: Bytes(est_bytes),
            bpp,
            needs_hdr_tonemap: vinfo.is_hdr,
            needs_8bit_convert: vinfo.is_10bit && !vinfo.is_hdr,
            strip_metadata: !req.keep_metadata && cfg.defaults.strip_metadata,
            warnings,
        }));
    };

    // Budgeted video planning:
    let safety = if hw_encoder.is_some() || matches!(codec, VideoCodec::Av1) {
        if d_secs < 15.0 { 0.92 } else { 0.94 }
    } else {
        0.975
    };

    let mux_bytes =
        estimate_mux_overhead_bytes(d_secs, fps.as_f64(), has_audio, src_audio_rate, audio_codec);
    let safe_budget_bytes = (target.as_u64() as f64 * safety).floor() as u64;
    if safe_budget_bytes <= mux_bytes + 4_096 {
        return Err(PlanError::TargetTooSmall {
            target,
            duration,
            minimum: Bytes(mux_bytes + 32_768),
        });
    }
    let payload_bits = ((safe_budget_bytes - mux_bytes) as f64) * 8.0;
    let total_bps = (payload_bits / d_secs).floor() as u64;

    // Build audio ladder rungs for auto-stepping.
    let audio_rungs: &[(u64, u32)] = match audio_codec {
        AudioCodec::Opus => &[(96_000, 2), (64_000, 2), (48_000, 2), (32_000, 1)],
        AudioCodec::Aac | AudioCodec::Mp3 => &[(128_000, 2), (96_000, 2), (64_000, 2), (48_000, 1)],
    };

    let mut audio_rung_idx: usize = if total_bps >= 1_200_000 {
        0
    } else if total_bps >= 600_000 {
        1
    } else if total_bps >= 300_000 {
        2
    } else {
        3
    };

    let mut audio_track = if !has_audio {
        None
    } else if let Some(pinned_abps) = req.audio_bitrate {
        if pinned_abps.as_u64() + 40_000 >= total_bps {
            let min_bytes = (((pinned_abps.as_u64() + 64_000) as f64 * d_secs) / 8.0 / safety)
                .ceil() as u64
                + mux_bytes;
            return Err(PlanError::TargetTooSmall {
                target,
                duration,
                minimum: Bytes(min_bytes),
            });
        }
        Some(PlannedAudioTrack {
            codec: audio_codec,
            bitrate: pinned_abps,
            channels: if req.mono { 1 } else { src_audio_channels },
            sample_rate: req.sample_rate,
        })
    } else {
        let (mut abps, mut ch) = audio_rungs[audio_rung_idx];
        let cap = (total_bps / 4).max(24_000);
        if let Some(src_ab) = src_audio_bps {
            abps = abps.min(src_ab.max(32_000));
        }
        abps = abps.min(cap);
        if req.mono || src_audio_channels == 1 {
            ch = 1;
        }
        Some(PlannedAudioTrack {
            codec: audio_codec,
            bitrate: BitsPerSec(abps),
            channels: ch,
            sample_rate: req.sample_rate,
        })
    };

    let calc_video_bps = |audio: &Option<PlannedAudioTrack>, cur_fps: Fps| -> u64 {
        let m = estimate_mux_overhead_bytes(
            d_secs,
            cur_fps.as_f64(),
            audio.is_some(),
            src_audio_rate,
            audio_codec,
        );
        let avail_bytes = safe_budget_bytes.saturating_sub(m);
        let tbps = ((avail_bytes as f64 * 8.0) / d_secs).floor() as u64;
        let abps = audio.as_ref().map_or(0, |a| a.bitrate.as_u64());
        tbps.saturating_sub(abps)
    };

    let mut video_bps = calc_video_bps(&audio_track, fps);
    if video_bps < 40_000 {
        let min_bytes = (((64_000 + audio_track.as_ref().map_or(0, |a| a.bitrate.as_u64())) as f64
            * d_secs)
            / 8.0
            / safety)
            .ceil() as u64
            + mux_bytes;
        return Err(PlanError::TargetTooSmall {
            target,
            duration,
            minimum: Bytes(min_bytes),
        });
    }

    let bpp_floor = codec.min_bpp();
    let calc_bpp = |vbps: u64, d: Dimensions, f: Fps| -> f64 {
        vbps as f64 / (d.pixels() as f64 * f.as_f64())
    };
    let mut bpp = calc_bpp(video_bps, dims, fps);

    // Step 1: If FPS is unpinned and > 30, drop FPS to 30 first to preserve resolution.
    if bpp < bpp_floor && req.fps.is_none() && fps.as_f64() > 30.5 {
        fps = Fps(30.0);
        video_bps = calc_video_bps(&audio_track, fps);
        bpp = calc_bpp(video_bps, dims, fps);
    }

    // Step 2: If still under floor and audio bitrate is unpinned, step audio down one rung at a time.
    while bpp < bpp_floor
        && req.audio_bitrate.is_none()
        && audio_track.is_some()
        && audio_rung_idx + 1 < audio_rungs.len()
    {
        audio_rung_idx += 1;
        let (abps, ch) = audio_rungs[audio_rung_idx];
        if let Some(a) = &mut audio_track {
            a.bitrate = BitsPerSec(a.bitrate.as_u64().min(abps));
            if req.mono || ch == 1 || src_audio_channels == 1 {
                a.channels = 1;
            }
        }
        video_bps = calc_video_bps(&audio_track, fps);
        bpp = calc_bpp(video_bps, dims, fps);
    }

    // Step 3: Step down resolution along standard mod-2 rungs if resolution is unpinned.
    if bpp < bpp_floor && req.resolution.is_none() {
        for &rung_h in &RESOLUTION_RUNGS {
            if rung_h >= dims.height {
                continue;
            }
            dims = src_dims.scale_to_height(rung_h);
            bpp = calc_bpp(video_bps, dims, fps);
            if bpp >= bpp_floor {
                break;
            }
        }
    }

    // Step 4: Step down FPS to 24 (then 15 at extreme budgets) if still under floor and FPS unpinned.
    if bpp < bpp_floor && req.fps.is_none() {
        for target_fps in [24.0, 15.0] {
            if fps.as_f64() > target_fps + 0.5 {
                fps = Fps(target_fps);
                video_bps = calc_video_bps(&audio_track, fps);
                bpp = calc_bpp(video_bps, dims, fps);
                if bpp >= bpp_floor {
                    break;
                }
            }
        }
    }

    if dims != src_dims && req.resolution.is_none() {
        warnings.push(PlanWarning::Downscaled {
            from: src_dims,
            to: dims,
        });
    }
    if bpp < bpp_floor {
        warnings.push(PlanWarning::LowBpp {
            bpp_milli: (bpp * 1000.0).round() as u32,
            floor_milli: (bpp_floor * 1000.0).round() as u32,
        });
    }
    if hw_encoder.is_some() && bpp < bpp_floor * 1.6 {
        warnings.push(PlanWarning::HwTightBudget);
    }

    let final_mux = estimate_mux_overhead_bytes(
        d_secs,
        fps.as_f64(),
        audio_track.is_some(),
        src_audio_rate,
        audio_codec,
    );
    let final_abps = audio_track.as_ref().map_or(0, |a| a.bitrate.as_u64());
    let estimated_bytes =
        (((video_bps + final_abps) as f64 * d_secs) / 8.0).round() as u64 + final_mux;

    Ok(MediaPlan::Video(VideoPlan {
        video_stream_index: vinfo.index,
        audio_stream_index,
        target_size: Some(target),
        codec,
        container_ext,
        hw_encoder,
        two_pass,
        dimensions: dims,
        fps,
        video_bitrate: BitsPerSec(video_bps),
        audio: audio_track,
        start,
        end,
        duration,
        estimated_size: Bytes(estimated_bytes.min(target.as_u64())),
        bpp,
        needs_hdr_tonemap: vinfo.is_hdr,
        needs_8bit_convert: vinfo.is_10bit && !vinfo.is_hdr,
        strip_metadata: !req.keep_metadata && cfg.defaults.strip_metadata,
        warnings,
    }))
}

fn plan_audio(
    probe: &ProbeResult,
    req: &CompressRequest,
    cfg: &Config,
    snapped_keyframe: Option<Seconds>,
) -> Result<MediaPlan, PlanError> {
    let total_dur = probe.duration_secs.ok_or(PlanError::MissingDuration)?;
    let (start, end, duration, trimmed) = resolve_trim(total_dur, req.start, req.end)?;
    let ainfo = probe
        .audio
        .as_ref()
        .ok_or(PlanError::UnsupportedMediaKind(probe.kind))?;

    if let Some(target) = req.target_size
        && !trimmed
        && !req.force
        && !req.copy
        && !has_audio_transcode_override(req)
        && probe.file_size_bytes <= target.as_u64()
    {
        return Ok(MediaPlan::NoOpAlreadyFits {
            input_size: probe.file_size(),
            target_size: target,
        });
    }

    let implicit_copy =
        req.target_size.is_none() && trimmed && !req.force && !has_audio_transcode_override(req);
    if req.copy || implicit_copy {
        let mut warnings = Vec::new();
        if req.target_size.is_some() {
            warnings.push(PlanWarning::CopyWithTargetSize);
        }
        let frac = (duration.as_f64() / total_dur.max(0.1)).clamp(0.01, 1.0);
        let est = ((probe.file_size_bytes as f64) * frac).round() as u64;
        let container_ext = probe
            .path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("m4a")
            .to_ascii_lowercase();
        return Ok(MediaPlan::StreamCopy(StreamCopyPlan {
            video_stream_index: None,
            audio_stream_index: Some(ainfo.index),
            video_codec_name: None,
            audio_codec_name: Some(ainfo.codec_name.clone()),
            start,
            end,
            snapped_start: snapped_keyframe,
            duration,
            target_size: req.target_size,
            estimated_size: Bytes(est.max(1)),
            container_ext,
            warnings,
        }));
    }

    let codec = req.audio_codec.unwrap_or(cfg.defaults.audio_codec);
    let d_secs = duration.as_f64().max(0.1);
    let overhead = 8_192_u64;

    let bitrate = if let Some(pinned) = req.audio_bitrate {
        pinned
    } else if let Some(target) = req.target_size {
        let safe_bytes = (target.as_u64() as f64 * 0.96).floor() as u64;
        if safe_bytes <= overhead + 1_024 {
            return Err(PlanError::TargetTooSmall {
                target,
                duration,
                minimum: Bytes(overhead + ((16_000.0 * d_secs) / 8.0 / 0.96).ceil() as u64),
            });
        }
        let raw_bps = (((safe_bytes - overhead) as f64 * 8.0) / d_secs).floor() as u64;
        if raw_bps < 16_000 {
            return Err(PlanError::TargetTooSmall {
                target,
                duration,
                minimum: Bytes(overhead + ((16_000.0 * d_secs) / 8.0 / 0.96).ceil() as u64),
            });
        }
        let max_bps = 320_000_u64;
        BitsPerSec(raw_bps.clamp(16_000, max_bps))
    } else {
        default_audio_bitrate(codec, req.mono)
    };

    let mono_threshold = match codec {
        AudioCodec::Opus => 40_000,
        AudioCodec::Aac | AudioCodec::Mp3 => 64_000,
    };
    let channels = if req.mono || ainfo.channels == 1 || bitrate.as_u64() < mono_threshold {
        1
    } else {
        2
    };
    let sample_rate = req.sample_rate.or_else(|| {
        if bitrate.as_u64() < 32_000 {
            Some(24_000)
        } else {
            None
        }
    });

    let est_bytes = ((bitrate.as_u64() as f64 * d_secs) / 8.0).round() as u64 + overhead;
    let estimated_size = req
        .target_size
        .map_or(Bytes(est_bytes), |t| Bytes(est_bytes.min(t.as_u64())));

    Ok(MediaPlan::Audio(AudioPlan {
        audio_stream_index: ainfo.index,
        target_size: req.target_size,
        codec,
        container_ext: codec.default_extension().to_owned(),
        bitrate,
        channels,
        sample_rate,
        start,
        end,
        duration,
        estimated_size,
        strip_metadata: !req.keep_metadata && cfg.defaults.strip_metadata,
        warnings: Vec::new(),
    }))
}

fn plan_image(
    probe: &ProbeResult,
    req: &CompressRequest,
    cfg: &Config,
) -> Result<MediaPlan, PlanError> {
    if req.copy {
        return Err(PlanError::CopyNotSupported);
    }
    let info = probe
        .image
        .as_ref()
        .ok_or(PlanError::UnsupportedMediaKind(probe.kind))?;

    let src_fmt = ImageFormat::from_extension(&info.format).unwrap_or(ImageFormat::Png);
    let output_format = req.image_format.unwrap_or(src_fmt);
    let src_dims = Dimensions {
        width: info.width.max(1),
        height: info.height.max(1),
    };
    let pinned_dimensions = req.resolution.map(|r| r.resolve(src_dims, false));

    if let Some(target) = req.target_size
        && !req.force
        && req.image_format.is_none()
        && pinned_dimensions.is_none()
        && probe.file_size_bytes <= target.as_u64()
    {
        return Ok(MediaPlan::NoOpAlreadyFits {
            input_size: probe.file_size(),
            target_size: target,
        });
    }

    let mut warnings = Vec::new();
    if info.is_animated {
        if let Some(req_fmt) = req.image_format
            && !matches!(req_fmt, ImageFormat::Png | ImageFormat::Webp)
        {
            return Err(PlanError::AnimatedFormatUnsupported {
                format: req_fmt.extension().to_owned(),
            });
        }
        warnings.push(PlanWarning::AnimatedImageViaFfmpeg);
    }

    let extension = if info.is_animated && req.image_format.is_none() {
        info.format.clone()
    } else {
        output_format.extension().to_owned()
    };

    Ok(MediaPlan::Image(ImagePlan {
        target_size: req.target_size,
        output_format,
        auto_format: req.auto_format,
        source_dimensions: src_dims,
        pinned_dimensions,
        quality_floor: req
            .quality_floor
            .unwrap_or(cfg.defaults.image_quality_floor),
        keep_metadata: req.keep_metadata || !cfg.defaults.strip_metadata,
        is_animated: info.is_animated,
        extension,
        warnings,
    }))
}

/// Estimate MP4/WebM container overhead using a packet-count model rather than a flat percent.
pub fn estimate_mux_overhead_bytes(
    duration_secs: f64,
    fps: f64,
    has_audio: bool,
    audio_sample_rate: u32,
    audio_codec: AudioCodec,
) -> u64 {
    let video_packets = (duration_secs * fps).ceil().max(1.0) as u64;
    let audio_packets = if has_audio {
        let frame_samples = match audio_codec {
            AudioCodec::Opus => 960.0,
            AudioCodec::Aac => 1024.0,
            AudioCodec::Mp3 => 1152.0,
        };
        (duration_secs * f64::from(audio_sample_rate.max(8_000)) / frame_samples)
            .ceil()
            .max(1.0) as u64
    } else {
        0
    };
    16_384 + 20 * (video_packets + audio_packets)
}

/// Compute a proportional backoff video bitrate after an overshoot, accounting for fixed audio & mux bytes.
pub fn compute_retry_video_bitrate(
    old_video_bps: BitsPerSec,
    target_bytes: Bytes,
    actual_bytes: Bytes,
    audio_bps: u64,
    duration_secs: f64,
) -> BitsPerSec {
    let audio_bytes = (audio_bps as f64 * duration_secs) / 8.0;
    let target_v_bytes = (target_bytes.as_u64() as f64 - audio_bytes).max(1_024.0);
    let actual_v_bytes = (actual_bytes.as_u64() as f64 - audio_bytes).max(target_v_bytes + 1.0);
    let ratio = (target_v_bytes / actual_v_bytes).clamp(0.35, 0.96);
    let scaled = (old_video_bps.as_u64() as f64 * ratio * 0.97).floor() as u64;
    BitsPerSec(scaled.max(32_000))
}

fn default_audio_bitrate(codec: AudioCodec, mono: bool) -> BitsPerSec {
    match (codec, mono) {
        (AudioCodec::Opus, false) => BitsPerSec::from_kbps(96),
        (AudioCodec::Opus, true) => BitsPerSec::from_kbps(48),
        (AudioCodec::Aac | AudioCodec::Mp3, false) => BitsPerSec::from_kbps(128),
        (AudioCodec::Aac | AudioCodec::Mp3, true) => BitsPerSec::from_kbps(64),
    }
}

/// Format a human-readable summary of the planned operation for `--dry-run` and GUI readouts.
pub fn format_plan_summary(
    probe: &ProbeResult,
    plan: &MediaPlan,
    output_path: &Path,
    copy_if_already_fits: bool,
) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "Input:   {} ({})",
        probe.path.display(),
        probe.file_size().format_detailed()
    ));
    lines.push(format!("Output:  {}", output_path.display()));
    match plan {
        MediaPlan::NoOpAlreadyFits {
            input_size,
            target_size,
        } => {
            if copy_if_already_fits {
                lines.push(format!(
                    "Action:  Copy — input ({input_size}) already fits under target ({target_size}); will copy unchanged to output (pass --force to re-encode)"
                ));
            } else {
                lines.push(format!(
                    "Action:  Skip — input ({input_size}) already fits under target ({target_size}); pass --force to re-encode"
                ));
            }
        }
        MediaPlan::StreamCopy(p) => {
            lines.push(format!(
                "Action:  Lossless stream copy (-c copy), {} .. {} ({})",
                p.start, p.end, p.duration
            ));
            if let Some(snap) = p.snapped_start {
                lines.push(format!("Snap:    Preceding keyframe at {snap}"));
            }
            lines.push(format!("Est:     ~{}", p.estimated_size.format_detailed()));
        }
        MediaPlan::Video(p) => {
            let enc = p
                .hw_encoder
                .as_ref()
                .map_or(p.codec.software_encoder(), |h| h.encoder_name);
            let mode = if p.two_pass {
                "2-pass VBR"
            } else {
                "1-pass VBR"
            };
            lines.push(format!(
                "Video:   {} ({enc}, {mode}), {}, {}, {} ({:.3} BPP)",
                p.codec.label(),
                p.dimensions,
                p.fps,
                p.video_bitrate,
                p.bpp
            ));
            match &p.audio {
                Some(a) => lines.push(format!(
                    "Audio:   {} {}, {} ch",
                    a.codec.label(),
                    a.bitrate,
                    a.channels
                )),
                None => lines.push("Audio:   stripped / none".to_owned()),
            }
            lines.push(format!(
                "Range:   {} .. {} ({})",
                p.start, p.end, p.duration
            ));
            if let Some(target) = p.target_size {
                lines.push(format!(
                    "Target:  {} (est. <= {})",
                    target.format_detailed(),
                    p.estimated_size.format_detailed()
                ));
            } else {
                lines.push(format!("Est:     ~{}", p.estimated_size.format_detailed()));
            }
        }
        MediaPlan::Audio(p) => {
            lines.push(format!(
                "Audio:   {} {}, {} ch{}",
                p.codec.label(),
                p.bitrate,
                p.channels,
                p.sample_rate
                    .map_or_else(String::new, |sr| format!(", {sr} Hz"))
            ));
            lines.push(format!(
                "Range:   {} .. {} ({})",
                p.start, p.end, p.duration
            ));
            if let Some(target) = p.target_size {
                lines.push(format!(
                    "Target:  {} (est. <= {})",
                    target.format_detailed(),
                    p.estimated_size.format_detailed()
                ));
            } else {
                lines.push(format!("Est:     ~{}", p.estimated_size.format_detailed()));
            }
        }
        MediaPlan::Image(p) => {
            lines.push(format!(
                "Image:   {} -> {} (quality floor {}, metadata {})",
                p.source_dimensions,
                p.output_format.extension().to_uppercase(),
                p.quality_floor,
                if p.keep_metadata { "kept" } else { "stripped" }
            ));
            if let Some(dims) = p.pinned_dimensions {
                lines.push(format!("Scale:   max {dims}"));
            }
            if let Some(target) = p.target_size {
                lines.push(format!("Target:  {}", target.format_detailed()));
            }
        }
    }
    for w in plan.warnings() {
        lines.push(format!("Note:    {w}"));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::{AudioStreamInfo, VideoStreamInfo};

    fn sample_video_probe(w: u32, h: u32, fps: f64, dur: f64, size: u64) -> ProbeResult {
        ProbeResult {
            path: PathBuf::from("clip.mp4"),
            file_size_bytes: size,
            kind: MediaKind::Video,
            format_name: "mov,mp4".to_owned(),
            duration_secs: Some(dur),
            overall_bitrate: Some(((size as f64 * 8.0) / dur) as u64),
            video: Some(VideoStreamInfo {
                index: 0,
                codec_name: "h264".to_owned(),
                coded_width: w,
                coded_height: h,
                display_width: w,
                display_height: h,
                sar: (1, 1),
                rotation_deg: 0,
                fps,
                is_vfr: false,
                pix_fmt: Some("yuv420p".to_owned()),
                is_hdr: false,
                is_10bit: false,
                bitrate: None,
                start_time: 0.0,
            }),
            audio: Some(AudioStreamInfo {
                index: 1,
                codec_name: "aac".to_owned(),
                sample_rate: 48_000,
                channels: 2,
                bitrate: Some(192_000),
                duration_secs: Some(dur),
                start_time: 0.0,
            }),
            subtitles: Vec::new(),
            image: None,
        }
    }

    #[test]
    fn video_squeeze_ladder_preserves_resolution_before_dropping() {
        let cfg = Config::default();
        // 4K 60fps 30s into 10MB -> should drop 60->30fps and scale down to preserve acceptable BPP.
        let probe = sample_video_probe(3840, 2160, 60.0, 30.0, 200_000_000);
        let req = CompressRequest {
            target_size: Some(Bytes::parse("10MB").unwrap()),
            ..Default::default()
        };
        let MediaPlan::Video(plan) = plan_media(&probe, &req, &cfg, None, None).unwrap() else {
            panic!("expected video plan");
        };
        assert!(plan.fps.as_f64() <= 30.0);
        assert!(plan.dimensions.height <= 1080);
        assert!(plan.estimated_size.as_u64() <= 10_000_000);
        assert!(plan.bpp >= VideoCodec::H264.min_bpp());
    }

    #[test]
    fn pinned_resolution_and_fps_are_respected_and_warn_on_low_bpp() {
        let cfg = Config::default();
        let probe = sample_video_probe(3840, 2160, 60.0, 60.0, 300_000_000);
        let req = CompressRequest {
            target_size: Some(Bytes::parse("5MB").unwrap()),
            resolution: Some(ResolutionSpec::Height(2160)),
            fps: Some(Fps(60.0)),
            ..Default::default()
        };
        let MediaPlan::Video(plan) = plan_media(&probe, &req, &cfg, None, None).unwrap() else {
            panic!("expected video plan");
        };
        assert_eq!(plan.dimensions.height, 2160);
        assert_eq!(plan.fps.as_f64(), 60.0);
        assert!(
            plan.warnings
                .iter()
                .any(|w| matches!(w, PlanWarning::LowBpp { .. }))
        );
    }

    #[test]
    fn already_fits_fast_path_triggers_without_force() {
        let cfg = Config::default();
        let probe = sample_video_probe(1280, 720, 30.0, 10.0, 4_000_000);
        let req = CompressRequest {
            target_size: Some(Bytes::parse("10MB").unwrap()),
            ..Default::default()
        };
        assert!(matches!(
            plan_media(&probe, &req, &cfg, None, None).unwrap(),
            MediaPlan::NoOpAlreadyFits { .. }
        ));

        let forced = CompressRequest { force: true, ..req };
        assert!(matches!(
            plan_media(&probe, &forced, &cfg, None, None).unwrap(),
            MediaPlan::Video(_)
        ));
    }

    #[test]
    fn trim_without_target_uses_lossless_copy() {
        let cfg = Config::default();
        let probe = sample_video_probe(1920, 1080, 30.0, 30.0, 50_000_000);
        let req = CompressRequest {
            start: Some(Seconds(5.0)),
            end: Some(Seconds(15.0)),
            ..Default::default()
        };
        let MediaPlan::StreamCopy(p) =
            plan_media(&probe, &req, &cfg, None, Some(Seconds(4.0))).unwrap()
        else {
            panic!("expected stream copy");
        };
        assert_eq!(p.snapped_start, Some(Seconds(4.0)));
        assert!((p.duration.as_f64() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn proportional_retry_scales_video_bitrate_down() {
        let next = compute_retry_video_bitrate(
            BitsPerSec(2_000_000),
            Bytes(10_000_000),
            Bytes(10_600_000),
            128_000,
            35.0,
        );
        assert!(next.as_u64() < 1_850_000);
        assert!(next.as_u64() > 1_600_000);
    }
}
