//! Media, image, archive, keyframe, and hardware-encoder probing.

use std::collections::HashMap;
use std::fs::{self, File};
#[cfg(test)]
use std::io::Cursor;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{LazyLock, Mutex};

use anyhow::{Context, Result, bail};
use image::{ImageDecoder, ImageReader};
use serde::{Deserialize, Serialize};

use crate::config::{ArchiveFormat, HwBackend, VideoCodec};
use crate::units::{BitsPerSec, Bytes, Dimensions, Fps, Seconds};

/// High-level classification of an input path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaKind {
    /// Video container (with or without audio).
    Video,
    /// Audio-only file.
    Audio,
    /// Still or animated raster image.
    Image,
    /// Supported archive (`.zip`, `.tar.gz`, `.tgz`).
    Archive,
    /// Unrecognized or unsupported file.
    Unknown,
}

/// Probed metadata for a video stream.
#[derive(Debug, Clone, Serialize)]
pub struct VideoStreamInfo {
    /// FFmpeg container stream index (`0:<index>`).
    pub index: usize,
    /// Decoder / codec name reported by ffprobe (e.g. `h264`, `hevc`, `vp9`).
    pub codec_name: String,
    /// Coded pixel dimensions before rotation.
    pub coded_width: u32,
    /// Coded pixel height before rotation.
    pub coded_height: u32,
    /// Display dimensions after applying display-matrix rotation.
    pub display_width: u32,
    /// Display height after applying display-matrix rotation.
    pub display_height: u32,
    /// Sample aspect ratio `(num, den)`.
    pub sar: (u32, u32),
    /// Clockwise rotation in degrees (`0`, `90`, `180`, `270`).
    pub rotation_deg: i32,
    /// Effective frames per second (VFR-aware and clamped).
    pub fps: f64,
    /// True when average and nominal frame rates diverge significantly.
    pub is_vfr: bool,
    /// Pixel format string if reported (e.g. `yuv420p`, `yuv420p10le`).
    pub pix_fmt: Option<String>,
    /// True if BT.2020 / PQ / HLG transfer detected.
    pub is_hdr: bool,
    /// True if 10-bit or higher pixel format detected.
    pub is_10bit: bool,
    /// Reported stream bitrate if known.
    pub bitrate: Option<u64>,
    /// Stream start timestamp offset in seconds.
    pub start_time: f64,
}

impl VideoStreamInfo {
    /// Return display dimensions as [`Dimensions`].
    pub fn display_dimensions(&self) -> Dimensions {
        Dimensions {
            width: self.display_width.max(2),
            height: self.display_height.max(2),
        }
    }

    /// Return effective FPS as [`Fps`].
    pub fn effective_fps(&self) -> Fps {
        Fps(self.fps.clamp(1.0, 240.0))
    }
}

/// Probed metadata for an audio stream.
#[derive(Debug, Clone, Serialize)]
pub struct AudioStreamInfo {
    /// FFmpeg container stream index (`0:<index>`).
    pub index: usize,
    /// Audio codec name (e.g. `aac`, `opus`, `mp3`, `pcm_s16le`).
    pub codec_name: String,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u32,
    /// Reported stream bitrate in bits/sec if known.
    pub bitrate: Option<u64>,
    /// Stream duration in seconds if known.
    pub duration_secs: Option<f64>,
    /// Stream start timestamp offset in seconds.
    pub start_time: f64,
}

/// Probed metadata for a subtitle stream.
#[derive(Debug, Clone, Serialize)]
pub struct SubtitleStreamInfo {
    /// FFmpeg container stream index (`0:<index>`).
    pub index: usize,
    /// Subtitle codec name (e.g. `subrip`, `ass`, `mov_text`, `webvtt`).
    pub codec_name: String,
}

/// Probed metadata for an image file.
#[derive(Debug, Clone, Serialize)]
pub struct ImageInfo {
    /// Orientation-corrected width in pixels.
    pub width: u32,
    /// Orientation-corrected height in pixels.
    pub height: u32,
    /// Format identifier (`png`, `apng`, `jpg`, `webp`, `gif`, `bmp`, `avif`, `heic`).
    pub format: String,
    /// True if image has an alpha channel.
    pub has_alpha: bool,
    /// True if multi-frame animation (animated GIF, APNG, animated WebP).
    pub is_animated: bool,
}

/// Combined probe metadata for any input file.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeResult {
    /// Input path.
    pub path: PathBuf,
    /// File size on disk in bytes.
    pub file_size_bytes: u64,
    /// Classified media kind.
    pub kind: MediaKind,
    /// Container or format name.
    pub format_name: String,
    /// Media duration in seconds (for video/audio).
    pub duration_secs: Option<f64>,
    /// Overall container bitrate in bits/sec if known.
    pub overall_bitrate: Option<u64>,
    /// Primary video stream metadata, if present.
    pub video: Option<VideoStreamInfo>,
    /// Primary audio stream metadata, if present.
    pub audio: Option<AudioStreamInfo>,
    /// Subtitle streams present in the container, in stream order.
    #[serde(default)]
    pub subtitles: Vec<SubtitleStreamInfo>,
    /// Image metadata, if present.
    pub image: Option<ImageInfo>,
}

impl ProbeResult {
    /// File size as [`Bytes`].
    pub const fn file_size(&self) -> Bytes {
        Bytes(self.file_size_bytes)
    }

    /// Media duration as [`Seconds`].
    pub fn duration(&self) -> Option<Seconds> {
        self.duration_secs.map(Seconds)
    }

    /// Overall bitrate as [`BitsPerSec`].
    pub fn overall_bitrate_typed(&self) -> Option<BitsPerSec> {
        self.overall_bitrate.map(BitsPerSec)
    }
}

/// A verified working hardware video encoder discovered on this host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedHwEncoder {
    /// Backend family.
    pub backend: HwBackend,
    /// FFmpeg encoder name (e.g. `h264_nvenc`, `h264_vaapi`).
    pub encoder_name: &'static str,
    /// Optional extra ffmpeg input/init arguments (e.g. VAAPI device).
    pub init_args: Vec<String>,
    /// Optional video filter suffix required for upload (e.g. `format=nv12,hwupload`).
    pub upload_filter: Option<&'static str>,
}

/// Probe any supported file (archive, image, audio, or video).
pub fn probe_path(path: &Path) -> Result<ProbeResult> {
    let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if !meta.is_file() {
        bail!("{} is not a regular file", path.display());
    }
    let file_size_bytes = meta.len();

    if let Some(fmt) = ArchiveFormat::from_path(path) {
        return Ok(ProbeResult {
            path: path.to_path_buf(),
            file_size_bytes,
            kind: MediaKind::Archive,
            format_name: fmt.extension().to_owned(),
            duration_secs: None,
            overall_bitrate: None,
            video: None,
            audio: None,
            subtitles: Vec::new(),
            image: None,
        });
    }

    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "png" | "apng" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "avif" | "heic" | "heif"
        ) && let Ok(img) = probe_image(path, &lower, file_size_bytes)
        {
            return Ok(img);
        }
    }

    probe_with_ffprobe(path, file_size_bytes)
}

fn probe_image(path: &Path, ext: &str, file_size_bytes: u64) -> Result<ProbeResult> {
    let is_animated = detect_animated_image(path, ext)?;
    if matches!(ext, "avif" | "heic" | "heif") {
        // Use ffprobe for AVIF/HEIC dimensions since image crate doesn't decode them natively.
        let ff = probe_with_ffprobe(path, file_size_bytes)?;
        let (w, h, has_alpha) = ff
            .video
            .as_ref()
            .map(|v| {
                let alpha = v
                    .pix_fmt
                    .as_deref()
                    .is_some_and(|p| p.contains("yuva") || p.contains("rgba"));
                (v.display_width, v.display_height, alpha)
            })
            .unwrap_or((0, 0, false));
        return Ok(ProbeResult {
            path: path.to_path_buf(),
            file_size_bytes,
            kind: MediaKind::Image,
            format_name: ext.to_owned(),
            duration_secs: ff.duration_secs,
            overall_bitrate: None,
            video: None,
            audio: None,
            subtitles: Vec::new(),
            image: Some(ImageInfo {
                width: w,
                height: h,
                format: ext.to_owned(),
                has_alpha,
                is_animated,
            }),
        });
    }

    let reader = ImageReader::open(path)
        .with_context(|| format!("open image {}", path.display()))?
        .with_guessed_format()
        .context("detect image format")?;
    let format_name = reader
        .format()
        .map(|f| match f {
            image::ImageFormat::Png if ext == "apng" => "apng",
            image::ImageFormat::Png => "png",
            image::ImageFormat::Jpeg => "jpg",
            image::ImageFormat::WebP => "webp",
            image::ImageFormat::Gif => "gif",
            image::ImageFormat::Bmp => "bmp",
            _ => ext,
        })
        .unwrap_or(ext)
        .to_owned();

    let mut decoder = reader.into_decoder().context("create image decoder")?;
    let (mut width, mut height) = decoder.dimensions();
    let color_type = decoder.color_type();
    if let Ok(orient) = decoder.orientation()
        && matches!(
            orient,
            image::metadata::Orientation::Rotate90
                | image::metadata::Orientation::Rotate270
                | image::metadata::Orientation::Rotate90FlipH
                | image::metadata::Orientation::Rotate270FlipH
        )
    {
        std::mem::swap(&mut width, &mut height);
    }

    Ok(ProbeResult {
        path: path.to_path_buf(),
        file_size_bytes,
        kind: MediaKind::Image,
        format_name: format_name.clone(),
        duration_secs: None,
        overall_bitrate: None,
        video: None,
        audio: None,
        subtitles: Vec::new(),
        image: Some(ImageInfo {
            width,
            height,
            format: format_name,
            has_alpha: color_type.has_alpha(),
            is_animated,
        }),
    })
}

/// Detect animated GIF, APNG (`acTL` chunk before first `IDAT`), or animated WebP (`ANIM` chunk).
pub fn detect_animated_image(path: &Path, ext: &str) -> Result<bool> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut magic = [0_u8; 12];
    let n = file.read(&mut magic).context("read image signature")?;
    let sig = &magic[..n];

    if sig.starts_with(b"\x89PNG\r\n\x1a\n") || matches!(ext, "png" | "apng") {
        file.seek(SeekFrom::Start(0))
            .context("rewind PNG for chunk scan")?;
        return reader_png_has_actl(&mut file);
    }
    if sig.starts_with(b"RIFF") && sig.len() >= 12 && &sig[8..12] == b"WEBP" {
        file.seek(SeekFrom::Start(0))
            .context("rewind WebP for header scan")?;
        let mut head = vec![0_u8; 65_536];
        let m = file.read(&mut head).context("read WebP header")?;
        head.truncate(m);
        return Ok(head.windows(4).any(|w| w == b"ANIM"));
    }
    if sig.starts_with(b"GIF87a") || sig.starts_with(b"GIF89a") || ext == "gif" {
        use image::AnimationDecoder;
        let reader = BufReader::new(File::open(path)?);
        let decoder = image::codecs::gif::GifDecoder::new(reader)
            .with_context(|| format!("decode gif {}", path.display()))?;
        let mut frames = decoder.into_frames();
        let first = frames.next();
        let second = frames.next();
        return Ok(first.is_some() && second.is_some());
    }
    Ok(false)
}

/// Stream-scan PNG chunks through the first `IDAT` (or `IEND`) without any 64 KiB cap.
fn reader_png_has_actl<R: Read + Seek>(r: &mut R) -> Result<bool> {
    let mut sig = [0_u8; 8];
    if r.read_exact(&mut sig).is_err() || &sig != b"\x89PNG\r\n\x1a\n" {
        return Ok(false);
    }
    let mut hdr = [0_u8; 8];
    loop {
        if r.read_exact(&mut hdr).is_err() {
            return Ok(false);
        }
        let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let ctype = &hdr[4..8];
        if ctype == b"acTL" {
            return Ok(true);
        }
        if ctype == b"IDAT" || ctype == b"IEND" {
            return Ok(false);
        }
        let skip = i64::from(len) + 4; // payload + CRC
        if r.seek(SeekFrom::Current(skip)).is_err() {
            return Ok(false);
        }
    }
}

#[cfg(test)]
fn scan_png_has_actl(bytes: &[u8]) -> bool {
    let mut cursor = Cursor::new(bytes);
    reader_png_has_actl(&mut cursor).unwrap_or(false)
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    format_name: Option<String>,
    duration: Option<String>,
    bit_rate: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    index: Option<usize>,
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    sample_aspect_ratio: Option<String>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    nb_frames: Option<String>,
    duration: Option<String>,
    bit_rate: Option<String>,
    pix_fmt: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    sample_rate: Option<String>,
    channels: Option<u32>,
    start_time: Option<String>,
    disposition: Option<FfprobeDisposition>,
    #[serde(default)]
    tags: HashMap<String, String>,
    #[serde(default)]
    side_data_list: Vec<FfprobeSideData>,
}

#[derive(Debug, Deserialize)]
struct FfprobeDisposition {
    attached_pic: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct FfprobeSideData {
    rotation: Option<i32>,
}

fn probe_with_ffprobe(path: &Path, file_size_bytes: u64) -> Result<ProbeResult> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .context("spawn ffprobe (is ffmpeg installed and on PATH?)")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffprobe failed for {}: {}", path.display(), stderr.trim());
    }

    let parsed: FfprobeOutput =
        serde_json::from_slice(&output.stdout).context("parse ffprobe JSON output")?;

    let format_name = parsed
        .format
        .as_ref()
        .and_then(|f| f.format_name.clone())
        .unwrap_or_else(|| "unknown".to_owned());
    let format_duration = parsed
        .format
        .as_ref()
        .and_then(|f| f.duration.as_deref())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d > 0.0);
    let overall_bitrate = parsed
        .format
        .as_ref()
        .and_then(|f| f.bit_rate.as_deref())
        .and_then(|s| s.parse::<u64>().ok());

    let mut video: Option<VideoStreamInfo> = None;
    let mut audio: Option<AudioStreamInfo> = None;
    let mut subtitles: Vec<SubtitleStreamInfo> = Vec::new();

    for (pos, stream) in parsed.streams.iter().enumerate() {
        let stream_index = stream.index.unwrap_or(pos);
        let ctype = stream.codec_type.as_deref().unwrap_or("");
        if ctype == "video" && video.is_none() {
            if stream.disposition.as_ref().and_then(|d| d.attached_pic) == Some(1) {
                continue;
            }
            let coded_width = stream.width.unwrap_or(0);
            let coded_height = stream.height.unwrap_or(0);
            if coded_width == 0 || coded_height == 0 {
                continue;
            }
            let rotation_deg = extract_rotation(stream);
            let (display_width, display_height) = if rotation_deg == 90 || rotation_deg == 270 {
                (coded_height, coded_width)
            } else {
                (coded_width, coded_height)
            };
            let sar = parse_ratio_u32(stream.sample_aspect_ratio.as_deref()).unwrap_or((1, 1));
            let stream_dur = stream
                .duration
                .as_deref()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|d| d.is_finite() && *d > 0.0)
                .or(format_duration);
            let (fps, is_vfr) = compute_effective_fps(
                stream.avg_frame_rate.as_deref(),
                stream.r_frame_rate.as_deref(),
                stream.nb_frames.as_deref(),
                stream_dur,
            );
            let pix_fmt = stream.pix_fmt.clone();
            let is_10bit = pix_fmt.as_deref().is_some_and(|p| {
                p.contains("10le")
                    || p.contains("10be")
                    || p.contains("p010")
                    || p.contains("12le")
                    || p.contains("12be")
            });
            let is_hdr = matches!(
                stream.color_transfer.as_deref(),
                Some("smpte2084" | "arib-std-b67")
            ) || matches!(stream.color_primaries.as_deref(), Some("bt2020"));

            video = Some(VideoStreamInfo {
                index: stream_index,
                codec_name: stream
                    .codec_name
                    .clone()
                    .unwrap_or_else(|| "unknown".to_owned()),
                coded_width,
                coded_height,
                display_width,
                display_height,
                sar,
                rotation_deg,
                fps,
                is_vfr,
                pix_fmt,
                is_hdr,
                is_10bit,
                bitrate: stream
                    .bit_rate
                    .as_deref()
                    .and_then(|s| s.parse::<u64>().ok()),
                start_time: stream
                    .start_time
                    .as_deref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0),
            });
        } else if ctype == "audio" && audio.is_none() {
            audio = Some(AudioStreamInfo {
                index: stream_index,
                codec_name: stream
                    .codec_name
                    .clone()
                    .unwrap_or_else(|| "unknown".to_owned()),
                sample_rate: stream
                    .sample_rate
                    .as_deref()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(48_000),
                channels: stream.channels.unwrap_or(2).max(1),
                bitrate: stream
                    .bit_rate
                    .as_deref()
                    .and_then(|s| s.parse::<u64>().ok()),
                duration_secs: stream
                    .duration
                    .as_deref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|d| d.is_finite() && *d > 0.0),
                start_time: stream
                    .start_time
                    .as_deref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0),
            });
        } else if ctype == "subtitle" {
            subtitles.push(SubtitleStreamInfo {
                index: stream_index,
                codec_name: stream
                    .codec_name
                    .clone()
                    .unwrap_or_else(|| "unknown".to_owned()),
            });
        }
    }

    let kind = if video.is_some() {
        MediaKind::Video
    } else if audio.is_some() {
        MediaKind::Audio
    } else {
        MediaKind::Unknown
    };

    Ok(ProbeResult {
        path: path.to_path_buf(),
        file_size_bytes,
        kind,
        format_name,
        duration_secs: format_duration.or_else(|| audio.as_ref().and_then(|a| a.duration_secs)),
        overall_bitrate,
        video,
        audio,
        subtitles,
        image: None,
    })
}

fn extract_rotation(stream: &FfprobeStream) -> i32 {
    for sd in &stream.side_data_list {
        if let Some(rot) = sd.rotation {
            return rot.rem_euclid(360);
        }
    }
    if let Some(rot_s) = stream.tags.get("rotate")
        && let Ok(rot) = rot_s.trim().parse::<i32>()
    {
        return rot.rem_euclid(360);
    }
    0
}

fn parse_ratio_f64(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    if let Some((n, d)) = s.split_once('/') {
        let num: f64 = n.parse().ok()?;
        let den: f64 = d.parse().ok()?;
        if den > 0.0 && num > 0.0 && (num / den).is_finite() {
            return Some(num / den);
        }
    } else if let Ok(v) = s.parse::<f64>()
        && v.is_finite()
        && v > 0.0
    {
        return Some(v);
    }
    None
}

fn parse_ratio_u32(raw: Option<&str>) -> Option<(u32, u32)> {
    let s = raw?.trim();
    let (n, d) = s.split_once(':')?;
    let num: u32 = n.parse().ok()?;
    let den: u32 = d.parse().ok()?;
    if num > 0 && den > 0 {
        Some((num, den))
    } else {
        None
    }
}

/// Derive effective FPS safely for VFR clips where `r_frame_rate` can be bogus (e.g. `1000/1`).
pub fn compute_effective_fps(
    avg_frame_rate: Option<&str>,
    r_frame_rate: Option<&str>,
    nb_frames: Option<&str>,
    duration_secs: Option<f64>,
) -> (f64, bool) {
    let avg = parse_ratio_f64(avg_frame_rate);
    let r = parse_ratio_f64(r_frame_rate);
    let counted = nb_frames
        .and_then(|s| s.parse::<u64>().ok())
        .zip(duration_secs)
        .and_then(|(n, d)| {
            if n > 0 && d > 0.0 {
                Some(n as f64 / d)
            } else {
                None
            }
        });

    let chosen = counted
        .filter(|&v| (1.0..=240.0).contains(&v))
        .or_else(|| avg.filter(|&v| (1.0..=240.0).contains(&v)))
        .or_else(|| r.filter(|&v| (1.0..=240.0).contains(&v)))
        .unwrap_or(30.0);

    let is_vfr = match (avg, r) {
        (Some(a), Some(rv)) if rv > 240.0 || (a - rv).abs() / rv.max(1.0) > 0.08 => true,
        _ => r.is_some_and(|rv| rv > 240.0),
    };

    (chosen.clamp(1.0, 240.0), is_vfr)
}

/// Probe keyframe presentation timestamps (in seconds) for the specified video stream index (or `v:0`).
pub fn probe_keyframes(path: &Path, video_stream_index: Option<usize>) -> Result<Vec<f64>> {
    let stream_spec = video_stream_index
        .map(|idx| idx.to_string())
        .unwrap_or_else(|| "v:0".to_owned());
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            &stream_spec,
            "-skip_frame",
            "nokey",
            "-show_entries",
            "frame=best_effort_timestamp_time,pts_time",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .context("spawn ffprobe to read keyframes")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffprobe keyframe probe failed: {}", stderr.trim());
    }

    let mut keyframes = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        for field in line.split(',') {
            if let Ok(ts) = field.trim().parse::<f64>()
                && ts.is_finite()
                && ts >= 0.0
            {
                keyframes.push(ts);
                break;
            }
        }
    }
    keyframes.sort_by(|a, b| a.total_cmp(b));
    keyframes.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    Ok(keyframes)
}

/// Return the nearest keyframe timestamp at or before `target_secs`.
pub fn nearest_keyframe_before(keyframes: &[f64], target_secs: f64) -> Option<f64> {
    if keyframes.is_empty() {
        return None;
    }
    let idx = keyframes.partition_point(|&k| k <= target_secs + 1e-3);
    if idx == 0 {
        Some(keyframes[0])
    } else {
        Some(keyframes[idx - 1])
    }
}

type HwProbeCache = HashMap<(VideoCodec, HwBackend), Option<DetectedHwEncoder>>;

static HW_PROBE_CACHE: LazyLock<Mutex<HwProbeCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Probe and cache a working hardware video encoder using a real 1-frame `ffmpeg` test encode.
pub fn probe_hw_encoder(codec: VideoCodec, backend: HwBackend) -> Option<DetectedHwEncoder> {
    if let Ok(guard) = HW_PROBE_CACHE.lock()
        && let Some(cached) = guard.get(&(codec, backend))
    {
        return cached.clone();
    }

    let candidates = hw_candidates(codec, backend);
    let mut found = None;
    for cand in candidates {
        if test_hw_encoder_one_frame(&cand) {
            found = Some(cand);
            break;
        }
    }

    if let Ok(mut guard) = HW_PROBE_CACHE.lock() {
        guard.insert((codec, backend), found.clone());
    }
    found
}

fn hw_candidates(codec: VideoCodec, backend: HwBackend) -> Vec<DetectedHwEncoder> {
    let all_backends = match backend {
        HwBackend::Auto => vec![
            HwBackend::Nvenc,
            HwBackend::Vaapi,
            HwBackend::Qsv,
            HwBackend::Amf,
            HwBackend::Vulkan,
        ],
        specific => vec![specific],
    };

    let mut out = Vec::new();
    for b in all_backends {
        let name = match (codec, b) {
            (VideoCodec::H264, HwBackend::Nvenc) => Some("h264_nvenc"),
            (VideoCodec::Hevc, HwBackend::Nvenc) => Some("hevc_nvenc"),
            (VideoCodec::Av1, HwBackend::Nvenc) => Some("av1_nvenc"),
            (VideoCodec::H264, HwBackend::Vaapi) => Some("h264_vaapi"),
            (VideoCodec::Hevc, HwBackend::Vaapi) => Some("hevc_vaapi"),
            (VideoCodec::Av1, HwBackend::Vaapi) => Some("av1_vaapi"),
            (VideoCodec::Vp9, HwBackend::Vaapi) => Some("vp9_vaapi"),
            (VideoCodec::H264, HwBackend::Qsv) => Some("h264_qsv"),
            (VideoCodec::Hevc, HwBackend::Qsv) => Some("hevc_qsv"),
            (VideoCodec::Av1, HwBackend::Qsv) => Some("av1_qsv"),
            (VideoCodec::Vp9, HwBackend::Qsv) => Some("vp9_qsv"),
            (VideoCodec::H264, HwBackend::Amf) => Some("h264_amf"),
            (VideoCodec::Hevc, HwBackend::Amf) => Some("hevc_amf"),
            (VideoCodec::Av1, HwBackend::Amf) => Some("av1_amf"),
            (VideoCodec::H264, HwBackend::Vulkan) => Some("h264_vulkan"),
            (VideoCodec::Hevc, HwBackend::Vulkan) => Some("hevc_vulkan"),
            (VideoCodec::Av1, HwBackend::Vulkan) => Some("av1_vulkan"),
            _ => None,
        };
        if let Some(encoder_name) = name {
            let (init_args, upload_filter) = match b {
                HwBackend::Vaapi => (
                    vec!["-vaapi_device".to_owned(), "/dev/dri/renderD128".to_owned()],
                    Some("format=nv12,hwupload"),
                ),
                HwBackend::Vulkan => (
                    vec!["-init_hw_device".to_owned(), "vulkan=vk:0".to_owned()],
                    Some("format=nv12,hwupload"),
                ),
                _ => (Vec::new(), None),
            };
            out.push(DetectedHwEncoder {
                backend: b,
                encoder_name,
                init_args,
                upload_filter,
            });
        }
    }
    out
}

fn test_hw_encoder_one_frame(cand: &DetectedHwEncoder) -> bool {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    cmd.args(&cand.init_args);
    cmd.args([
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1",
        "-frames:v",
        "1",
    ]);
    if let Some(vf) = cand.upload_filter {
        cmd.args(["-vf", vf]);
    }
    cmd.args(["-c:v", cand.encoder_name, "-f", "null", "-"]);
    cmd.output().is_ok_and(|o| o.status.success())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfr_effective_fps_ignores_bogus_1000_fps() {
        let (fps, is_vfr) =
            compute_effective_fps(Some("29.97"), Some("1000/1"), Some("300"), Some(10.0));
        assert!(is_vfr);
        assert!((fps - 30.0).abs() < 0.1);
    }

    #[test]
    fn keyframe_snap_selects_preceding_keyframe() {
        let kfs = [0.0, 2.0, 4.5, 8.0];
        assert_eq!(nearest_keyframe_before(&kfs, 3.2), Some(2.0));
        assert_eq!(nearest_keyframe_before(&kfs, 0.0), Some(0.0));
        assert_eq!(nearest_keyframe_before(&kfs, 4.5), Some(4.5));
        assert_eq!(nearest_keyframe_before(&kfs, 12.0), Some(8.0));
    }

    #[test]
    fn actl_chunk_scanner_distinguishes_static_and_apng() {
        let static_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR0123456789abc\x00\x00\x00\x00\x00\x00\x00\x00IDAT\x00\x00\x00\x00";
        assert!(!scan_png_has_actl(static_png));

        let apng = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x08acTL01234567\x00\x00\x00\x00\x00\x00\x00\x00IDAT\x00\x00\x00\x00";
        assert!(scan_png_has_actl(apng));

        // Valid APNG whose acTL chunk appears past 64 KiB (after an 80 KiB ancillary tEXt chunk).
        let mut big_apng = Vec::new();
        big_apng.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let text_len = 80_000_u32;
        big_apng.extend_from_slice(&text_len.to_be_bytes());
        big_apng.extend_from_slice(b"tEXt");
        big_apng.resize(big_apng.len() + text_len as usize + 4, b'A');
        big_apng.extend_from_slice(&8_u32.to_be_bytes());
        big_apng.extend_from_slice(b"acTL");
        big_apng.extend_from_slice(&[0_u8; 12]);
        big_apng.extend_from_slice(&0_u32.to_be_bytes());
        big_apng.extend_from_slice(b"IDAT");
        big_apng.extend_from_slice(&[0_u8; 4]);
        assert!(
            scan_png_has_actl(&big_apng),
            "acTL past 64 KiB must still be detected before IDAT"
        );
    }
}
