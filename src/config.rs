//! User configuration loaded from `$XDG_CONFIG_HOME/clamp/config.toml` with atomic saves.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::units::Bytes;

/// Current configuration schema version.
pub const SCHEMA_VERSION: u32 = 1;

/// Supported output video codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum, Default)]
#[serde(rename_all = "lowercase")]
pub enum VideoCodec {
    /// H.264 / AVC (`libx264` or HW equivalents) — default for universal playback.
    #[default]
    H264,
    /// H.265 / HEVC (`libx265` or HW equivalents).
    Hevc,
    /// AV1 (`libsvtav1` or HW equivalents).
    Av1,
    /// VP9 (`libvpx-vp9` or HW equivalents).
    Vp9,
}

impl VideoCodec {
    /// Default container file extension for this codec.
    pub const fn default_extension(self) -> &'static str {
        match self {
            Self::H264 | Self::Hevc | Self::Av1 => "mp4",
            Self::Vp9 => "webm",
        }
    }

    /// Software ffmpeg encoder name.
    pub const fn software_encoder(self) -> &'static str {
        match self {
            Self::H264 => "libx264",
            Self::Hevc => "libx265",
            Self::Av1 => "libsvtav1",
            Self::Vp9 => "libvpx-vp9",
        }
    }

    /// Minimum acceptable bits-per-pixel floor for the squeeze ladder.
    pub const fn min_bpp(self) -> f64 {
        match self {
            Self::H264 => 0.065,
            Self::Hevc => 0.045,
            Self::Vp9 => 0.042,
            Self::Av1 => 0.035,
        }
    }

    /// Human-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
            Self::Vp9 => "VP9",
        }
    }
}

/// Supported output audio codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum, Default)]
#[serde(rename_all = "lowercase")]
pub enum AudioCodec {
    /// AAC (`aac`) — universal MP4 compatibility.
    #[default]
    Aac,
    /// Opus (`libopus`) — best efficiency at low bitrates.
    Opus,
    /// MP3 (`libmp3lame`).
    Mp3,
}

impl AudioCodec {
    /// FFmpeg encoder name.
    pub const fn encoder(self) -> &'static str {
        match self {
            Self::Aac => "aac",
            Self::Opus => "libopus",
            Self::Mp3 => "libmp3lame",
        }
    }

    /// Default standalone audio file extension.
    pub const fn default_extension(self) -> &'static str {
        match self {
            Self::Aac => "m4a",
            Self::Opus => "opus",
            Self::Mp3 => "mp3",
        }
    }

    /// Human-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Aac => "AAC",
            Self::Opus => "Opus",
            Self::Mp3 => "MP3",
        }
    }
}

/// Hardware acceleration backend selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum, Default)]
#[serde(rename_all = "lowercase")]
pub enum HwBackend {
    /// Probe and select the first working hardware encoder on this host.
    #[default]
    Auto,
    /// NVIDIA NVENC.
    Nvenc,
    /// Linux VA-API.
    Vaapi,
    /// Intel Quick Sync Video.
    Qsv,
    /// AMD AMF.
    Amf,
    /// Vulkan Video.
    Vulkan,
}

impl HwBackend {
    /// Human-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Nvenc => "NVENC",
            Self::Vaapi => "VAAPI",
            Self::Qsv => "QSV",
            Self::Amf => "AMF",
            Self::Vulkan => "Vulkan",
        }
    }
}

/// Supported image output formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ImageFormat {
    /// PNG (lossless + pure-Rust PNG8 quantization ladder).
    Png,
    /// JPEG (progressive + optimized Huffman via `jpeg-encoder`).
    Jpg,
    /// WebP (lossless in-process or lossy via `ffmpeg`).
    Webp,
    /// AVIF (via `ffmpeg`).
    Avif,
}

impl ImageFormat {
    /// Canonical lowercase extension.
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpg => "jpg",
            Self::Webp => "webp",
            Self::Avif => "avif",
        }
    }

    /// Infer format from a file extension.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "png" | "apng" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpg),
            "webp" => Some(Self::Webp),
            "avif" => Some(Self::Avif),
            _ => None,
        }
    }
}

/// Supported archive container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum ArchiveFormat {
    /// Standard ZIP archive (`deflate` via pure-Rust `zlib-rs`).
    Zip,
    /// Gzip-compressed TAR archive (`.tar.gz` / `.tgz`).
    TarGz,
}

impl ArchiveFormat {
    /// Default file extension.
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Zip => "zip",
            Self::TarGz => "tar.gz",
        }
    }

    /// Infer archive format from a path's suffix.
    pub fn from_path(path: &Path) -> Option<Self> {
        let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".zip") {
            Some(Self::Zip)
        } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
            Some(Self::TarGz)
        } else {
            None
        }
    }
}

/// Top-level persisted configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Schema version (must equal [`SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Default encoder and archiver preferences.
    pub defaults: DefaultsConfig,
    /// GUI preview and timeline preferences.
    pub preview: PreviewConfig,
    /// Named size-budget presets (e.g. `discord`, `discord-20mb`, `discord-nitro`).
    pub presets: BTreeMap<String, PresetConfig>,
}

/// Default encoding and archive settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DefaultsConfig {
    /// Default video codec.
    pub video_codec: VideoCodec,
    /// Default audio codec.
    pub audio_codec: AudioCodec,
    /// Whether to prefer hardware video encoding by default (false = SW 2-pass).
    pub hw_encode: bool,
    /// Preferred hardware encoder backend.
    pub hw_backend: HwBackend,
    /// Strip EXIF/GPS metadata from images/videos by default.
    pub strip_metadata: bool,
    /// Default archive compression level (`0..=9`).
    pub archive_level: u32,
    /// Maximum unpacked bytes allowed when extracting an archive (zip-bomb guard).
    pub max_extract_bytes: String,
    /// Default JPEG/WebP quality floor before downscaling (`1..=100`).
    pub image_quality_floor: u8,
}

/// Preview player and timeline settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PreviewConfig {
    /// Maximum preview vertical resolution in pixels (`0` = native).
    pub max_height: u32,
    /// Maximum preview frame rate.
    pub max_fps: u32,
    /// Number of thumbnails generated for the timeline filmstrip.
    pub filmstrip_frames: usize,
    /// Number of waveform amplitude buckets generated for the timeline.
    pub waveform_buckets: usize,
    /// Initial playback volume (`0.0..=2.0`).
    pub volume: f32,
    /// Loop playback within the active trim range.
    pub loop_trim: bool,
}

/// Reusable compression preset stored under `[presets.<name>]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PresetConfig {
    /// Target file size string (e.g. `"10MB"`, `"20MB"`, `"50MB"`).
    pub size: String,
    /// Optional default video codec override.
    pub video_codec: Option<VideoCodec>,
    /// Optional default audio codec override.
    pub audio_codec: Option<AudioCodec>,
    /// Optional max height cap (e.g. `720` or `1080`).
    pub max_height: Option<u32>,
    /// Optional FPS cap.
    pub max_fps: Option<f64>,
}

impl Default for DefaultsConfig {
    fn default() -> Self {
        Self {
            video_codec: VideoCodec::H264,
            audio_codec: AudioCodec::Aac,
            hw_encode: false,
            hw_backend: HwBackend::Auto,
            strip_metadata: true,
            archive_level: 6,
            max_extract_bytes: "4GiB".to_owned(),
            image_quality_floor: 60,
        }
    }
}

impl Default for PreviewConfig {
    fn default() -> Self {
        Self {
            max_height: 720,
            max_fps: 30,
            filmstrip_frames: 24,
            waveform_buckets: 600,
            volume: 1.0,
            loop_trim: true,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        let mut presets = BTreeMap::new();
        presets.insert(
            "discord".to_owned(),
            PresetConfig {
                size: "10MB".to_owned(),
                video_codec: Some(VideoCodec::H264),
                audio_codec: Some(AudioCodec::Aac),
                max_height: None,
                max_fps: None,
            },
        );
        presets.insert(
            "discord-20mb".to_owned(),
            PresetConfig {
                size: "20MB".to_owned(),
                video_codec: Some(VideoCodec::H264),
                audio_codec: Some(AudioCodec::Aac),
                max_height: None,
                max_fps: None,
            },
        );
        presets.insert(
            "discord-nitro".to_owned(),
            PresetConfig {
                size: "50MB".to_owned(),
                video_codec: Some(VideoCodec::H264),
                audio_codec: Some(AudioCodec::Aac),
                max_height: None,
                max_fps: None,
            },
        );
        Self {
            schema_version: SCHEMA_VERSION,
            defaults: DefaultsConfig::default(),
            preview: PreviewConfig::default(),
            presets,
        }
    }
}

impl Config {
    /// Resolve `$XDG_CONFIG_HOME/clamp/config.toml` (falling back to `$HOME/.config/clamp/config.toml`).
    pub fn default_path() -> Result<PathBuf> {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return Ok(PathBuf::from(xdg).join("clamp").join("config.toml"));
        }
        let home = env::var("HOME").context("neither XDG_CONFIG_HOME nor HOME is set")?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("clamp")
            .join("config.toml"))
    }

    /// Load and validate the configuration from the default XDG path, or return defaults if absent.
    pub fn load_default() -> Result<Self> {
        let path = Self::default_path()?;
        Self::load_from(&path)
    }

    /// Load and validate configuration from a specific path; returns defaults if the file does not exist.
    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw =
            fs::read_to_string(path).with_context(|| format!("read config {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("parse TOML config {}", path.display()))?;
        cfg.validate()
            .with_context(|| format!("invalid config in {}", path.display()))?;
        Ok(cfg)
    }

    /// Validate all fields and parsed unit strings.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SCHEMA_VERSION {
            bail!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                self.schema_version
            );
        }
        if self.defaults.archive_level > 9 {
            bail!(
                "defaults.archive_level must be 0..=9 (got {})",
                self.defaults.archive_level
            );
        }
        if !(1..=100).contains(&self.defaults.image_quality_floor) {
            bail!(
                "defaults.image_quality_floor must be 1..=100 (got {})",
                self.defaults.image_quality_floor
            );
        }
        Bytes::parse(&self.defaults.max_extract_bytes).with_context(|| {
            format!(
                "invalid defaults.max_extract_bytes {:?}",
                self.defaults.max_extract_bytes
            )
        })?;
        if self.preview.max_fps == 0 || self.preview.max_fps > 240 {
            bail!(
                "preview.max_fps must be 1..=240 (got {})",
                self.preview.max_fps
            );
        }
        if !(4..=120).contains(&self.preview.filmstrip_frames) {
            bail!(
                "preview.filmstrip_frames must be 4..=120 (got {})",
                self.preview.filmstrip_frames
            );
        }
        if !(32..=4096).contains(&self.preview.waveform_buckets) {
            bail!(
                "preview.waveform_buckets must be 32..=4096 (got {})",
                self.preview.waveform_buckets
            );
        }
        if !self.preview.volume.is_finite() || !(0.0..=2.0).contains(&self.preview.volume) {
            bail!(
                "preview.volume must be in 0.0..=2.0 (got {})",
                self.preview.volume
            );
        }
        for (name, preset) in &self.presets {
            Bytes::parse(&preset.size)
                .with_context(|| format!("invalid size {:?} in preset {name:?}", preset.size))?;
            if let Some(fps) = preset.max_fps
                && (!fps.is_finite() || fps <= 0.0 || fps > 240.0)
            {
                bail!("invalid max_fps {fps} in preset {name:?}");
            }
        }
        Ok(())
    }

    /// Return the configured zip-bomb extraction byte limit.
    pub fn max_extract_bytes(&self) -> Result<Bytes> {
        Bytes::parse(&self.defaults.max_extract_bytes)
            .map_err(|e| anyhow::anyhow!("invalid max_extract_bytes: {e}"))
    }

    /// Atomically serialize and save configuration to the default XDG path.
    pub fn save_default(&self) -> Result<PathBuf> {
        let path = Self::default_path()?;
        self.save_to(&path)?;
        Ok(path)
    }

    /// Atomically serialize and save configuration to `path` via a sibling temp file + rename.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        self.validate().context("validate config before saving")?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("create config directory {}", parent.display()))?;
        let text = toml::to_string_pretty(self).context("serialize config to TOML")?;
        let mut tmp = NamedTempFile::new_in(parent)
            .with_context(|| format!("create temporary config in {}", parent.display()))?;
        tmp.write_all(text.as_bytes())
            .context("write temporary config")?;
        tmp.as_file().sync_all().context("sync temporary config")?;
        tmp.persist(path)
            .map_err(|e| e.error)
            .with_context(|| format!("rename config into {}", path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn default_config_round_trips_atomically() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("clamp").join("config.toml");
        let cfg = Config::default();
        cfg.save_to(&path).unwrap();
        let loaded = Config::load_from(&path).unwrap();
        assert_eq!(cfg, loaded);
    }

    #[test]
    fn rejects_invalid_schema_and_preset_size() {
        let cfg = Config {
            schema_version: 99,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = Config::default();
        cfg.presets.get_mut("discord").unwrap().size = "bogus".to_owned();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn startup_loader_rejects_unknown_keys_at_every_level() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let cases = [
            ("schema_versoin = 1", "schema_versoin"),
            ("[defaults]\nvideo_code = 'h264'", "video_code"),
            ("[preview]\nmax_frps = 30", "max_frps"),
            (
                "[presets.custom]\nsize = '12MB'\nmax_heigt = 720",
                "max_heigt",
            ),
        ];
        for (raw, key) in cases {
            fs::write(&path, raw).unwrap();
            let error = Config::load_from(&path).unwrap_err();
            let detail = format!("{error:#}");
            assert!(detail.contains("parse TOML config"), "{detail}");
            assert!(detail.contains("unknown field"), "{detail}");
            assert!(detail.contains(key), "{detail}");
        }
    }
}
