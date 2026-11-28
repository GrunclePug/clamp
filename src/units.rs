//! Strongly typed unit primitives and parsers for sizes, bitrates, durations, and dimensions.

use std::fmt;
use std::str::FromStr;

use thiserror::Error;

/// Errors returned when parsing user-supplied units.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum UnitParseError {
    /// Input string was empty.
    #[error("empty value")]
    Empty,
    /// Numeric portion could not be parsed or was non-positive / non-finite.
    #[error("invalid numeric value in {0:?}")]
    InvalidNumber(String),
    /// Unknown or unsupported unit suffix.
    #[error("unknown unit {0:?}")]
    UnknownUnit(String),
    /// Value overflowed the target integer representation.
    #[error("value overflowed bounds: {0:?}")]
    Overflow(String),
    /// Timestamp syntax was malformed.
    #[error("invalid timestamp {0:?} (expected SS, MM:SS, or HH:MM:SS)")]
    InvalidTimestamp(String),
    /// Resolution syntax was malformed.
    #[error("invalid resolution {0:?} (expected WxH or shorthand like 720p, 1080p, 4k)")]
    InvalidResolution(String),
}

/// Byte count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Bytes(pub u64);

impl Bytes {
    /// Construct from raw bytes.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Return the underlying byte count.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Parse a human size string strictly distinguishing SI decimal (`MB` = 10^6) and IEC binary (`MiB` = 2^20).
    ///
    /// Bare `K`, `M`, `G` are treated as decimal SI (`KB`, `MB`, `GB`) so a target like `10M`
    /// lands conservatively under both 10 MB and 10 MiB platform caps.
    pub fn parse(input: &str) -> Result<Self, UnitParseError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(UnitParseError::Empty);
        }
        let split = s
            .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '_')
            .unwrap_or(s.len());
        let num_str = s[..split].replace('_', "");
        let unit_str = s[split..].trim();

        let num: f64 = num_str
            .parse()
            .map_err(|_| UnitParseError::InvalidNumber(s.to_owned()))?;
        if !num.is_finite() || num <= 0.0 {
            return Err(UnitParseError::InvalidNumber(s.to_owned()));
        }

        let mult: f64 = match unit_str.to_ascii_lowercase().as_str() {
            "" | "b" => 1.0,
            "k" | "kb" => 1_000.0,
            "m" | "mb" => 1_000_000.0,
            "g" | "gb" => 1_000_000_000.0,
            "t" | "tb" => 1_000_000_000_000.0,
            "ki" | "kib" => 1_024.0,
            "mi" | "mib" => 1_048_576.0,
            "gi" | "gib" => 1_073_741_824.0,
            "ti" | "tib" => 1_099_511_627_776.0,
            _ => return Err(UnitParseError::UnknownUnit(unit_str.to_owned())),
        };

        let val = (num * mult).floor();
        if !val.is_finite() || val < 1.0 || val > u64::MAX as f64 {
            return Err(UnitParseError::Overflow(s.to_owned()));
        }
        Ok(Self(val as u64))
    }

    /// Format concisely in decimal SI units (e.g. `10.00 MB`).
    pub fn format_decimal(self) -> String {
        let b = self.0 as f64;
        if self.0 >= 1_000_000_000 {
            format!("{:.2} GB", b / 1_000_000_000.0)
        } else if self.0 >= 1_000_000 {
            format!("{:.2} MB", b / 1_000_000.0)
        } else if self.0 >= 1_000 {
            format!("{:.1} KB", b / 1_000.0)
        } else {
            format!("{} B", self.0)
        }
    }

    /// Format showing both decimal SI and binary IEC when at least 1 MB (e.g. `10.00 MB (9.54 MiB)`).
    pub fn format_detailed(self) -> String {
        let b = self.0 as f64;
        if self.0 >= 1_000_000_000 {
            format!(
                "{:.2} GB ({:.2} GiB)",
                b / 1_000_000_000.0,
                b / 1_073_741_824.0
            )
        } else if self.0 >= 1_000_000 {
            format!("{:.2} MB ({:.2} MiB)", b / 1_000_000.0, b / 1_048_576.0)
        } else if self.0 >= 1_000 {
            format!("{:.1} KB ({:.1} KiB)", b / 1_000.0, b / 1_024.0)
        } else {
            format!("{} B", self.0)
        }
    }
}

impl FromStr for Bytes {
    type Err = UnitParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for Bytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_decimal())
    }
}

/// Bitrate in bits per second.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BitsPerSec(pub u64);

impl BitsPerSec {
    /// Construct from raw bits per second.
    pub const fn new(bps: u64) -> Self {
        Self(bps)
    }

    /// Construct from kilobits per second.
    pub const fn from_kbps(kbps: u64) -> Self {
        Self(kbps * 1_000)
    }

    /// Underlying bits per second.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Parse a bitrate string like `128k`, `1.5M`, `96kbps`, or raw `96000`.
    pub fn parse(input: &str) -> Result<Self, UnitParseError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(UnitParseError::Empty);
        }
        let split = s
            .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '_')
            .unwrap_or(s.len());
        let num_str = s[..split].replace('_', "");
        let unit_str = s[split..].trim();

        let num: f64 = num_str
            .parse()
            .map_err(|_| UnitParseError::InvalidNumber(s.to_owned()))?;
        if !num.is_finite() || num <= 0.0 {
            return Err(UnitParseError::InvalidNumber(s.to_owned()));
        }

        let mult: f64 = match unit_str.to_ascii_lowercase().as_str() {
            "" | "b" | "bps" => 1.0,
            "k" | "kb" | "kbps" | "kbit" => 1_000.0,
            "m" | "mb" | "mbps" | "mbit" => 1_000_000.0,
            _ => return Err(UnitParseError::UnknownUnit(unit_str.to_owned())),
        };

        let val = (num * mult).round();
        if !val.is_finite() || val < 1.0 || val > u64::MAX as f64 {
            return Err(UnitParseError::Overflow(s.to_owned()));
        }
        Ok(Self(val as u64))
    }

    /// Format as an `ffmpeg` bitrate argument (integer bits/sec).
    pub fn as_ffmpeg_arg(self) -> String {
        self.0.to_string()
    }
}

impl FromStr for BitsPerSec {
    type Err = UnitParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for BitsPerSec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 >= 1_000_000 {
            write!(f, "{:.2} Mbps", self.0 as f64 / 1_000_000.0)
        } else if self.0 >= 1_000 {
            write!(f, "{:.0} kbps", self.0 as f64 / 1_000.0)
        } else {
            write!(f, "{} bps", self.0)
        }
    }
}

/// Non-negative timestamp or duration in seconds.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Seconds(pub f64);

impl Seconds {
    /// Construct a validated non-negative duration.
    pub fn new(secs: f64) -> Result<Self, UnitParseError> {
        if !secs.is_finite() || secs < 0.0 {
            return Err(UnitParseError::InvalidNumber(secs.to_string()));
        }
        Ok(Self(secs))
    }

    /// Raw value in seconds.
    pub const fn as_f64(self) -> f64 {
        self.0
    }

    /// Parse `SS(.fff)`, `MM:SS(.fff)`, or `HH:MM:SS(.fff)`.
    pub fn parse(input: &str) -> Result<Self, UnitParseError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(UnitParseError::Empty);
        }
        let parts: Vec<&str> = s.split(':').collect();
        let total = match parts.as_slice() {
            [sec_s] => {
                let sec: f64 = sec_s
                    .parse()
                    .map_err(|_| UnitParseError::InvalidTimestamp(s.to_owned()))?;
                if !sec.is_finite() || sec < 0.0 {
                    return Err(UnitParseError::InvalidTimestamp(s.to_owned()));
                }
                sec
            }
            [min_s, sec_s] => {
                let min: u64 = min_s
                    .parse()
                    .map_err(|_| UnitParseError::InvalidTimestamp(s.to_owned()))?;
                let sec: f64 = sec_s
                    .parse()
                    .map_err(|_| UnitParseError::InvalidTimestamp(s.to_owned()))?;
                if !sec.is_finite() || !(0.0..60.0).contains(&sec) {
                    return Err(UnitParseError::InvalidTimestamp(s.to_owned()));
                }
                (min as f64) * 60.0 + sec
            }
            [hr_s, min_s, sec_s] => {
                let hr: u64 = hr_s
                    .parse()
                    .map_err(|_| UnitParseError::InvalidTimestamp(s.to_owned()))?;
                let min: u64 = min_s
                    .parse()
                    .map_err(|_| UnitParseError::InvalidTimestamp(s.to_owned()))?;
                let sec: f64 = sec_s
                    .parse()
                    .map_err(|_| UnitParseError::InvalidTimestamp(s.to_owned()))?;
                if min >= 60 || !sec.is_finite() || !(0.0..60.0).contains(&sec) {
                    return Err(UnitParseError::InvalidTimestamp(s.to_owned()));
                }
                (hr as f64) * 3600.0 + (min as f64) * 60.0 + sec
            }
            _ => return Err(UnitParseError::InvalidTimestamp(s.to_owned())),
        };
        Ok(Self(total))
    }

    /// Format as `HH:MM:SS.mmm` (or `MM:SS.mm` when under one hour).
    pub fn format_hms(self) -> String {
        let total_ms = (self.0.max(0.0) * 1000.0).round() as u64;
        let ms = total_ms % 1000;
        let total_s = total_ms / 1000;
        let s = total_s % 60;
        let total_m = total_s / 60;
        let m = total_m % 60;
        let h = total_m / 60;
        if h > 0 {
            format!("{h:02}:{m:02}:{s:02}.{ms:03}")
        } else {
            format!("{m:02}:{s:02}.{ms:03}")
        }
    }
}

impl FromStr for Seconds {
    type Err = UnitParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for Seconds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_hms())
    }
}

/// Pixel dimensions for video frames or images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dimensions {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl Dimensions {
    /// Construct validated non-zero dimensions.
    pub fn new(width: u32, height: u32) -> Result<Self, UnitParseError> {
        if width == 0 || height == 0 {
            return Err(UnitParseError::InvalidResolution(format!(
                "{width}x{height}"
            )));
        }
        Ok(Self { width, height })
    }

    /// Round dimensions down to the nearest even numbers (>= 2) for `yuv420p`.
    pub fn even_aligned(self) -> Self {
        Self {
            width: (self.width & !1).max(2),
            height: (self.height & !1).max(2),
        }
    }

    /// Scale while preserving aspect ratio so the shorter side or height fits `target_height`, even-aligned.
    pub fn scale_to_height(self, target_height: u32) -> Self {
        if target_height >= self.height {
            return self.even_aligned();
        }
        let ratio = f64::from(self.width) / f64::from(self.height);
        let new_h = (target_height & !1).max(2);
        let raw_w = (f64::from(new_h) * ratio).round().max(2.0) as u32;
        let new_w = (raw_w & !1).max(2);
        Self {
            width: new_w,
            height: new_h,
        }
    }

    /// Scale proportionally to fit inside `max_dims` without upscaling.
    pub fn fit_within(self, max_dims: Self, even: bool) -> Self {
        if self.width <= max_dims.width && self.height <= max_dims.height {
            return if even { self.even_aligned() } else { self };
        }
        let sx = f64::from(max_dims.width) / f64::from(self.width);
        let sy = f64::from(max_dims.height) / f64::from(self.height);
        let scale = sx.min(sy);
        let mut w = (f64::from(self.width) * scale).round().max(1.0) as u32;
        let mut h = (f64::from(self.height) * scale).round().max(1.0) as u32;
        if even {
            w = (w & !1).max(2);
            h = (h & !1).max(2);
        }
        Self {
            width: w,
            height: h,
        }
    }

    /// Scale by a factor in `(0.0, 1.0]`.
    pub fn scale_by(self, factor: f64, even: bool) -> Self {
        let mut w = (f64::from(self.width) * factor).round().max(1.0) as u32;
        let mut h = (f64::from(self.height) * factor).round().max(1.0) as u32;
        if even {
            w = (w & !1).max(2);
            h = (h & !1).max(2);
        }
        Self {
            width: w,
            height: h,
        }
    }

    /// Total pixel count.
    pub fn pixels(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

impl fmt::Display for Dimensions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

/// Resolution constraint parsed from CLI flags (`1920x1080` or height shorthand `720p`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionSpec {
    /// Exact target box (`WxH`, fitted preserving aspect ratio unless exact match).
    Box(Dimensions),
    /// Target height preserving aspect ratio (`720p`, `1080p`, `4k`).
    Height(u32),
}

impl ResolutionSpec {
    /// Resolve against source dimensions, optionally forcing even alignment for video.
    pub fn resolve(self, source: Dimensions, even: bool) -> Dimensions {
        match self {
            Self::Box(b) => source.fit_within(b, even),
            Self::Height(h) => {
                if even {
                    source.scale_to_height(h)
                } else if h >= source.height {
                    source
                } else {
                    let ratio = f64::from(source.width) / f64::from(source.height);
                    Dimensions {
                        width: (f64::from(h) * ratio).round().max(1.0) as u32,
                        height: h.max(1),
                    }
                }
            }
        }
    }

    /// Parse `WxH`, `720p`, `1080p`, `1440p`, `2160p`, `4k`.
    pub fn parse(input: &str) -> Result<Self, UnitParseError> {
        let s = input.trim().to_ascii_lowercase();
        if s.is_empty() {
            return Err(UnitParseError::Empty);
        }
        if s == "4k" || s == "uhd" {
            return Ok(Self::Height(2160));
        }
        if let Some(h_str) = s.strip_suffix('p') {
            let h: u32 = h_str
                .parse()
                .map_err(|_| UnitParseError::InvalidResolution(input.to_owned()))?;
            if h < 16 {
                return Err(UnitParseError::InvalidResolution(input.to_owned()));
            }
            return Ok(Self::Height(h));
        }
        if let Some((w_str, h_str)) = s.split_once('x') {
            let w: u32 = w_str
                .parse()
                .map_err(|_| UnitParseError::InvalidResolution(input.to_owned()))?;
            let h: u32 = h_str
                .parse()
                .map_err(|_| UnitParseError::InvalidResolution(input.to_owned()))?;
            return Ok(Self::Box(Dimensions::new(w, h)?));
        }
        Err(UnitParseError::InvalidResolution(input.to_owned()))
    }
}

impl FromStr for ResolutionSpec {
    type Err = UnitParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for ResolutionSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Box(d) => write!(f, "{d}"),
            Self::Height(h) => write!(f, "{h}p"),
        }
    }
}

/// Frames per second (positive, finite).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Fps(pub f64);

impl Fps {
    /// Construct a validated FPS value.
    pub fn new(fps: f64) -> Result<Self, UnitParseError> {
        if !fps.is_finite() || fps <= 0.0 || fps > 1000.0 {
            return Err(UnitParseError::InvalidNumber(fps.to_string()));
        }
        Ok(Self(fps))
    }

    /// Raw frames per second.
    pub const fn as_f64(self) -> f64 {
        self.0
    }
}

impl FromStr for Fps {
    type Err = UnitParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let v: f64 = s
            .trim()
            .parse()
            .map_err(|_| UnitParseError::InvalidNumber(s.to_owned()))?;
        Self::new(v)
    }
}

impl fmt::Display for Fps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if (self.0 - self.0.round()).abs() < 0.05 {
            write!(f, "{:.0} fps", self.0.round())
        } else {
            write!(f, "{:.2} fps", self.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_decimal_and_binary_sizes() {
        let cases = [
            ("10MB", 10_000_000),
            ("10M", 10_000_000),
            ("10MiB", 10_485_760),
            ("20MB", 20_000_000),
            ("500KB", 500_000),
            ("500KiB", 512_000),
            ("1.5MB", 1_500_000),
            ("4GiB", 4_294_967_296),
            ("1024", 1024),
        ];
        for (raw, expected) in cases {
            assert_eq!(Bytes::parse(raw).unwrap().as_u64(), expected, "case {raw}");
        }
    }

    #[test]
    fn rejects_invalid_sizes() {
        for raw in ["", "0MB", "-5MB", "abc", "10XB", "NaN"] {
            assert!(Bytes::parse(raw).is_err(), "expected err for {raw:?}");
        }
    }

    #[test]
    fn parses_timestamps() {
        let cases = [
            ("0", 0.0),
            ("12.5", 12.5),
            ("01:30", 90.0),
            ("01:02:03.25", 3723.25),
        ];
        for (raw, expected) in cases {
            let got = Seconds::parse(raw).unwrap().as_f64();
            assert!((got - expected).abs() < 1e-6, "case {raw}: got {got}");
        }
        for bad in ["", "-1", "01:60", "1:2:3:4", "abc"] {
            assert!(Seconds::parse(bad).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn parses_resolutions_and_scales_even() {
        assert_eq!(
            ResolutionSpec::parse("720p").unwrap(),
            ResolutionSpec::Height(720)
        );
        assert_eq!(
            ResolutionSpec::parse("4k").unwrap(),
            ResolutionSpec::Height(2160)
        );
        let src = Dimensions::new(1920, 1080).unwrap();
        assert_eq!(
            ResolutionSpec::parse("720p").unwrap().resolve(src, true),
            Dimensions {
                width: 1280,
                height: 720
            }
        );
        let odd = Dimensions::new(1921, 1081).unwrap();
        let aligned = odd.even_aligned();
        assert_eq!(aligned.width % 2, 0);
        assert_eq!(aligned.height % 2, 0);
    }

    #[test]
    fn parses_bitrates() {
        assert_eq!(BitsPerSec::parse("128k").unwrap().as_u64(), 128_000);
        assert_eq!(BitsPerSec::parse("1.5M").unwrap().as_u64(), 1_500_000);
        assert_eq!(BitsPerSec::parse("96kbps").unwrap().as_u64(), 96_000);
        assert!(BitsPerSec::parse("0k").is_err());
    }
}
