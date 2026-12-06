//! Command-line interface definitions (hybrid shorthand + subcommands) and headless execution.

use std::io::{self, Write};
#[cfg(feature = "gui")]
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};

use crate::archive::{
    collect_pack_items, default_extract_dest, default_pack_output_path, extract_archive,
    list_archive, pack_archive,
};
use crate::config::{ArchiveFormat, AudioCodec, Config, HwBackend, ImageFormat, VideoCodec};
use crate::encode::execute_av_plan;
use crate::ffmpeg::CancelToken;
use crate::image::execute_image_plan;
use crate::plan::{
    CompressRequest, MediaPlan, format_plan_summary, plan_media, validate_output_container,
};
use crate::probe::{
    MediaKind, nearest_keyframe_before, probe_hw_encoder, probe_keyframes, probe_path,
};
use crate::units::{BitsPerSec, Bytes, Fps, ResolutionSpec, Seconds};

/// CLI and GUI media compressor, trimmer, and archiver targeting exact file sizes.
#[derive(Debug, Parser)]
#[command(
    name = "clamp",
    version = env!("CARGO_PKG_VERSION"),
    about = "Compress and trim video, audio, and images to a target file size, or pack/extract zip and tar.gz archives.",
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    /// Launch the GUI (optionally preloading a file or folder).
    #[arg(long, value_name = "PATH", num_args = 0..=1, default_missing_value = "")]
    pub gui: Option<String>,

    /// Render the GUI on lavapipe without a window and print its state (optionally save a PNG).
    #[cfg(feature = "gui")]
    #[arg(long, value_name = "PNG", require_equals = true, conflicts_with_all = ["gui", "MediaArgs"])]
    pub headless: Option<Option<PathBuf>>,

    /// Number of frames to render in headless mode.
    #[cfg(feature = "gui")]
    #[arg(long, value_name = "N", requires = "headless", default_value = "3")]
    pub headless_frames: NonZeroU32,

    /// Explicit subcommand (`compress`, `pack`, `extract`, `probe`).
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Top-level media compression/trimming shorthand (`clamp clip.mp4 -s 20MB`).
    #[command(flatten)]
    pub media: MediaArgs,
}

/// Top-level CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Compress or trim a video, audio, or image file (explicit alias for top-level shorthand).
    Compress(MediaArgs),
    /// Compress files or folders into a .zip or .tar.gz archive.
    Pack(PackArgs),
    /// Extract or list entries of a .zip or .tar.gz archive.
    Extract(ExtractArgs),
    /// Inspect media, image, or archive metadata.
    Probe(ProbeArgs),
}

/// Arguments for media compression and trimming.
#[derive(Debug, Args, Clone, Default)]
pub struct MediaArgs {
    /// Input media file path.
    pub input: Option<PathBuf>,

    /// Target maximum file size (e.g. `10MB`, `20MB`, `8MiB`, `500KB`).
    #[arg(short = 's', long = "size")]
    pub size: Option<Bytes>,

    /// Named preset from `config.toml` (e.g. `discord`, `discord-20mb`, `discord-nitro`).
    #[arg(short = 'p', long = "preset")]
    pub preset: Option<String>,

    /// Output file path (defaults to `<stem>_clamped.<ext>` in the input directory).
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Allow overwriting an existing destination file (never overwrites the source file).
    #[arg(long)]
    pub overwrite: bool,

    /// Trim start timestamp (`SS`, `MM:SS`, or `HH:MM:SS.mmm`).
    #[arg(long)]
    pub start: Option<Seconds>,

    /// Trim end timestamp (`SS`, `MM:SS`, or `HH:MM:SS.mmm`).
    #[arg(long)]
    pub end: Option<Seconds>,

    /// Lossless stream-copy trim (`-c copy`, snaps to keyframes).
    #[arg(long)]
    pub copy: bool,

    /// Print the planned output specifications and exit without writing files.
    #[arg(long)]
    pub dry_run: bool,

    /// Re-encode even when the input already fits under the target size.
    #[arg(long)]
    pub force: bool,

    /// Video codec override.
    #[arg(long, value_enum)]
    pub codec: Option<VideoCodec>,

    /// Pin or cap resolution (e.g. `1280x720`, `720p`, `1080p`, `4k`).
    #[arg(long)]
    pub resolution: Option<ResolutionSpec>,

    /// Pin exact output FPS.
    #[arg(long)]
    pub fps: Option<Fps>,

    /// Cap maximum output FPS without upsampling.
    #[arg(long)]
    pub max_fps: Option<Fps>,

    /// Enable hardware video encoding (falls back to SW 2-pass if unavailable or on overshoot).
    #[arg(long, conflicts_with = "no_hw")]
    pub hw: bool,

    /// Force software video encoding even if `hw_encode = true` in config.
    #[arg(long, conflicts_with = "hw")]
    pub no_hw: bool,

    /// Preferred hardware video encoder backend.
    #[arg(long, value_enum)]
    pub hw_backend: Option<HwBackend>,

    /// Audio codec override.
    #[arg(long, value_enum)]
    pub audio_codec: Option<AudioCodec>,

    /// Pin audio bitrate (e.g. `96k`, `128k`).
    #[arg(long)]
    pub audio_bitrate: Option<BitsPerSec>,

    /// Downmix audio to mono.
    #[arg(long)]
    pub mono: bool,

    /// Override audio sample rate in Hz (e.g. `44100`, `48000`).
    #[arg(long)]
    pub sample_rate: Option<u32>,

    /// Strip the audio track from video outputs.
    #[arg(long)]
    pub no_audio: bool,

    /// Output image format override.
    #[arg(long, value_enum)]
    pub format: Option<ImageFormat>,

    /// Allow switching opaque PNGs to WebP/JPEG when native PNG cannot fit cleanly.
    #[arg(long)]
    pub auto_format: bool,

    /// Minimum JPEG/WebP quality floor (`1..=100`) before downscaling images.
    #[arg(long)]
    pub quality_floor: Option<u8>,

    /// Preserve EXIF/GPS metadata instead of stripping it by default.
    #[arg(long)]
    pub keep_metadata: bool,
}

/// Arguments for `clamp pack`.
#[derive(Debug, Args, Clone)]
pub struct PackArgs {
    /// Files and/or folders to include in the archive.
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,

    /// Destination archive path (`.zip`, `.tar.gz`, or `.tgz`).
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Explicit archive format (inferred from `--output` when omitted).
    #[arg(long, value_enum)]
    pub format: Option<ArchiveFormat>,

    /// Compression level (`0` = store, `9` = smallest).
    #[arg(short = 'l', long = "level")]
    pub level: Option<u32>,

    /// Allow overwriting an existing destination archive.
    #[arg(long)]
    pub overwrite: bool,

    /// List files that would be packed without writing an archive.
    #[arg(long)]
    pub dry_run: bool,
}

/// Arguments for `clamp extract`.
#[derive(Debug, Args, Clone)]
pub struct ExtractArgs {
    /// Archive file (`.zip`, `.tar.gz`, or `.tgz`).
    pub archive: PathBuf,

    /// Destination directory (defaults to a folder named after the archive stem).
    #[arg(short = 'C', long = "dest")]
    pub dest: Option<PathBuf>,

    /// Preview archive entries without extracting.
    #[arg(long)]
    pub list: bool,

    /// Maximum allowed total unpacked bytes (zip-bomb protection).
    #[arg(long)]
    pub max_size: Option<Bytes>,

    /// Allow overwriting existing files in the destination directory.
    #[arg(long)]
    pub overwrite: bool,
}

/// Arguments for `clamp probe`.
#[derive(Debug, Args, Clone)]
pub struct ProbeArgs {
    /// Path to inspect.
    pub input: PathBuf,

    /// Emit machine-readable JSON.
    #[arg(long)]
    pub json: bool,
}

/// Decide whether the parsed CLI arguments should open the GUI.
pub fn should_launch_gui(cli: &Cli) -> bool {
    if cli.gui.is_some() {
        return true;
    }
    cli.command.is_none() && cli.media.input.is_none()
}

/// Extract optional preload path when launching the GUI.
pub fn gui_initial_path(cli: &Cli) -> Option<PathBuf> {
    cli.gui
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Build a [`CompressRequest`] from CLI flags and config presets.
pub fn build_compress_request(args: &MediaArgs, cfg: &Config) -> Result<CompressRequest> {
    let mut target_size = args.size;
    let mut video_codec = args.codec;
    let mut audio_codec = args.audio_codec;
    let mut resolution = args.resolution;
    let mut max_fps = args.max_fps;

    if let Some(preset_name) = &args.preset {
        let preset = cfg.presets.get(preset_name).with_context(|| {
            let names: Vec<&str> = cfg.presets.keys().map(String::as_str).collect();
            format!(
                "unknown preset {preset_name:?} (available: {})",
                names.join(", ")
            )
        })?;
        if target_size.is_none() {
            target_size = Some(Bytes::parse(&preset.size)?);
        }
        if video_codec.is_none() {
            video_codec = preset.video_codec;
        }
        if audio_codec.is_none() {
            audio_codec = preset.audio_codec;
        }
        if resolution.is_none()
            && let Some(h) = preset.max_height
        {
            resolution = Some(ResolutionSpec::Height(h));
        }
        if max_fps.is_none()
            && let Some(f) = preset.max_fps
        {
            max_fps = Some(Fps::new(f)?);
        }
    }

    let hw_encode = if args.hw {
        Some(true)
    } else if args.no_hw {
        Some(false)
    } else {
        None
    };

    Ok(CompressRequest {
        target_size,
        start: args.start,
        end: args.end,
        copy: args.copy,
        force: args.force,
        video_codec,
        resolution,
        fps: args.fps,
        max_fps,
        hw_encode,
        hw_backend: args.hw_backend,
        audio_codec,
        audio_bitrate: args.audio_bitrate,
        mono: args.mono,
        sample_rate: args.sample_rate,
        no_audio: args.no_audio,
        image_format: args.format,
        auto_format: args.auto_format,
        quality_floor: args.quality_floor,
        keep_metadata: args.keep_metadata,
    })
}

/// Execute headless CLI commands.
pub fn run_cli(cli: Cli, cfg: &Config) -> Result<()> {
    match cli.command {
        Some(Command::Compress(args)) => run_media(&args, cfg),
        Some(Command::Probe(args)) => run_probe(&args),
        Some(Command::Pack(args)) => run_pack(&args, cfg),
        Some(Command::Extract(args)) => run_extract(&args, cfg),
        None => run_media(&cli.media, cfg),
    }
}

fn run_pack(args: &PackArgs, cfg: &Config) -> Result<()> {
    let format = match (args.format, &args.output) {
        (Some(f), _) => f,
        (None, Some(out)) => ArchiveFormat::from_path(out).unwrap_or(ArchiveFormat::Zip),
        (None, None) => ArchiveFormat::Zip,
    };
    let output_path = args
        .output
        .clone()
        .unwrap_or_else(|| default_pack_output_path(&args.inputs, format));
    let level = args.level.unwrap_or(cfg.defaults.archive_level);

    let items = collect_pack_items(&args.inputs)?;
    let file_count = items.iter().filter(|i| !i.is_dir).count();
    let total_bytes: u64 = items.iter().map(|i| i.size_bytes).sum();
    eprintln!(
        "Pack:    {} file(s) ({}) -> {} ({}, level {level})",
        file_count,
        Bytes(total_bytes).format_detailed(),
        output_path.display(),
        format.extension()
    );
    if args.dry_run {
        for item in &items {
            let tag = if item.is_dir { "DIR " } else { "FILE" };
            println!(
                "  [{tag}] {:>10}  {}",
                Bytes(item.size_bytes),
                item.rel_path.display()
            );
        }
        return Ok(());
    }

    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let outcome = pack_archive(
        &args.inputs,
        &output_path,
        format,
        level,
        args.overwrite,
        &cancel,
        |p| {
            if let Some(total) = p.entries_total {
                let _ = write!(
                    io::stderr(),
                    "\rPacking {}/{}: {}   ",
                    p.entries_done,
                    total,
                    p.current_entry
                );
                let _ = io::stderr().flush();
            }
        },
    )?;
    eprintln!();
    println!(
        "Done: {} ({} files, {} -> {})",
        outcome.output_path.display(),
        outcome.files_packed,
        outcome.input_bytes.format_decimal(),
        outcome.output_bytes.format_detailed()
    );
    Ok(())
}

fn run_extract(args: &ExtractArgs, cfg: &Config) -> Result<()> {
    if args.list {
        let listing = list_archive(&args.archive)?;
        println!(
            "Archive: {} ({}, {}, {} entries, {} unpacked)",
            args.archive.display(),
            listing.format.extension(),
            listing.archive_bytes.format_detailed(),
            listing.entries.len(),
            listing.total_uncompressed_bytes.format_detailed()
        );
        for e in &listing.entries {
            let tag = if e.is_symlink {
                "LINK"
            } else if e.is_dir {
                "DIR "
            } else {
                "FILE"
            };
            println!("  [{tag}] {:>10}  {}", Bytes(e.uncompressed_bytes), e.path);
        }
        if listing.skipped_unsafe_entries > 0 {
            eprintln!(
                "Warning: {} unsafe/symlink entry(s) will be rejected on extract.",
                listing.skipped_unsafe_entries
            );
        }
        return Ok(());
    }

    let dest = args
        .dest
        .clone()
        .unwrap_or_else(|| default_extract_dest(&args.archive));
    let max_size = match args.max_size {
        Some(m) => m,
        None => cfg.max_extract_bytes()?,
    };
    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let outcome = extract_archive(
        &args.archive,
        &dest,
        max_size,
        args.overwrite,
        &cancel,
        |p| {
            let _ = write!(
                io::stderr(),
                "\rExtracting {}: {}   ",
                p.entries_done,
                p.current_entry
            );
            let _ = io::stderr().flush();
        },
    )?;
    eprintln!();
    println!(
        "Done: extracted {} file(s) ({}) into {}",
        outcome.files_extracted,
        outcome.bytes_written.format_detailed(),
        outcome.dest_dir.display()
    );
    Ok(())
}

fn run_probe(args: &ProbeArgs) -> Result<()> {
    let probe = probe_path(&args.input)?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&probe).context("serialize probe JSON")?
        );
        return Ok(());
    }
    println!("Path:     {}", probe.path.display());
    println!("Kind:     {:?}", probe.kind);
    println!("Format:   {}", probe.format_name);
    println!("Size:     {}", probe.file_size().format_detailed());
    if let Some(d) = probe.duration() {
        println!("Duration: {d}");
    }
    if let Some(v) = &probe.video {
        println!(
            "Video:    {} {}x{} @ {:.2} fps{}{}{}",
            v.codec_name,
            v.display_width,
            v.display_height,
            v.fps,
            if v.is_vfr { " (VFR)" } else { "" },
            if v.is_hdr { " [HDR]" } else { "" },
            if v.rotation_deg != 0 {
                format!(" [rot {}°]", v.rotation_deg)
            } else {
                String::new()
            }
        );
    }
    if let Some(a) = &probe.audio {
        println!(
            "Audio:    {} {} Hz {} ch{}",
            a.codec_name,
            a.sample_rate,
            a.channels,
            a.bitrate
                .map_or_else(String::new, |b| format!(" ({})", BitsPerSec(b)))
        );
    }
    if let Some(img) = &probe.image {
        println!(
            "Image:    {} {}x{}{}{}",
            img.format.to_uppercase(),
            img.width,
            img.height,
            if img.has_alpha { " [alpha]" } else { "" },
            if img.is_animated { " [animated]" } else { "" }
        );
    }
    Ok(())
}

fn run_media(args: &MediaArgs, cfg: &Config) -> Result<()> {
    let input = args
        .input
        .as_ref()
        .context("missing input file path (run with --help for usage)")?;
    let probe = probe_path(input)?;
    if probe.kind == MediaKind::Archive {
        bail!(
            "{} is an archive; use `clamp extract {}` or `clamp pack`",
            input.display(),
            input.display()
        );
    }

    let req = build_compress_request(args, cfg)?;

    let want_hw = req.hw_encode.unwrap_or(cfg.defaults.hw_encode);
    let hw_encoder = if want_hw && probe.kind == MediaKind::Video {
        let codec = req.video_codec.unwrap_or(cfg.defaults.video_codec);
        let backend = req.hw_backend.unwrap_or(cfg.defaults.hw_backend);
        probe_hw_encoder(codec, backend)
    } else {
        None
    };

    let snapped_kf = if probe.kind == MediaKind::Video
        && (req.copy || (req.target_size.is_none() && (req.start.is_some() || req.end.is_some())))
    {
        let start_s = req.start.map_or(0.0, Seconds::as_f64);
        let v_idx = probe.video.as_ref().map(|v| v.index);
        probe_keyframes(&probe.path, v_idx)
            .ok()
            .and_then(|kfs| nearest_keyframe_before(&kfs, start_s))
            .map(Seconds)
    } else {
        None
    };

    let plan = plan_media(&probe, &req, cfg, hw_encoder, snapped_kf)?;
    let explicit_output = args.output.is_some();
    let output_path = args
        .output
        .clone()
        .unwrap_or_else(|| plan.default_output_path(&probe.path));
    validate_output_container(&plan, &output_path)?;
    if matches!(plan, MediaPlan::NoOpAlreadyFits { .. }) && explicit_output {
        crate::plan::validate_noop_copy_extension(&probe.path, &output_path)?;
    }

    let summary = format_plan_summary(&probe, &plan, &output_path, explicit_output);
    eprintln!("{summary}");
    if args.dry_run {
        return Ok(());
    }

    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let outcome = match &plan {
        MediaPlan::Image(_) => {
            execute_image_plan(&probe, &plan, &output_path, args.overwrite, &cancel, |p| {
                let pct = (p.fraction * 100.0).clamp(0.0, 100.0);
                let _ = write!(io::stderr(), "\rImage: {:5.1}%   ", pct);
                let _ = io::stderr().flush();
            })?
        }
        _ => execute_av_plan(
            &probe,
            &plan,
            &output_path,
            args.overwrite,
            explicit_output,
            &cancel,
            |p| {
                let pct = (p.fraction * 100.0).clamp(0.0, 100.0);
                let speed_str = p
                    .speed
                    .map_or_else(String::new, |sp| format!(" ({sp:.2}x)"));
                let _ = write!(
                    io::stderr(),
                    "\rPass {}/{}: {:5.1}%{speed_str}   ",
                    p.pass,
                    p.total_passes,
                    pct
                );
                let _ = io::stderr().flush();
            },
        )?,
    };
    eprintln!();

    if outcome.skipped_already_fits {
        if explicit_output {
            println!(
                "Copied: {} ({}) already fits target.",
                outcome.output_path.display(),
                outcome.output_bytes.format_detailed()
            );
        } else {
            println!(
                "Skipped: {} ({}) already fits target.",
                outcome.output_path.display(),
                outcome.output_bytes.format_detailed()
            );
        }
    } else {
        println!(
            "Done: {} ({} -> {})",
            outcome.output_path.display(),
            outcome.input_bytes.format_decimal(),
            outcome.output_bytes.format_detailed()
        );
    }
    for note in &outcome.notes {
        eprintln!("Note: {note}");
    }
    Ok(())
}
