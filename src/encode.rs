//! Video and audio encoding execution with 2-pass VBR, HW backends, proportional retries, and strict size checks.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use anyhow::{Context, Result, bail};
use tempfile::TempDir;

use crate::config::{HwBackend, VideoCodec};
use crate::ffmpeg::{
    CancelToken, ProgressUpdate, StagingOutput, run_ffmpeg_with_progress, validate_output_safety,
};
use crate::plan::{
    AudioPlan, MediaPlan, StreamCopyPlan, VideoPlan, compute_retry_video_bitrate,
    validate_noop_copy_extension, validate_output_container,
};
use crate::probe::{ProbeResult, SubtitleStreamInfo};
use crate::units::{BitsPerSec, Bytes};

/// Maximum proportional retry attempts if an encode overshoots the target byte budget.
const MAX_OVERSHOOT_RETRIES: usize = 2;

/// Summary returned after a media compression/trim operation completes.
#[derive(Debug, Clone)]
pub struct EncodeOutcome {
    /// Final output path (or source path if skipped).
    pub output_path: PathBuf,
    /// Input size in bytes.
    pub input_bytes: Bytes,
    /// Output size in bytes.
    pub output_bytes: Bytes,
    /// True if operation was skipped because input already fit.
    pub skipped_already_fits: bool,
    /// Number of overshoot retries performed.
    pub retries: usize,
    /// Whether hardware encoding fell back to software 2-pass after overshooting.
    pub fell_back_to_software: bool,
    /// Optional informational notes (e.g. format hints).
    pub notes: Vec<String>,
}

/// Execute a video, audio, stream-copy, or already-fits plan.
///
/// When `copy_if_already_fits` is `true` (e.g. an explicit `-o` destination was requested),
/// an already-fitting input is copied atomically to `output_path` instead of leaving it unwritten.
pub fn execute_av_plan<F>(
    probe: &ProbeResult,
    plan: &MediaPlan,
    output_path: &Path,
    overwrite: bool,
    copy_if_already_fits: bool,
    cancel: &CancelToken,
    mut on_progress: F,
) -> Result<EncodeOutcome>
where
    F: FnMut(ProgressUpdate),
{
    match plan {
        MediaPlan::NoOpAlreadyFits {
            input_size,
            target_size,
        } => {
            if copy_if_already_fits {
                validate_output_safety(&probe.path, output_path, overwrite)?;
                validate_noop_copy_extension(&probe.path, output_path)?;
                let mut src = File::open(&probe.path)
                    .with_context(|| format!("open {} for copy", probe.path.display()))?;
                #[cfg(unix)]
                let src_ordinary_mode = Some(
                    src.metadata()
                        .with_context(|| format!("stat {}", probe.path.display()))?
                        .permissions()
                        .mode()
                        & 0o777,
                );
                #[cfg(not(unix))]
                let src_ordinary_mode: Option<u32> = None;

                // Stage privately (0600 inside 0700 dir) and preserve the opened source's
                // ordinary permission bits when creating a new output.
                let staging = StagingOutput::new(output_path)?;
                let mut copied = 0_u64;
                {
                    let mut tmp_file = staging.create_file(true)?;
                    let mut out = BufWriter::new(&mut tmp_file);
                    let mut buf = [0_u8; 64 * 1024];
                    loop {
                        if cancel.load(Ordering::Relaxed) {
                            bail!("operation cancelled");
                        }
                        let n = src
                            .read(&mut buf)
                            .with_context(|| format!("read {}", probe.path.display()))?;
                        if n == 0 {
                            break;
                        }
                        copied = copied.saturating_add(n as u64);
                        if copied > target_size.as_u64() {
                            bail!(
                                "input grew beyond target size {} during copy ({} read); pass --force to re-encode",
                                target_size.format_detailed(),
                                Bytes(copied).format_detailed()
                            );
                        }
                        out.write_all(&buf[..n]).with_context(|| {
                            format!("write staged copy for {}", output_path.display())
                        })?;
                    }
                    out.flush().with_context(|| {
                        format!("flush staged copy for {}", output_path.display())
                    })?;
                    drop(out);
                    tmp_file.sync_all().with_context(|| {
                        format!("sync staged copy for {}", output_path.display())
                    })?;
                }
                staging.publish(overwrite, src_ordinary_mode, Some(cancel))?;
                return Ok(EncodeOutcome {
                    output_path: output_path.to_path_buf(),
                    input_bytes: Bytes(copied),
                    output_bytes: Bytes(copied),
                    skipped_already_fits: true,
                    retries: 0,
                    fell_back_to_software: false,
                    notes: vec![
                        "Input already fits under target size; copied unchanged to requested output."
                            .to_owned(),
                    ],
                });
            }
            Ok(EncodeOutcome {
                output_path: probe.path.clone(),
                input_bytes: *input_size,
                output_bytes: *input_size,
                skipped_already_fits: true,
                retries: 0,
                fell_back_to_software: false,
                notes: vec!["Input already fits under target size; skipped encoding.".to_owned()],
            })
        }
        MediaPlan::StreamCopy(p) => {
            validate_output_safety(&probe.path, output_path, overwrite)?;
            validate_output_container(plan, output_path)?;
            execute_stream_copy(probe, p, output_path, overwrite, cancel, &mut on_progress)
        }
        MediaPlan::Video(p) => {
            validate_output_safety(&probe.path, output_path, overwrite)?;
            validate_output_container(plan, output_path)?;
            execute_video(probe, p, output_path, overwrite, cancel, &mut on_progress)
        }
        MediaPlan::Audio(p) => {
            validate_output_safety(&probe.path, output_path, overwrite)?;
            validate_output_container(plan, output_path)?;
            execute_audio(probe, p, output_path, overwrite, cancel, &mut on_progress)
        }
        MediaPlan::Image(_) => {
            bail!("image plans must be executed via clamp::image::execute_image_plan")
        }
    }
}

fn execute_stream_copy<F>(
    probe: &ProbeResult,
    plan: &StreamCopyPlan,
    output_path: &Path,
    overwrite: bool,
    cancel: &CancelToken,
    on_progress: &mut F,
) -> Result<EncodeOutcome>
where
    F: FnMut(ProgressUpdate),
{
    let staging = StagingOutput::new(output_path)?;

    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| plan.container_ext.clone());

    let mut args = vec![
        "-ss".to_owned(),
        format!("{:.6}", plan.start.as_f64()),
        "-i".to_owned(),
        probe.path.to_string_lossy().into_owned(),
        "-t".to_owned(),
        format!("{:.6}", plan.duration.as_f64()),
    ];
    if let Some(vi) = plan.video_stream_index {
        args.extend(["-map".to_owned(), format!("0:{vi}")]);
    }
    if let Some(ai) = plan.audio_stream_index {
        args.extend(["-map".to_owned(), format!("0:{ai}")]);
    }
    push_compatible_subtitle_maps(&mut args, &probe.subtitles, &ext, true);
    args.extend([
        "-c".to_owned(),
        "copy".to_owned(),
        "-avoid_negative_ts".to_owned(),
        "make_zero".to_owned(),
    ]);
    if matches!(ext.as_str(), "mp4" | "m4a" | "mov") {
        args.extend(["-movflags".to_owned(), "+faststart".to_owned()]);
    }
    let staged_out = staging.ffmpeg_staged_path()?;
    args.push(staged_out.to_string_lossy().into_owned());

    run_ffmpeg_with_progress(&args, plan.duration.as_f64(), 1, 1, cancel, on_progress)?;

    let out_bytes = staging.staged_len()?;
    if let Some(target) = plan.target_size
        && out_bytes > target.as_u64()
    {
        bail!(
            "lossless copy output ({}) exceeds target size ({}); omit --copy to re-encode within budget",
            Bytes(out_bytes).format_detailed(),
            target.format_detailed()
        );
    }

    staging.publish(overwrite, None, Some(cancel))?;
    Ok(EncodeOutcome {
        output_path: output_path.to_path_buf(),
        input_bytes: probe.file_size(),
        output_bytes: Bytes(out_bytes),
        skipped_already_fits: false,
        retries: 0,
        fell_back_to_software: false,
        notes: Vec::new(),
    })
}

fn execute_video<F>(
    probe: &ProbeResult,
    plan: &VideoPlan,
    output_path: &Path,
    overwrite: bool,
    cancel: &CancelToken,
    on_progress: &mut F,
) -> Result<EncodeOutcome>
where
    F: FnMut(ProgressUpdate),
{
    let staging = StagingOutput::new(output_path)?;
    let staged_out = staging.ffmpeg_staged_path()?;
    let pass_dir = TempDir::new().context("create temp dir for ffmpeg 2-pass logs")?;

    let mut cur_plan = plan.clone();
    let mut retries = 0_usize;
    let mut fell_back_to_software = false;
    let mut pass1_done = false;
    let mut smallest_seen: Option<u64> = None;

    loop {
        if cur_plan.two_pass && cur_plan.hw_encoder.is_none() {
            let log_prefix = pass_dir.path().join("passlog");
            if !pass1_done {
                let p1_args = build_video_pass1_args(probe, &cur_plan, &log_prefix);
                run_ffmpeg_with_progress(
                    &p1_args,
                    cur_plan.duration.as_f64(),
                    1,
                    2,
                    cancel,
                    &mut *on_progress,
                )?;
                pass1_done = true;
            }
            let p2_args = build_video_pass2_args(probe, &cur_plan, &log_prefix, &staged_out);
            run_ffmpeg_with_progress(
                &p2_args,
                cur_plan.duration.as_f64(),
                2,
                2,
                cancel,
                &mut *on_progress,
            )?;
        } else {
            let args = build_video_single_pass_args(probe, &cur_plan, &staged_out);
            run_ffmpeg_with_progress(
                &args,
                cur_plan.duration.as_f64(),
                1,
                1,
                cancel,
                &mut *on_progress,
            )?;
        }

        let actual = staging.staged_len()?;
        smallest_seen = Some(smallest_seen.map_or(actual, |s| s.min(actual)));

        let Some(target) = cur_plan.target_size else {
            staging.publish(overwrite, None, Some(cancel))?;
            return Ok(EncodeOutcome {
                output_path: output_path.to_path_buf(),
                input_bytes: probe.file_size(),
                output_bytes: Bytes(actual),
                skipped_already_fits: false,
                retries,
                fell_back_to_software,
                notes: Vec::new(),
            });
        };

        if actual <= target.as_u64() {
            staging.publish(overwrite, None, Some(cancel))?;
            let mut notes = Vec::new();
            if fell_back_to_software {
                notes.push(
                    "Hardware encoder overshot target; automatically fell back to software 2-pass."
                        .to_owned(),
                );
            }
            return Ok(EncodeOutcome {
                output_path: output_path.to_path_buf(),
                input_bytes: probe.file_size(),
                output_bytes: Bytes(actual),
                skipped_already_fits: false,
                retries,
                fell_back_to_software,
                notes,
            });
        }

        let audio_bps = cur_plan.audio.as_ref().map_or(0, |a| a.bitrate.as_u64());
        if retries < MAX_OVERSHOOT_RETRIES {
            retries += 1;
            let next_v = compute_retry_video_bitrate(
                cur_plan.video_bitrate,
                target,
                Bytes(actual),
                audio_bps,
                cur_plan.duration.as_f64(),
            );
            log::warn!(
                "video output {} exceeded target {}; retry {retries}/{MAX_OVERSHOOT_RETRIES} at {next_v}",
                Bytes(actual),
                target
            );
            cur_plan.video_bitrate = next_v;
            // For SW 2-pass, pass1_done stays true because geometry/FPS/codec are unchanged.
            continue;
        }

        // If HW encoding exhausted retries and still overshot, fall back to SW 2-pass once.
        if cur_plan.hw_encoder.is_some() {
            log::warn!(
                "hardware encode still exceeded target ({} > {}); falling back to software 2-pass",
                Bytes(actual),
                target
            );
            cur_plan.hw_encoder = None;
            cur_plan.two_pass = !matches!(cur_plan.codec, VideoCodec::Av1);
            cur_plan.video_bitrate = compute_retry_video_bitrate(
                cur_plan.video_bitrate,
                target,
                Bytes(actual),
                audio_bps,
                cur_plan.duration.as_f64(),
            );
            pass1_done = false;
            retries = 0;
            fell_back_to_software = true;
            continue;
        }

        bail!(
            "encoded video ({}) still exceeded target {} after retries (smallest measured: {}); try lowering pinned resolution/FPS or raising target size",
            Bytes(actual).format_detailed(),
            target.format_detailed(),
            Bytes(smallest_seen.unwrap_or(actual)).format_detailed()
        );
    }
}

fn build_video_filter_chain(plan: &VideoPlan) -> String {
    let mut filters = Vec::new();
    filters.push(format!("fps={:.4}", plan.fps.as_f64()));
    if plan.needs_hdr_tonemap {
        filters.push(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
                .to_owned(),
        );
    } else if plan.needs_8bit_convert {
        filters.push("format=yuv420p".to_owned());
    }
    filters.push(format!(
        "scale={}:{}:flags=lanczos,setsar=1",
        plan.dimensions.width, plan.dimensions.height
    ));
    if let Some(hw) = &plan.hw_encoder
        && let Some(upload) = hw.upload_filter
    {
        filters.push(upload.to_owned());
    }
    filters.join(",")
}

fn push_common_video_input_args(args: &mut Vec<String>, probe: &ProbeResult, plan: &VideoPlan) {
    if let Some(hw) = &plan.hw_encoder {
        args.extend(hw.init_args.iter().cloned());
    }
    if plan.start.as_f64() > 0.0 {
        args.extend(["-ss".to_owned(), format!("{:.6}", plan.start.as_f64())]);
    }
    args.extend([
        "-i".to_owned(),
        probe.path.to_string_lossy().into_owned(),
        "-t".to_owned(),
        format!("{:.6}", plan.duration.as_f64()),
        "-map".to_owned(),
        format!("0:{}", plan.video_stream_index),
        "-vf".to_owned(),
        build_video_filter_chain(plan),
    ]);
    if plan.hw_encoder.is_none() {
        args.extend(["-pix_fmt".to_owned(), "yuv420p".to_owned()]);
    }
}

fn build_video_pass1_args(probe: &ProbeResult, plan: &VideoPlan, log_prefix: &Path) -> Vec<String> {
    let mut args = Vec::new();
    push_common_video_input_args(&mut args, probe, plan);
    args.extend([
        "-c:v".to_owned(),
        plan.codec.software_encoder().to_owned(),
        "-b:v".to_owned(),
        plan.video_bitrate.as_ffmpeg_arg(),
    ]);
    match plan.codec {
        VideoCodec::H264 => {
            args.extend([
                "-preset".to_owned(),
                "medium".to_owned(),
                "-pass".to_owned(),
                "1".to_owned(),
                "-passlogfile".to_owned(),
                log_prefix.to_string_lossy().into_owned(),
            ]);
        }
        VideoCodec::Hevc => {
            let stats = log_prefix.with_extension("x265.log");
            args.extend([
                "-preset".to_owned(),
                "medium".to_owned(),
                "-x265-params".to_owned(),
                format!("pass=1:stats={}", stats.display()),
            ]);
        }
        VideoCodec::Vp9 => {
            args.extend([
                "-pass".to_owned(),
                "1".to_owned(),
                "-passlogfile".to_owned(),
                log_prefix.to_string_lossy().into_owned(),
                "-speed".to_owned(),
                "4".to_owned(),
            ]);
        }
        VideoCodec::Av1 => {}
    }
    args.extend([
        "-an".to_owned(),
        "-sn".to_owned(),
        "-f".to_owned(),
        "null".to_owned(),
        "-".to_owned(),
    ]);
    args
}

fn build_video_pass2_args(
    probe: &ProbeResult,
    plan: &VideoPlan,
    log_prefix: &Path,
    out_path: &Path,
) -> Vec<String> {
    let mut args = Vec::new();
    push_common_video_input_args(&mut args, probe, plan);
    args.extend([
        "-c:v".to_owned(),
        plan.codec.software_encoder().to_owned(),
        "-b:v".to_owned(),
        plan.video_bitrate.as_ffmpeg_arg(),
    ]);
    match plan.codec {
        VideoCodec::H264 => {
            args.extend([
                "-preset".to_owned(),
                "medium".to_owned(),
                "-pass".to_owned(),
                "2".to_owned(),
                "-passlogfile".to_owned(),
                log_prefix.to_string_lossy().into_owned(),
            ]);
        }
        VideoCodec::Hevc => {
            let stats = log_prefix.with_extension("x265.log");
            args.extend([
                "-preset".to_owned(),
                "medium".to_owned(),
                "-tag:v".to_owned(),
                "hvc1".to_owned(),
                "-x265-params".to_owned(),
                format!("pass=2:stats={}", stats.display()),
            ]);
        }
        VideoCodec::Vp9 => {
            args.extend([
                "-pass".to_owned(),
                "2".to_owned(),
                "-passlogfile".to_owned(),
                log_prefix.to_string_lossy().into_owned(),
                "-speed".to_owned(),
                "2".to_owned(),
            ]);
        }
        VideoCodec::Av1 => {}
    }
    push_video_audio_and_mux_args(&mut args, probe, plan, out_path);
    args
}

fn build_video_single_pass_args(
    probe: &ProbeResult,
    plan: &VideoPlan,
    out_path: &Path,
) -> Vec<String> {
    let mut args = Vec::new();
    push_common_video_input_args(&mut args, probe, plan);
    let maxrate = BitsPerSec((plan.video_bitrate.as_u64() as f64 * 1.15).round() as u64);
    let bufsize = BitsPerSec(plan.video_bitrate.as_u64().saturating_mul(2));

    if let Some(hw) = &plan.hw_encoder {
        args.extend([
            "-c:v".to_owned(),
            hw.encoder_name.to_owned(),
            "-b:v".to_owned(),
            plan.video_bitrate.as_ffmpeg_arg(),
            "-maxrate".to_owned(),
            maxrate.as_ffmpeg_arg(),
            "-bufsize".to_owned(),
            bufsize.as_ffmpeg_arg(),
        ]);
        if hw.backend == HwBackend::Nvenc {
            args.extend([
                "-rc".to_owned(),
                "vbr".to_owned(),
                "-multipass".to_owned(),
                "fullres".to_owned(),
            ]);
        }
    } else {
        // Software single-pass (SVT-AV1).
        args.extend([
            "-c:v".to_owned(),
            plan.codec.software_encoder().to_owned(),
            "-b:v".to_owned(),
            plan.video_bitrate.as_ffmpeg_arg(),
            "-preset".to_owned(),
            "6".to_owned(),
        ]);
    }
    if plan.codec == VideoCodec::Hevc {
        args.extend(["-tag:v".to_owned(), "hvc1".to_owned()]);
    }
    push_video_audio_and_mux_args(&mut args, probe, plan, out_path);
    args
}

/// Map subtitle streams compatible with `ext` alongside explicit video/audio maps, converting
/// incompatible text subtitle codecs per track during transcoding and skipping unsupported ones
/// in stream-copy mode.
fn push_compatible_subtitle_maps(
    args: &mut Vec<String>,
    subtitles: &[SubtitleStreamInfo],
    ext: &str,
    stream_copy_only: bool,
) {
    if subtitles.is_empty() {
        return;
    }
    let is_text_sub = |codec: &str| {
        matches!(
            codec,
            "subrip" | "srt" | "ass" | "ssa" | "webvtt" | "mov_text" | "text"
        )
    };
    let is_mkv_native_sub = |codec: &str| {
        matches!(
            codec,
            "subrip"
                | "srt"
                | "ass"
                | "ssa"
                | "webvtt"
                | "text"
                | "dvd_subtitle"
                | "hdmv_pgs_subtitle"
                | "hdmv_text_subtitle"
                | "dvb_subtitle"
                | "arib_caption"
        )
    };
    let mut out_sub_idx = 0_usize;
    let mut per_track_codecs: Vec<(usize, &'static str)> = Vec::new();
    for sub in subtitles {
        let codec = sub.codec_name.as_str();
        let target_codec: Option<&'static str> = match ext {
            "mkv" | "mka" | "mks" => {
                if is_mkv_native_sub(codec) {
                    Some("copy")
                } else if !stream_copy_only && is_text_sub(codec) {
                    Some("srt")
                } else {
                    None
                }
            }
            "mp4" | "m4v" | "mov" => {
                if codec == "mov_text" {
                    Some("copy")
                } else if !stream_copy_only && is_text_sub(codec) {
                    Some("mov_text")
                } else {
                    None
                }
            }
            "webm" => {
                if codec == "webvtt" {
                    Some("copy")
                } else if !stream_copy_only && is_text_sub(codec) {
                    Some("webvtt")
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(sub_codec) = target_codec {
            args.extend(["-map".to_owned(), format!("0:{}", sub.index)]);
            if !stream_copy_only {
                per_track_codecs.push((out_sub_idx, sub_codec));
            }
            out_sub_idx += 1;
        }
    }
    for (idx, sub_codec) in per_track_codecs {
        args.extend([format!("-c:s:{idx}"), sub_codec.to_owned()]);
    }
}

fn push_video_audio_and_mux_args(
    args: &mut Vec<String>,
    probe: &ProbeResult,
    plan: &VideoPlan,
    out_path: &Path,
) {
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| plan.container_ext.clone());

    if let (Some(a), Some(ai)) = (&plan.audio, plan.audio_stream_index) {
        args.extend([
            "-map".to_owned(),
            format!("0:{ai}"),
            "-c:a".to_owned(),
            a.codec.encoder().to_owned(),
            "-b:a".to_owned(),
            a.bitrate.as_ffmpeg_arg(),
            "-ac".to_owned(),
            a.channels.to_string(),
        ]);
        if let Some(sr) = a.sample_rate {
            args.extend(["-ar".to_owned(), sr.to_string()]);
        }
    } else {
        args.push("-an".to_owned());
    }
    push_compatible_subtitle_maps(args, &probe.subtitles, &ext, false);
    if plan.strip_metadata {
        args.extend(["-map_metadata".to_owned(), "-1".to_owned()]);
    }
    if matches!(ext.as_str(), "mp4" | "m4v" | "mov") {
        args.extend(["-movflags".to_owned(), "+faststart".to_owned()]);
    }
    args.push(out_path.to_string_lossy().into_owned());
}

fn execute_audio<F>(
    probe: &ProbeResult,
    plan: &AudioPlan,
    output_path: &Path,
    overwrite: bool,
    cancel: &CancelToken,
    on_progress: &mut F,
) -> Result<EncodeOutcome>
where
    F: FnMut(ProgressUpdate),
{
    let staging = StagingOutput::new(output_path)?;
    let mut cur_bitrate = plan.bitrate;
    let mut retries = 0_usize;

    loop {
        let mut args = Vec::new();
        if plan.start.as_f64() > 0.0 {
            args.extend(["-ss".to_owned(), format!("{:.6}", plan.start.as_f64())]);
        }
        args.extend([
            "-i".to_owned(),
            probe.path.to_string_lossy().into_owned(),
            "-t".to_owned(),
            format!("{:.6}", plan.duration.as_f64()),
            "-map".to_owned(),
            format!("0:{}", plan.audio_stream_index),
            "-vn".to_owned(),
            "-c:a".to_owned(),
            plan.codec.encoder().to_owned(),
            "-b:a".to_owned(),
            cur_bitrate.as_ffmpeg_arg(),
            "-ac".to_owned(),
            plan.channels.to_string(),
        ]);
        if let Some(sr) = plan.sample_rate {
            args.extend(["-ar".to_owned(), sr.to_string()]);
        }
        if plan.strip_metadata {
            args.extend(["-map_metadata".to_owned(), "-1".to_owned()]);
        }
        let audio_ext = output_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| plan.container_ext.clone());
        if matches!(audio_ext.as_str(), "m4a" | "mp4" | "mov") {
            args.extend(["-movflags".to_owned(), "+faststart".to_owned()]);
        }
        let staged_out = staging.ffmpeg_staged_path()?;
        args.push(staged_out.to_string_lossy().into_owned());

        run_ffmpeg_with_progress(
            &args,
            plan.duration.as_f64(),
            1,
            1,
            cancel,
            &mut *on_progress,
        )?;

        let actual = staging.staged_len()?;
        if let Some(target) = plan.target_size
            && actual > target.as_u64()
        {
            if retries < MAX_OVERSHOOT_RETRIES {
                retries += 1;
                let ratio = (target.as_u64() as f64 / actual as f64).clamp(0.4, 0.96);
                let next_bps = ((cur_bitrate.as_u64() as f64) * ratio * 0.96).floor() as u64;
                cur_bitrate = BitsPerSec(next_bps.max(16_000));
                continue;
            }
            bail!(
                "encoded audio ({}) exceeded target {} after retries",
                Bytes(actual).format_detailed(),
                target.format_detailed()
            );
        }

        staging.publish(overwrite, None, Some(cancel))?;
        return Ok(EncodeOutcome {
            output_path: output_path.to_path_buf(),
            input_bytes: probe.file_size(),
            output_bytes: Bytes(actual),
            skipped_already_fits: false,
            retries,
            fell_back_to_software: false,
            notes: Vec::new(),
        });
    }
}
