//! End-to-end integration tests for video/audio probing, planning, encoding, trimming, and safety.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tempfile::TempDir;

use clamp::config::{AudioCodec, Config, VideoCodec};
use clamp::encode::execute_av_plan;
use clamp::plan::{
    CompressRequest, MediaPlan, format_plan_summary, plan_media, validate_noop_copy_extension,
    validate_output_container,
};
use clamp::probe::{MediaKind, nearest_keyframe_before, probe_keyframes, probe_path};
use clamp::units::{Bytes, Seconds};

fn gen_synthetic_video(path: &Path, duration_secs: u32, gop: u32) {
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size=640x360:rate=30:duration={duration_secs}"),
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency=440:sample_rate=48000:duration={duration_secs}"),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-g",
            &gop.to_string(),
            "-bf",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(path)
        .status()
        .expect("spawn ffmpeg for synthetic video");
    assert!(status.success(), "ffmpeg synthetic video failed");
}

fn gen_synthetic_audio(path: &Path, duration_secs: u32) {
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency=520:sample_rate=48000:duration={duration_secs}"),
            "-c:a",
            "pcm_s16le",
        ])
        .arg(path)
        .status()
        .expect("spawn ffmpeg for synthetic audio");
    assert!(status.success(), "ffmpeg synthetic audio failed");
}

#[test]
fn video_two_pass_strictly_under_target_size() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("src.mp4");
    let output = dir.path().join("out.mp4");
    gen_synthetic_video(&input, 6, 30);

    let probe = probe_path(&input).unwrap();
    assert_eq!(probe.kind, MediaKind::Video);
    assert!(
        probe.file_size_bytes > 400_000,
        "fixture should be large enough to compress"
    );

    let target = Bytes::parse("250KB").unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        target_size: Some(target),
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    assert!(matches!(plan, MediaPlan::Video(_)));

    let cancel = Arc::new(AtomicBool::new(false));
    let mut saw_progress = false;
    let outcome = execute_av_plan(&probe, &plan, &output, false, false, &cancel, |_| {
        saw_progress = true;
    })
    .unwrap();

    assert!(saw_progress, "expected progress updates");
    assert!(
        outcome.output_bytes.as_u64() <= target.as_u64(),
        "output {} exceeded target {}",
        outcome.output_bytes,
        target
    );
    let out_probe = probe_path(&output).unwrap();
    assert_eq!(out_probe.kind, MediaKind::Video);
    assert_eq!(out_probe.video.as_ref().unwrap().codec_name, "h264");
    assert_eq!(
        out_probe.video.as_ref().unwrap().pix_fmt.as_deref(),
        Some("yuv420p")
    );
    // Ensure no stray .clamp-tmp files remain.
    for entry in fs::read_dir(dir.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.starts_with(".clamp-tmp-"),
            "leftover temp file {name}"
        );
    }
}

#[test]
fn video_lossless_copy_trim_and_keyframe_probe() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("clip.mp4");
    let output = dir.path().join("trimmed.mp4");
    gen_synthetic_video(&input, 6, 60); // keyframes every 2s

    let probe = probe_path(&input).unwrap();
    let kfs = probe_keyframes(&input, probe.video.as_ref().map(|v| v.index)).unwrap();
    assert!(kfs.len() >= 2, "expected multiple keyframes, got {kfs:?}");
    let snapped = nearest_keyframe_before(&kfs, 2.5).map(Seconds);

    let cfg = Config::default();
    let req = CompressRequest {
        start: Some(Seconds(2.5)),
        end: Some(Seconds(5.0)),
        copy: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, snapped).unwrap();
    assert!(matches!(plan, MediaPlan::StreamCopy(_)));

    let cancel = Arc::new(AtomicBool::new(false));
    let outcome = execute_av_plan(&probe, &plan, &output, false, false, &cancel, |_| {}).unwrap();
    assert!(outcome.output_bytes.as_u64() > 0);
    let out_probe = probe_path(&output).unwrap();
    assert!(out_probe.duration_secs.unwrap() < 4.5);
}

#[test]
fn audio_compress_strictly_under_target_size() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("tone.wav");
    let output = dir.path().join("tone.m4a");
    gen_synthetic_audio(&input, 8);

    let probe = probe_path(&input).unwrap();
    assert_eq!(probe.kind, MediaKind::Audio);

    let target = Bytes::parse("60KB").unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        target_size: Some(target),
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    assert!(matches!(plan, MediaPlan::Audio(_)));

    let cancel = Arc::new(AtomicBool::new(false));
    let outcome = execute_av_plan(&probe, &plan, &output, false, false, &cancel, |_| {}).unwrap();
    assert!(
        outcome.output_bytes.as_u64() <= target.as_u64(),
        "audio output {} exceeded target {}",
        outcome.output_bytes,
        target
    );
}

#[test]
fn refuses_to_overwrite_source_file() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("tone.wav");
    gen_synthetic_audio(&input, 2);

    let probe = probe_path(&input).unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        target_size: Some(Bytes::parse("20KB").unwrap()),
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let err = execute_av_plan(&probe, &plan, &input, true, false, &cancel, |_| {}).unwrap_err();
    assert!(err.to_string().contains("refusing to overwrite source"));
}

#[test]
fn vp9_with_aac_defaults_to_mp4_and_rejects_webm() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("src.mp4");
    gen_synthetic_video(&input, 2, 30);

    let probe = probe_path(&input).unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        target_size: Some(Bytes::parse("150KB").unwrap()),
        video_codec: Some(VideoCodec::Vp9),
        audio_codec: Some(AudioCodec::Aac),
        force: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let MediaPlan::Video(vp) = &plan else {
        panic!("expected video plan");
    };
    assert_eq!(vp.container_ext, "mp4");
    assert!(validate_output_container(&plan, &dir.path().join("out.mp4")).is_ok());
    let err = validate_output_container(&plan, &dir.path().join("out.webm")).unwrap_err();
    assert!(err.to_string().contains("webm"));
}

#[test]
fn multi_stream_maps_selected_video_and_audio_tracks() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("multi.mp4");
    let output = dir.path().join("mapped.mp4");
    // Stream 0: 320x240 video, Stream 1: 640x360 video (higher res, which ffmpeg default selection would pick!),
    // Stream 2: 440Hz mono audio, Stream 3: 880Hz stereo audio.
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=24:duration=2",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=24:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=2",
            "-map",
            "0:v:0",
            "-map",
            "1:v:0",
            "-map",
            "2:a:0",
            "-map",
            "3:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
        ])
        .arg(&input)
        .status()
        .expect("spawn ffmpeg for multi-stream video");
    assert!(status.success());

    let probe = probe_path(&input).unwrap();
    let vinfo = probe.video.as_ref().unwrap();
    assert_eq!((vinfo.display_width, vinfo.display_height), (320, 240));
    assert_eq!(vinfo.index, 0);

    let cfg = Config::default();
    let req = CompressRequest {
        force: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let MediaPlan::Video(vp) = &plan else {
        panic!("expected video plan");
    };
    assert_eq!(vp.video_stream_index, 0);

    let cancel = Arc::new(AtomicBool::new(false));
    execute_av_plan(&probe, &plan, &output, false, false, &cancel, |_| {}).unwrap();
    let out_probe = probe_path(&output).unwrap();
    let out_v = out_probe.video.as_ref().unwrap();
    assert_eq!(
        (out_v.display_width, out_v.display_height),
        (320, 240),
        "explicit stream map must encode the selected 320x240 stream, not ffmpeg's higher-res default"
    );
}

#[test]
fn sub_100ms_trim_preserves_requested_duration() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("short.mp4");
    gen_synthetic_video(&input, 2, 30);

    let probe = probe_path(&input).unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        start: Some(Seconds(1.0)),
        end: Some(Seconds(1.05)),
        force: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let MediaPlan::Video(vp) = plan else {
        panic!("expected video plan");
    };
    assert!(
        (vp.duration.as_f64() - 0.05).abs() < 1e-6,
        "expected exact 0.05s duration, got {}",
        vp.duration.as_f64()
    );
}

#[test]
fn already_fits_copies_to_explicit_output_safely() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("small.wav");
    let explicit_out = dir.path().join("copied.wav");
    gen_synthetic_audio(&input, 1);

    let probe = probe_path(&input).unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        target_size: Some(Bytes::parse("5MB").unwrap()),
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    assert!(matches!(plan, MediaPlan::NoOpAlreadyFits { .. }));

    let cancel = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&input, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let outcome =
        execute_av_plan(&probe, &plan, &explicit_out, false, true, &cancel, |_| {}).unwrap();
    assert!(outcome.skipped_already_fits);
    assert_eq!(outcome.output_path, explicit_out);
    assert_eq!(fs::read(&explicit_out).unwrap(), fs::read(&input).unwrap());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let out_mode = fs::metadata(&explicit_out).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            out_mode, 0o600,
            "already-fits copy of 0600 input must preserve 0600 permissions, got {out_mode:o}"
        );
    }

    // Without overwrite, repeating copy to existing explicit destination fails safely.
    let err =
        execute_av_plan(&probe, &plan, &explicit_out, false, true, &cancel, |_| {}).unwrap_err();
    assert!(err.to_string().contains("already exists"));

    // Mismatched extension refuses raw copy (both in dry-run validator and execution).
    let bad_ext = dir.path().join("wrong.mp3");
    assert!(validate_noop_copy_extension(&input, &bad_ext).is_err());
    let err2 = execute_av_plan(&probe, &plan, &bad_ext, false, true, &cancel, |_| {}).unwrap_err();
    assert!(err2.to_string().contains("unchanged .wav copy"));

    // Dry-run summary distinguishes Copy vs Skip when explicit output is provided.
    assert!(format_plan_summary(&probe, &plan, &explicit_out, true).contains("Action:  Copy"));
    assert!(format_plan_summary(&probe, &plan, &explicit_out, false).contains("Action:  Skip"));

    // Growing the input past the target after probing must fail instead of publishing an oversize file.
    let small_target = Bytes::new(probe.file_size_bytes);
    let tight_req = CompressRequest {
        target_size: Some(small_target),
        ..Default::default()
    };
    let tight_plan = plan_media(&probe, &tight_req, &cfg, None, None).unwrap();
    let mut grown = fs::read(&input).unwrap();
    grown.extend_from_slice(&[0_u8; 4096]);
    fs::write(&input, &grown).unwrap();
    let grown_out = dir.path().join("grown.wav");
    let err3 = execute_av_plan(
        &probe,
        &tight_plan,
        &grown_out,
        false,
        true,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert!(err3.to_string().contains("grew beyond target"));
    assert!(!grown_out.exists());

    // Pre-cancelled explicit copy must abort without creating output.
    let cancelled = Arc::new(AtomicBool::new(true));
    let cancelled_out = dir.path().join("cancelled.wav");
    let err4 = execute_av_plan(
        &probe,
        &plan,
        &cancelled_out,
        false,
        true,
        &cancelled,
        |_| {},
    )
    .unwrap_err();
    assert!(err4.to_string().contains("cancelled"));
    assert!(!cancelled_out.exists());
}

#[test]
fn rejects_incompatible_explicit_video_and_audio_containers() {
    let dir = TempDir::new().unwrap();
    let video = dir.path().join("vid.mp4");
    let audio = dir.path().join("aud.wav");
    gen_synthetic_video(&video, 2, 30);
    gen_synthetic_audio(&audio, 2);

    let cfg = Config::default();

    let vprobe = probe_path(&video).unwrap();
    let vplan = plan_media(
        &vprobe,
        &CompressRequest {
            force: true,
            ..Default::default()
        },
        &cfg,
        None,
        None,
    )
    .unwrap();
    assert!(validate_output_container(&vplan, &dir.path().join("bad.wav")).is_err());
    assert!(validate_output_container(&vplan, &dir.path().join("ok.mkv")).is_ok());

    // VP9 cannot be muxed into .mov (FFmpeg movenc rejects it).
    let vp9_plan = plan_media(
        &vprobe,
        &CompressRequest {
            video_codec: Some(VideoCodec::Vp9),
            force: true,
            ..Default::default()
        },
        &cfg,
        None,
        None,
    )
    .unwrap();
    assert!(validate_output_container(&vp9_plan, &dir.path().join("bad.mov")).is_err());

    let aprobe = probe_path(&audio).unwrap();
    let aplan = plan_media(
        &aprobe,
        &CompressRequest {
            audio_codec: Some(AudioCodec::Aac),
            force: true,
            ..Default::default()
        },
        &cfg,
        None,
        None,
    )
    .unwrap();
    assert!(validate_output_container(&aplan, &dir.path().join("bad.webm")).is_err());
    assert!(validate_output_container(&aplan, &dir.path().join("ok.m4a")).is_ok());

    // Opus cannot be muxed into .m4a (FFmpeg ipod muxer rejects it).
    let opus_plan = plan_media(
        &aprobe,
        &CompressRequest {
            audio_codec: Some(AudioCodec::Opus),
            force: true,
            ..Default::default()
        },
        &cfg,
        None,
        None,
    )
    .unwrap();
    assert!(validate_output_container(&opus_plan, &dir.path().join("bad.m4a")).is_err());
    assert!(validate_output_container(&opus_plan, &dir.path().join("ok.ogg")).is_ok());

    // Valid Theora .ogg stream copy is allowed, AV1 .ogg is rejected, and AC-3 .m4a is allowed.
    let ogg_copy_plan = MediaPlan::StreamCopy(clamp::plan::StreamCopyPlan {
        video_stream_index: Some(0),
        audio_stream_index: Some(1),
        video_codec_name: Some("theora".to_owned()),
        audio_codec_name: Some("vorbis".to_owned()),
        start: Seconds(0.0),
        end: Seconds(2.0),
        snapped_start: None,
        duration: Seconds(2.0),
        target_size: None,
        estimated_size: Bytes(10_000),
        container_ext: "ogg".to_owned(),
        warnings: Vec::new(),
    });
    assert!(validate_output_container(&ogg_copy_plan, &dir.path().join("clip.ogg")).is_ok());

    let av1_ogg_copy_plan = MediaPlan::StreamCopy(clamp::plan::StreamCopyPlan {
        video_stream_index: Some(0),
        audio_stream_index: None,
        video_codec_name: Some("av1".to_owned()),
        audio_codec_name: None,
        start: Seconds(0.0),
        end: Seconds(2.0),
        snapped_start: None,
        duration: Seconds(2.0),
        target_size: None,
        estimated_size: Bytes(10_000),
        container_ext: "ogg".to_owned(),
        warnings: Vec::new(),
    });
    assert!(validate_output_container(&av1_ogg_copy_plan, &dir.path().join("bad.ogg")).is_err());

    let ac3_m4a_copy_plan = MediaPlan::StreamCopy(clamp::plan::StreamCopyPlan {
        video_stream_index: None,
        audio_stream_index: Some(0),
        video_codec_name: None,
        audio_codec_name: Some("ac3".to_owned()),
        start: Seconds(0.0),
        end: Seconds(2.0),
        snapped_start: None,
        duration: Seconds(2.0),
        target_size: None,
        estimated_size: Bytes(10_000),
        container_ext: "m4a".to_owned(),
        warnings: Vec::new(),
    });
    assert!(validate_output_container(&ac3_m4a_copy_plan, &dir.path().join("ok.m4a")).is_ok());
}

#[test]
fn mp4_with_mov_text_subtitles_converts_and_copies_to_mkv_cleanly() {
    let dir = TempDir::new().unwrap();
    let srt_path = dir.path().join("subs.srt");
    fs::write(
        &srt_path,
        "1\n00:00:00,000 --> 00:00:02,000\nMP4 mov_text subtitle\n",
    )
    .unwrap();

    let mp4_in = dir.path().join("with_mov_text.mp4");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=24:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-i",
        ])
        .arg(&srt_path)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:s:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-c:s",
            "mov_text",
        ])
        .arg(&mp4_in)
        .status()
        .expect("spawn ffmpeg for mp4 with mov_text");
    assert!(status.success());

    let probe = probe_path(&mp4_in).unwrap();
    assert_eq!(probe.subtitles.len(), 1);
    assert_eq!(probe.subtitles[0].codec_name, "mov_text");

    let cfg = Config::default();
    let cancel = Arc::new(AtomicBool::new(false));

    // 1. Transcoding MP4 (with mov_text) -> MKV converts mov_text to srt per track instead of failing.
    let mkv_transcoded = dir.path().join("transcoded.mkv");
    let plan = plan_media(
        &probe,
        &CompressRequest {
            force: true,
            ..Default::default()
        },
        &cfg,
        None,
        None,
    )
    .unwrap();
    execute_av_plan(
        &probe,
        &plan,
        &mkv_transcoded,
        false,
        false,
        &cancel,
        |_| {},
    )
    .unwrap();
    let transcoded_probe = probe_path(&mkv_transcoded).unwrap();
    assert_eq!(transcoded_probe.subtitles.len(), 1);
    assert_eq!(transcoded_probe.subtitles[0].codec_name, "subrip");

    // 2. Stream-copy MP4 (with mov_text) -> MKV skips unsupported mov_text instead of failing muxing.
    let mkv_copied = dir.path().join("copied.mkv");
    let copy_plan = plan_media(
        &probe,
        &CompressRequest {
            start: Some(Seconds(0.0)),
            end: Some(Seconds(1.5)),
            copy: true,
            ..Default::default()
        },
        &cfg,
        None,
        None,
    )
    .unwrap();
    execute_av_plan(
        &probe,
        &copy_plan,
        &mkv_copied,
        false,
        false,
        &cancel,
        |_| {},
    )
    .unwrap();
    assert!(probe_path(&mkv_copied).unwrap().video.is_some());
}

#[test]
fn lossless_mkv_trim_preserves_subtitle_stream() {
    let dir = TempDir::new().unwrap();
    let srt_path = dir.path().join("subs.srt");
    fs::write(
        &srt_path,
        "1\n00:00:00,000 --> 00:00:03,000\nHello subtitle world\n",
    )
    .unwrap();

    let mkv_in = dir.path().join("with_subs.mkv");
    let mkv_out = dir.path().join("trimmed_subs.mkv");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=24:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-i",
        ])
        .arg(&srt_path)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:s:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-c:s",
            "srt",
        ])
        .arg(&mkv_in)
        .status()
        .expect("spawn ffmpeg for mkv with subtitles");
    assert!(status.success());

    let probe = probe_path(&mkv_in).unwrap();
    assert_eq!(probe.subtitles.len(), 1, "expected probed subtitle stream");

    let cfg = Config::default();
    let req = CompressRequest {
        start: Some(Seconds(0.0)),
        end: Some(Seconds(2.5)),
        copy: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    execute_av_plan(&probe, &plan, &mkv_out, false, false, &cancel, |_| {}).unwrap();

    let out_probe = probe_path(&mkv_out).unwrap();
    assert_eq!(
        out_probe.subtitles.len(),
        1,
        "lossless MKV trim must preserve compatible subtitle streams"
    );
}
