//! End-to-end integration tests for video/audio probing, planning, encoding, trimming, and safety.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tempfile::TempDir;

use clamp::config::Config;
use clamp::encode::execute_av_plan;
use clamp::plan::{CompressRequest, MediaPlan, plan_media};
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
    let outcome = execute_av_plan(&probe, &plan, &output, false, &cancel, |_| {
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
    let kfs = probe_keyframes(&input).unwrap();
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
    let outcome = execute_av_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();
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
    let outcome = execute_av_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();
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
    let err = execute_av_plan(&probe, &plan, &input, true, &cancel, |_| {}).unwrap_err();
    assert!(err.to_string().contains("refusing to overwrite source"));
}
