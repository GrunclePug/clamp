//! End-to-end integration tests for JPEG, PNG (opaque + alpha), EXIF orientation, animated GIF, and WebP.

use std::fs::File;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use image::{
    DynamicImage, GenericImageView, ImageDecoder, ImageFormat as ImgFmt, ImageReader, Rgba,
    RgbaImage,
};
use tempfile::TempDir;

use clamp::config::{Config, ImageFormat};
use clamp::image::execute_image_plan;
use clamp::plan::{CompressRequest, plan_media};
use clamp::probe::{MediaKind, detect_animated_image, probe_path};
use clamp::units::Bytes;

fn make_noisy_rgba(w: u32, h: u32, with_alpha: bool) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let n = ((x.wrapping_mul(2654435761) ^ y.wrapping_mul(2246822519)) >> 16) as u8;
            let r = ((x * 255 / w.max(1)) as u8).wrapping_add(n / 3);
            let g = ((y * 255 / h.max(1)) as u8).wrapping_add(n / 4);
            let b = (((x + y) * 127 / (w + h).max(1)) as u8).wrapping_add(n / 2);
            let a = if with_alpha {
                if (x + y) % 5 == 0 { 128 } else { 255 }
            } else {
                255
            };
            img.put_pixel(x, y, Rgba([r, g, b, a]));
        }
    }
    img
}

fn write_exif_rotated_jpeg(path: &Path, w: u32, h: u32) {
    // Write a landscape JPEG with an EXIF Orientation=6 (Rotate 90 CW) APP1 segment
    // so after apply_orientation it becomes portrait (h x w).
    let rgb = make_noisy_rgba(w, h, false);
    let mut raw_jpeg = Vec::new();
    let enc = jpeg_encoder::Encoder::new(&mut raw_jpeg, 92);
    enc.encode(
        DynamicImage::ImageRgba8(rgb).to_rgb8().as_raw(),
        w as u16,
        h as u16,
        jpeg_encoder::ColorType::Rgb,
    )
    .unwrap();

    // Minimal valid EXIF APP1 payload: "Exif\0\0" + little-endian TIFF header + 1 IFD entry (tag 0x0112 = 6).
    let exif_payload: &[u8] = &[
        b'E', b'x', b'i', b'f', 0, 0, // Exif header
        b'I', b'I', 0x2A, 0x00, // Little-endian TIFF
        0x08, 0x00, 0x00, 0x00, // Offset to IFD0 = 8
        0x01, 0x00, // 1 entry
        0x12, 0x01, // Tag: Orientation (0x0112)
        0x03, 0x00, // Type: SHORT
        0x01, 0x00, 0x00, 0x00, // Count: 1
        0x06, 0x00, 0x00, 0x00, // Value: 6 (Rotate 90 CW)
        0x00, 0x00, 0x00, 0x00, // Next IFD offset = 0
    ];
    let mut with_exif = Vec::with_capacity(raw_jpeg.len() + exif_payload.len() + 4);
    with_exif.extend_from_slice(&raw_jpeg[..2]); // SOI
    with_exif.extend_from_slice(&[0xFF, 0xE1]); // APP1 marker
    let seg_len = (exif_payload.len() + 2) as u16;
    with_exif.extend_from_slice(&seg_len.to_be_bytes());
    with_exif.extend_from_slice(exif_payload);
    with_exif.extend_from_slice(&raw_jpeg[2..]);
    std::fs::write(path, with_exif).unwrap();
}

#[test]
fn jpeg_binary_search_hits_budget_and_applies_exif_orientation() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("photo.jpg");
    let output = dir.path().join("photo_out.jpg");
    // Coded 400x200 with EXIF Rotate90 -> display 200x400.
    write_exif_rotated_jpeg(&input, 400, 200);

    let probe = probe_path(&input).unwrap();
    assert_eq!(probe.kind, MediaKind::Image);
    let info = probe.image.as_ref().unwrap();
    assert_eq!((info.width, info.height), (200, 400));

    let target = Bytes::parse("18KB").unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        target_size: Some(target),
        force: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let outcome = execute_image_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();

    assert!(outcome.output_bytes.as_u64() <= target.as_u64());
    // Decoded pixels must now be portrait (height > width) without relying on EXIF.
    let decoded = image::open(&output).unwrap();
    let (dw, dh) = decoded.dimensions();
    assert!(
        dh > dw,
        "expected EXIF orientation baked into pixels, got {dw}x{dh}"
    );
}

#[test]
fn png_opaque_and_translucent_hit_budget_pure_rust() {
    let dir = TempDir::new().unwrap();
    let cfg = Config::default();
    let cancel = Arc::new(AtomicBool::new(false));

    for (name, with_alpha) in [("opaque.png", false), ("alpha.png", true)] {
        let input = dir.path().join(name);
        let output = dir.path().join(format!("out_{name}"));
        DynamicImage::ImageRgba8(make_noisy_rgba(320, 240, with_alpha))
            .save_with_format(&input, ImgFmt::Png)
            .unwrap();

        let probe = probe_path(&input).unwrap();
        let target = Bytes::new(probe.file_size_bytes / 3);
        let req = CompressRequest {
            target_size: Some(target),
            ..Default::default()
        };
        let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
        let outcome = execute_image_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();
        assert!(
            outcome.output_bytes.as_u64() <= target.as_u64(),
            "{name}: {} > {}",
            outcome.output_bytes,
            target
        );
        // Verify valid decodable PNG.
        let decoded = image::open(&output).unwrap();
        assert!(decoded.width() > 0 && decoded.height() > 0);
    }
}

#[test]
fn webp_lossy_compression_via_ffmpeg_hits_budget() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("pic.png");
    let output = dir.path().join("pic.webp");
    DynamicImage::ImageRgba8(make_noisy_rgba(320, 240, false))
        .save_with_format(&input, ImgFmt::Png)
        .unwrap();

    let probe = probe_path(&input).unwrap();
    let target = Bytes::parse("20KB").unwrap();
    let cfg = Config::default();
    let req = CompressRequest {
        target_size: Some(target),
        image_format: Some(ImageFormat::Webp),
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let outcome = execute_image_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();
    assert!(outcome.output_bytes.as_u64() <= target.as_u64());
}

#[test]
fn animated_gif_is_detected_and_not_flattened() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("anim.gif");
    let output = dir.path().join("anim_out.gif");
    {
        let file = File::create(&input).unwrap();
        let mut enc = image::codecs::gif::GifEncoder::new(file);
        for i in 0..3_u8 {
            let mut img = RgbaImage::new(64, 64);
            for p in img.pixels_mut() {
                *p = Rgba([i * 80, 100, 200 - i * 40, 255]);
            }
            enc.encode_frame(image::Frame::new(img)).unwrap();
        }
    }

    assert!(detect_animated_image(&input, "gif").unwrap());
    let probe = probe_path(&input).unwrap();
    assert!(probe.image.as_ref().unwrap().is_animated);

    let cfg = Config::default();
    let req = CompressRequest {
        force: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let outcome = execute_image_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();
    assert!(outcome.output_bytes.as_u64() > 0);
    assert!(
        detect_animated_image(&output, "gif").unwrap(),
        "output GIF must retain multiple frames"
    );
}

#[test]
fn apng_preserves_animation_and_rejects_non_animated_output_format() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("anim.png");
    let output = dir.path().join("anim_out.png");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=5:duration=1",
            "-c:v",
            "apng",
            "-plays",
            "0",
            "-f",
            "apng",
        ])
        .arg(&input)
        .status()
        .expect("spawn ffmpeg for APNG");
    assert!(status.success());

    let probe = probe_path(&input).unwrap();
    assert!(probe.image.as_ref().unwrap().is_animated);

    let cfg = Config::default();
    // Non-animated target format must be rejected during planning.
    let bad_req = CompressRequest {
        image_format: Some(ImageFormat::Jpg),
        force: true,
        ..Default::default()
    };
    let err = plan_media(&probe, &bad_req, &cfg, None, None).unwrap_err();
    assert!(err.to_string().contains("animated"));

    // Default .png output must succeed using explicit APNG muxer and retain frames.
    let req = CompressRequest {
        force: true,
        ..Default::default()
    };
    let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let outcome = execute_image_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();
    assert!(outcome.output_bytes.as_u64() > 0);
    assert!(
        detect_animated_image(&output, "png").unwrap(),
        "output APNG must remain animated"
    );

    // Explicit .apng output must also succeed and reopen as MediaKind::Image (not Video).
    let apng_out = dir.path().join("anim_out.apng");
    let outcome2 = execute_image_plan(&probe, &plan, &apng_out, false, &cancel, |_| {}).unwrap();
    assert!(outcome2.output_bytes.as_u64() > 0);
    let reopened = probe_path(&apng_out).unwrap();
    assert_eq!(reopened.kind, MediaKind::Image);
    assert!(reopened.image.as_ref().unwrap().is_animated);
}

#[test]
fn keep_metadata_preserves_normalized_exif_on_jpeg_and_png() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("rotated.jpg");
    write_exif_rotated_jpeg(&input, 320, 160);

    let probe = probe_path(&input).unwrap();
    let cfg = Config::default();
    let cancel = Arc::new(AtomicBool::new(false));

    for (fmt, out_name) in [
        (ImageFormat::Jpg, "kept.jpg"),
        (ImageFormat::Png, "kept.png"),
    ] {
        let output = dir.path().join(out_name);
        let req = CompressRequest {
            image_format: Some(fmt),
            keep_metadata: true,
            force: true,
            ..Default::default()
        };
        let plan = plan_media(&probe, &req, &cfg, None, None).unwrap();
        let outcome = execute_image_plan(&probe, &plan, &output, false, &cancel, |_| {}).unwrap();
        assert!(outcome.output_bytes.as_u64() > 0);
        assert!(
            outcome
                .notes
                .iter()
                .any(|n| n.contains("EXIF metadata preserved")),
            "expected EXIF preserved note for {out_name}: {:?}",
            outcome.notes
        );

        let mut decoder = ImageReader::open(&output)
            .unwrap()
            .with_guessed_format()
            .unwrap()
            .into_decoder()
            .unwrap();
        let exif = decoder.exif_metadata().unwrap();
        assert!(exif.is_some(), "expected preserved EXIF for {out_name}");
        assert_eq!(
            decoder.orientation().unwrap(),
            image::metadata::Orientation::NoTransforms,
            "preserved EXIF orientation must be normalized to upright for {out_name}"
        );
    }
}

#[test]
fn lossless_webp_preserves_exif_and_oversized_jpeg_exif_reports_loss() {
    let dir = TempDir::new().unwrap();
    let png_path = dir.path().join("with_big_exif.png");
    let img = make_noisy_rgba(128, 128, false);

    // Build a valid TIFF EXIF payload exceeding JPEG's 64 KiB APP1 limit (~70 KiB).
    let mut big_exif = vec![
        b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // LE TIFF header -> IFD0 at 8
        0x01, 0x00, // 1 entry
        0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
        0x00, // Orientation=1
        0x00, 0x00, 0x00, 0x00, // next IFD = 0
    ];
    big_exif.resize(70_000, 0x20);

    {
        let mut info = png::Info::with_size(128, 128);
        info.color_type = png::ColorType::Rgba;
        info.bit_depth = png::BitDepth::Eight;
        info.exif_metadata = Some(std::borrow::Cow::Borrowed(&big_exif));
        let f = File::create(&png_path).unwrap();
        let enc = png::Encoder::with_info(f, info).unwrap();
        let mut w = enc.write_header().unwrap();
        w.write_image_data(img.as_raw()).unwrap();
    }

    let probe = probe_path(&png_path).unwrap();
    let cfg = Config::default();
    let cancel = Arc::new(AtomicBool::new(false));

    // 1. Converting PNG with >64KiB EXIF to JPEG must NOT falsely claim EXIF was preserved.
    let jpg_out = dir.path().join("out.jpg");
    let jpg_req = CompressRequest {
        image_format: Some(ImageFormat::Jpg),
        keep_metadata: true,
        force: true,
        ..Default::default()
    };
    let jpg_plan = plan_media(&probe, &jpg_req, &cfg, None, None).unwrap();
    let jpg_outcome =
        execute_image_plan(&probe, &jpg_plan, &jpg_out, false, &cancel, |_| {}).unwrap();
    assert!(
        !jpg_outcome
            .notes
            .iter()
            .any(|n| n.contains("EXIF metadata preserved")),
        "oversized EXIF must not be reported as preserved in JPEG: {:?}",
        jpg_outcome.notes
    );
    assert!(
        jpg_outcome
            .notes
            .iter()
            .any(|n| n.contains("could not be preserved")),
        "expected honest EXIF loss note for JPEG: {:?}",
        jpg_outcome.notes
    );

    // 2. Lossless WebP with normal EXIF preserves EXIF directly.
    let small_jpg = dir.path().join("small_exif.jpg");
    write_exif_rotated_jpeg(&small_jpg, 120, 80);
    let small_probe = probe_path(&small_jpg).unwrap();
    let webp_out = dir.path().join("kept.webp");
    let webp_req = CompressRequest {
        target_size: Some(Bytes::parse("500KB").unwrap()),
        image_format: Some(ImageFormat::Webp),
        keep_metadata: true,
        force: true,
        ..Default::default()
    };
    let webp_plan = plan_media(&small_probe, &webp_req, &cfg, None, None).unwrap();
    let webp_outcome =
        execute_image_plan(&small_probe, &webp_plan, &webp_out, false, &cancel, |_| {}).unwrap();
    assert!(
        webp_outcome
            .notes
            .iter()
            .any(|n| n.contains("EXIF metadata preserved")),
        "lossless WebP should preserve EXIF: {:?}",
        webp_outcome.notes
    );
    let mut dec = ImageReader::open(&webp_out)
        .unwrap()
        .with_guessed_format()
        .unwrap()
        .into_decoder()
        .unwrap();
    assert!(dec.exif_metadata().unwrap().is_some());

    // 3. New static image written with overwrite=true must inherit umask-derived permissions (not 0600).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let baseline = dir.path().join("umask_probe.tmp");
        std::fs::write(&baseline, b"x").unwrap();
        let expected_mode = std::fs::metadata(&baseline).unwrap().permissions().mode() & 0o777;

        let new_with_overwrite = dir.path().join("new_overwrite.webp");
        execute_image_plan(
            &small_probe,
            &webp_plan,
            &new_with_overwrite,
            true,
            &cancel,
            |_| {},
        )
        .unwrap();
        let actual_mode = std::fs::metadata(&new_with_overwrite)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            actual_mode, expected_mode,
            "new static image with --overwrite should get umask-derived mode {expected_mode:o}, got {actual_mode:o}"
        );
    }
}
