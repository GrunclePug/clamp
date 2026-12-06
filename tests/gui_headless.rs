//! Headless `egui-wgpu` verification on software Vulkan (`lavapipe`) covering all workspace
//! modes, interactive timeline rendering, and live preview frame decoding.

#![cfg(feature = "gui")]

use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use image::{DynamicImage, ImageFormat as ImgFmt, Rgba, RgbaImage};
use tempfile::TempDir;

use clamp::archive::pack_archive;
use clamp::config::{ArchiveFormat, Config, ImageFormat};
use clamp::gui::headless::{HeadlessRenderer, write_rgba8_png};
use clamp::gui::media_view::MediaUiActions;
use clamp::gui::timeline::TimelineEvents;
use clamp::gui::{App, Msg, WorkspaceMode};

fn gen_video(path: &Path) {
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
        ])
        .arg(path)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success());
}

fn pixel_checksum(rgba: &[u8]) -> u64 {
    let mut acc = 0_u64;
    for (i, &b) in rgba.iter().enumerate() {
        acc = acc.wrapping_add(u64::from(b).wrapping_mul((i as u64 & 0xFF) + 1));
    }
    acc
}

#[test]
fn headless_lavapipe_renders_all_workspace_modes_and_preview_timeline() {
    let dir = TempDir::new().unwrap();
    let video_path = dir.path().join("sample.mp4");
    gen_video(&video_path);

    // Prepare a small zip archive for Extract mode and a folder for Pack mode.
    let pack_dir = dir.path().join("bundle");
    fs::create_dir_all(&pack_dir).unwrap();
    fs::write(pack_dir.join("notes.txt"), b"clamp headless gui test\n").unwrap();
    let archive_path = dir.path().join("bundle.zip");
    let cancel = Arc::new(AtomicBool::new(false));
    pack_archive(
        std::slice::from_ref(&pack_dir),
        &archive_path,
        ArchiveFormat::Zip,
        6,
        false,
        &cancel,
        |_| {},
    )
    .unwrap();

    let mut renderer = HeadlessRenderer::new(1280, 800).expect("init lavapipe renderer");
    let mut app = App::new(Config::default(), true);

    // 1. Empty initial Media workspace.
    let px_empty = renderer
        .render_steps(3, &mut app)
        .expect("render empty workspace");
    let png_empty = dir.path().join("01_empty.png");
    write_rgba8_png(&png_empty, 1280, 800, &px_empty).unwrap();
    assert!(fs::metadata(&png_empty).unwrap().len() > 2_000);

    // 2. Loaded Media workspace with timeline filmstrip + waveform + scrub frame + live trim recalculation.
    app.update(Msg::OpenPath(video_path.clone()));
    let deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < deadline {
        let ctx = renderer.egui_ctx().clone();
        app.update(Msg::PollBackground(ctx));
        if app.media().preview_texture.is_some()
            && !app.media().timeline.waveform.is_empty()
            && app.media().timeline.filmstrip.iter().any(Option::is_some)
        {
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }
    assert!(
        app.media().preview_texture.is_some(),
        "expected initial scrub frame texture"
    );
    assert!(
        !app.media().timeline.waveform.is_empty(),
        "expected extracted waveform buckets"
    );

    // Verify live trim recalculation + playback frames in headless monotonic clock mode.
    let mut edit = app.media().timeline.edit;
    edit.trim_start = 1.0;
    edit.trim_end = 3.0;
    app.update(Msg::Media(MediaUiActions {
        timeline: Some(TimelineEvents {
            edit,
            trim_changed: true,
            scrub_to: None,
            is_dragging: false,
        }),
        ..Default::default()
    }));
    app.update(Msg::TogglePlayback);
    thread::sleep(Duration::from_millis(200));
    {
        let ctx = renderer.egui_ctx().clone();
        app.update(Msg::PollBackground(ctx));
    }
    app.update(Msg::TogglePlayback);

    let px_media = renderer
        .render_steps(3, &mut app)
        .expect("render media workspace");
    let png_media = dir.path().join("02_media.png");
    write_rgba8_png(&png_media, 1280, 800, &px_media).unwrap();
    let dump_media = app.state_dump();
    assert!(dump_media.contains("media_loaded=true"));
    assert!(dump_media.contains("media_plan_ok=true"));

    // 3. Archive Pack workspace.
    app.update(Msg::OpenPath(pack_dir.clone()));
    assert_eq!(app.mode(), WorkspaceMode::ArchivePack);
    let px_pack = renderer
        .render_steps(3, &mut app)
        .expect("render pack workspace");
    let png_pack = dir.path().join("03_pack.png");
    write_rgba8_png(&png_pack, 1280, 800, &px_pack).unwrap();

    // 4. Archive Extract workspace.
    app.update(Msg::OpenPath(archive_path.clone()));
    assert_eq!(app.mode(), WorkspaceMode::ArchiveExtract);
    let px_extract = renderer
        .render_steps(3, &mut app)
        .expect("render extract workspace");
    let png_extract = dir.path().join("04_extract.png");
    write_rgba8_png(&png_extract, 1280, 800, &px_extract).unwrap();

    // Ensure all 4 rendered frames are distinct, non-blank renders.
    let c1 = pixel_checksum(&px_empty);
    let c2 = pixel_checksum(&px_media);
    let c3 = pixel_checksum(&px_pack);
    let c4 = pixel_checksum(&px_extract);
    assert_ne!(c1, c2, "empty and media renders must differ");
    assert_ne!(c2, c3, "media and pack renders must differ");
    assert_ne!(c3, c4, "pack and extract renders must differ");

    app.shutdown();
}

#[test]
fn gui_auto_output_path_tracks_format_and_wake_callback_fires() {
    let dir = TempDir::new().unwrap();
    let jpg_path = dir.path().join("photo.jpg");
    let mut img = RgbaImage::new(64, 64);
    for p in img.pixels_mut() {
        *p = Rgba([120, 180, 220, 255]);
    }
    DynamicImage::ImageRgba8(img)
        .to_rgb8()
        .save_with_format(&jpg_path, ImgFmt::Jpeg)
        .unwrap();

    let mut app = App::new(Config::default(), true);
    let wakes = Arc::new(AtomicUsize::new(0));
    let wakes_cb = Arc::clone(&wakes);
    app.set_wake_callback(Arc::new(move || {
        wakes_cb.fetch_add(1, Ordering::Relaxed);
    }));

    app.update(Msg::OpenPath(jpg_path));
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && wakes.load(Ordering::Relaxed) == 0 {
        thread::sleep(Duration::from_millis(15));
    }
    assert!(
        wakes.load(Ordering::Relaxed) > 0,
        "background still-image preview load must fire the wake callback"
    );
    assert!(
        app.media().settings.output_path_text.ends_with(".jpg"),
        "initial auto output path should end with .jpg, got {}",
        app.media().settings.output_path_text
    );

    // Changing format updates the auto-derived output path extension.
    let mut settings = app.media().settings.clone();
    settings.image_format = Some(ImageFormat::Webp);
    app.update(Msg::Media(MediaUiActions {
        settings: Some(settings),
        plan_changed: true,
        ..Default::default()
    }));
    assert!(
        app.media().settings.output_path_text.ends_with(".webp"),
        "switching image format should update auto output path to .webp, got {}",
        app.media().settings.output_path_text
    );

    // Pinning a custom path keeps it untouched across further format changes.
    let custom = dir.path().join("custom_name.webp");
    let mut settings = app.media().settings.clone();
    settings.output_path_text = custom.to_string_lossy().into_owned();
    settings.output_path_custom = true;
    settings.image_format = Some(ImageFormat::Png);
    app.update(Msg::Media(MediaUiActions {
        settings: Some(settings),
        plan_changed: true,
        ..Default::default()
    }));
    assert_eq!(
        app.media().settings.output_path_text,
        custom.to_string_lossy()
    );

    app.shutdown();
}

#[test]
fn headless_cli_creates_repeatable_png_and_state() {
    let dir = TempDir::new().unwrap();
    let config = dir.path().join("clamp/config.toml");
    let first_png = dir.path().join("first.png");
    let second_png = dir.path().join("second.png");
    let run = |png: &Path| {
        let mut flag = OsString::from("--headless=");
        flag.push(png);
        let output = Command::new(env!("CARGO_BIN_EXE_clamp"))
            .arg(flag)
            .args(["--headless-frames", "3"])
            .env("XDG_CONFIG_HOME", dir.path())
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    };

    fs::create_dir(config.parent().unwrap()).unwrap();
    let prefs = b"[defaults]\narchive_level = 4\n";
    fs::write(&config, prefs).unwrap();
    let first_state = run(&first_png);
    let second_state = run(&second_png);
    assert_eq!(fs::read(&config).unwrap(), prefs);

    assert_eq!(first_state, second_state);
    assert!(
        String::from_utf8(first_state)
            .unwrap()
            .starts_with("mode=Media\n")
    );
    assert_eq!(fs::read(first_png).unwrap(), fs::read(second_png).unwrap());

    let output = Command::new(env!("CARGO_BIN_EXE_clamp"))
        .args(["--headless", "clip.mp4"])
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", dir.path())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(!dir.path().join("clip.mp4").exists());
}

#[test]
fn headless_save_settings_leaves_config_untouched() {
    const CHILD_CONFIG: &str = "CLAMP_TEST_HEADLESS_SAVE_CONFIG";
    if let Some(path) = std::env::var_os(CHILD_CONFIG) {
        let path = std::path::PathBuf::from(path);
        assert_eq!(path, Config::default_path().unwrap());
        assert!(path.with_file_name("headless-save-test").is_file());
        let config = Config::load_default().unwrap();
        assert_eq!(config.defaults.archive_level, 4);
        let mut app = App::new(config, true);
        app.update(Msg::EditDefaults(clamp::config::DefaultsConfig {
            archive_level: 9,
            ..Default::default()
        }));
        app.update(Msg::SaveSettings);
        return;
    }

    // Isolate the user's real preferences even if saving in headless mode regresses.
    let dir = TempDir::new().unwrap();
    let config = dir.path().join("clamp/config.toml");
    fs::create_dir(config.parent().unwrap()).unwrap();
    fs::write(config.with_file_name("headless-save-test"), b"").unwrap();
    let prefs = b"[defaults]\narchive_level = 4\n";
    fs::write(&config, prefs).unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "headless_save_settings_leaves_config_untouched"])
        .env("XDG_CONFIG_HOME", dir.path())
        .env(CHILD_CONFIG, &config)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    assert_eq!(fs::read(config).unwrap(), prefs);
}
