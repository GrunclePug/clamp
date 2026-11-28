//! In-process pure-Rust image optimization (JPEG/PNG/lossless WebP) with `ffmpeg` routing for
//! lossy WebP, AVIF, HEIC, and animated images.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use color_quant::NeuQuant;
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};
use image::codecs::webp::WebPEncoder;
use image::metadata::Orientation;
use image::{DynamicImage, GenericImageView, ImageDecoder, ImageEncoder, ImageReader, RgbaImage};
use jpeg_encoder::{ColorType as JpegColorType, Encoder as JpegEncoder};
use png::{BitDepth, ColorType as PngColorType, Compression, Encoder as PngEncoder, Filter, Info};

use crate::config::ImageFormat;
use crate::encode::EncodeOutcome;
use crate::ffmpeg::{
    CancelToken, ProgressUpdate, StagingOutput, run_ffmpeg_with_progress, validate_output_safety,
};
use crate::plan::{ImagePlan, MediaPlan, validate_output_container};
use crate::probe::ProbeResult;
use crate::units::{Bytes, Dimensions};

/// Decoded image together with preserved color profile and optional EXIF metadata.
struct LoadedImage {
    img: DynamicImage,
    icc_profile: Option<Vec<u8>>,
    exif_metadata: Option<Vec<u8>>,
    is_opaque: bool,
}

/// Optional preserved metadata passed to still encoders.
#[derive(Clone, Copy, Default)]
struct ImageMeta<'a> {
    icc: Option<&'a [u8]>,
    exif: Option<&'a [u8]>,
}

/// Execute an [`ImagePlan`] and return the resulting [`EncodeOutcome`].
pub fn execute_image_plan<F>(
    probe: &ProbeResult,
    plan: &MediaPlan,
    output_path: &Path,
    overwrite: bool,
    cancel: &CancelToken,
    mut on_progress: F,
) -> Result<EncodeOutcome>
where
    F: FnMut(ProgressUpdate),
{
    let MediaPlan::Image(img_plan) = plan else {
        bail!("execute_image_plan requires MediaPlan::Image");
    };

    validate_output_safety(&probe.path, output_path, overwrite)?;
    validate_output_container(plan, output_path)?;

    // Animated images (animated GIF, APNG, animated WebP) go through ffmpeg so frames are preserved.
    if img_plan.is_animated {
        return execute_animated_via_ffmpeg(
            probe,
            img_plan,
            output_path,
            overwrite,
            cancel,
            &mut on_progress,
        );
    }

    on_progress(ProgressUpdate {
        pass: 1,
        total_passes: 1,
        fraction: 0.1,
        ..Default::default()
    });

    let loaded = load_still_image(&probe.path)?;
    let working_img = if let Some(pinned) = img_plan.pinned_dimensions {
        resize_image(&loaded.img, pinned)?
    } else {
        loaded.img.clone()
    };

    let meta = ImageMeta {
        icc: loaded.icc_profile.as_deref(),
        exif: img_plan
            .keep_metadata
            .then_some(loaded.exif_metadata.as_deref())
            .flatten(),
    };
    let target = img_plan.target_size.map(Bytes::as_u64);

    // Handle opt-in --auto-format on opaque or transparent PNGs when target is set.
    let (final_bytes, final_output_path, mut notes, exif_embedded) = if img_plan.auto_format
        && img_plan.output_format == ImageFormat::Png
        && let Some(target_bytes) = target
    {
        encode_png_auto_format(
            &working_img,
            loaded.is_opaque,
            meta,
            target_bytes,
            img_plan,
            output_path,
            cancel,
        )?
    } else {
        let (bytes, notes, exif_ok) = match img_plan.output_format {
            ImageFormat::Jpg => encode_jpeg_budget(&working_img, meta, target, img_plan, cancel)?,
            ImageFormat::Png => {
                let (b, n) = encode_png_budget(
                    &working_img,
                    loaded.is_opaque,
                    meta,
                    target,
                    img_plan,
                    cancel,
                )?;
                (b, n, meta.exif.is_some())
            }
            ImageFormat::Webp => encode_webp_budget(&working_img, meta, target, img_plan, cancel)?,
            ImageFormat::Avif => {
                let (b, n) = encode_avif_via_ffmpeg(&working_img, target, img_plan, cancel)?;
                (b, n, false)
            }
        };
        (bytes, output_path.to_path_buf(), notes, exif_ok)
    };

    if img_plan.keep_metadata && loaded.exif_metadata.is_some() {
        if exif_embedded {
            notes.push("EXIF metadata preserved (orientation normalized to upright).".to_owned());
        } else {
            let actual_ext = final_output_path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_else(|| img_plan.output_format.extension().to_owned());
            if matches!(actual_ext.as_str(), "jpg" | "jpeg") {
                notes.push(
                    "EXIF metadata could not be preserved in JPEG output (exceeds JPEG APP1 capacity)."
                        .to_owned(),
                );
            } else {
                notes.push(format!(
                    "EXIF metadata preservation is not supported for {} output.",
                    actual_ext.to_uppercase()
                ));
            }
        }
    }

    if let Some(target_bytes) = target
        && final_bytes.len() as u64 > target_bytes
    {
        bail!(
            "compressed image ({}) still exceeded target {} (try lowering --quality-floor, allowing downscaling, or switching --format)",
            Bytes(final_bytes.len() as u64).format_detailed(),
            Bytes(target_bytes).format_detailed()
        );
    }

    if final_output_path != output_path {
        validate_output_safety(&probe.path, &final_output_path, overwrite)?;
    }

    let staging = StagingOutput::new(&final_output_path)?;
    {
        // Always stage with umask-derived permissions inside the verified 0700 staging dir;
        // `publish` preserves existing file permissions when overwriting an existing file.
        let mut f = staging.create_file(false)?;
        f.write_all(&final_bytes).context("write temp image")?;
        f.sync_all().context("sync temp image")?;
    }
    staging.publish(overwrite, None, Some(cancel))?;

    on_progress(ProgressUpdate {
        pass: 1,
        total_passes: 1,
        fraction: 1.0,
        ..Default::default()
    });

    if !img_plan.keep_metadata {
        notes.push("EXIF/GPS metadata stripped (color profile preserved).".to_owned());
    }

    Ok(EncodeOutcome {
        output_path: final_output_path,
        input_bytes: probe.file_size(),
        output_bytes: Bytes(final_bytes.len() as u64),
        skipped_already_fits: false,
        retries: 0,
        fell_back_to_software: false,
        notes,
    })
}

fn load_still_image(path: &Path) -> Result<LoadedImage> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if matches!(ext.as_str(), "avif" | "heic" | "heif") {
        let img = decode_via_ffmpeg_png(path)?;
        let is_opaque = check_image_opaque(&img);
        return Ok(LoadedImage {
            img,
            icc_profile: None,
            exif_metadata: None,
            is_opaque,
        });
    }

    let reader = ImageReader::open(path)
        .with_context(|| format!("open image {}", path.display()))?
        .with_guessed_format()
        .context("detect image format")?;
    let mut decoder = reader.into_decoder().context("create image decoder")?;
    let orientation = decoder.orientation().ok();
    let icc_profile = decoder.icc_profile().ok().flatten();
    let mut exif_metadata = decoder.exif_metadata().ok().flatten();
    let mut img = DynamicImage::from_decoder(decoder).context("decode image pixels")?;
    if let Some(orient) = orientation {
        img.apply_orientation(orient);
        if let Some(exif) = &mut exif_metadata {
            let _ = Orientation::remove_from_exif_chunk(exif);
        }
    }
    let is_opaque = check_image_opaque(&img);
    Ok(LoadedImage {
        img,
        icc_profile,
        exif_metadata,
        is_opaque,
    })
}

fn decode_via_ffmpeg_png(path: &Path) -> Result<DynamicImage> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ])
        .output()
        .context("spawn ffmpeg to decode AVIF/HEIC image")?;
    if !out.status.success() {
        bail!(
            "ffmpeg image decode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    image::load_from_memory_with_format(&out.stdout, image::ImageFormat::Png)
        .context("decode PNG piped from ffmpeg")
}

fn check_image_opaque(img: &DynamicImage) -> bool {
    if !img.color().has_alpha() {
        return true;
    }
    let rgba = img.to_rgba8();
    rgba.pixels().all(|p| p.0[3] == 255)
}

fn check_image_grayscale(rgba: &RgbaImage) -> bool {
    rgba.pixels().all(|p| p.0[0] == p.0[1] && p.0[1] == p.0[2])
}

/// High-quality SIMD Lanczos3 downscale using `fast_image_resize`.
pub fn resize_image(img: &DynamicImage, target: Dimensions) -> Result<DynamicImage> {
    let (src_w, src_h) = img.dimensions();
    if src_w == target.width && src_h == target.height {
        return Ok(img.clone());
    }
    let mut dst_img = DynamicImage::new(target.width, target.height, img.color());
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    resizer
        .resize(img, &mut dst_img, &opts)
        .context("resize image with fast_image_resize")?;
    Ok(dst_img)
}

fn encode_jpeg_once(
    img: &DynamicImage,
    quality: u8,
    meta: ImageMeta<'_>,
) -> Result<(Vec<u8>, bool)> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let w16 = u16::try_from(w).context("JPEG width exceeds 65535")?;
    let h16 = u16::try_from(h).context("JPEG height exceeds 65535")?;
    let mut buf = Vec::with_capacity((w as usize * h as usize) / 4);
    let mut enc = JpegEncoder::new(&mut buf, quality);
    enc.set_progressive(true);
    enc.set_optimized_huffman_tables(true);
    if let Some(profile) = meta.icc {
        let _ = enc.add_icc_profile(profile);
    }
    let exif_embedded = if let Some(exif) = meta.exif {
        enc.add_exif_metadata(exif).is_ok()
    } else {
        false
    };
    enc.encode(rgb.as_raw(), w16, h16, JpegColorType::Rgb)
        .context("encode progressive JPEG")?;
    Ok((buf, exif_embedded))
}

fn encode_jpeg_budget(
    img: &DynamicImage,
    meta: ImageMeta<'_>,
    target: Option<u64>,
    plan: &ImagePlan,
    cancel: &CancelToken,
) -> Result<(Vec<u8>, Vec<String>, bool)> {
    let Some(target_bytes) = target else {
        let (bytes, exif_ok) = encode_jpeg_once(img, 88, meta)?;
        return Ok((bytes, Vec::new(), exif_ok));
    };

    let q_floor = plan.quality_floor.clamp(10, 95);
    let q_max = 95_u8.max(q_floor);

    // 1. Try binary-searching quality at full resolution first (quality-first).
    if let Some((best_bytes, _q, exif_ok)) =
        binary_search_jpeg_quality(img, meta, target_bytes, q_floor, q_max, cancel)?
    {
        return Ok((best_bytes, Vec::new(), exif_ok));
    }

    // 2. If resolution is pinned, drop quality below floor as a last resort before failing.
    if plan.pinned_dimensions.is_some() {
        if let Some((best_bytes, q, exif_ok)) =
            binary_search_jpeg_quality(img, meta, target_bytes, 15, q_floor, cancel)?
        {
            return Ok((
                best_bytes,
                vec![format!(
                    "Pinned resolution required dropping JPEG quality to {q} (below floor {q_floor})."
                )],
                exif_ok,
            ));
        }
        let (bytes, exif_ok) = encode_jpeg_once(img, 15, meta)?;
        return Ok((bytes, Vec::new(), exif_ok));
    }

    // 3. Binary-search downscale factor at q_floor, then re-tune quality upward within budget.
    let (src_w, src_h) = img.dimensions();
    let src_dims = Dimensions {
        width: src_w,
        height: src_h,
    };
    let mut lo = 0.20_f64;
    let mut hi = 0.98_f64;
    let mut best_fit: Option<(DynamicImage, Vec<u8>, bool)> = None;

    for _ in 0..7 {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            bail!("operation cancelled");
        }
        let mid = 0.5 * (lo + hi);
        let dims = src_dims.scale_by(mid, false);
        let scaled = resize_image(img, dims)?;
        let (candidate, exif_ok) = encode_jpeg_once(&scaled, q_floor, meta)?;
        if candidate.len() as u64 <= target_bytes {
            best_fit = Some((scaled, candidate, exif_ok));
            lo = mid;
        } else {
            hi = mid;
        }
    }

    if let Some((best_scaled, fallback_bytes, fallback_exif)) = best_fit {
        let (bw, bh) = best_scaled.dimensions();
        let (bytes, exif_ok) =
            binary_search_jpeg_quality(&best_scaled, meta, target_bytes, q_floor, q_max, cancel)?
                .map_or((fallback_bytes, fallback_exif), |(b, _, e)| (b, e));
        return Ok((
            bytes,
            vec![format!(
                "Scaled {src_w}x{src_h} -> {bw}x{bh} to stay above quality floor {q_floor}."
            )],
            exif_ok,
        ));
    }

    // Extreme tiny target fallback: 20% scale at quality 25.
    let tiny = resize_image(img, src_dims.scale_by(0.20, false))?;
    let (bytes, exif_ok) = encode_jpeg_once(&tiny, 25, meta)?;
    Ok((bytes, Vec::new(), exif_ok))
}

fn binary_search_jpeg_quality(
    img: &DynamicImage,
    meta: ImageMeta<'_>,
    target_bytes: u64,
    q_min: u8,
    q_max: u8,
    cancel: &CancelToken,
) -> Result<Option<(Vec<u8>, u8, bool)>> {
    let mut lo = q_min;
    let mut hi = q_max;
    let mut best: Option<(Vec<u8>, u8, bool)> = None;

    while lo <= hi {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            bail!("operation cancelled");
        }
        let mid = lo + (hi - lo) / 2;
        let (data, exif_ok) = encode_jpeg_once(img, mid, meta)?;
        if data.len() as u64 <= target_bytes {
            best = Some((data, mid, exif_ok));
            if mid == q_max {
                break;
            }
            lo = mid + 1;
        } else {
            if mid == q_min {
                break;
            }
            hi = mid - 1;
        }
    }
    Ok(best)
}

/// Encode a PNG with pure-Rust lossless reductions (alpha drop, grayscale, exact <=256 palette,
/// `Compression::High` + best of `Adaptive` and `MinEntropy`, preserving ICC/optional EXIF).
fn encode_png_lossless_best(
    img: &DynamicImage,
    is_opaque: bool,
    meta: ImageMeta<'_>,
) -> Result<Vec<u8>> {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let is_gray = check_image_grayscale(&rgba);

    // Try exact palette reduction if <= 256 unique colors exist.
    if let Some(exact) = try_exact_palette(&rgba, is_opaque) {
        let best_pal = encode_indexed_png(
            w,
            h,
            &exact.palette,
            exact.trns.as_deref(),
            &exact.indices,
            meta,
        )?;
        return Ok(best_pal);
    }

    let (color_type, raw): (PngColorType, Vec<u8>) = if is_gray && is_opaque {
        let gray: Vec<u8> = rgba.pixels().map(|p| p.0[0]).collect();
        (PngColorType::Grayscale, gray)
    } else if is_gray {
        let ga: Vec<u8> = rgba.pixels().flat_map(|p| [p.0[0], p.0[3]]).collect();
        (PngColorType::GrayscaleAlpha, ga)
    } else if is_opaque {
        let rgb: Vec<u8> = rgba
            .pixels()
            .flat_map(|p| [p.0[0], p.0[1], p.0[2]])
            .collect();
        (PngColorType::Rgb, rgb)
    } else {
        (PngColorType::Rgba, rgba.as_raw().clone())
    };

    let mut best: Option<Vec<u8>> = None;
    for filter in [Filter::Adaptive, Filter::MinEntropy] {
        let data = encode_raw_png(w, h, color_type, BitDepth::Eight, &raw, filter, meta)?;
        if best.as_ref().is_none_or(|b| data.len() < b.len()) {
            best = Some(data);
        }
    }
    Ok(best.expect("at least one filter encoded"))
}

struct ExactPalette {
    palette: Vec<u8>,
    trns: Option<Vec<u8>>,
    indices: Vec<u8>,
}

fn try_exact_palette(rgba: &RgbaImage, is_opaque: bool) -> Option<ExactPalette> {
    let mut map: HashMap<[u8; 4], u8> = HashMap::new();
    let mut colors: Vec<[u8; 4]> = Vec::new();
    let mut indices = Vec::with_capacity((rgba.width() * rgba.height()) as usize);

    for px in rgba.pixels() {
        let key = if is_opaque {
            [px.0[0], px.0[1], px.0[2], 255]
        } else {
            px.0
        };
        let idx = if let Some(&existing) = map.get(&key) {
            existing
        } else {
            if colors.len() >= 256 {
                return None;
            }
            let next = colors.len() as u8;
            colors.push(key);
            map.insert(key, next);
            next
        };
        indices.push(idx);
    }

    let mut palette = Vec::with_capacity(colors.len() * 3);
    let mut trns = if is_opaque {
        None
    } else {
        Some(Vec::with_capacity(colors.len()))
    };
    for c in colors {
        palette.extend_from_slice(&c[..3]);
        if let Some(t) = &mut trns {
            t.push(c[3]);
        }
    }
    Some(ExactPalette {
        palette,
        trns,
        indices,
    })
}

fn encode_raw_png(
    w: u32,
    h: u32,
    color_type: PngColorType,
    depth: BitDepth,
    data: &[u8],
    filter: Filter,
    meta: ImageMeta<'_>,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut info = Info::with_size(w, h);
    info.color_type = color_type;
    info.bit_depth = depth;
    if let Some(profile) = meta.icc {
        info.icc_profile = Some(Cow::Borrowed(profile));
    }
    if let Some(exif) = meta.exif {
        info.exif_metadata = Some(Cow::Borrowed(exif));
    }
    {
        let mut encoder = PngEncoder::with_info(&mut out, info).context("init PNG encoder")?;
        encoder.set_compression(Compression::High);
        encoder.set_filter(filter);
        let mut writer = encoder.write_header().context("write PNG header")?;
        writer.write_image_data(data).context("write PNG data")?;
    }
    Ok(out)
}

fn encode_indexed_png(
    w: u32,
    h: u32,
    palette: &[u8],
    trns: Option<&[u8]>,
    indices: &[u8],
    meta: ImageMeta<'_>,
) -> Result<Vec<u8>> {
    let num_colors = palette.len() / 3;
    let (depth, payload) = if num_colors <= 16 {
        (
            BitDepth::Four,
            pack_4bit_rows(w as usize, h as usize, indices),
        )
    } else {
        (BitDepth::Eight, indices.to_vec())
    };

    let mut best: Option<Vec<u8>> = None;
    for filter in [Filter::NoFilter, Filter::Adaptive] {
        let mut out = Vec::new();
        let mut info = Info::with_size(w, h);
        info.color_type = PngColorType::Indexed;
        info.bit_depth = depth;
        info.palette = Some(Cow::Borrowed(palette));
        if let Some(t) = trns {
            info.trns = Some(Cow::Borrowed(t));
        }
        if let Some(profile) = meta.icc {
            info.icc_profile = Some(Cow::Borrowed(profile));
        }
        if let Some(exif) = meta.exif {
            info.exif_metadata = Some(Cow::Borrowed(exif));
        }
        {
            let mut encoder =
                PngEncoder::with_info(&mut out, info).context("init indexed PNG encoder")?;
            encoder.set_compression(Compression::High);
            encoder.set_filter(filter);
            let mut writer = encoder.write_header().context("write indexed PNG header")?;
            writer
                .write_image_data(&payload)
                .context("write indexed PNG data")?;
        }
        if best.as_ref().is_none_or(|b| out.len() < b.len()) {
            best = Some(out);
        }
    }
    Ok(best.expect("indexed PNG encoded"))
}

fn pack_4bit_rows(w: usize, h: usize, indices: &[u8]) -> Vec<u8> {
    let row_bytes = w.div_ceil(2);
    let mut packed = vec![0_u8; row_bytes * h];
    for y in 0..h {
        let row = &indices[y * w..(y + 1) * w];
        let dst = &mut packed[y * row_bytes..(y + 1) * row_bytes];
        for (x, &idx) in row.iter().enumerate() {
            let nibble = idx & 0x0F;
            if x % 2 == 0 {
                dst[x / 2] |= nibble << 4;
            } else {
                dst[x / 2] |= nibble;
            }
        }
    }
    packed
}

/// Quantize RGBA image to `colors` palette entries via pure-Rust `color_quant` (NeuQuant),
/// with optional Floyd-Steinberg dithering.
fn encode_png8_quantized(
    img: &DynamicImage,
    is_opaque: bool,
    colors: usize,
    dither: bool,
    meta: ImageMeta<'_>,
) -> Result<Vec<u8>> {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let samplefac = if w * h > 1_000_000 { 10 } else { 4 };
    let nq = NeuQuant::new(samplefac, colors.clamp(2, 256), rgba.as_raw());
    let cmap_rgba = nq.color_map_rgba();
    let entry_count = cmap_rgba.len() / 4;

    let mut palette = Vec::with_capacity(entry_count * 3);
    let mut trns = if is_opaque {
        None
    } else {
        Some(Vec::with_capacity(entry_count))
    };
    let mut lut = Vec::with_capacity(entry_count);
    for chunk in cmap_rgba.as_chunks::<4>().0 {
        palette.extend_from_slice(&chunk[..3]);
        if let Some(t) = &mut trns {
            t.push(chunk[3]);
        }
        lut.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }

    let indices = if !dither {
        rgba.pixels().map(|p| nq.index_of(&p.0) as u8).collect()
    } else {
        // Floyd-Steinberg dithering on RGB+A channels.
        let wf = w as usize;
        let hf = h as usize;
        let mut work: Vec<[f32; 4]> = rgba
            .pixels()
            .map(|p| {
                [
                    f32::from(p.0[0]),
                    f32::from(p.0[1]),
                    f32::from(p.0[2]),
                    f32::from(p.0[3]),
                ]
            })
            .collect();
        let mut out_idx = vec![0_u8; wf * hf];
        for y in 0..hf {
            for x in 0..wf {
                let i = y * wf + x;
                let old = work[i];
                let clamped = [
                    old[0].clamp(0.0, 255.0).round() as u8,
                    old[1].clamp(0.0, 255.0).round() as u8,
                    old[2].clamp(0.0, 255.0).round() as u8,
                    if is_opaque {
                        255
                    } else {
                        old[3].clamp(0.0, 255.0).round() as u8
                    },
                ];
                let idx = nq.index_of(&clamped);
                out_idx[i] = idx as u8;
                let chosen = lut[idx];
                let err = [
                    old[0] - f32::from(chosen[0]),
                    old[1] - f32::from(chosen[1]),
                    old[2] - f32::from(chosen[2]),
                    if is_opaque {
                        0.0
                    } else {
                        old[3] - f32::from(chosen[3])
                    },
                ];
                let spread = |work: &mut [[f32; 4]], nx: usize, ny: usize, factor: f32| {
                    let ni = ny * wf + nx;
                    for c in 0..4 {
                        work[ni][c] += err[c] * factor;
                    }
                };
                if x + 1 < wf {
                    spread(&mut work, x + 1, y, 7.0 / 16.0);
                }
                if y + 1 < hf {
                    if x > 0 {
                        spread(&mut work, x - 1, y + 1, 3.0 / 16.0);
                    }
                    spread(&mut work, x, y + 1, 5.0 / 16.0);
                    if x + 1 < wf {
                        spread(&mut work, x + 1, y + 1, 1.0 / 16.0);
                    }
                }
            }
        }
        out_idx
    };

    encode_indexed_png(w, h, &palette, trns.as_deref(), &indices, meta)
}

fn encode_png_budget(
    img: &DynamicImage,
    is_opaque: bool,
    meta: ImageMeta<'_>,
    target: Option<u64>,
    plan: &ImagePlan,
    cancel: &CancelToken,
) -> Result<(Vec<u8>, Vec<String>)> {
    let lossless = encode_png_lossless_best(img, is_opaque, meta)?;
    let Some(target_bytes) = target else {
        return Ok((lossless, Vec::new()));
    };
    if lossless.len() as u64 <= target_bytes {
        return Ok((lossless, Vec::new()));
    }

    let mut notes = Vec::new();
    let mut smallest = lossless;

    // 1. Short non-monotonic PNG8 ladder at full resolution (try non-dithered first for UI/text).
    for &colors in &[256_usize, 128, 64] {
        for &dither in &[false, true] {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                bail!("operation cancelled");
            }
            let cand = encode_png8_quantized(img, is_opaque, colors, dither, meta)?;
            if cand.len() as u64 <= target_bytes {
                if is_opaque {
                    notes.push(
                        "Opaque PNG required palette quantization; pass `--format webp` or `--format jpg` (or `--auto-format`) for higher full-res fidelity."
                            .to_owned(),
                    );
                }
                return Ok((cand, notes));
            }
            if cand.len() < smallest.len() {
                smallest = cand;
            }
        }
    }

    // 2. If resolution is unpinned, downscale from original and prefer 256-color/lossless over harsh 16-color banding.
    if plan.pinned_dimensions.is_none() {
        let (src_w, src_h) = img.dimensions();
        let src_dims = Dimensions {
            width: src_w,
            height: src_h,
        };
        for &scale in &[0.85_f64, 0.70, 0.55, 0.42, 0.30, 0.20] {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                bail!("operation cancelled");
            }
            let dims = src_dims.scale_by(scale, false);
            let scaled = resize_image(img, dims)?;
            let scaled_lossless = encode_png_lossless_best(&scaled, is_opaque, meta)?;
            if scaled_lossless.len() as u64 <= target_bytes {
                notes.push(format!(
                    "Scaled PNG {src_w}x{src_h} -> {}x{} to fit budget.",
                    dims.width, dims.height
                ));
                if is_opaque {
                    notes.push(
                        "Tip: `--format jpg` or `--format webp` may fit at full resolution."
                            .to_owned(),
                    );
                }
                return Ok((scaled_lossless, notes));
            }
            for &colors in &[256_usize, 128, 64, 16] {
                let cand = encode_png8_quantized(&scaled, is_opaque, colors, false, meta)?;
                if cand.len() as u64 <= target_bytes {
                    notes.push(format!(
                        "Scaled PNG {src_w}x{src_h} -> {}x{} ({colors}-color palette) to fit budget.",
                        dims.width, dims.height
                    ));
                    if is_opaque {
                        notes.push(
                            "Tip: `--format jpg` or `--format webp` may fit at full resolution."
                                .to_owned(),
                        );
                    }
                    return Ok((cand, notes));
                }
                if cand.len() < smallest.len() {
                    smallest = cand;
                }
            }
        }
    } else {
        // Pinned resolution: try 16-color 4-bit indexed PNG as last resort.
        let cand16 = encode_png8_quantized(img, is_opaque, 16, false, meta)?;
        if cand16.len() < smallest.len() {
            smallest = cand16;
        }
    }

    Ok((smallest, notes))
}

fn encode_png_auto_format(
    img: &DynamicImage,
    is_opaque: bool,
    meta: ImageMeta<'_>,
    target_bytes: u64,
    plan: &ImagePlan,
    output_path: &Path,
    cancel: &CancelToken,
) -> Result<(Vec<u8>, PathBuf, Vec<String>, bool)> {
    // 1. Try pure lossless PNG first.
    let lossless_png = encode_png_lossless_best(img, is_opaque, meta)?;
    if lossless_png.len() as u64 <= target_bytes {
        return Ok((
            lossless_png,
            output_path.to_path_buf(),
            Vec::new(),
            meta.exif.is_some(),
        ));
    }

    // 2. Try pure-Rust lossless WebP (keeps alpha, ICC, and EXIF directly).
    if let Ok((lossless_webp, exif_ok)) = encode_lossless_webp_in_process(img, meta)
        && lossless_webp.len() as u64 <= target_bytes
    {
        let webp_path = output_path.with_extension("webp");
        return Ok((
            lossless_webp,
            webp_path,
            vec!["Auto-format: switched to lossless WebP to fit at full resolution.".to_owned()],
            exif_ok,
        ));
    }

    // 3. For opaque images, try full-res progressive JPEG before quantizing/downscaling PNG.
    if is_opaque
        && let Some((jpg_bytes, q, exif_ok)) = binary_search_jpeg_quality(
            img,
            meta,
            target_bytes,
            plan.quality_floor.clamp(10, 95),
            95,
            cancel,
        )?
    {
        let jpg_path = output_path.with_extension("jpg");
        return Ok((
            jpg_bytes,
            jpg_path,
            vec![format!(
                "Auto-format: switched opaque PNG to progressive JPEG (q={q}) to fit at full resolution."
            )],
            exif_ok,
        ));
    }

    // 4. Fall back to standard PNG ladder.
    let (bytes, notes) = encode_png_budget(img, is_opaque, meta, Some(target_bytes), plan, cancel)?;
    Ok((bytes, output_path.to_path_buf(), notes, meta.exif.is_some()))
}

fn encode_lossless_webp_in_process(
    img: &DynamicImage,
    meta: ImageMeta<'_>,
) -> Result<(Vec<u8>, bool)> {
    let mut out = Vec::new();
    let mut encoder = WebPEncoder::new_lossless(&mut out);
    if let Some(icc) = meta.icc {
        let _ = encoder.set_icc_profile(icc.to_vec());
    }
    let exif_embedded = if let Some(exif) = meta.exif {
        encoder.set_exif_metadata(exif.to_vec()).is_ok()
    } else {
        false
    };
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        encoder
            .write_image(rgba.as_raw(), w, h, image::ExtendedColorType::Rgba8)
            .context("encode lossless RGBA WebP")?;
    } else {
        let rgb = img.to_rgb8();
        let (w, h) = rgb.dimensions();
        encoder
            .write_image(rgb.as_raw(), w, h, image::ExtendedColorType::Rgb8)
            .context("encode lossless RGB WebP")?;
    }
    Ok((out, exif_embedded))
}

fn encode_webp_budget(
    img: &DynamicImage,
    meta: ImageMeta<'_>,
    target: Option<u64>,
    plan: &ImagePlan,
    cancel: &CancelToken,
) -> Result<(Vec<u8>, Vec<String>, bool)> {
    let Some(target_bytes) = target else {
        return Ok((
            encode_still_via_ffmpeg(img, "libwebp", 82, "webp")?,
            Vec::new(),
            false,
        ));
    };

    if let Ok((lossless, exif_ok)) = encode_lossless_webp_in_process(img, meta)
        && lossless.len() as u64 <= target_bytes
    {
        return Ok((
            lossless,
            vec!["Encoded as lossless WebP within budget.".to_owned()],
            exif_ok,
        ));
    }

    let q_floor = plan.quality_floor.clamp(10, 95);
    if let Some(bytes) =
        binary_search_ffmpeg_still(img, "libwebp", "webp", target_bytes, q_floor, 95, cancel)?
    {
        return Ok((bytes, Vec::new(), false));
    }

    if plan.pinned_dimensions.is_none() {
        let (w, h) = img.dimensions();
        let src_dims = Dimensions {
            width: w,
            height: h,
        };
        for &scale in &[0.80_f64, 0.65, 0.50, 0.35, 0.25] {
            let scaled = resize_image(img, src_dims.scale_by(scale, false))?;
            if let Some(bytes) = binary_search_ffmpeg_still(
                &scaled,
                "libwebp",
                "webp",
                target_bytes,
                q_floor,
                95,
                cancel,
            )? {
                return Ok((
                    bytes,
                    vec![format!(
                        "Scaled WebP {w}x{h} -> {}x{} to stay above quality floor {q_floor}.",
                        scaled.width(),
                        scaled.height()
                    )],
                    false,
                ));
            }
        }
    }

    Ok((
        encode_still_via_ffmpeg(img, "libwebp", 20, "webp")?,
        Vec::new(),
        false,
    ))
}

fn encode_avif_via_ffmpeg(
    img: &DynamicImage,
    target: Option<u64>,
    plan: &ImagePlan,
    cancel: &CancelToken,
) -> Result<(Vec<u8>, Vec<String>)> {
    let Some(target_bytes) = target else {
        return Ok((
            encode_still_via_ffmpeg(img, "libaom-av1", 75, "avif")?,
            Vec::new(),
        ));
    };
    let q_floor = plan.quality_floor.clamp(15, 95);
    if let Some(bytes) =
        binary_search_ffmpeg_still(img, "libaom-av1", "avif", target_bytes, q_floor, 95, cancel)?
    {
        return Ok((bytes, Vec::new()));
    }
    if plan.pinned_dimensions.is_none() {
        let (w, h) = img.dimensions();
        let src_dims = Dimensions {
            width: w,
            height: h,
        };
        for &scale in &[0.75_f64, 0.55, 0.35] {
            let scaled = resize_image(img, src_dims.scale_by(scale, false))?;
            if let Some(bytes) = binary_search_ffmpeg_still(
                &scaled,
                "libaom-av1",
                "avif",
                target_bytes,
                q_floor,
                95,
                cancel,
            )? {
                return Ok((bytes, Vec::new()));
            }
        }
    }
    Ok((
        encode_still_via_ffmpeg(img, "libaom-av1", 25, "avif")?,
        Vec::new(),
    ))
}

fn binary_search_ffmpeg_still(
    img: &DynamicImage,
    encoder: &str,
    ext: &str,
    target_bytes: u64,
    q_min: u8,
    q_max: u8,
    cancel: &CancelToken,
) -> Result<Option<Vec<u8>>> {
    let mut lo = q_min;
    let mut hi = q_max;
    let mut best: Option<Vec<u8>> = None;
    while lo <= hi {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            bail!("operation cancelled");
        }
        let mid = lo + (hi - lo) / 2;
        let data = encode_still_via_ffmpeg(img, encoder, mid, ext)?;
        if data.len() as u64 <= target_bytes {
            best = Some(data);
            if mid == q_max {
                break;
            }
            lo = mid + 1;
        } else {
            if mid == q_min {
                break;
            }
            hi = mid - 1;
        }
    }
    Ok(best)
}

fn encode_still_via_ffmpeg(
    img: &DynamicImage,
    encoder: &str,
    quality: u8,
    ext: &str,
) -> Result<Vec<u8>> {
    let dir = tempfile::TempDir::new().context("create temp dir for ffmpeg image encode")?;
    let src_png = dir.path().join("in.png");
    let dst_file = dir.path().join(format!("out.{ext}"));
    img.save_with_format(&src_png, image::ImageFormat::Png)
        .context("write temp PNG for ffmpeg")?;

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&src_png);
    if encoder == "libwebp" {
        cmd.args([
            "-c:v",
            "libwebp",
            "-quality",
            &quality.to_string(),
            "-compression_level",
            "6",
        ]);
    } else {
        // Map 1..=100 quality inversely to AV1 CRF (63..=12).
        let crf = (63.0 - (f64::from(quality) / 100.0) * 51.0).round() as u32;
        cmd.args([
            "-c:v",
            encoder,
            "-still-picture",
            "1",
            "-crf",
            &crf.to_string(),
            "-cpu-used",
            "6",
            "-pix_fmt",
            "yuv420p",
        ]);
    }
    cmd.arg(&dst_file);
    let out = cmd.output().context("spawn ffmpeg for image encoding")?;
    if !out.status.success() {
        bail!(
            "ffmpeg {encoder} encode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    fs::read(&dst_file).context("read ffmpeg encoded image")
}

fn execute_animated_via_ffmpeg<F>(
    probe: &ProbeResult,
    plan: &ImagePlan,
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
        .unwrap_or_else(|| plan.extension.clone());

    if !matches!(ext.as_str(), "webp" | "gif" | "png" | "apng") {
        bail!(
            "animated image cannot be saved as .{ext} without dropping frames (use .gif, .webp, or .png)"
        );
    }

    let scale_steps: &[f64] = if plan.pinned_dimensions.is_some() {
        &[1.0]
    } else {
        &[1.0, 0.80, 0.65, 0.50, 0.35]
    };

    let staged_out = staging.ffmpeg_staged_path()?;
    for &scale in scale_steps {
        let target_dims = if let Some(p) = plan.pinned_dimensions {
            p
        } else {
            plan.source_dimensions.scale_by(scale, true)
        };
        let mut args = vec!["-i".to_owned(), probe.path.to_string_lossy().into_owned()];
        if !plan.keep_metadata {
            args.extend(["-map_metadata".to_owned(), "-1".to_owned()]);
        }
        match ext.as_str() {
            "webp" => {
                args.extend([
                    "-vf".to_owned(),
                    format!(
                        "scale={}:{}:flags=lanczos",
                        target_dims.width, target_dims.height
                    ),
                    "-c:v".to_owned(),
                    "libwebp_anim".to_owned(),
                    "-quality".to_owned(),
                    plan.quality_floor.to_string(),
                    "-loop".to_owned(),
                    "0".to_owned(),
                    "-f".to_owned(),
                    "webp".to_owned(),
                ]);
            }
            "gif" => {
                args.extend([
                    "-vf".to_owned(),
                    format!(
                        "scale={}:{}:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
                        target_dims.width, target_dims.height
                    ),
                    "-f".to_owned(),
                    "gif".to_owned(),
                ]);
            }
            "png" | "apng" => {
                args.extend([
                    "-vf".to_owned(),
                    format!(
                        "scale={}:{}:flags=lanczos",
                        target_dims.width, target_dims.height
                    ),
                    "-c:v".to_owned(),
                    "apng".to_owned(),
                    "-plays".to_owned(),
                    "0".to_owned(),
                    "-f".to_owned(),
                    "apng".to_owned(),
                ]);
            }
            _ => unreachable!("checked above"),
        }
        args.push(staged_out.to_string_lossy().into_owned());

        run_ffmpeg_with_progress(
            &args,
            probe.duration_secs.unwrap_or(1.0),
            1,
            1,
            cancel,
            &mut *on_progress,
        )?;
        let out_bytes = staging.staged_len()?;
        if plan.target_size.is_none_or(|t| out_bytes <= t.as_u64()) {
            staging.publish(overwrite, None, Some(cancel))?;
            return Ok(EncodeOutcome {
                output_path: output_path.to_path_buf(),
                input_bytes: probe.file_size(),
                output_bytes: Bytes(out_bytes),
                skipped_already_fits: false,
                retries: 0,
                fell_back_to_software: false,
                notes: vec!["Preserved animation frames via ffmpeg.".to_owned()],
            });
        }
    }

    let last_bytes = staging.staged_len().unwrap_or(0);
    bail!(
        "animated image ({}) still exceeded target size {}",
        Bytes(last_bytes).format_detailed(),
        plan.target_size.unwrap_or(Bytes(0)).format_detailed()
    );
}
