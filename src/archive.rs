//! Pure-Rust `.zip` and `.tar.gz`/`.tgz` archiving and extraction using unified `zlib-rs`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::Ordering;

use anyhow::{Context, Result, bail};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::config::ArchiveFormat;
use crate::ffmpeg::{CancelToken, StagingOutput};
use crate::units::Bytes;

/// Progress update emitted during archive pack or extract operations.
#[derive(Debug, Clone)]
pub struct ArchiveProgress {
    /// Entry currently being processed.
    pub current_entry: String,
    /// Number of entries processed so far.
    pub entries_done: usize,
    /// Total entries when known.
    pub entries_total: Option<usize>,
    /// Bytes processed so far.
    pub bytes_done: u64,
    /// Total uncompressed bytes when known.
    pub bytes_total: Option<u64>,
}

/// Summary of a single archive entry for preview listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveEntryInfo {
    /// Normalized relative entry path inside the archive.
    pub path: String,
    /// Uncompressed size in bytes.
    pub uncompressed_bytes: u64,
    /// Compressed size in bytes (if known, e.g. for ZIP).
    pub compressed_bytes: Option<u64>,
    /// True if directory entry.
    pub is_dir: bool,
    /// True if symlink entry (blocked on extraction).
    pub is_symlink: bool,
}

/// Preview summary of an archive before extraction.
#[derive(Debug, Clone)]
pub struct ArchiveListing {
    /// Detected archive format.
    pub format: ArchiveFormat,
    /// Archive file size on disk.
    pub archive_bytes: Bytes,
    /// Total uncompressed bytes across all entries.
    pub total_uncompressed_bytes: Bytes,
    /// All listed entries.
    pub entries: Vec<ArchiveEntryInfo>,
    /// Count of symlink or unsafe entries flagged.
    pub skipped_unsafe_entries: usize,
}

/// Result of packing files/folders into an archive.
#[derive(Debug, Clone)]
pub struct PackOutcome {
    /// Final archive output path.
    pub output_path: PathBuf,
    /// Number of files packed.
    pub files_packed: usize,
    /// Total input bytes read.
    pub input_bytes: Bytes,
    /// Final compressed archive size.
    pub output_bytes: Bytes,
}

/// Result of extracting an archive.
#[derive(Debug, Clone)]
pub struct ExtractOutcome {
    /// Destination directory where files were written.
    pub dest_dir: PathBuf,
    /// Number of files extracted.
    pub files_extracted: usize,
    /// Total uncompressed bytes written.
    pub bytes_written: Bytes,
}

/// A single file or directory item collected for archive packing.
#[derive(Debug, Clone)]
pub struct PackItem {
    /// Path on disk.
    pub disk_path: PathBuf,
    /// Normalized relative path inside the archive.
    pub rel_path: PathBuf,
    /// File size in bytes (`0` for directories).
    pub size_bytes: u64,
    /// True if this item is a directory entry.
    pub is_dir: bool,
}

/// Plan items to be packed, preserving both regular files and directories (including empty ones).
/// Duplicate directory paths (e.g. two folders sharing a basename) are deduplicated while file
/// entries are kept intact so duplicate-file conflicts remain detected.
pub fn collect_pack_items(inputs: &[PathBuf]) -> Result<Vec<PackItem>> {
    if inputs.is_empty() {
        bail!("no input files or directories specified");
    }
    let mut items = Vec::new();
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    for raw in inputs {
        let meta =
            fs::symlink_metadata(raw).with_context(|| format!("stat input {}", raw.display()))?;
        let base_name = raw
            .file_name()
            .map(PathBuf::from)
            .with_context(|| format!("input {} has no file name", raw.display()))?;
        if meta.is_file() {
            items.push(PackItem {
                disk_path: raw.clone(),
                rel_path: base_name,
                size_bytes: meta.len(),
                is_dir: false,
            });
        } else if meta.is_dir() {
            if seen_dirs.insert(base_name.clone()) {
                items.push(PackItem {
                    disk_path: raw.clone(),
                    rel_path: base_name.clone(),
                    size_bytes: 0,
                    is_dir: true,
                });
            }
            walk_dir(raw, &base_name, &mut items, &mut seen_dirs)?;
        } else {
            bail!("unsupported special file/symlink input {}", raw.display());
        }
    }
    Ok(items)
}

fn walk_dir(
    disk_dir: &Path,
    archive_prefix: &Path,
    out: &mut Vec<PackItem>,
    seen_dirs: &mut HashSet<PathBuf>,
) -> Result<()> {
    let mut entries: Vec<_> = fs::read_dir(disk_dir)
        .with_context(|| format!("read directory {}", disk_dir.display()))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("iterate directory entries")?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let meta =
            fs::symlink_metadata(&path).with_context(|| format!("stat {}", path.display()))?;
        let rel = archive_prefix.join(entry.file_name());
        if meta.is_file() {
            out.push(PackItem {
                disk_path: path,
                rel_path: rel,
                size_bytes: meta.len(),
                is_dir: false,
            });
        } else if meta.is_dir() {
            if seen_dirs.insert(rel.clone()) {
                out.push(PackItem {
                    disk_path: path.clone(),
                    rel_path: rel.clone(),
                    size_bytes: 0,
                    is_dir: true,
                });
            }
            walk_dir(&path, &rel, out, seen_dirs)?;
        }
        // Intentionally skip symlinks/FIFOs/sockets for safe portable archives.
    }
    Ok(())
}

/// Derive a default non-overwriting archive path from input paths and chosen format.
pub fn default_pack_output_path(inputs: &[PathBuf], format: ArchiveFormat) -> PathBuf {
    let ext = format.extension();
    if inputs.len() == 1 {
        let first = &inputs[0];
        let stem = first
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("archive");
        let parent = first
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        parent.join(format!("{stem}.{ext}"))
    } else {
        PathBuf::from(format!("archive.{ext}"))
    }
}

/// Derive a default extraction folder next to the archive (stripping `.zip`, `.tar.gz`, `.tgz`).
pub fn default_extract_dest(archive: &Path) -> PathBuf {
    let name = archive
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("extracted");
    let stem = name
        .strip_suffix(".tar.gz")
        .or_else(|| name.strip_suffix(".TAR.GZ"))
        .or_else(|| name.strip_suffix(".tgz"))
        .or_else(|| name.strip_suffix(".TGZ"))
        .or_else(|| name.strip_suffix(".zip"))
        .or_else(|| name.strip_suffix(".ZIP"))
        .unwrap_or(name);
    let parent = archive
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    parent.join(stem)
}

/// Pack files and/or directories into a `.zip` or `.tar.gz` archive atomically.
pub fn pack_archive<F>(
    inputs: &[PathBuf],
    output_path: &Path,
    format: ArchiveFormat,
    level: u32,
    overwrite: bool,
    cancel: &CancelToken,
    mut on_progress: F,
) -> Result<PackOutcome>
where
    F: FnMut(ArchiveProgress),
{
    if level > 9 {
        bail!("compression level must be 0..=9 (got {level})");
    }
    if let Ok(meta) = fs::symlink_metadata(output_path) {
        if meta.file_type().is_symlink() {
            bail!(
                "refusing to write archive through symlink {}",
                output_path.display()
            );
        }
        if !overwrite {
            bail!(
                "output archive {} already exists (pass --overwrite to replace it)",
                output_path.display()
            );
        }
    }

    let items = collect_pack_items(inputs)?;
    let total_entries = items.len();
    let files_packed = items.iter().filter(|i| !i.is_dir).count();
    let total_bytes: u64 = items.iter().map(|i| i.size_bytes).sum();

    let staging = StagingOutput::new(output_path)?;
    let file = staging.create_file()?;

    let mut bytes_done = 0_u64;
    match format {
        ArchiveFormat::Zip => {
            let mut writer = ZipWriter::new(BufWriter::new(file));
            let opts = if level == 0 {
                SimpleFileOptions::default().compression_method(CompressionMethod::Stored)
            } else {
                SimpleFileOptions::default()
                    .compression_method(CompressionMethod::Deflated)
                    .compression_level(Some(i64::from(level)))
            };

            let mut buf = vec![0_u8; 64 * 1024];
            for (idx, item) in items.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    bail!("operation cancelled");
                }
                let rel_str = item.rel_path.to_string_lossy().replace('\\', "/");
                if item.is_dir {
                    writer
                        .add_directory(&rel_str, opts)
                        .with_context(|| format!("add zip dir {rel_str}"))?;
                } else {
                    writer
                        .start_file(&rel_str, opts)
                        .with_context(|| format!("start zip entry {rel_str}"))?;
                    let mut src = File::open(&item.disk_path)
                        .with_context(|| format!("open {}", item.disk_path.display()))?;
                    loop {
                        if cancel.load(Ordering::Relaxed) {
                            bail!("operation cancelled");
                        }
                        let n = src.read(&mut buf)?;
                        if n == 0 {
                            break;
                        }
                        writer.write_all(&buf[..n])?;
                        bytes_done += n as u64;
                    }
                }
                on_progress(ArchiveProgress {
                    current_entry: rel_str,
                    entries_done: idx + 1,
                    entries_total: Some(total_entries),
                    bytes_done,
                    bytes_total: Some(total_bytes),
                });
            }
            let inner = writer.finish().context("finalize zip archive")?;
            inner
                .into_inner()
                .map_err(|e| anyhow::anyhow!("flush zip writer: {e}"))?
                .sync_all()
                .context("sync temp zip")?;
        }
        ArchiveFormat::TarGz => {
            let gz = GzEncoder::new(BufWriter::new(file), Compression::new(level));
            let mut builder = tar::Builder::new(gz);
            builder.follow_symlinks(false);

            for (idx, item) in items.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    bail!("operation cancelled");
                }
                let rel_str = item.rel_path.to_string_lossy().replace('\\', "/");
                if item.is_dir {
                    builder
                        .append_dir(&item.rel_path, &item.disk_path)
                        .with_context(|| format!("append dir {rel_str} to tar"))?;
                } else {
                    builder
                        .append_path_with_name(&item.disk_path, &item.rel_path)
                        .with_context(|| format!("append {rel_str} to tar"))?;
                    bytes_done += item.size_bytes;
                }
                on_progress(ArchiveProgress {
                    current_entry: rel_str,
                    entries_done: idx + 1,
                    entries_total: Some(total_entries),
                    bytes_done,
                    bytes_total: Some(total_bytes),
                });
            }
            let gz = builder.into_inner().context("finalize tar stream")?;
            let bw = gz.finish().context("finalize gzip stream")?;
            bw.into_inner()
                .map_err(|e| anyhow::anyhow!("flush tar.gz writer: {e}"))?
                .sync_all()
                .context("sync temp tar.gz")?;
        }
    }

    let out_bytes = staging.staged_len()?;
    staging.publish(overwrite, Some(cancel))?;

    Ok(PackOutcome {
        output_path: output_path.to_path_buf(),
        files_packed,
        input_bytes: Bytes(total_bytes),
        output_bytes: Bytes(out_bytes),
    })
}

/// Inspect all entries of a `.zip` or `.tar.gz`/`.tgz` archive without writing to disk.
pub fn list_archive(archive_path: &Path) -> Result<ArchiveListing> {
    let format = ArchiveFormat::from_path(archive_path).with_context(|| {
        format!(
            "unsupported archive extension for {} (expected .zip, .tar.gz, or .tgz)",
            archive_path.display()
        )
    })?;
    let archive_bytes = fs::metadata(archive_path)
        .with_context(|| format!("stat archive {}", archive_path.display()))?
        .len();

    let mut entries = Vec::new();
    let mut total_uncompressed = 0_u64;
    let mut skipped_unsafe = 0_usize;

    match format {
        ArchiveFormat::Zip => {
            let file = File::open(archive_path)
                .with_context(|| format!("open zip {}", archive_path.display()))?;
            let mut zip = ZipArchive::new(BufReader::new(file)).context("read zip directory")?;
            for i in 0..zip.len() {
                let entry = zip.by_index(i).context("read zip entry")?;
                let is_symlink = entry.is_symlink();
                let safe_path = entry.enclosed_name();
                if is_symlink || safe_path.is_none() {
                    skipped_unsafe += 1;
                }
                let size = entry.size();
                if !entry.is_dir() {
                    total_uncompressed = total_uncompressed.saturating_add(size);
                }
                let entry_name = entry.name().context("decode zip entry name")?.into_owned();
                entries.push(ArchiveEntryInfo {
                    path: entry_name,
                    uncompressed_bytes: size,
                    compressed_bytes: Some(entry.compressed_size()),
                    is_dir: entry.is_dir(),
                    is_symlink,
                });
            }
        }
        ArchiveFormat::TarGz => {
            let file = File::open(archive_path)
                .with_context(|| format!("open tar.gz {}", archive_path.display()))?;
            let dec = GzDecoder::new(BufReader::new(file));
            let mut tar = tar::Archive::new(dec);
            for entry_res in tar.entries().context("iterate tar entries")? {
                let entry = entry_res.context("read tar entry")?;
                let path = entry.path().context("decode tar entry path")?.into_owned();
                let kind = entry.header().entry_type();
                let is_dir = kind.is_dir();
                let is_symlink = kind.is_symlink() || kind.is_hard_link();
                let is_root_curdir = is_dir && is_curdir_only(&path);
                let safe =
                    (is_root_curdir || sanitize_relative_path(&path).is_some()) && !is_symlink;
                if !safe {
                    skipped_unsafe += 1;
                }
                let size = entry.header().size().unwrap_or(0);
                if !is_dir {
                    total_uncompressed = total_uncompressed.saturating_add(size);
                }
                entries.push(ArchiveEntryInfo {
                    path: path.to_string_lossy().into_owned(),
                    uncompressed_bytes: size,
                    compressed_bytes: None,
                    is_dir,
                    is_symlink,
                });
            }
        }
    }

    Ok(ArchiveListing {
        format,
        archive_bytes: Bytes(archive_bytes),
        total_uncompressed_bytes: Bytes(total_uncompressed),
        entries,
        skipped_unsafe_entries: skipped_unsafe,
    })
}

/// True if a path consists solely of `.` (`Component::CurDir`) components (e.g. `.` or `./`).
fn is_curdir_only(path: &Path) -> bool {
    let mut saw_curdir = false;
    for comp in path.components() {
        match comp {
            Component::CurDir => saw_curdir = true,
            _ => return false,
        }
    }
    saw_curdir
}

/// Safely validate a relative archive entry path (rejecting absolute paths, root prefixes, and `..`).
fn sanitize_relative_path(path: &Path) -> Option<PathBuf> {
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(c) => clean.push(c),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if clean.as_os_str().is_empty() {
        None
    } else {
        Some(clean)
    }
}

/// Extract a `.zip` or `.tar.gz`/`.tgz` archive safely with zip-slip, symlink, zip-bomb, and no-overwrite guards.
pub fn extract_archive<F>(
    archive_path: &Path,
    dest_dir: &Path,
    max_unpacked_bytes: Bytes,
    overwrite: bool,
    cancel: &CancelToken,
    mut on_progress: F,
) -> Result<ExtractOutcome>
where
    F: FnMut(ArchiveProgress),
{
    let format = ArchiveFormat::from_path(archive_path).with_context(|| {
        format!(
            "unsupported archive extension for {} (expected .zip, .tar.gz, or .tgz)",
            archive_path.display()
        )
    })?;

    fs::create_dir_all(dest_dir)
        .with_context(|| format!("create destination directory {}", dest_dir.display()))?;
    let canon_dest = fs::canonicalize(dest_dir)
        .with_context(|| format!("canonicalize destination {}", dest_dir.display()))?;

    let mut files_extracted = 0_usize;
    let mut bytes_written = 0_u64;
    let limit = max_unpacked_bytes.as_u64();

    match format {
        ArchiveFormat::Zip => {
            let file = File::open(archive_path)
                .with_context(|| format!("open zip {}", archive_path.display()))?;
            let mut zip = ZipArchive::new(BufReader::new(file)).context("open zip archive")?;
            let total_entries = zip.len();

            for i in 0..total_entries {
                if cancel.load(Ordering::Relaxed) {
                    bail!("operation cancelled");
                }
                let mut entry = zip.by_index(i).context("read zip entry")?;
                let raw_name = entry.name().context("decode zip entry name")?.into_owned();
                if entry.is_symlink() {
                    bail!("refusing to extract symlink entry {raw_name:?} from archive");
                }
                let rel = entry.enclosed_name().with_context(|| {
                    format!("unsafe path traversal entry {raw_name:?} blocked (zip-slip)")
                })?;

                if entry.is_dir() {
                    create_dir_within_dest(&canon_dest, &rel)?;
                    continue;
                }
                let written = extract_file_bounded(
                    &canon_dest,
                    &rel,
                    &mut entry,
                    limit.saturating_sub(bytes_written),
                    overwrite,
                    cancel,
                )?;
                bytes_written = bytes_written.saturating_add(written);
                files_extracted += 1;
                on_progress(ArchiveProgress {
                    current_entry: raw_name,
                    entries_done: i + 1,
                    entries_total: Some(total_entries),
                    bytes_done: bytes_written,
                    bytes_total: None,
                });
            }
        }
        ArchiveFormat::TarGz => {
            let file = File::open(archive_path)
                .with_context(|| format!("open tar.gz {}", archive_path.display()))?;
            let dec = GzDecoder::new(BufReader::new(file));
            let mut tar = tar::Archive::new(dec);
            for (idx, entry_res) in tar.entries().context("read tar entries")?.enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    bail!("operation cancelled");
                }
                let mut entry = entry_res.context("read tar entry")?;
                let raw_path = entry.path().context("read tar path")?.into_owned();
                let raw_name = raw_path.to_string_lossy().into_owned();
                let kind = entry.header().entry_type();

                if kind.is_symlink() || kind.is_hard_link() {
                    bail!("refusing to extract link entry {raw_name:?} from archive");
                }
                if !kind.is_file() && !kind.is_dir() {
                    continue;
                }
                // Accept `./` root directory entry commonly produced by `tar -czf out.tar.gz .`.
                if kind.is_dir() && is_curdir_only(&raw_path) {
                    continue;
                }
                let rel = sanitize_relative_path(&raw_path)
                    .with_context(|| format!("unsafe path traversal entry {raw_name:?} blocked"))?;

                if kind.is_dir() {
                    create_dir_within_dest(&canon_dest, &rel)?;
                    continue;
                }
                let written = extract_file_bounded(
                    &canon_dest,
                    &rel,
                    &mut entry,
                    limit.saturating_sub(bytes_written),
                    overwrite,
                    cancel,
                )?;
                bytes_written = bytes_written.saturating_add(written);
                files_extracted += 1;
                on_progress(ArchiveProgress {
                    current_entry: raw_name,
                    entries_done: idx + 1,
                    entries_total: None,
                    bytes_done: bytes_written,
                    bytes_total: None,
                });
            }
        }
    }

    Ok(ExtractOutcome {
        dest_dir: canon_dest,
        files_extracted,
        bytes_written: Bytes(bytes_written),
    })
}

/// Walk `rel` component-by-component starting from `canon_dest`, rejecting any symlink or
/// non-directory ancestor at any depth and creating missing subdirectories.
fn create_dir_within_dest(canon_dest: &Path, rel: &Path) -> Result<()> {
    let mut cur = canon_dest.to_path_buf();
    for comp in rel.components() {
        let Component::Normal(seg) = comp else {
            bail!("unsafe path component in archive entry {}", rel.display());
        };
        cur.push(seg);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    bail!(
                        "refusing to extract through symlink or non-directory {}",
                        cur.display()
                    );
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&cur)
                    .with_context(|| format!("create directory {}", cur.display()))?;
            }
            Err(e) => {
                return Err(e).with_context(|| format!("stat {}", cur.display()));
            }
        }
    }
    Ok(())
}

fn extract_file_bounded<R: Read>(
    canon_dest: &Path,
    rel: &Path,
    reader: &mut R,
    remaining_limit: u64,
    overwrite: bool,
    cancel: &CancelToken,
) -> Result<u64> {
    if let Some(parent_rel) = rel.parent()
        && !parent_rel.as_os_str().is_empty()
    {
        create_dir_within_dest(canon_dest, parent_rel)?;
    }
    let dest_path = canon_dest.join(rel);
    if let Ok(meta) = fs::symlink_metadata(&dest_path) {
        if meta.file_type().is_symlink() {
            bail!(
                "refusing to write through existing symlink {}",
                dest_path.display()
            );
        }
        if meta.file_type().is_dir() {
            bail!(
                "destination {} is an existing directory",
                dest_path.display()
            );
        }
        if !overwrite {
            bail!(
                "destination file {} already exists (pass --overwrite to replace)",
                dest_path.display()
            );
        }
    }

    let staging = StagingOutput::new(&dest_path)?;
    let mut total = 0_u64;
    {
        let mut tmp_file = staging.create_file()?;
        let mut out = BufWriter::new(&mut tmp_file);
        let mut buf = [0_u8; 64 * 1024];
        loop {
            if cancel.load(Ordering::Relaxed) {
                bail!("operation cancelled");
            }
            let n = reader.read(&mut buf).context("read archive entry stream")?;
            if n == 0 {
                break;
            }
            total = total.saturating_add(n as u64);
            if total > remaining_limit {
                bail!(
                    "archive extraction exceeded maximum unpacked size limit (possible zip bomb)"
                );
            }
            out.write_all(&buf[..n])
                .with_context(|| format!("write temp for {}", dest_path.display()))?;
        }
        out.flush()
            .with_context(|| format!("flush {}", dest_path.display()))?;
    }
    staging.publish(overwrite, Some(cancel))?;
    Ok(total)
}
