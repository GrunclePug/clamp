//! Safe `ffmpeg` subprocess execution, progress parsing, cancellation, and atomic output helpers.

use std::collections::hash_map::RandomState;
#[cfg(not(unix))]
use std::fs::OpenOptions;
use std::fs::{self, File};
use std::hash::BuildHasher;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
#[cfg(unix)]
use rustix::fs::{CWD, Mode, OFlags, openat};
#[cfg(target_os = "linux")]
use rustix::fs::{RenameFlags, renameat_with};

/// Shared cancellation flag checked by long-running ffmpeg or archive workers.
pub type CancelToken = Arc<AtomicBool>;

/// Progress update parsed from `ffmpeg -progress pipe:1`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProgressUpdate {
    /// Encoded media timestamp in seconds.
    pub out_time_secs: f64,
    /// Encoding speed multiplier (e.g. `2.4` for `2.4x`), if reported.
    pub speed: Option<f64>,
    /// Current encoded output size in bytes, if reported.
    pub total_size_bytes: Option<u64>,
    /// Current pass index (1-based).
    pub pass: u8,
    /// Total pass count (1 or 2).
    pub total_passes: u8,
    /// Normalized overall progress in `0.0..=1.0`.
    pub fraction: f32,
}

/// Guard ensuring a spawned child process is always killed and reaped on drop.
pub struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    /// Wrap a spawned [`Child`].
    pub const fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    /// Borrow the inner [`Child`] mutably.
    pub fn as_mut(&mut self) -> Option<&mut Child> {
        self.child.as_mut()
    }

    /// Take ownership of the child (caller assumes reaping responsibility).
    pub fn take(&mut self) -> Option<Child> {
        self.child.take()
    }

    /// Kill and wait for the child immediately.
    pub fn kill_and_wait(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

/// RAII guard removing a temporary sibling output file unless explicitly disarmed after rename.
pub struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    /// Guard `path` so it is deleted on early return or error.
    pub const fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// Borrow the guarded path.
    pub fn path(&self) -> &Path {
        self.path.as_deref().expect("TempFileGuard path present")
    }

    /// Disarm the guard (typically right after renaming the temp file into place).
    pub fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
    }
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Create an exclusively owned sibling temporary file with a random name (`O_CREAT | O_EXCL | O_NOFOLLOW`
/// and umask-derived `0o666` permissions on Unix), preserving `output`'s extension for `ffmpeg`.
pub fn create_sibling_temp(output: &Path) -> Result<(File, TempFileGuard)> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("create output directory {}", parent.display()))?;
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .unwrap_or("tmp");
    let pid = std::process::id();

    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let rand = RandomState::new().hash_one((pid, seq, Instant::now()));
        let candidate = parent.join(format!(".clamp-tmp-{pid}-{seq}-{rand:016x}.{ext}"));
        #[cfg(unix)]
        let open_res = openat(
            CWD,
            &candidate,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o666),
        )
        .map(File::from)
        .map_err(std::io::Error::from);
        #[cfg(not(unix))]
        let open_res = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate);

        match open_res {
            Ok(file) => return Ok((file, TempFileGuard::new(candidate))),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("create sibling temp {}", candidate.display()));
            }
        }
    }
    bail!(
        "failed to allocate unique temporary file in {}",
        parent.display()
    );
}

/// Reserve a unique sibling temp path preserving `output`'s file extension so `ffmpeg` infers the muxer.
pub fn sibling_temp_path(output: &Path) -> Result<PathBuf> {
    let (_file, mut guard) = create_sibling_temp(output)?;
    let path = guard.path().to_path_buf();
    guard.disarm();
    Ok(path)
}

/// Verify that `output` does not alias `input` (even via symlinks), is not a symlink itself,
/// and won't overwrite without `--overwrite`.
pub fn validate_output_safety(input: &Path, output: &Path, overwrite: bool) -> Result<()> {
    let canon_in = fs::canonicalize(input)
        .with_context(|| format!("resolve input path {}", input.display()))?;

    if let Ok(meta) = fs::symlink_metadata(output) {
        if meta.file_type().is_symlink() {
            bail!(
                "refusing to write through symlink output {}",
                output.display()
            );
        }
        let canon_out = fs::canonicalize(output)
            .with_context(|| format!("resolve output path {}", output.display()))?;
        if canon_in == canon_out {
            bail!(
                "refusing to overwrite source file {} (specify a different --output path)",
                input.display()
            );
        }
        if !overwrite {
            bail!(
                "output {} already exists (pass --overwrite to replace it)",
                output.display()
            );
        }
    } else if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty())
        && let Ok(canon_parent) = fs::canonicalize(parent)
        && let Some(file_name) = output.file_name()
        && canon_parent.join(file_name) == canon_in
    {
        bail!(
            "refusing to overwrite source file {} (specify a different --output path)",
            input.display()
        );
    }
    Ok(())
}

/// Atomically publish `temp_guard` to `final_path`, enforcing atomic no-clobber when `overwrite == false`.
pub fn publish_temp_file(
    temp_guard: &mut TempFileGuard,
    final_path: &Path,
    overwrite: bool,
) -> Result<()> {
    let existing_meta = fs::symlink_metadata(final_path).ok();
    if let Some(meta) = &existing_meta
        && meta.file_type().is_symlink()
    {
        bail!(
            "refusing to overwrite symlink destination {}",
            final_path.display()
        );
    }
    if overwrite {
        // Preserve ordinary file permissions when replacing an existing destination.
        if let Some(meta) = &existing_meta
            && meta.file_type().is_file()
        {
            let _ = fs::set_permissions(temp_guard.path(), meta.permissions());
        }
        fs::rename(temp_guard.path(), final_path).with_context(|| {
            format!(
                "rename {} -> {}",
                temp_guard.path().display(),
                final_path.display()
            )
        })?;
        temp_guard.disarm();
        return Ok(());
    }

    // On Linux, prefer atomic RENAME_NOREPLACE (works even without hard-link support).
    #[cfg(target_os = "linux")]
    match renameat_with(
        CWD,
        temp_guard.path(),
        CWD,
        final_path,
        RenameFlags::NOREPLACE,
    ) {
        Ok(()) => {
            temp_guard.disarm();
            return Ok(());
        }
        Err(rustix::io::Errno::EXIST) => {
            bail!(
                "output {} already exists (pass --overwrite to replace it)",
                final_path.display()
            );
        }
        Err(rustix::io::Errno::INVAL | rustix::io::Errno::NOSYS | rustix::io::Errno::OPNOTSUPP) => {
            // Fall through to atomic hard_link + unlink below.
        }
        Err(e) => {
            return Err(std::io::Error::from(e)).with_context(|| {
                format!(
                    "publish {} -> {}",
                    temp_guard.path().display(),
                    final_path.display()
                )
            });
        }
    }

    // Atomic no-clobber publish via hard_link + remove temp (never fall back to racy rename).
    match fs::hard_link(temp_guard.path(), final_path) {
        Ok(()) => {
            let _ = fs::remove_file(temp_guard.path());
            temp_guard.disarm();
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            bail!(
                "output {} already exists (pass --overwrite to replace it)",
                final_path.display()
            );
        }
        Err(e) => Err(e).with_context(|| {
            format!(
                "atomic no-clobber publish {} -> {} failed (filesystem may not support RENAME_NOREPLACE or hard links)",
                temp_guard.path().display(),
                final_path.display()
            )
        }),
    }
}

/// Run `ffmpeg` with `-progress pipe:1`, streaming progress callbacks and respecting `cancel`.
pub fn run_ffmpeg_with_progress<F>(
    args: &[String],
    duration_secs: f64,
    pass: u8,
    total_passes: u8,
    cancel: &CancelToken,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(ProgressUpdate),
{
    if cancel.load(Ordering::Relaxed) {
        bail!("operation cancelled");
    }

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-y", "-nostats", "-progress", "pipe:1"]);
    cmd.args(args);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut guard = ChildGuard::new(
        cmd.spawn()
            .context("spawn ffmpeg (is ffmpeg installed and on PATH?)")?,
    );

    let child = guard.as_mut().expect("child present");
    let mut stdin = child.stdin.take();
    let stdout = child.stdout.take().context("capture ffmpeg stdout")?;
    let stderr = child.stderr.take().context("capture ffmpeg stderr")?;

    // Drain stderr on a dedicated thread so a verbose encoder never deadlocks the pipe.
    let stderr_handle = thread::spawn(move || {
        let mut buf = String::new();
        let mut reader = BufReader::new(stderr);
        let _ = reader.read_to_string(&mut buf);
        buf
    });

    // Cancellation watcher sends 'q\n' to ffmpeg stdin so containers flush/close cleanly.
    let cancel_done = Arc::new(AtomicBool::new(false));
    let cancel_flag = Arc::clone(cancel);
    let done_flag = Arc::clone(&cancel_done);
    let cancel_thread = thread::spawn(move || {
        while !done_flag.load(Ordering::Relaxed) {
            if cancel_flag.load(Ordering::Relaxed) {
                if let Some(mut s) = stdin.take() {
                    let _ = s.write_all(b"q\n");
                    let _ = s.flush();
                }
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
    });

    let mut cur = ProgressUpdate {
        pass,
        total_passes,
        ..Default::default()
    };

    let reader = BufReader::new(stdout);
    let mut cancel_started: Option<Instant> = None;
    for line_res in reader.lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        if cancel.load(Ordering::Relaxed) {
            let started = *cancel_started.get_or_insert_with(Instant::now);
            if started.elapsed() >= Duration::from_secs(2) {
                guard.kill_and_wait();
                break;
            }
        }
        if let Some((key, val)) = line.split_once('=') {
            let v = val.trim();
            match key.trim() {
                "out_time_us" | "out_time_ms" => {
                    if let Ok(us) = v.parse::<i64>()
                        && us >= 0
                    {
                        // Note: ffmpeg writes microseconds for both `out_time_us` and `out_time_ms`.
                        cur.out_time_secs = us as f64 / 1_000_000.0;
                    }
                }
                "total_size" => {
                    if let Ok(sz) = v.parse::<u64>() {
                        cur.total_size_bytes = Some(sz);
                    }
                }
                "speed" => {
                    if let Some(num) = v.strip_suffix('x')
                        && let Ok(sp) = num.trim().parse::<f64>()
                        && sp.is_finite()
                        && sp > 0.0
                    {
                        cur.speed = Some(sp);
                    }
                }
                "progress" => {
                    let pass_frac = if v == "end" {
                        1.0
                    } else if duration_secs > 0.0 {
                        (cur.out_time_secs / duration_secs).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let base = f64::from(pass.saturating_sub(1));
                    let total = f64::from(total_passes.max(1));
                    cur.fraction = ((base + pass_frac) / total).clamp(0.0, 1.0) as f32;
                    on_progress(cur);
                    if v == "end" {
                        break;
                    }
                }
                _ => {}
            }
        }
    }

    cancel_done.store(true, Ordering::Relaxed);
    let _ = cancel_thread.join();

    let status = if let Some(mut c) = guard.take() {
        c.wait().context("wait for ffmpeg")?
    } else {
        let _ = stderr_handle.join();
        bail!("operation cancelled");
    };
    let stderr_text = stderr_handle.join().unwrap_or_default();

    if cancel.load(Ordering::Relaxed) {
        bail!("operation cancelled");
    }
    if !status.success() {
        let tail: Vec<&str> = stderr_text.lines().rev().take(12).collect();
        let summary = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
        bail!("ffmpeg exited with {status}:\n{summary}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn output_safety_rejects_same_file_and_existing_without_overwrite() {
        let dir = TempDir::new().unwrap();
        let src = dir.path().join("in.mp4");
        let dst = dir.path().join("out.mp4");
        fs::write(&src, b"abc").unwrap();

        assert!(validate_output_safety(&src, &src, true).is_err());
        assert!(validate_output_safety(&src, &dst, false).is_ok());

        fs::write(&dst, b"def").unwrap();
        assert!(validate_output_safety(&src, &dst, false).is_err());
        assert!(validate_output_safety(&src, &dst, true).is_ok());
    }

    #[test]
    fn sibling_temp_preserves_extension() {
        let dir = TempDir::new().unwrap();
        let dst = dir.path().join("video.mp4");
        let tmp = sibling_temp_path(&dst).unwrap();
        assert_eq!(tmp.parent(), Some(dir.path()));
        assert_eq!(tmp.extension().and_then(|e| e.to_str()), Some("mp4"));
    }

    #[test]
    fn publish_temp_file_no_clobber_and_rejects_symlink_destination() {
        let dir = TempDir::new().unwrap();
        let dst = dir.path().join("out.bin");
        fs::write(&dst, b"existing").unwrap();

        let tmp = sibling_temp_path(&dst).unwrap();
        fs::write(&tmp, b"replacement").unwrap();
        let mut guard = TempFileGuard::new(tmp);
        let err = publish_temp_file(&mut guard, &dst, false).unwrap_err();
        assert!(err.to_string().contains("already exists"));
        assert_eq!(fs::read(&dst).unwrap(), b"existing");
        drop(guard);

        #[cfg(unix)]
        {
            let target = dir.path().join("victim.bin");
            fs::write(&target, b"keep-me").unwrap();
            let link = dir.path().join("link.bin");
            std::os::unix::fs::symlink(&target, &link).unwrap();

            let tmp2 = sibling_temp_path(&link).unwrap();
            fs::write(&tmp2, b"pwned").unwrap();
            let mut guard2 = TempFileGuard::new(tmp2);
            let err2 = publish_temp_file(&mut guard2, &link, true).unwrap_err();
            assert!(err2.to_string().contains("symlink"));
            assert_eq!(fs::read(&target).unwrap(), b"keep-me");
        }
    }
}
