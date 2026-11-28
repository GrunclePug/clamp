//! Safe `ffmpeg` subprocess execution, progress parsing, cancellation, and atomic output helpers.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tempfile::TempPath;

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

/// Same-filesystem temporary output file staged next to the final destination and published
/// atomically (or removed automatically on drop if encoding fails or is cancelled).
pub struct StagingOutput {
    temp_path: TempPath,
    dest_path: PathBuf,
}

impl StagingOutput {
    /// Allocate a same-filesystem temporary file next to `output`, preserving `output`'s extension
    /// so `ffmpeg` infers the muxer and applying process umask permissions on Unix.
    pub fn new(output: &Path) -> Result<Self> {
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if output.file_name().is_none() {
            bail!("output path {} has no file name", output.display());
        }
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty() && e.len() <= 16)
            .unwrap_or("tmp");

        let suffix = format!(".{ext}");
        let mut builder = tempfile::Builder::new();
        builder.prefix(".clamp-tmp-").suffix(&suffix);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o666));
        }
        let temp = builder
            .tempfile_in(parent)
            .with_context(|| format!("create temporary file in {}", parent.display()))?;
        Ok(Self {
            temp_path: temp.into_temp_path(),
            dest_path: output.to_path_buf(),
        })
    }

    /// Path to the staged temporary file (safe to pass to `ffmpeg -y` or `fs::copy`).
    pub fn path(&self) -> &Path {
        self.temp_path.as_ref()
    }

    /// Open the staged file for writing (truncating any earlier attempt while preserving mode).
    pub fn create_file(&self) -> Result<File> {
        File::create(self.path())
            .with_context(|| format!("open staged file for {}", self.dest_path.display()))
    }

    /// Return the current byte length of the staged file.
    pub fn staged_len(&self) -> Result<u64> {
        Ok(fs::metadata(self.path())
            .with_context(|| format!("stat staged output for {}", self.dest_path.display()))?
            .len())
    }

    /// Atomically publish the staged file to the destination path.
    ///
    /// Rejects symlink or directory destinations, checks cancellation immediately before publish,
    /// preserves ordinary permissions when replacing an existing file, and uses atomic no-clobber
    /// (`RENAME_NOREPLACE` / hard-link fallback via `tempfile`) when `overwrite` is false.
    pub fn publish(self, overwrite: bool, cancel: Option<&CancelToken>) -> Result<()> {
        if let Ok(meta) = fs::symlink_metadata(&self.dest_path) {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to overwrite symlink destination {}",
                    self.dest_path.display()
                );
            }
            if meta.file_type().is_dir() {
                bail!(
                    "destination {} is an existing directory",
                    self.dest_path.display()
                );
            }
            #[cfg(unix)]
            if overwrite && meta.file_type().is_file() {
                use std::os::unix::fs::PermissionsExt;
                let mode = meta.permissions().mode() & 0o777;
                fs::set_permissions(self.path(), fs::Permissions::from_mode(mode)).with_context(
                    || {
                        format!(
                            "preserve permissions on staged output for {}",
                            self.dest_path.display()
                        )
                    },
                )?;
            }
        }

        if let Some(token) = cancel
            && token.load(Ordering::Relaxed)
        {
            bail!("operation cancelled");
        }

        if overwrite {
            self.temp_path
                .persist(&self.dest_path)
                .map_err(|e| e.error)
                .with_context(|| format!("publish output {}", self.dest_path.display()))?;
        } else {
            self.temp_path
                .persist_noclobber(&self.dest_path)
                .map_err(|e| {
                    if e.error.kind() == std::io::ErrorKind::AlreadyExists {
                        anyhow::anyhow!(
                            "output {} already exists (pass --overwrite to replace it)",
                            self.dest_path.display()
                        )
                    } else {
                        anyhow::Error::new(e.error)
                            .context(format!("publish output {}", self.dest_path.display()))
                    }
                })?;
        }
        Ok(())
    }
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
    fn staging_output_preserves_extension_and_handles_no_clobber_and_symlinks() {
        let dir = TempDir::new().unwrap();
        let dst = dir.path().join("video.mp4");
        let staging = StagingOutput::new(&dst).unwrap();
        assert_eq!(
            staging.path().extension().and_then(|e| e.to_str()),
            Some("mp4")
        );
        drop(staging);

        fs::write(&dst, b"existing").unwrap();
        let st1 = StagingOutput::new(&dst).unwrap();
        st1.create_file().unwrap().write_all(b"new").unwrap();
        let err = st1.publish(false, None).unwrap_err();
        assert!(err.to_string().contains("already exists"));
        assert_eq!(fs::read(&dst).unwrap(), b"existing");

        let st2 = StagingOutput::new(&dst).unwrap();
        st2.create_file().unwrap().write_all(b"replaced").unwrap();
        st2.publish(true, None).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), b"replaced");

        #[cfg(unix)]
        {
            let target = dir.path().join("victim.bin");
            fs::write(&target, b"keep-me").unwrap();
            let link = dir.path().join("link.bin");
            std::os::unix::fs::symlink(&target, &link).unwrap();

            let st3 = StagingOutput::new(&link).unwrap();
            st3.create_file().unwrap().write_all(b"pwned").unwrap();
            let err2 = st3.publish(true, None).unwrap_err();
            assert!(err2.to_string().contains("symlink"));
            assert_eq!(fs::read(&target).unwrap(), b"keep-me");
        }
    }
}
