//! Safe `ffmpeg` subprocess execution, progress parsing, cancellation, and atomic output helpers.

#[cfg(unix)]
use std::collections::hash_map::RandomState;
#[cfg(unix)]
use std::ffi::OsString;
#[cfg(not(unix))]
use std::fs::OpenOptions;
use std::fs::{self, File};
#[cfg(unix)]
use std::hash::BuildHasher;
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(unix)]
use std::path::Component;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
#[cfg(unix)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
#[cfg(unix)]
use rustix::fs::{
    AtFlags, CWD, FileType, Mode, OFlags, Stat, fchmod, fstat, linkat, mkdirat, openat, renameat,
    statat, unlinkat,
};
#[cfg(target_os = "linux")]
use rustix::fs::{RenameFlags, renameat_with};
#[cfg(unix)]
use rustix::process::geteuid;
#[cfg(not(unix))]
use tempfile::TempDir;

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

/// Flags for no-follow directory traversal (`O_PATH` on Linux so searchable-only `0711` ancestors work).
#[cfg(target_os = "linux")]
pub(crate) const fn dir_traverse_oflags() -> OFlags {
    OFlags::PATH
        .union(OFlags::DIRECTORY)
        .union(OFlags::NOFOLLOW)
        .union(OFlags::CLOEXEC)
}

/// Flags for no-follow directory traversal on non-Linux Unix systems.
#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) const fn dir_traverse_oflags() -> OFlags {
    OFlags::DIRECTORY
        .union(OFlags::NOFOLLOW)
        .union(OFlags::CLOEXEC)
}

/// Walk an already-canonicalized absolute directory path component-by-component starting from `/`
/// using `O_DIRECTORY | O_NOFOLLOW` (plus `O_PATH` on Linux) so substituted symlinks cannot
/// redirect the directory fd and searchable-only (`0711`) ancestors remain traversable.
#[cfg(unix)]
pub(crate) fn open_dir_nofollow_from_root(canon_dir: &Path) -> Result<OwnedFd> {
    let flags = dir_traverse_oflags();
    let mut current = openat(CWD, "/", flags, Mode::empty())
        .map_err(std::io::Error::from)
        .context("open filesystem root directory")?;

    for comp in canon_dir.components() {
        match comp {
            Component::RootDir => {}
            Component::Normal(seg) => {
                current =
                    openat(current.as_fd(), seg, flags, Mode::empty()).map_err(|e| match e {
                        rustix::io::Errno::LOOP | rustix::io::Errno::NOTDIR => anyhow::anyhow!(
                            "refusing to traverse symlink or non-directory component {:?} in {}",
                            seg.to_string_lossy(),
                            canon_dir.display()
                        ),
                        other => anyhow::Error::new(std::io::Error::from(other)).context(format!(
                            "open directory component {:?} in {}",
                            seg.to_string_lossy(),
                            canon_dir.display()
                        )),
                    })?;
            }
            _ => {
                bail!("non-canonical path component in {}", canon_dir.display());
            }
        }
    }
    Ok(current)
}

#[cfg(unix)]
static STAGE_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
struct StageDirCleanup<'a> {
    parent_fd: BorrowedFd<'a>,
    name: Option<String>,
}

#[cfg(unix)]
impl Drop for StageDirCleanup<'_> {
    fn drop(&mut self) {
        if let Some(name) = &self.name {
            let _ = unlinkat(self.parent_fd, name, AtFlags::REMOVEDIR);
        }
    }
}

/// Create a private `0700` staging directory under `parent_fd`, reopen it with `O_NOFOLLOW`, and
/// verify via `fstat` that it is a real directory owned by the current effective UID with ordinary
/// permissions `0700` (allowing an inherited setgid `02000` bit from setgid parent directories).
#[cfg(unix)]
pub(crate) fn create_verified_stage_dir(
    parent_fd: BorrowedFd<'_>,
    parent_label: &Path,
) -> Result<(String, OwnedFd, Stat)> {
    let pid = std::process::id();
    let mut created_name: Option<String> = None;
    for _ in 0..64 {
        let seq = STAGE_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let rand = RandomState::new().hash_one((pid, seq, Instant::now()));
        let candidate = format!(".clamp-stage-{pid}-{seq}-{rand:016x}");
        match mkdirat(parent_fd, &candidate, Mode::from_raw_mode(0o700)) {
            Ok(()) => {
                created_name = Some(candidate);
                break;
            }
            Err(rustix::io::Errno::EXIST) => continue,
            Err(e) => {
                return Err(std::io::Error::from(e)).with_context(|| {
                    format!("create staging directory in {}", parent_label.display())
                });
            }
        }
    }
    let stage_dir_name = created_name.context("failed to allocate staging directory")?;
    let mut cleanup = StageDirCleanup {
        parent_fd,
        name: Some(stage_dir_name.clone()),
    };
    let stage_fd = openat(
        parent_fd,
        &stage_dir_name,
        OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(std::io::Error::from)
    .context("open staging directory fd")?;
    let st = fstat(stage_fd.as_fd())
        .map_err(std::io::Error::from)
        .context("fstat staging directory fd")?;
    let euid = geteuid().as_raw();
    if st.st_uid != euid {
        // Do not attempt to remove a directory owned by someone else.
        cleanup.name = None;
        bail!(
            "staging directory verification failed (unexpected owner for {:?})",
            stage_dir_name
        );
    }
    // Allow inherited SGID (0o2000) under setgid parent dirs, while requiring exact 0700 ordinary
    // bits and forbidding SUID (0o4000) and sticky (0o1000).
    if FileType::from_raw_mode(st.st_mode) != FileType::Directory || (st.st_mode & 0o5777) != 0o700
    {
        bail!(
            "staging directory verification failed (unexpected mode {:04o} for {:?})",
            st.st_mode & 0o7777,
            stage_dir_name
        );
    }
    cleanup.name = None;
    Ok((stage_dir_name, stage_fd, st))
}

/// Protected same-filesystem staging directory (`0700` on Unix) holding one staged output file.
///
/// In-process writers operate strictly through directory descriptors (`stage_fd` and `parent_fd`)
/// without requiring procfs. External `ffmpeg` callers resolve [`Self::ffmpeg_staged_path`], which
/// on Linux binds directly to `/proc/<pid>/fd/<stage_fd>/<name>` after verifying device/inode match
/// and on non-Linux Unix verifies the parent directory is private or sticky before returning a path.
pub struct StagingOutput {
    #[cfg(not(unix))]
    _stage_dir: TempDir,
    #[cfg(not(unix))]
    staged_path: PathBuf,
    #[cfg(unix)]
    stage_dir_name: String,
    #[cfg(unix)]
    stage_fd: OwnedFd,
    #[cfg(target_os = "linux")]
    stage_dev: u64,
    #[cfg(target_os = "linux")]
    stage_ino: u64,
    #[cfg(all(unix, not(target_os = "linux")))]
    canon_parent: PathBuf,
    stage_name: String,
    #[cfg(unix)]
    parent_fd: OwnedFd,
    #[cfg(unix)]
    dest_name: OsString,
    dest_path: PathBuf,
}

#[cfg(unix)]
impl Drop for StagingOutput {
    fn drop(&mut self) {
        let _ = unlinkat(self.stage_fd.as_fd(), &self.stage_name, AtFlags::empty());
        let _ = unlinkat(
            self.parent_fd.as_fd(),
            &self.stage_dir_name,
            AtFlags::REMOVEDIR,
        );
    }
}

impl StagingOutput {
    /// Allocate a verified private (`0700` on Unix) same-filesystem staging directory next to
    /// `output`, preserving `output`'s extension on the staged filename so `ffmpeg` infers the muxer.
    pub fn new(output: &Path) -> Result<Self> {
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let dest_file_name = output
            .file_name()
            .with_context(|| format!("output path {} has no file name", output.display()))?;
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .unwrap_or("tmp");
        let stage_name = format!("out.{ext}");

        #[cfg(unix)]
        {
            let canon_parent = fs::canonicalize(parent)
                .with_context(|| format!("canonicalize output directory {}", parent.display()))?;
            let parent_fd = open_dir_nofollow_from_root(&canon_parent)?;
            let (stage_dir_name, stage_fd, stage_st) =
                create_verified_stage_dir(parent_fd.as_fd(), &canon_parent)?;
            #[cfg(not(target_os = "linux"))]
            let _ = stage_st;

            Ok(Self {
                stage_dir_name,
                stage_fd,
                #[cfg(target_os = "linux")]
                stage_dev: stage_st.st_dev,
                #[cfg(target_os = "linux")]
                stage_ino: stage_st.st_ino,
                #[cfg(all(unix, not(target_os = "linux")))]
                canon_parent,
                stage_name,
                parent_fd,
                dest_name: dest_file_name.to_os_string(),
                dest_path: output.to_path_buf(),
            })
        }
        #[cfg(not(unix))]
        {
            let stage_dir = tempfile::Builder::new()
                .prefix(".clamp-stage-")
                .tempdir_in(parent)
                .with_context(|| format!("create staging directory in {}", parent.display()))?;
            let staged_path = stage_dir.path().join(&stage_name);
            Ok(Self {
                _stage_dir: stage_dir,
                staged_path,
                stage_name,
                dest_path: output.to_path_buf(),
            })
        }
    }

    /// Resolve a safe path for external `ffmpeg -y` output bound to the verified staging directory.
    ///
    /// In-process writers should use [`Self::create_file`] instead so they never depend on procfs.
    pub fn ffmpeg_staged_path(&self) -> Result<PathBuf> {
        #[cfg(target_os = "linux")]
        {
            let proc_dir = PathBuf::from(format!(
                "/proc/{}/fd/{}",
                std::process::id(),
                self.stage_fd.as_raw_fd()
            ));
            let proc_st = rustix::fs::stat(&proc_dir)
                .map_err(std::io::Error::from)
                .with_context(|| {
                    format!("verify procfs descriptor binding {}", proc_dir.display())
                })?;
            if proc_st.st_dev != self.stage_dev || proc_st.st_ino != self.stage_ino {
                bail!("procfs descriptor path does not match verified staging directory");
            }
            Ok(proc_dir.join(&self.stage_name))
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            // On non-Linux Unix, verify the parent directory cannot have our staging directory
            // replaced by another non-root user (either owner-private or sticky like /tmp).
            let parent_st = fstat(self.parent_fd.as_fd())
                .map_err(std::io::Error::from)
                .with_context(|| {
                    format!(
                        "fstat destination parent directory {}",
                        self.canon_parent.display()
                    )
                })?;
            let euid = geteuid().as_raw();
            let owner_private = parent_st.st_uid == euid && (parent_st.st_mode & 0o022) == 0;
            let sticky_dir = (parent_st.st_mode & 0o1000) != 0;
            if !owner_private && !sticky_dir {
                bail!(
                    "refusing to run ffmpeg in shared non-sticky directory {} where staging could be replaced",
                    self.canon_parent.display()
                );
            }
            Ok(self
                .canon_parent
                .join(&self.stage_dir_name)
                .join(&self.stage_name))
        }
        #[cfg(not(unix))]
        {
            Ok(self.staged_path.clone())
        }
    }

    /// Exclusively create and return an owned write handle for the staged file.
    ///
    /// When `private` is true, creates the file with mode `0600` on Unix; otherwise uses `0666`
    /// (umask-derived permissions while still shielded inside the `0700` staging directory).
    pub fn create_file(&self, private: bool) -> Result<File> {
        #[cfg(unix)]
        {
            let mode = if private {
                Mode::from_raw_mode(0o600)
            } else {
                Mode::from_raw_mode(0o666)
            };
            let fd = openat(
                self.stage_fd.as_fd(),
                &self.stage_name,
                OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                mode,
            )
            .map_err(std::io::Error::from)
            .with_context(|| format!("create staged file for {}", self.dest_path.display()))?;
            Ok(File::from(fd))
        }
        #[cfg(not(unix))]
        {
            let _ = private;
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&self.staged_path)
                .with_context(|| format!("create staged file {}", self.staged_path.display()))
        }
    }

    /// Return the current byte length of the staged file without following symlinks.
    pub fn staged_len(&self) -> Result<u64> {
        #[cfg(unix)]
        {
            let st = statat(
                self.stage_fd.as_fd(),
                &self.stage_name,
                AtFlags::SYMLINK_NOFOLLOW,
            )
            .map_err(std::io::Error::from)
            .with_context(|| format!("stat staged output for {}", self.dest_path.display()))?;
            if FileType::from_raw_mode(st.st_mode) != FileType::RegularFile {
                bail!(
                    "staged output for {} is not a regular file",
                    self.dest_path.display()
                );
            }
            Ok(st.st_size.max(0) as u64)
        }
        #[cfg(not(unix))]
        {
            Ok(fs::symlink_metadata(&self.staged_path)
                .with_context(|| format!("stat staged file {}", self.staged_path.display()))?
                .len())
        }
    }

    /// Atomically publish the staged file to the destination path.
    ///
    /// - Rejects symlink or directory destinations.
    /// - When `overwrite` is true and an existing regular file is being replaced, preserves only its
    ///   ordinary permission bits (`& 0o777`) through the owned staged file descriptor.
    /// - When creating a new destination and `new_file_mode` is `Some(bits)`, applies `bits & 0o777`
    ///   through the owned staged file descriptor (e.g. preserving source permissions on copy).
    /// - Checks `cancel` after all preflight/permission operations, immediately before rename/link.
    /// - When `overwrite` is false, uses atomic `RENAME_NOREPLACE` or `linkat` + `unlinkat` and
    ///   never falls back to a racy check-then-rename.
    pub fn publish(
        &self,
        overwrite: bool,
        new_file_mode: Option<u32>,
        cancel: Option<&CancelToken>,
    ) -> Result<()> {
        #[cfg(unix)]
        {
            let staged_fd = openat(
                self.stage_fd.as_fd(),
                &self.stage_name,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(std::io::Error::from)
            .with_context(|| format!("open staged output for {}", self.dest_path.display()))?;

            let existing_ordinary_mode = match statat(
                self.parent_fd.as_fd(),
                &self.dest_name,
                AtFlags::SYMLINK_NOFOLLOW,
            ) {
                Ok(st) => match FileType::from_raw_mode(st.st_mode) {
                    FileType::Symlink => {
                        bail!(
                            "refusing to overwrite symlink destination {}",
                            self.dest_path.display()
                        );
                    }
                    FileType::Directory => {
                        bail!(
                            "destination {} is an existing directory",
                            self.dest_path.display()
                        );
                    }
                    ft => {
                        if !overwrite {
                            bail!(
                                "output {} already exists (pass --overwrite to replace it)",
                                self.dest_path.display()
                            );
                        }
                        (ft == FileType::RegularFile).then_some(st.st_mode & 0o777)
                    }
                },
                Err(rustix::io::Errno::NOENT) => None,
                Err(e) => {
                    return Err(std::io::Error::from(e))
                        .with_context(|| format!("stat destination {}", self.dest_path.display()));
                }
            };

            let target_mode = if overwrite {
                existing_ordinary_mode.or_else(|| new_file_mode.map(|m| m & 0o777))
            } else {
                new_file_mode.map(|m| m & 0o777)
            };
            if let Some(bits) = target_mode {
                fchmod(staged_fd.as_fd(), Mode::from_raw_mode(bits))
                    .map_err(std::io::Error::from)
                    .with_context(|| {
                        format!(
                            "set permissions on staged output for {}",
                            self.dest_path.display()
                        )
                    })?;
            }
            drop(staged_fd);

            if let Some(token) = cancel
                && token.load(Ordering::Relaxed)
            {
                bail!("operation cancelled");
            }

            if overwrite {
                renameat(
                    self.stage_fd.as_fd(),
                    &self.stage_name,
                    self.parent_fd.as_fd(),
                    &self.dest_name,
                )
                .map_err(std::io::Error::from)
                .with_context(|| format!("publish output {}", self.dest_path.display()))?;
                return Ok(());
            }

            #[cfg(target_os = "linux")]
            match renameat_with(
                self.stage_fd.as_fd(),
                &self.stage_name,
                self.parent_fd.as_fd(),
                &self.dest_name,
                RenameFlags::NOREPLACE,
            ) {
                Ok(()) => return Ok(()),
                Err(rustix::io::Errno::EXIST) => {
                    bail!(
                        "output {} already exists (pass --overwrite to replace it)",
                        self.dest_path.display()
                    );
                }
                Err(
                    rustix::io::Errno::INVAL
                    | rustix::io::Errno::NOSYS
                    | rustix::io::Errno::OPNOTSUPP,
                ) => {
                    // Fall through to atomic linkat + unlinkat below.
                }
                Err(e) => {
                    return Err(std::io::Error::from(e))
                        .with_context(|| format!("publish output {}", self.dest_path.display()));
                }
            }

            // Recheck cancellation immediately before fallback linkat.
            if let Some(token) = cancel
                && token.load(Ordering::Relaxed)
            {
                bail!("operation cancelled");
            }

            match linkat(
                self.stage_fd.as_fd(),
                &self.stage_name,
                self.parent_fd.as_fd(),
                &self.dest_name,
                AtFlags::empty(),
            ) {
                Ok(()) => {
                    let _ = unlinkat(self.stage_fd.as_fd(), &self.stage_name, AtFlags::empty());
                    Ok(())
                }
                Err(rustix::io::Errno::EXIST) => {
                    bail!(
                        "output {} already exists (pass --overwrite to replace it)",
                        self.dest_path.display()
                    );
                }
                Err(e) => Err(std::io::Error::from(e)).with_context(|| {
                    format!(
                        "atomic no-clobber publish {} failed (filesystem may not support RENAME_NOREPLACE or hard links)",
                        self.dest_path.display()
                    )
                }),
            }
        }
        #[cfg(not(unix))]
        {
            let _ = new_file_mode;
            if let Ok(meta) = fs::symlink_metadata(&self.dest_path)
                && meta.file_type().is_symlink()
            {
                bail!(
                    "refusing to overwrite symlink destination {}",
                    self.dest_path.display()
                );
            }
            if let Some(token) = cancel
                && token.load(Ordering::Relaxed)
            {
                bail!("operation cancelled");
            }
            if overwrite {
                fs::rename(&self.staged_path, &self.dest_path)?;
                return Ok(());
            }
            match fs::hard_link(&self.staged_path, &self.dest_path) {
                Ok(()) => {
                    let _ = fs::remove_file(&self.staged_path);
                    Ok(())
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    bail!(
                        "output {} already exists (pass --overwrite to replace it)",
                        self.dest_path.display()
                    );
                }
                Err(e) => Err(e).with_context(|| {
                    format!(
                        "atomic no-clobber publish {} -> {} failed",
                        self.staged_path.display(),
                        self.dest_path.display()
                    )
                }),
            }
        }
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
    fn staging_output_preserves_extension_in_private_dir() {
        let dir = TempDir::new().unwrap();
        let dst = dir.path().join("video.mp4");
        let staging = StagingOutput::new(&dst).unwrap();
        let staged = staging.ffmpeg_staged_path().unwrap();
        assert_eq!(staged.extension().and_then(|e| e.to_str()), Some("mp4"));
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::PermissionsExt;
            let s = staged.to_string_lossy();
            assert!(
                s.starts_with(&format!("/proc/{}/fd/", std::process::id())),
                "Linux staging path must bind via procfs fd, got {s}"
            );
            let st = fstat(staging.stage_fd.as_fd()).unwrap();
            assert_eq!(st.st_mode & 0o5777, 0o700, "staging dir must be 0700");

            // Verify setgid parent directory (02755 -> child staging dir 02700) succeeds.
            let sgid_dir = dir.path().join("sgid_parent");
            fs::create_dir_all(&sgid_dir).unwrap();
            fs::set_permissions(&sgid_dir, fs::Permissions::from_mode(0o2755)).unwrap();
            let sgid_dst = sgid_dir.join("out.bin");
            let sgid_stage = StagingOutput::new(&sgid_dst).unwrap();
            {
                let mut f = sgid_stage.create_file(false).unwrap();
                f.write_all(b"in-setgid-dir").unwrap();
            }
            sgid_stage.publish(false, None, None).unwrap();
            assert_eq!(fs::read(&sgid_dst).unwrap(), b"in-setgid-dir");

            // Also verify searchable-only (0111) ancestor traversal works via O_PATH.
            let exec_only = dir.path().join("exec_only");
            let leaf = exec_only.join("sub");
            fs::create_dir_all(&leaf).unwrap();
            fs::set_permissions(&exec_only, fs::Permissions::from_mode(0o111)).unwrap();
            let leaf_dst = leaf.join("out.bin");
            let leaf_stage = StagingOutput::new(&leaf_dst);
            let publish_res = leaf_stage.and_then(|st_out| {
                {
                    let mut f = st_out.create_file(false)?;
                    f.write_all(b"through-0111")?;
                }
                st_out.publish(false, None, None)
            });
            fs::set_permissions(&exec_only, fs::Permissions::from_mode(0o755)).unwrap();
            publish_res.expect("O_PATH traversal should succeed through 0111 ancestor");
            assert_eq!(fs::read(&leaf_dst).unwrap(), b"through-0111");
        }
    }

    #[test]
    fn staging_publish_no_clobber_rejects_symlink_and_masks_special_bits() {
        let dir = TempDir::new().unwrap();
        let dst = dir.path().join("out.bin");
        fs::write(&dst, b"existing").unwrap();

        let staging = StagingOutput::new(&dst).unwrap();
        {
            let mut f = staging.create_file(false).unwrap();
            f.write_all(b"replacement").unwrap();
        }
        let err = staging.publish(false, None, None).unwrap_err();
        assert!(err.to_string().contains("already exists"));
        assert_eq!(fs::read(&dst).unwrap(), b"existing");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            // Special bits (e.g. sticky bit 0o1000) must not be copied onto replacement inode.
            fs::set_permissions(&dst, fs::Permissions::from_mode(0o1640)).unwrap();
            staging.publish(true, None, None).unwrap();
            let mode = fs::metadata(&dst).unwrap().permissions().mode() & 0o7777;
            assert_eq!(
                mode, 0o0640,
                "overwrite must preserve ordinary bits (0640) and drop special bits, got {mode:o}"
            );

            // Symlink destination must always be rejected.
            let target = dir.path().join("victim.bin");
            fs::write(&target, b"keep-me").unwrap();
            let link = dir.path().join("link.bin");
            std::os::unix::fs::symlink(&target, &link).unwrap();

            let staging2 = StagingOutput::new(&link).unwrap();
            {
                let mut f = staging2.create_file(false).unwrap();
                f.write_all(b"pwned").unwrap();
            }
            let err2 = staging2.publish(true, None, None).unwrap_err();
            assert!(err2.to_string().contains("symlink"));
            assert_eq!(fs::read(&target).unwrap(), b"keep-me");
        }
    }
}
