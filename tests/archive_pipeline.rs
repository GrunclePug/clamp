//! End-to-end integration tests for pure-Rust zip and tar.gz archiving and extraction safety.

use std::fs::{self, File};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use flate2::Compression;
use flate2::write::GzEncoder;
use tempfile::TempDir;
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use clamp::archive::{extract_archive, list_archive, pack_archive};
use clamp::config::ArchiveFormat;
use clamp::units::Bytes;

#[test]
fn zip_and_targz_round_trip_nested_folders() {
    let dir = TempDir::new().unwrap();
    let src_root = dir.path().join("project");
    fs::create_dir_all(src_root.join("sub")).unwrap();
    fs::write(src_root.join("hello.txt"), b"hello world\n".repeat(200)).unwrap();
    fs::write(src_root.join("sub").join("data.bin"), vec![42_u8; 4096]).unwrap();

    let cancel = Arc::new(AtomicBool::new(false));

    for (fmt, name) in [
        (ArchiveFormat::Zip, "out.zip"),
        (ArchiveFormat::TarGz, "out.tar.gz"),
    ] {
        let archive = dir.path().join(name);
        let packed = pack_archive(
            std::slice::from_ref(&src_root),
            &archive,
            fmt,
            6,
            false,
            &cancel,
            |_| {},
        )
        .unwrap();
        assert_eq!(packed.files_packed, 2);
        assert!(packed.output_bytes.as_u64() < packed.input_bytes.as_u64());

        let listing = list_archive(&archive).unwrap();
        assert_eq!(listing.format, fmt);
        assert!(listing.entries.len() >= 2);
        assert_eq!(listing.skipped_unsafe_entries, 0);

        let dest = dir.path().join(format!("extracted_{}", fmt.extension()));
        let extracted = extract_archive(
            &archive,
            &dest,
            Bytes::parse("10MB").unwrap(),
            false,
            &cancel,
            |_| {},
        )
        .unwrap();
        assert_eq!(extracted.files_extracted, 2);
        assert_eq!(
            fs::read(dest.join("project/hello.txt")).unwrap(),
            b"hello world\n".repeat(200)
        );
        assert_eq!(
            fs::read(dest.join("project/sub/data.bin")).unwrap(),
            vec![42_u8; 4096]
        );

        // No-overwrite default must reject extracting again without --overwrite.
        let err = extract_archive(
            &archive,
            &dest,
            Bytes::parse("10MB").unwrap(),
            false,
            &cancel,
            |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("already exists"));
    }
}

#[test]
fn blocks_zip_slip_path_traversal() {
    let dir = TempDir::new().unwrap();
    let evil_zip = dir.path().join("evil.zip");
    {
        let mut zw = ZipWriter::new(File::create(&evil_zip).unwrap());
        zw.start_file("../escaped.txt", SimpleFileOptions::default())
            .unwrap();
        zw.write_all(b"pwned").unwrap();
        zw.finish().unwrap();
    }

    let dest = dir.path().join("safe_dest");
    let cancel = Arc::new(AtomicBool::new(false));
    let err = extract_archive(
        &evil_zip,
        &dest,
        Bytes::parse("10MB").unwrap(),
        false,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("zip-slip") || err.to_string().contains("unsafe"),
        "unexpected error: {err}"
    );
    assert!(!dir.path().join("escaped.txt").exists());
}

#[test]
fn blocks_tar_symlink_and_zip_bomb_limit() {
    let dir = TempDir::new().unwrap();
    let cancel = Arc::new(AtomicBool::new(false));

    // 1. Escaping symlink inside tar.gz
    let sym_tar = dir.path().join("sym.tar.gz");
    {
        let gz = GzEncoder::new(File::create(&sym_tar).unwrap(), Compression::fast());
        let mut b = tar::Builder::new(gz);
        let mut hdr = tar::Header::new_gnu();
        hdr.set_entry_type(tar::EntryType::Symlink);
        hdr.set_size(0);
        hdr.set_cksum();
        b.append_link(&mut hdr, "escape_link", "/etc/passwd")
            .unwrap();
        b.into_inner().unwrap().finish().unwrap();
    }
    let err = extract_archive(
        &sym_tar,
        &dir.path().join("sym_out"),
        Bytes::parse("10MB").unwrap(),
        false,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("link entry"),
        "unexpected error: {err}"
    );

    // 2. Zip-bomb size limit enforcement
    let bomb_zip = dir.path().join("bomb.zip");
    {
        let mut zw = ZipWriter::new(File::create(&bomb_zip).unwrap());
        zw.start_file("big.txt", SimpleFileOptions::default())
            .unwrap();
        zw.write_all(&vec![b'A'; 200_000]).unwrap();
        zw.finish().unwrap();
    }
    let err = extract_archive(
        &bomb_zip,
        &dir.path().join("bomb_out"),
        Bytes::parse("50KB").unwrap(),
        false,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("zip bomb") || err.to_string().contains("maximum unpacked size"),
        "unexpected error: {err}"
    );
}

#[cfg(unix)]
#[test]
fn rejects_existing_and_dangling_symlink_destinations() {
    let dir = TempDir::new().unwrap();
    let archive = dir.path().join("payload.zip");
    {
        let mut zw = ZipWriter::new(File::create(&archive).unwrap());
        zw.start_file("doc.txt", SimpleFileOptions::default())
            .unwrap();
        zw.write_all(b"new-contents").unwrap();
        zw.finish().unwrap();
    }

    let cancel = Arc::new(AtomicBool::new(false));

    // 1. Existing symlink pointing outside dest.
    let outside = dir.path().join("outside.txt");
    fs::write(&outside, b"keep-safe").unwrap();
    let dest_existing = dir.path().join("dest_existing");
    fs::create_dir_all(&dest_existing).unwrap();
    std::os::unix::fs::symlink(&outside, dest_existing.join("doc.txt")).unwrap();

    for overwrite in [false, true] {
        let err = extract_archive(
            &archive,
            &dest_existing,
            Bytes::parse("10MB").unwrap(),
            overwrite,
            &cancel,
            |_| {},
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("symlink"),
            "expected symlink error (overwrite={overwrite}), got: {err}"
        );
        assert_eq!(fs::read(&outside).unwrap(), b"keep-safe");
    }

    // 2. Dangling symlink pointing to non-existent outside path.
    let dangling_target = dir.path().join("never_create.txt");
    let dest_dangling = dir.path().join("dest_dangling");
    fs::create_dir_all(&dest_dangling).unwrap();
    std::os::unix::fs::symlink(&dangling_target, dest_dangling.join("doc.txt")).unwrap();

    for overwrite in [false, true] {
        let err = extract_archive(
            &archive,
            &dest_dangling,
            Bytes::parse("10MB").unwrap(),
            overwrite,
            &cancel,
            |_| {},
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("symlink"),
            "expected dangling symlink error (overwrite={overwrite}), got: {err}"
        );
        assert!(!dangling_target.exists());
    }
}

#[test]
fn overwrite_preserves_existing_file_on_zip_bomb_limit_error() {
    let dir = TempDir::new().unwrap();
    let bomb_zip = dir.path().join("bomb.zip");
    {
        let mut zw = ZipWriter::new(File::create(&bomb_zip).unwrap());
        zw.start_file("big.txt", SimpleFileOptions::default())
            .unwrap();
        zw.write_all(&vec![b'B'; 200_000]).unwrap();
        zw.finish().unwrap();
    }

    let dest = dir.path().join("dest");
    fs::create_dir_all(&dest).unwrap();
    let existing = dest.join("big.txt");
    fs::write(&existing, b"original-data").unwrap();

    let cancel = Arc::new(AtomicBool::new(false));
    let err = extract_archive(
        &bomb_zip,
        &dest,
        Bytes::parse("50KB").unwrap(),
        true,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("zip bomb") || err.to_string().contains("maximum unpacked size"),
        "unexpected error: {err}"
    );
    assert_eq!(
        fs::read(&existing).unwrap(),
        b"original-data",
        "existing file must remain intact when bounded extraction fails"
    );
}

#[test]
fn preserves_empty_directories_in_zip_and_targz() {
    let dir = TempDir::new().unwrap();
    let src_root = dir.path().join("tree");
    fs::create_dir_all(src_root.join("empty_sub/nested_empty")).unwrap();
    fs::write(src_root.join("readme.txt"), b"hello").unwrap();

    let cancel = Arc::new(AtomicBool::new(false));
    for (fmt, name) in [
        (ArchiveFormat::Zip, "dirs.zip"),
        (ArchiveFormat::TarGz, "dirs.tar.gz"),
    ] {
        let archive = dir.path().join(name);
        pack_archive(
            std::slice::from_ref(&src_root),
            &archive,
            fmt,
            6,
            false,
            &cancel,
            |_| {},
        )
        .unwrap();

        let dest = dir.path().join(format!("out_{}", fmt.extension()));
        extract_archive(
            &archive,
            &dest,
            Bytes::parse("10MB").unwrap(),
            false,
            &cancel,
            |_| {},
        )
        .unwrap();

        assert!(
            dest.join("tree/empty_sub/nested_empty").is_dir(),
            "empty nested directory missing for {fmt:?}"
        );
        assert_eq!(fs::read(dest.join("tree/readme.txt")).unwrap(), b"hello");
    }
}

#[test]
fn extracts_targz_rooted_at_dot_slash() {
    let dir = TempDir::new().unwrap();
    let tar_path = dir.path().join("rooted.tar.gz");
    {
        let gz = GzEncoder::new(File::create(&tar_path).unwrap(), Compression::fast());
        let mut b = tar::Builder::new(gz);

        let mut dir_hdr = tar::Header::new_gnu();
        dir_hdr.set_entry_type(tar::EntryType::Directory);
        dir_hdr.set_size(0);
        dir_hdr.set_mode(0o755);
        dir_hdr.set_cksum();
        b.append_data(&mut dir_hdr, "./", std::io::empty()).unwrap();

        let data = b"hello from dot-slash tar";
        let mut file_hdr = tar::Header::new_gnu();
        file_hdr.set_entry_type(tar::EntryType::Regular);
        file_hdr.set_size(data.len() as u64);
        file_hdr.set_mode(0o644);
        file_hdr.set_cksum();
        b.append_data(&mut file_hdr, "./hello.txt", &data[..])
            .unwrap();

        b.into_inner().unwrap().finish().unwrap();
    }

    let dest = dir.path().join("dot_out");
    let cancel = Arc::new(AtomicBool::new(false));
    let out = extract_archive(
        &tar_path,
        &dest,
        Bytes::parse("10MB").unwrap(),
        false,
        &cancel,
        |_| {},
    )
    .unwrap();
    assert_eq!(out.files_extracted, 1);
    assert_eq!(
        fs::read(dest.join("hello.txt")).unwrap(),
        b"hello from dot-slash tar"
    );
}

#[cfg(unix)]
#[test]
fn blocks_symlink_higher_up_inside_extraction_root_and_preserves_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().unwrap();
    let archive = dir.path().join("nested.zip");
    {
        let mut zw = ZipWriter::new(File::create(&archive).unwrap());
        zw.start_file("a/b/c.txt", SimpleFileOptions::default())
            .unwrap();
        zw.write_all(b"escape-attempt").unwrap();
        zw.finish().unwrap();
    }

    // Create dest/a -> outside_dir, where outside_dir/b already exists as a real directory.
    // Walking only from parent upward and stopping at the first existing dir (`b`) would miss `a`!
    let outside = dir.path().join("outside");
    fs::create_dir_all(outside.join("b")).unwrap();
    let dest = dir.path().join("dest");
    fs::create_dir_all(&dest).unwrap();
    std::os::unix::fs::symlink(&outside, dest.join("a")).unwrap();

    let cancel = Arc::new(AtomicBool::new(false));
    let err = extract_archive(
        &archive,
        &dest,
        Bytes::parse("10MB").unwrap(),
        true,
        &cancel,
        |_| {},
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("symlink") || err.to_string().contains("non-directory"),
        "expected symlink ancestor rejection, got: {err}"
    );
    assert!(!outside.join("b/c.txt").exists());

    // Verify new files do not end up 0600 and overwriting preserves ordinary mode (0640).
    let clean_dest = dir.path().join("clean_dest");
    extract_archive(
        &archive,
        &clean_dest,
        Bytes::parse("10MB").unwrap(),
        false,
        &cancel,
        |_| {},
    )
    .unwrap();
    let extracted_file = clean_dest.join("a/b/c.txt");
    let new_mode = fs::metadata(&extracted_file).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        new_mode & 0o600,
        0o600,
        "new extracted file should be user rw, got {new_mode:o}"
    );
    // Explicitly set group-readable 0640 and verify overwrite preserves it.
    fs::set_permissions(&extracted_file, fs::Permissions::from_mode(0o640)).unwrap();
    extract_archive(
        &archive,
        &clean_dest,
        Bytes::parse("10MB").unwrap(),
        true,
        &cancel,
        |_| {},
    )
    .unwrap();
    let overwritten_mode = fs::metadata(&extracted_file).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        overwritten_mode, 0o640,
        "overwrite must preserve destination permissions (0640), got {overwritten_mode:o}"
    );
}

#[test]
fn packs_two_folders_with_same_basename_and_distinct_files() {
    let dir = TempDir::new().unwrap();
    let first = dir.path().join("one/shared");
    let second = dir.path().join("two/shared");
    fs::create_dir_all(&first).unwrap();
    fs::create_dir_all(&second).unwrap();
    fs::write(first.join("a.txt"), b"alpha").unwrap();
    fs::write(second.join("b.txt"), b"beta").unwrap();

    let cancel = Arc::new(AtomicBool::new(false));
    for (fmt, name) in [
        (ArchiveFormat::Zip, "merged.zip"),
        (ArchiveFormat::TarGz, "merged.tar.gz"),
    ] {
        let archive = dir.path().join(name);
        let packed = pack_archive(
            &[first.clone(), second.clone()],
            &archive,
            fmt,
            6,
            false,
            &cancel,
            |_| {},
        )
        .unwrap();
        assert_eq!(packed.files_packed, 2);

        let dest = dir.path().join(format!("merged_out_{}", fmt.extension()));
        extract_archive(
            &archive,
            &dest,
            Bytes::parse("10MB").unwrap(),
            false,
            &cancel,
            |_| {},
        )
        .unwrap();
        assert_eq!(fs::read(dest.join("shared/a.txt")).unwrap(), b"alpha");
        assert_eq!(fs::read(dest.join("shared/b.txt")).unwrap(), b"beta");
    }

    // Duplicate file paths inside same-basename folders must still be rejected in ZIP.
    fs::write(second.join("a.txt"), b"conflict").unwrap();
    let dup_zip = dir.path().join("dup.zip");
    assert!(
        pack_archive(
            &[first, second],
            &dup_zip,
            ArchiveFormat::Zip,
            6,
            false,
            &cancel,
            |_| {},
        )
        .is_err()
    );
}
