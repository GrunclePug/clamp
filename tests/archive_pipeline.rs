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
