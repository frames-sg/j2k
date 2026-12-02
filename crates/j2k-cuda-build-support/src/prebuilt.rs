//! Prebuilt PTX kept in an engine crate's `ptx/` directory.
//!
//! Each module has two files there: `<stem>.ptx`, the `cargo oxide build`
//! output, and `<stem>.sources`, a digest of the staged project it was built
//! from. A build uses the prebuilt PTX only when the digest matches the
//! project it has just staged, so edited kernel sources never run stale PTX.

use std::{
    fs, io,
    path::{Component, Path},
};

/// Directory, relative to an engine crate's manifest, that holds prebuilt PTX.
pub(super) const PREBUILT_DIR: &str = "ptx";
/// Architecture of the prebuilt PTX, and the default `--arch`.
pub(super) const PREBUILT_ARCH: &str = "sm_80";

/// Outcome of looking for a module's prebuilt PTX.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Prebuilt {
    /// The crate ships no PTX for this module.
    Missing,
    /// The crate's PTX was built from different sources or settings.
    Stale,
    /// PTX built from exactly the staged sources.
    Fresh(Vec<u8>),
}

/// Digest of everything a device build reads: the staged project tree
/// (without its `target` directory), the shared SIMT prelude, and the target
/// architecture.
///
/// It detects changed sources; it is not a security boundary, because the
/// PTX ships beside the sources it describes.
pub(super) fn source_digest(project_dir: &Path, prelude: &[u8], arch: &str) -> io::Result<String> {
    let mut files = Vec::new();
    collect_files(project_dir, project_dir, &mut files)?;
    files.sort();
    let mut hash = Fnv1a64::new();
    for (relative, path) in &files {
        let bytes = fs::read(path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("failed to read staged file {}: {error}", path.display()),
            )
        })?;
        hash.write_field(relative.as_bytes());
        hash.write_field(&bytes);
    }
    hash.write_field(b"cuda_oxide_simt_prelude.rs");
    hash.write_field(prelude);
    hash.write_field(arch.as_bytes());
    Ok(format!("fnv1a64={:016x} arch={arch}\n", hash.finish()))
}

/// Looks up the prebuilt PTX for `stem` and checks it against `digest`.
pub(super) fn find_prebuilt(manifest_dir: &Path, stem: &str, digest: &str) -> io::Result<Prebuilt> {
    let directory = manifest_dir.join(PREBUILT_DIR);
    let ptx_path = directory.join(format!("{stem}.ptx"));
    if !ptx_path.is_file() {
        return Ok(Prebuilt::Missing);
    }
    let sources_path = directory.join(format!("{stem}.sources"));
    println!("cargo:rerun-if-changed={}", ptx_path.display());
    println!("cargo:rerun-if-changed={}", sources_path.display());
    let recorded = match fs::read_to_string(&sources_path) {
        Ok(recorded) => recorded,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Prebuilt::Stale),
        Err(error) => {
            return Err(io::Error::new(
                error.kind(),
                format!(
                    "failed to read prebuilt PTX digest {}: {error}",
                    sources_path.display()
                ),
            ))
        }
    };
    if recorded != digest {
        return Ok(Prebuilt::Stale);
    }
    fs::read(&ptx_path).map(Prebuilt::Fresh).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to read prebuilt PTX {}: {error}",
                ptx_path.display()
            ),
        )
    })
}

fn collect_files(
    root: &Path,
    directory: &Path,
    files: &mut Vec<(String, std::path::PathBuf)>,
) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if directory == root && entry.file_name() == "target" {
            continue;
        }
        if entry.file_type()?.is_dir() {
            collect_files(root, &path, files)?;
        } else {
            files.push((portable_relative_path(root, &path)?, path));
        }
    }
    Ok(())
}

/// `path` relative to `root` with `/` separators, so the digest is the same
/// on every host.
fn portable_relative_path(root: &Path, path: &Path) -> io::Result<String> {
    let relative = path.strip_prefix(root).map_err(|_| {
        io::Error::other(format!("{} is outside {}", path.display(), root.display()))
    })?;
    let mut portable = String::new();
    for component in relative.components() {
        let Component::Normal(part) = component else {
            return Err(io::Error::other(format!(
                "unexpected component in staged path {}",
                relative.display()
            )));
        };
        if !portable.is_empty() {
            portable.push('/');
        }
        portable.push_str(&part.to_string_lossy());
    }
    Ok(portable)
}

/// 64-bit FNV-1a. Each field is written with its length first, so field
/// boundaries can't shift between inputs.
struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_field(&mut self, bytes: &[u8]) {
        self.write(&(bytes.len() as u64).to_le_bytes());
        self.write(bytes);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}
