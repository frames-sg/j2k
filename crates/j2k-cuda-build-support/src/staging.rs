use std::{fs, io, path::Path};

pub(super) const SIMT_PRELUDE: &[u8] = include_bytes!("cuda_oxide_simt_prelude.rs");
const CODEC_MATH_PATH_PLACEHOLDER: &str = "__J2K_CODEC_MATH_PATH__";

/// Location of the staged `j2k-codec-math` copy, relative to the device crate.
///
/// The shared crates are copied inside the device crate's workspace. Cargo
/// then hashes their location relative to that workspace root instead of by
/// absolute path, so the crate disambiguators in the PTX symbol names don't
/// depend on where the checkout or the Cargo registry lives.
pub(super) const STAGED_CODEC_MATH_PATH: &str = "deps/j2k-codec-math";
pub(super) const STAGED_J2K_TYPES_PATH: &str = "deps/j2k-types";
/// Edition of `j2k-codec-math` and `j2k-types`; a test checks it against the
/// workspace manifest.
pub(super) const SHARED_CRATE_EDITION: &str = "2021";
/// Version given to the staged copies. It is fixed so that a release version
/// bump doesn't change the PTX.
const SHARED_CRATE_VERSION: &str = "0.0.0";
/// The device workspace's lockfile, staged from the committed
/// `simt/Cargo.lock.in` so every build resolves the same dependencies.
pub(super) const DEVICE_LOCKFILE: &str = "simt/Cargo.lock";

pub(super) fn copy_project(
    source_dir: &Path,
    project_dir: &Path,
    extra_sources: &[&str],
) -> io::Result<()> {
    copy_file_as(
        source_dir,
        project_dir,
        Path::new("Cargo.toml.in"),
        Path::new("Cargo.toml"),
    )?;
    for relative in ["rust-toolchain.toml", "src/main.rs"] {
        copy_file(source_dir, project_dir, Path::new(relative))?;
    }
    copy_file_as(
        source_dir,
        project_dir,
        Path::new("simt/Cargo.toml.in"),
        Path::new("simt/Cargo.toml"),
    )?;
    copy_file_as(
        source_dir,
        project_dir,
        Path::new("simt/Cargo.lock.in"),
        Path::new(DEVICE_LOCKFILE),
    )?;
    copy_file(source_dir, project_dir, Path::new("simt/src/main.rs"))?;
    for relative in extra_sources {
        copy_file(source_dir, project_dir, Path::new(relative))?;
    }
    Ok(())
}

fn copy_file(source_dir: &Path, project_dir: &Path, relative: &Path) -> io::Result<()> {
    copy_file_as(source_dir, project_dir, relative, relative)
}

pub(super) fn copy_file_as(
    source_dir: &Path,
    project_dir: &Path,
    source_relative: &Path,
    dest_relative: &Path,
) -> io::Result<()> {
    let source = source_dir.join(source_relative);
    let dest = project_dir.join(dest_relative);
    create_parent_dir(&dest)?;
    if source_relative.extension().and_then(|value| value.to_str()) == Some("in") {
        let source_text = fs::read_to_string(&source).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "failed to read cuda-oxide project template {}: {error}",
                    source.display()
                ),
            )
        })?;
        let rendered = source_text.replace(CODEC_MATH_PATH_PLACEHOLDER, STAGED_CODEC_MATH_PATH);
        fs::write(&dest, rendered).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "failed to render cuda-oxide project template {} to {}: {error}",
                    source.display(),
                    dest.display()
                ),
            )
        })
    } else {
        copy_staged_file(&source, &dest)
    }
}

/// Removes everything an earlier build staged in `project_dir` except the
/// device build's `target` directory, so stale files never reach the build.
pub(super) fn clear_staged_project(project_dir: &Path) -> io::Result<()> {
    let entries = match fs::read_dir(project_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(io::Error::new(
                error.kind(),
                format!(
                    "failed to read staged cuda-oxide project {}: {error}",
                    project_dir.display()
                ),
            ))
        }
    };
    for entry in entries {
        let entry = entry?;
        if entry.file_name() == "target" {
            continue;
        }
        let path = entry.path();
        let removed = if entry.file_type()?.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        removed.map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "failed to remove stale staged file {}: {error}",
                    path.display()
                ),
            )
        })?;
    }
    Ok(())
}

/// Copies `j2k-codec-math` and `j2k-types` into the device crate's workspace
/// and gives each a generated manifest with relative dependency paths.
///
/// The source manifests can't be copied as they are: in a checkout they
/// inherit fields from the J2K workspace, and a packaged `j2k-codec-math`
/// names `j2k-types` by registry version.
pub(super) fn stage_shared_crates(
    project_dir: &Path,
    codec_math_crate_path: &Path,
    j2k_types_crate_path: &Path,
) -> io::Result<()> {
    let device_dir = project_dir.join("simt");
    stage_shared_crate(
        codec_math_crate_path,
        &device_dir.join(STAGED_CODEC_MATH_PATH),
        "j2k-codec-math",
        &["src", "generated"],
        "j2k-types = { path = \"../j2k-types\" }\n",
    )?;
    stage_shared_crate(
        j2k_types_crate_path,
        &device_dir.join(STAGED_J2K_TYPES_PATH),
        "j2k-types",
        &["src"],
        "",
    )
}

fn stage_shared_crate(
    source: &Path,
    dest: &Path,
    name: &str,
    directories: &[&str],
    dependencies: &str,
) -> io::Result<()> {
    for directory in directories {
        copy_tree(&source.join(directory), &dest.join(directory))?;
    }
    let manifest_path = dest.join("Cargo.toml");
    fs::write(&manifest_path, shared_crate_manifest(name, dependencies)).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to write staged {name} manifest {}: {error}",
                manifest_path.display()
            ),
        )
    })
}

pub(super) fn shared_crate_manifest(name: &str, dependencies: &str) -> String {
    format!(
        "[package]\nname = \"{name}\"\nversion = \"{SHARED_CRATE_VERSION}\"\n\
         edition = \"{SHARED_CRATE_EDITION}\"\npublish = false\n\n\
         [lib]\npath = \"src/lib.rs\"\n\n[dependencies]\n{dependencies}"
    )
}

fn copy_tree(source: &Path, dest: &Path) -> io::Result<()> {
    let entries = fs::read_dir(source).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to read shared crate directory {}: {error}",
                source.display()
            ),
        )
    })?;
    fs::create_dir_all(dest).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("failed to create {}: {error}", dest.display()),
        )
    })?;
    for entry in entries {
        let entry = entry?;
        let target = dest.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            copy_staged_file(&entry.path(), &target)?;
        }
    }
    Ok(())
}

fn copy_staged_file(source: &Path, dest: &Path) -> io::Result<()> {
    fs::copy(source, dest).map(|_| ()).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to stage cuda-oxide project file {} to {}: {error}",
                source.display(),
                dest.display()
            ),
        )
    })
}

fn create_parent_dir(dest: &Path) -> io::Result<()> {
    let Some(parent) = dest.parent() else {
        return Ok(());
    };
    fs::create_dir_all(parent).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to create cuda-oxide project dir {}: {error}",
                parent.display()
            ),
        )
    })
}

pub(super) fn stage_cuda_oxide_shared_prelude(out_dir: &Path) -> io::Result<()> {
    let dest = out_dir.join("cuda_oxide_simt_prelude.rs");
    fs::write(&dest, SIMT_PRELUDE).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to stage CUDA-Oxide SIMT prelude to {}: {error}",
                dest.display()
            ),
        )
    })
}
