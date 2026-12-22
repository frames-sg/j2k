// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared CUDA-Oxide project staging and PTX packaging for internal engine crates.

use std::{
    env,
    error::Error,
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

mod prebuilt;
mod staging;

use prebuilt::{find_prebuilt, source_digest, Prebuilt, PREBUILT_ARCH};
use staging::{
    clear_staged_project, copy_project, stage_cuda_oxide_shared_prelude, stage_shared_crates,
    DEVICE_LOCKFILE, SIMT_PRELUDE,
};
#[cfg(test)]
use staging::{copy_file_as, shared_crate_manifest, SHARED_CRATE_EDITION, STAGED_J2K_TYPES_PATH};

const REQUIRE_CUDA_OXIDE_BUILD_ENV: &str = "J2K_REQUIRE_CUDA_OXIDE_BUILD";
const REBUILD_ENV: &str = "J2K_CUDA_OXIDE_REBUILD";
const ARCH_ENV: &str = "J2K_CUDA_OXIDE_ARCH";
/// Compile-time variable that tells the crate which architecture its kernels
/// target, so the runtime can turn away older GPUs.
const KERNEL_ARCH_ENV: &str = "J2K_CUDA_KERNEL_ARCH";
const CODEC_MATH_MANIFEST_DIR_ENV: &str = "DEP_J2K_CODEC_MATH_MANIFEST_DIR";
const PACKAGE_VERSION: &str = env!("CARGO_PKG_VERSION");
/// One feature-gated CUDA-Oxide project packaged by a codec engine.
#[derive(Clone, Copy, Debug)]
pub struct CudaOxideProject {
    /// Cargo feature environment variable that enables this project.
    pub feature_env: &'static str,
    /// Source directory relative to the calling crate manifest.
    pub source_dir: &'static str,
    /// NUL-terminated PTX file written into the calling crate's `OUT_DIR`.
    pub output_name: &'static str,
    /// PTX artifact emitted by `cargo oxide build`.
    pub artifact_name: &'static str,
    /// Human-readable build diagnostic name.
    pub display_name: &'static str,
    /// Rust sources beyond the standard staged project files.
    pub extra_sources: &'static [&'static str],
    /// Rust cfg emitted when the real CUDA-Oxide build succeeds.
    pub built_cfg: &'static str,
}

/// Stage and compile the enabled CUDA-Oxide projects for one crate.
///
/// A project uses the PTX shipped in the crate's `ptx/` directory when that
/// PTX was built from exactly the staged sources for the requested
/// architecture, unless `J2K_CUDA_OXIDE_REBUILD` is set. Otherwise it is
/// built with `cargo oxide build`.
///
/// `aggregate_cfg`, when present, is emitted whenever any listed project
/// feature is enabled, including hosts that use placeholder PTX.
///
/// # Errors
///
/// Returns an error when Cargo omits required build metadata, the shared
/// codec-math source cannot be located, project staging fails, a required
/// CUDA-Oxide build cannot run, or its PTX artifact cannot be packaged.
pub fn build_cuda_oxide_projects(
    projects: &[CudaOxideProject],
    aggregate_cfg: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let out_dir = PathBuf::from(
        env::var_os("OUT_DIR").ok_or_else(|| io::Error::other("Cargo did not provide OUT_DIR"))?,
    );
    let host = env::var("HOST")?;
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR")
            .ok_or_else(|| io::Error::other("Cargo did not provide CARGO_MANIFEST_DIR"))?,
    );
    let shared_crates = SharedCrates::locate(&manifest_dir)?;
    emit_metadata(projects, aggregate_cfg, &shared_crates);
    stage_cuda_oxide_shared_prelude(&out_dir)?;

    let settings = BuildSettings::from_env();
    println!("cargo:rustc-env={KERNEL_ARCH_ENV}={}", settings.arch);
    for project in projects
        .iter()
        .filter(|project| env::var_os(project.feature_env).is_some())
    {
        if compile_project(
            &manifest_dir,
            &out_dir,
            &host,
            &shared_crates,
            *project,
            &settings,
        )? {
            println!("cargo:rustc-cfg={}", project.built_cfg);
        }
    }
    Ok(())
}

/// Build settings read from the environment.
#[derive(Debug)]
struct BuildSettings {
    /// `cargo oxide build --arch` value.
    arch: String,
    /// Build from source even when fresh prebuilt PTX exists.
    rebuild: bool,
    /// Make a failed build an error instead of writing placeholder PTX.
    require_cuda_oxide: bool,
}

impl BuildSettings {
    fn from_env() -> Self {
        Self {
            arch: env::var(ARCH_ENV).unwrap_or_else(|_| PREBUILT_ARCH.to_string()),
            rebuild: env::var_os(REBUILD_ENV).is_some(),
            require_cuda_oxide: env::var_os(REQUIRE_CUDA_OXIDE_BUILD_ENV).is_some(),
        }
    }
}

/// The `j2k-codec-math` and `j2k-types` source directories that the device
/// crates depend on.
#[derive(Debug)]
struct SharedCrates {
    codec_math: PathBuf,
    j2k_types: PathBuf,
}

impl SharedCrates {
    fn locate(manifest_dir: &Path) -> io::Result<Self> {
        let codec_math = codec_math_crate_path(manifest_dir)?;
        let j2k_types = j2k_types_crate_path(&codec_math, PACKAGE_VERSION)?;
        Ok(Self {
            codec_math,
            j2k_types,
        })
    }
}

fn codec_math_crate_path(manifest_dir: &Path) -> Result<PathBuf, io::Error> {
    if let Some(path) = env::var_os(CODEC_MATH_MANIFEST_DIR_ENV) {
        let path = PathBuf::from(path);
        if path.join("Cargo.toml").is_file() {
            return Ok(path);
        }
        return Err(io::Error::other(format!(
            "{CODEC_MATH_MANIFEST_DIR_ENV} does not identify a j2k-codec-math crate: {}",
            path.display()
        )));
    }

    fallback_codec_math_crate_path(manifest_dir, PACKAGE_VERSION)
}

fn fallback_codec_math_crate_path(
    manifest_dir: &Path,
    version: &str,
) -> Result<PathBuf, io::Error> {
    sibling_crate_path(manifest_dir, "j2k-codec-math", version).map_err(|_| {
        let parent = manifest_dir
        .parent()
        .map_or_else(|| Path::new("<missing parent>"), |path| path);
        io::Error::other(format!(
            "Cargo did not provide {CODEC_MATH_MANIFEST_DIR_ENV} and no sibling j2k-codec-math crate exists at {} or {}",
            parent.join("j2k-codec-math").display(),
            parent.join(format!("j2k-codec-math-{version}")).display()
        ))
    })
}

fn j2k_types_crate_path(codec_math_crate_path: &Path, version: &str) -> io::Result<PathBuf> {
    sibling_crate_path(codec_math_crate_path, "j2k-types", version).map_err(|_| {
        let parent = codec_math_crate_path
            .parent()
            .map_or_else(|| Path::new("<missing parent>"), |path| path);
        io::Error::other(format!(
            "no sibling j2k-types crate exists at {} or {}",
            parent.join("j2k-types").display(),
            parent.join(format!("j2k-types-{version}")).display()
        ))
    })
}

fn sibling_crate_path(manifest_dir: &Path, crate_name: &str, version: &str) -> io::Result<PathBuf> {
    let parent = manifest_dir
        .parent()
        .ok_or_else(|| io::Error::other("CUDA crate manifest has no crates parent"))?;
    for candidate in [
        parent.join(crate_name),
        parent.join(format!("{crate_name}-{version}")),
    ] {
        if candidate.join("Cargo.toml").is_file() {
            return Ok(candidate);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("no sibling {crate_name} crate"),
    ))
}

fn emit_metadata(
    projects: &[CudaOxideProject],
    aggregate_cfg: Option<&str>,
    shared_crates: &SharedCrates,
) {
    // Cargo scans a listed directory recursively. These are the directories
    // `stage_shared_crates` copies.
    for directory in [
        shared_crates.codec_math.join("src"),
        shared_crates.codec_math.join("generated"),
        shared_crates.j2k_types.join("src"),
    ] {
        println!("cargo:rerun-if-changed={}", directory.display());
    }
    for project in projects {
        for relative in [
            "Cargo.toml.in",
            "rust-toolchain.toml",
            "src/main.rs",
            "simt/Cargo.toml.in",
            "simt/Cargo.lock.in",
            "simt/src/main.rs",
        ]
        .into_iter()
        .chain(project.extra_sources.iter().copied())
        {
            println!("cargo:rerun-if-changed={}/{}", project.source_dir, relative);
        }
        println!("cargo:rustc-check-cfg=cfg({})", project.built_cfg);
    }
    println!("cargo:rerun-if-env-changed={ARCH_ENV}");
    println!("cargo:rerun-if-env-changed={REBUILD_ENV}");
    println!("cargo:rerun-if-env-changed={REQUIRE_CUDA_OXIDE_BUILD_ENV}");
    if let Some(cfg) = aggregate_cfg {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
        if projects
            .iter()
            .any(|project| env::var_os(project.feature_env).is_some())
        {
            println!("cargo:rustc-cfg={cfg}");
        }
    }
}

/// Produces one project's PTX in `out_dir`. Returns whether it is real PTX
/// rather than a placeholder.
fn compile_project(
    manifest_dir: &Path,
    out_dir: &Path,
    host: &str,
    shared_crates: &SharedCrates,
    project: CudaOxideProject,
    settings: &BuildSettings,
) -> io::Result<bool> {
    let output = out_dir.join(project.output_name);
    let stem = project.output_name.trim_end_matches(".ptx");
    let project_dir = out_dir.join(stem);
    stage_project(
        &manifest_dir.join(project.source_dir),
        &project_dir,
        shared_crates,
        project.extra_sources,
    )?;
    let digest = source_digest(&project_dir, SIMT_PRELUDE, &settings.arch)?;
    // `cargo xtask cuda-ptx` reads this to check and regenerate prebuilt PTX.
    write_out_file(
        &out_dir.join(format!("{stem}.sources")),
        digest.as_bytes(),
        project.display_name,
    )?;

    if !settings.rebuild && settings.arch == PREBUILT_ARCH {
        match find_prebuilt(manifest_dir, stem, &digest)? {
            Prebuilt::Fresh(bytes) => {
                write_ptx(&output, bytes, project.display_name)?;
                return Ok(true);
            }
            Prebuilt::Stale => println!(
                "cargo:warning=prebuilt {} PTX was built from different sources; building it from source",
                project.display_name
            ),
            Prebuilt::Missing => {}
        }
    }

    if !host.contains("linux") {
        return skip_project(
            &output,
            settings.require_cuda_oxide,
            project.display_name,
            &format!(
                "{} requires a Linux host; current HOST={host}",
                project.display_name
            ),
        );
    }
    build_with_cargo_oxide(&project_dir, &output, project, settings)
}

fn build_with_cargo_oxide(
    project_dir: &Path,
    output: &Path,
    project: CudaOxideProject,
    settings: &BuildSettings,
) -> io::Result<bool> {
    let arch = &settings.arch;
    println!(
        "cargo:warning=building {} with `cargo oxide build --arch {arch}`",
        project.display_name
    );
    let lockfile = project_dir.join(DEVICE_LOCKFILE);
    let pinned_lockfile = fs::read(&lockfile).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to read staged lockfile {}: {error}",
                lockfile.display()
            ),
        )
    })?;
    let status = match cargo_oxide_build_status(project_dir, arch) {
        Ok(status) => status,
        Err(error) => {
            return skip_project(
                output,
                settings.require_cuda_oxide,
                project.display_name,
                &format!("failed to invoke cargo oxide build: {error}"),
            );
        }
    };
    if !status.success() {
        return skip_project(
            output,
            settings.require_cuda_oxide,
            project.display_name,
            &format!("{} build failed with status {status}", project.display_name),
        );
    }
    if let Err(message) = check_pinned_lockfile(&lockfile, &pinned_lockfile, project) {
        return skip_project(
            output,
            settings.require_cuda_oxide,
            project.display_name,
            &message,
        );
    }

    let generated = project_dir.join("ptx").join(project.artifact_name);
    let bytes = fs::read(&generated).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "{} build did not produce {}: {error}",
                project.display_name,
                generated.display()
            ),
        )
    })?;
    write_ptx(output, bytes, project.display_name)?;
    Ok(true)
}

/// Fails when the device build resolved different dependencies than the
/// committed `simt/Cargo.lock.in` pins, which Cargo does by rewriting the
/// staged lockfile.
fn check_pinned_lockfile(
    lockfile: &Path,
    pinned: &[u8],
    project: CudaOxideProject,
) -> Result<(), String> {
    let resolved = fs::read(lockfile)
        .map_err(|error| format!("failed to read {}: {error}", lockfile.display()))?;
    if resolved == pinned {
        return Ok(());
    }
    Err(format!(
        "{} build changed its pinned dependencies; review {} and copy it to {}/simt/Cargo.lock.in",
        project.display_name,
        lockfile.display(),
        project.source_dir
    ))
}

/// Writes PTX for `cuModuleLoadData`, which needs a NUL terminator.
fn write_ptx(output: &Path, mut bytes: Vec<u8>, display_name: &str) -> io::Result<()> {
    if bytes.last().copied() != Some(0) {
        bytes.push(0);
    }
    write_out_file(output, &bytes, display_name)
}

fn write_out_file(path: &Path, bytes: &[u8], display_name: &str) -> io::Result<()> {
    fs::write(path, bytes).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to write {display_name} output {}: {error}",
                path.display()
            ),
        )
    })
}

/// Stages one CUDA-Oxide project so that nothing in it names an absolute
/// path, which keeps its PTX the same wherever the sources live.
fn stage_project(
    source_dir: &Path,
    project_dir: &Path,
    shared_crates: &SharedCrates,
    extra_sources: &[&str],
) -> io::Result<()> {
    clear_staged_project(project_dir)?;
    copy_project(source_dir, project_dir, extra_sources)?;
    stage_shared_crates(
        project_dir,
        &shared_crates.codec_math,
        &shared_crates.j2k_types,
    )
}

fn cargo_oxide_build_status(
    project_dir: &Path,
    arch: &str,
) -> io::Result<std::process::ExitStatus> {
    cargo_oxide_build_command(project_dir, arch).status()
}

fn cargo_oxide_build_command(project_dir: &Path, arch: &str) -> Command {
    let mut command = Command::new("cargo");
    command
        .args(["oxide", "build", "--arch"])
        .arg(arch)
        .env_remove("RUSTUP_TOOLCHAIN")
        .env_remove("RUSTC")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("RUSTDOC")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        // A caller's shared target directory would let a freshly staged
        // project reuse another OUT_DIR's fresh device build and emit no PTX.
        .env("CARGO_TARGET_DIR", project_dir.join("target"))
        .current_dir(project_dir);
    command
}

fn skip_project(
    output: &Path,
    required: bool,
    display_name: &str,
    message: &str,
) -> io::Result<bool> {
    if required {
        return Err(io::Error::other(message.to_string()));
    }
    println!("cargo:warning=skipping {display_name} build: {message}");
    fs::write(output, b".version 7.0\n.target sm_52\n.address_size 64\n\0").map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("write placeholder {display_name} PTX: {error}"),
        )
    })?;
    Ok(false)
}

#[cfg(test)]
mod tests;
