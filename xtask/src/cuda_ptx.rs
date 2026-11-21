// SPDX-License-Identifier: MIT OR Apache-2.0

//! `cargo xtask cuda-ptx`: regenerate or check the prebuilt CUDA-Oxide PTX
//! kept in each CUDA engine crate's `ptx/` directory.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use serde_json::Value;

use crate::process::{cargo, retry_executable_busy};

/// Crates whose build scripts compile CUDA-Oxide kernel projects.
const PTX_CRATES: &[&str] = &[
    "j2k-cuda-runtime",
    "j2k-cuda-j2k-engine",
    "j2k-cuda-jpeg-engine",
    "j2k-cuda-transcode-engine",
];
const PREBUILT_DIR: &str = "ptx";
const TARGET_DIR: &str = "target/cuda-ptx";
const PTX_EXTENSION: &str = "ptx";
const SOURCES_EXTENSION: &str = "sources";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Build every module from source and compare PTX and digests.
    Check,
    /// Build every module from source and replace the committed files.
    Write,
    /// Compare only the source digests; no CUDA-Oxide build is needed.
    SourcesOnly,
}

/// Files of one crate's `ptx/` directory, by file name.
type ModuleFiles = BTreeMap<String, Vec<u8>>;

pub(crate) fn cuda_ptx(args: impl Iterator<Item = String>) -> Result<(), String> {
    let Some(mode) = parse_mode(args)? else {
        print_help();
        return Ok(());
    };
    if mode != Mode::SourcesOnly && !cfg!(target_os = "linux") {
        return Err(
            "cargo xtask cuda-ptx builds PTX with cargo-oxide, which needs Linux; use --sources-only on other hosts"
                .to_string(),
        );
    }
    let features = cuda_oxide_features(&cargo_metadata()?)?;
    let out_dirs = build_modules(mode, &features)?;
    let mut built = BTreeMap::new();
    for (crate_name, out_dir) in &out_dirs {
        built.insert(crate_name.clone(), built_files(out_dir, mode)?);
    }
    if mode == Mode::Write {
        for (crate_name, files) in &built {
            write_committed(&crate_dir(crate_name), files)?;
        }
        return Ok(());
    }
    let mut stale = Vec::new();
    for (crate_name, files) in &built {
        let committed = committed_files(&crate_dir(crate_name), mode)?;
        stale.extend(
            stale_files(&committed, files)
                .into_iter()
                .map(|file| format!("{crate_name}/{PREBUILT_DIR}/{file}")),
        );
    }
    if stale.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "prebuilt CUDA PTX is stale: {}; run `cargo xtask cuda-ptx --write` on a Linux host with cargo-oxide and review the diff",
            stale.join(", ")
        ))
    }
}

fn parse_mode(args: impl Iterator<Item = String>) -> Result<Option<Mode>, String> {
    let mut mode = Mode::Check;
    for arg in args {
        let requested = match arg.as_str() {
            "--write" => Mode::Write,
            "--sources-only" => Mode::SourcesOnly,
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown cuda-ptx argument `{other}`")),
        };
        if mode != Mode::Check {
            return Err("pass at most one of --write and --sources-only".to_string());
        }
        mode = requested;
    }
    Ok(Some(mode))
}

fn crate_dir(crate_name: &str) -> PathBuf {
    Path::new("crates").join(crate_name)
}

fn cargo_metadata() -> Result<Value, String> {
    let output = retry_executable_busy(|| {
        Command::new(cargo())
            .args(["metadata", "--no-deps", "--format-version=1"])
            .output()
    })
    .map_err(|err| format!("failed to start cargo metadata: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_slice(&output.stdout).map_err(|err| format!("parse cargo metadata: {err}"))
}

/// Every `cuda-oxide*` feature of the PTX crates, as `crate/feature`.
fn cuda_oxide_features(metadata: &Value) -> Result<Vec<String>, String> {
    let packages = metadata["packages"]
        .as_array()
        .ok_or("cargo metadata has no packages array")?;
    let mut features = Vec::new();
    for crate_name in PTX_CRATES {
        let package = packages
            .iter()
            .find(|package| package["name"] == *crate_name)
            .ok_or_else(|| format!("cargo metadata has no {crate_name} package"))?;
        let names = package["features"]
            .as_object()
            .ok_or_else(|| format!("{crate_name} metadata has no features table"))?
            .keys()
            .filter(|feature| feature.starts_with("cuda-oxide"));
        let before = features.len();
        features.extend(names.map(|feature| format!("{crate_name}/{feature}")));
        if features.len() == before {
            return Err(format!("{crate_name} has no cuda-oxide features"));
        }
    }
    Ok(features)
}

/// Runs the PTX crates' build scripts and returns each crate's `OUT_DIR`.
fn build_modules(mode: Mode, features: &[String]) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut command = Command::new(cargo());
    command
        .args([
            "check",
            "--locked",
            "--message-format=json-render-diagnostics",
        ])
        .args(PTX_CRATES.iter().flat_map(|name| ["-p", name]))
        .arg("--features")
        .arg(features.join(","))
        .env("CARGO_TARGET_DIR", TARGET_DIR)
        // The prebuilt PTX is for the default architecture only.
        .env_remove("J2K_CUDA_OXIDE_ARCH")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if mode == Mode::SourcesOnly {
        command
            .env_remove("J2K_CUDA_OXIDE_REBUILD")
            .env_remove("J2K_REQUIRE_CUDA_OXIDE_BUILD");
    } else {
        command
            .env("J2K_CUDA_OXIDE_REBUILD", "1")
            .env("J2K_REQUIRE_CUDA_OXIDE_BUILD", "1");
    }
    eprintln!(
        "+ cargo check -p <PTX crates> --features <{} cuda-oxide features>",
        features.len()
    );
    let output = retry_executable_busy(|| command.output())
        .map_err(|err| format!("failed to start cargo check: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo check of the PTX crates exited with {}",
            output.status
        ));
    }
    let out_dirs = build_script_out_dirs(&String::from_utf8_lossy(&output.stdout))?;
    for crate_name in PTX_CRATES {
        if !out_dirs.contains_key(*crate_name) {
            return Err(format!("cargo did not run the {crate_name} build script"));
        }
    }
    Ok(out_dirs)
}

/// Maps each PTX crate to the `OUT_DIR` from cargo's JSON messages.
fn build_script_out_dirs(messages: &str) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut out_dirs = BTreeMap::new();
    for line in messages.lines().filter(|line| line.starts_with('{')) {
        let message: Value =
            serde_json::from_str(line).map_err(|err| format!("parse cargo message: {err}"))?;
        if message["reason"] != "build-script-executed" {
            continue;
        }
        let package_id = message["package_id"]
            .as_str()
            .ok_or("build-script-executed message has no package_id")?;
        let name = package_name(package_id)?;
        if !PTX_CRATES.contains(&name.as_str()) {
            continue;
        }
        let out_dir = message["out_dir"]
            .as_str()
            .ok_or_else(|| format!("{name} build script message has no out_dir"))?;
        out_dirs.insert(name, PathBuf::from(out_dir));
    }
    Ok(out_dirs)
}

/// Package name from a cargo package ID such as
/// `path+file:///src/crates/j2k-cuda-runtime#0.15.0` or
/// `path+file:///src/crates/runtime#j2k-cuda-runtime@0.15.0`.
fn package_name(package_id: &str) -> Result<String, String> {
    let (url, fragment) = package_id
        .split_once('#')
        .ok_or_else(|| format!("unexpected package id `{package_id}`"))?;
    if let Some((name, _version)) = fragment.split_once('@') {
        return Ok(name.to_string());
    }
    url.rsplit('/')
        .next()
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("unexpected package id `{package_id}`"))
}

/// Reads the modules a build script wrote: the PTX without the NUL the build
/// script appends, and the source digests.
fn built_files(out_dir: &Path, mode: Mode) -> Result<ModuleFiles, String> {
    let mut files = ModuleFiles::new();
    for (name, extension) in list_files(out_dir)? {
        let wanted = match extension.as_str() {
            SOURCES_EXTENSION => true,
            PTX_EXTENSION => mode != Mode::SourcesOnly,
            _ => false,
        };
        if !wanted {
            continue;
        }
        let path = out_dir.join(&name);
        let mut bytes = fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
        if extension == PTX_EXTENSION && bytes.last() == Some(&0) {
            bytes.pop();
        }
        files.insert(name, bytes);
    }
    if files.is_empty() {
        return Err(format!("no PTX modules found in {}", out_dir.display()));
    }
    Ok(files)
}

fn committed_files(crate_dir: &Path, mode: Mode) -> Result<ModuleFiles, String> {
    let directory = crate_dir.join(PREBUILT_DIR);
    if !directory.is_dir() {
        return Ok(ModuleFiles::new());
    }
    let mut files = ModuleFiles::new();
    for (name, extension) in list_files(&directory)? {
        if extension == SOURCES_EXTENSION || (extension == PTX_EXTENSION && mode == Mode::Check) {
            let path = directory.join(&name);
            let bytes = fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
            files.insert(name, bytes);
        }
    }
    Ok(files)
}

fn list_files(directory: &Path) -> Result<Vec<(String, String)>, String> {
    let entries =
        fs::read_dir(directory).map_err(|err| format!("read {}: {err}", directory.display()))?;
    let mut files = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|err| format!("read {}: {err}", directory.display()))?
            .path();
        if !path.is_file() {
            continue;
        }
        let (Some(name), Some(extension)) = (
            path.file_name().and_then(|name| name.to_str()),
            path.extension().and_then(|extension| extension.to_str()),
        ) else {
            continue;
        };
        files.push((name.to_string(), extension.to_string()));
    }
    files.sort();
    Ok(files)
}

/// Names of files that differ, are missing, or are left over.
fn stale_files(committed: &ModuleFiles, built: &ModuleFiles) -> Vec<String> {
    let mut stale = Vec::new();
    for (name, bytes) in built {
        match committed.get(name) {
            Some(existing) if existing == bytes => {}
            Some(_) => stale.push(name.clone()),
            None => stale.push(format!("{name} (missing)")),
        }
    }
    stale.extend(
        committed
            .keys()
            .filter(|name| !built.contains_key(*name))
            .map(|name| format!("{name} (no longer built)")),
    );
    stale
}

fn write_committed(crate_dir: &Path, built: &ModuleFiles) -> Result<(), String> {
    let directory = crate_dir.join(PREBUILT_DIR);
    fs::create_dir_all(&directory)
        .map_err(|err| format!("create {}: {err}", directory.display()))?;
    for (name, extension) in list_files(&directory)? {
        let generated = extension == PTX_EXTENSION || extension == SOURCES_EXTENSION;
        if generated && !built.contains_key(&name) {
            let path = directory.join(&name);
            fs::remove_file(&path).map_err(|err| format!("remove {}: {err}", path.display()))?;
        }
    }
    for (name, bytes) in built {
        let path = directory.join(name);
        fs::write(&path, bytes).map_err(|err| format!("write {}: {err}", path.display()))?;
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}

fn print_help() {
    println!(
        "usage: cargo xtask cuda-ptx [--write | --sources-only]\n\n\
         Builds every CUDA-Oxide kernel module from source and compares the PTX and\n\
         source digests with the files in crates/<crate>/ptx/. Needs Linux with\n\
         cargo-oxide and libclang.\n\n\
         options:\n\
           --write         replace the files in crates/<crate>/ptx/ with the fresh build\n\
           --sources-only  only check that the recorded digests match the current\n\
                           sources; runs on any host without cargo-oxide"
    );
}

#[cfg(test)]
mod tests;
