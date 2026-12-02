// SPDX-License-Identifier: MIT OR Apache-2.0

//! Every published crate ships the workspace license texts.
//!
//! Each crate directory holds byte-identical copies of the root `LICENSE-MIT`
//! and `LICENSE-APACHE`. They are regular files, not symlinks: a checkout with
//! `core.symlinks=false` (the Git for Windows default) turns a symlink into a
//! text file holding the link path, and `cargo package` then ships that path
//! as the license.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use super::repo_root;

const WORKSPACE_LICENSE_FILES: [&str; 2] = ["LICENSE-APACHE", "LICENSE-MIT"];

static NEXT_LICENSE_TEST_ID: AtomicU64 = AtomicU64::new(0);

fn published_crate_names(root: &Path) -> Vec<String> {
    let source =
        fs::read_to_string(root.join("release-crates.json")).expect("read release-crates.json");
    let manifest: serde_json::Value =
        serde_json::from_str(&source).expect("parse release-crates.json");
    manifest["crates"]
        .as_array()
        .expect("release-crates.json has a crates array")
        .iter()
        .map(|entry| {
            entry["name"]
                .as_str()
                .expect("release crate entry has a name")
                .to_owned()
        })
        .collect()
}

fn workspace_package_dirs(root: &Path) -> BTreeMap<String, PathBuf> {
    let output = Command::new("cargo")
        .args(["metadata", "--locked", "--no-deps", "--format-version=1"])
        .current_dir(root)
        .output()
        .expect("run cargo metadata");
    assert!(
        output.status.success(),
        "cargo metadata failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse cargo metadata");
    metadata["packages"]
        .as_array()
        .expect("metadata packages array")
        .iter()
        .map(|package| {
            let name = package["name"].as_str().expect("package name").to_owned();
            let manifest = Path::new(package["manifest_path"].as_str().expect("manifest path"));
            let dir = manifest.parent().expect("manifest path has a parent");
            (name, dir.to_path_buf())
        })
        .collect()
}

fn published_crate_dirs(root: &Path) -> Vec<(String, PathBuf)> {
    let dirs = workspace_package_dirs(root);
    let names = published_crate_names(root);
    assert!(!names.is_empty(), "release-crates.json lists no crates");
    names
        .into_iter()
        .map(|name| {
            let dir = dirs
                .get(&name)
                .unwrap_or_else(|| panic!("release crate `{name}` is not a workspace package"))
                .clone();
            (name, dir)
        })
        .collect()
}

/// Says why `copy` is not a usable copy of `original`, or `None` if it is.
fn license_copy_problem(original: &Path, copy: &Path) -> Option<String> {
    let metadata = match fs::symlink_metadata(copy) {
        Ok(metadata) => metadata,
        Err(error) => return Some(format!("is missing ({error})")),
    };
    if metadata.file_type().is_symlink() {
        return Some("is a symlink; commit a copy of the root file instead".to_owned());
    }
    if !metadata.is_file() {
        return Some("is not a regular file".to_owned());
    }
    let expected =
        fs::read(original).unwrap_or_else(|error| panic!("read {}: {error}", original.display()));
    let actual = fs::read(copy).unwrap_or_else(|error| panic!("read {}: {error}", copy.display()));
    (actual != expected).then(|| "differs from the root file".to_owned())
}

#[test]
fn published_crates_carry_copies_of_the_workspace_licenses() {
    let root = repo_root();
    let mut problems = Vec::new();
    for (name, dir) in published_crate_dirs(root) {
        for file in WORKSPACE_LICENSE_FILES {
            if let Some(problem) = license_copy_problem(&root.join(file), &dir.join(file)) {
                problems.push(format!("{name}: {file} {problem}"));
            }
        }
    }
    assert!(
        problems.is_empty(),
        "every crate in release-crates.json must hold byte-identical copies of the root \
         {WORKSPACE_LICENSE_FILES:?}; copy them from the repository root:\n{}",
        problems.join("\n")
    );
}

#[test]
fn published_crate_packages_include_the_workspace_licenses() {
    let root = repo_root();
    let mut missing = Vec::new();
    for (name, _) in published_crate_dirs(root) {
        let output = Command::new("cargo")
            .args(["package", "--list", "--allow-dirty", "-p", &name])
            .current_dir(root)
            .output()
            .unwrap_or_else(|error| panic!("run cargo package --list -p {name}: {error}"));
        assert!(
            output.status.success(),
            "cargo package --list -p {name} failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let listing = String::from_utf8(output.stdout).expect("package listing is UTF-8");
        for file in WORKSPACE_LICENSE_FILES {
            if !listing.lines().any(|line| line == file) {
                missing.push(format!("{name}: {file}"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "`cargo package` must ship the workspace license files; add them to the crate's \
         `include` list:\n{}",
        missing.join("\n")
    );
}

#[test]
fn license_copy_check_rejects_missing_changed_and_non_file_copies() {
    let directory = std::env::temp_dir().join(format!(
        "j2k-license-copy-{}-{}",
        std::process::id(),
        NEXT_LICENSE_TEST_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(directory.join("not-a-file")).expect("create license test directory");
    let original = directory.join("LICENSE-MIT");
    fs::write(&original, "license text\n").expect("write original license");
    let identical = directory.join("identical");
    fs::write(&identical, "license text\n").expect("write identical copy");
    let changed = directory.join("changed");
    fs::write(&changed, "license text\r\n").expect("write changed copy");

    let identical_problem = license_copy_problem(&original, &identical);
    let changed_problem = license_copy_problem(&original, &changed);
    let missing_problem = license_copy_problem(&original, &directory.join("missing"));
    let directory_problem = license_copy_problem(&original, &directory.join("not-a-file"));
    fs::remove_dir_all(&directory).expect("remove license test directory");

    assert_eq!(identical_problem, None);
    assert!(changed_problem.is_some_and(|problem| problem.contains("differs")));
    assert!(missing_problem.is_some_and(|problem| problem.contains("missing")));
    assert!(directory_problem.is_some_and(|problem| problem.contains("not a regular file")));
}

#[cfg(unix)]
#[test]
fn license_copy_check_rejects_symlinks_to_the_root_file() {
    use std::os::unix::fs::symlink;

    let directory = std::env::temp_dir().join(format!(
        "j2k-license-symlink-{}-{}",
        std::process::id(),
        NEXT_LICENSE_TEST_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&directory).expect("create license test directory");
    let original = directory.join("LICENSE-MIT");
    fs::write(&original, "license text\n").expect("write original license");
    let linked = directory.join("linked");
    symlink(&original, &linked).expect("link license copy");

    let problem = license_copy_problem(&original, &linked);
    fs::remove_dir_all(&directory).expect("remove license test directory");

    assert!(
        problem.is_some_and(|problem| problem.contains("symlink")),
        "a symlink to identical text must still be rejected"
    );
}
