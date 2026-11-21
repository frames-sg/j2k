use std::{ffi::OsString, fs, panic::catch_unwind, path::Path};

use super::{
    cargo_oxide_build_command, check_pinned_lockfile, codec_math_crate_path, compile_project,
    copy_file_as, fallback_codec_math_crate_path, j2k_types_crate_path, shared_crate_manifest,
    skip_project, source_digest, stage_project, BuildSettings, CudaOxideProject, SharedCrates,
    CODEC_MATH_MANIFEST_DIR_ENV, SHARED_CRATE_EDITION, SIMT_PRELUDE, STAGED_J2K_TYPES_PATH,
};

struct TestDir(std::path::PathBuf);

impl TestDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "j2k-cuda-build-support-{label}-{}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create test directory");
        Self(path)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct EnvironmentRestore {
    key: &'static str,
    previous: Option<OsString>,
}

impl EnvironmentRestore {
    fn set(key: &'static str, value: &Path) -> Self {
        let previous = std::env::var_os(key);
        std::env::set_var(key, value);
        Self { key, previous }
    }
}

impl Drop for EnvironmentRestore {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            std::env::set_var(self.key, previous);
        } else {
            std::env::remove_var(self.key);
        }
    }
}

#[test]
fn cargo_oxide_build_uses_the_staged_project_target_dir() {
    let project_dir = Path::new("/tmp/out/cuda_oxide_example");
    let command = cargo_oxide_build_command(project_dir, "sm_89");

    let target_dir = command
        .get_envs()
        .find(|(key, _)| *key == "CARGO_TARGET_DIR")
        .and_then(|(_, value)| value);
    assert_eq!(
        target_dir,
        Some(project_dir.join("target").as_os_str()),
        "nested device builds must not share the caller's target directory"
    );
    assert_eq!(command.get_current_dir(), Some(project_dir));
}

#[test]
fn required_cuda_oxide_skip_uses_explicit_error_path() {
    let outcome = catch_unwind(|| {
        skip_project(
            Path::new("unused.ptx"),
            true,
            "test CUDA-Oxide project",
            "required compiler is unavailable",
        )
    });

    let error = outcome
        .expect("required build failure must not panic")
        .expect_err("required build failure must return an error");
    assert_eq!(error.to_string(), "required compiler is unavailable");
}

#[test]
fn optional_cuda_oxide_skip_preserves_placeholder_ptx() {
    let dir = TestDir::new("placeholder");
    let output = dir.0.join("placeholder.ptx");

    assert!(
        !skip_project(&output, false, "test project", "not available")
            .expect("optional skip writes placeholder")
    );
    assert_eq!(
        fs::read(output).expect("read placeholder"),
        b".version 7.0\n.target sm_52\n.address_size 64\n\0"
    );
}

#[test]
fn template_staging_reports_source_context() {
    let dir = TestDir::new("missing-template");
    let source_dir = dir.0.join("source");
    let project_dir = dir.0.join("project");
    fs::create_dir_all(&source_dir).expect("create source directory");

    let error = copy_file_as(
        &source_dir,
        &project_dir,
        Path::new("missing.toml.in"),
        Path::new("Cargo.toml"),
    )
    .expect_err("missing template returns an error");
    assert!(error.to_string().contains("missing.toml.in"));
}

#[test]
fn packaged_codec_math_fallback_uses_the_versioned_extraction_directory() {
    let dir = TestDir::new("versioned-codec-math");
    let packaged = dir.0.join("packaged");
    let runtime = packaged.join("j2k-cuda-runtime-0.10.0");
    let codec_math = packaged.join("j2k-codec-math-0.10.0");
    fs::create_dir_all(&runtime).expect("create packaged runtime");
    fs::create_dir_all(&codec_math).expect("create packaged codec math");
    fs::write(
        codec_math.join("Cargo.toml"),
        "[package]\nname='j2k-codec-math'\n",
    )
    .expect("write codec math manifest");

    assert_eq!(
        fallback_codec_math_crate_path(&runtime, "0.10.0").expect("locate versioned codec math"),
        codec_math
    );
}

#[test]
fn packaged_codec_math_fallback_reports_both_missing_sibling_locations() {
    let dir = TestDir::new("missing-codec-math");
    let runtime = dir.0.join("j2k-cuda-runtime-0.10.0");
    fs::create_dir_all(&runtime).expect("create packaged runtime");

    let error = fallback_codec_math_crate_path(&runtime, "0.10.0")
        .expect_err("missing codec-math siblings must be rejected");
    let message = error.to_string();
    assert!(message.contains(dir.0.join("j2k-codec-math").to_string_lossy().as_ref()));
    assert!(message.contains(
        dir.0
            .join("j2k-codec-math-0.10.0")
            .to_string_lossy()
            .as_ref()
    ));
}

#[test]
fn explicit_codec_math_metadata_must_identify_a_crate_manifest() {
    let dir = TestDir::new("invalid-codec-math-metadata");
    let invalid_codec_math = dir.0.join("not-a-codec-math-crate");
    fs::create_dir_all(&invalid_codec_math).expect("create invalid codec-math directory");
    let _restore = EnvironmentRestore::set(CODEC_MATH_MANIFEST_DIR_ENV, &invalid_codec_math);

    let error = codec_math_crate_path(Path::new("unused-manifest"))
        .expect_err("metadata without a crate manifest must be rejected");
    assert!(error.to_string().contains(
        format!("{CODEC_MATH_MANIFEST_DIR_ENV} does not identify a j2k-codec-math crate").as_str()
    ));
    assert!(error
        .to_string()
        .contains(invalid_codec_math.to_string_lossy().as_ref()));
}

#[test]
fn packaged_j2k_types_lookup_reports_both_missing_sibling_locations() {
    let dir = TestDir::new("missing-j2k-types");
    let codec_math = dir.0.join("j2k-codec-math-0.10.0");
    fs::create_dir_all(&codec_math).expect("create packaged codec math");

    let error = j2k_types_crate_path(&codec_math, "0.10.0")
        .expect_err("missing j2k-types siblings must be rejected");
    let message = error.to_string();
    assert!(message.contains(dir.0.join("j2k-types").to_string_lossy().as_ref()));
    assert!(message.contains(dir.0.join("j2k-types-0.10.0").to_string_lossy().as_ref()));
}

fn write_file(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().expect("file has a parent")).expect("create parent");
    fs::write(path, contents).expect("write fixture file");
}

/// Writes a kernel project template and packaged-style shared crates under
/// `root`, the way a crates.io build sees them.
fn write_packaged_sources(root: &Path) -> (std::path::PathBuf, SharedCrates) {
    let registry = root.join("registry");
    let source_dir = registry.join("j2k-cuda-example-0.10.0/src/cuda_oxide_example");
    write_file(
        &source_dir.join("Cargo.toml.in"),
        "[package]\nname = \"host\"\n",
    );
    write_file(&source_dir.join("rust-toolchain.toml"), "[toolchain]\n");
    write_file(&source_dir.join("src/main.rs"), "fn main() {}\n");
    write_file(
        &source_dir.join("simt/Cargo.toml.in"),
        "[dependencies]\nj2k-codec-math = { path = \"__J2K_CODEC_MATH_PATH__\" }\n",
    );
    write_file(&source_dir.join("simt/src/main.rs"), "fn main() {}\n");
    write_file(&source_dir.join("simt/src/extra.rs"), "// extra\n");
    write_file(&source_dir.join("simt/Cargo.lock.in"), "version = 4\n");

    let codec_math = registry.join("j2k-codec-math-0.10.0");
    write_file(
        &codec_math.join("Cargo.toml"),
        "[package]\nname = \"j2k-codec-math\"\n[dependencies.j2k-types]\nversion = \"=0.10.0\"\n",
    );
    write_file(&codec_math.join("src/lib.rs"), "pub mod jpeg;\n");
    write_file(&codec_math.join("src/jpeg/idct.rs"), "// idct\n");
    write_file(&codec_math.join("generated/table.metal"), "// table\n");
    let j2k_types = registry.join("j2k-types-0.10.0");
    write_file(
        &j2k_types.join("Cargo.toml"),
        "[package]\nname = \"j2k-types\"\n",
    );
    write_file(&j2k_types.join("src/lib.rs"), "// types\n");
    (
        source_dir,
        SharedCrates {
            codec_math,
            j2k_types,
        },
    )
}

fn collect_tree(root: &Path) -> Vec<(String, Vec<u8>)> {
    fn walk(root: &Path, dir: &Path, files: &mut Vec<(String, Vec<u8>)>) {
        for entry in fs::read_dir(dir).expect("read staged directory") {
            let path = entry.expect("staged entry").path();
            if path.is_dir() {
                walk(root, &path, files);
            } else {
                let relative = path.strip_prefix(root).expect("relative path");
                files.push((
                    relative.to_string_lossy().into_owned(),
                    fs::read(&path).expect("read staged file"),
                ));
            }
        }
    }
    let mut files = Vec::new();
    walk(root, root, &mut files);
    files.sort();
    files
}

#[test]
fn staged_projects_are_identical_wherever_the_sources_live() {
    let dir = TestDir::new("path-independent-staging");
    let mut trees = Vec::new();
    for location in ["first", "a/much/longer/second/location"] {
        let root = dir.0.join(location);
        let (source_dir, shared_crates) = write_packaged_sources(&root);
        let project_dir = root.join("out/cuda_oxide_example");
        stage_project(
            &source_dir,
            &project_dir,
            &shared_crates,
            &["simt/src/extra.rs"],
        )
        .expect("stage project");

        let tree = collect_tree(&project_dir);
        for (path, bytes) in &tree {
            let text = String::from_utf8_lossy(bytes);
            assert!(
                !text.contains(dir.0.to_string_lossy().as_ref()),
                "staged {path} names an absolute source path: {text}"
            );
        }
        trees.push(tree);
    }

    assert_eq!(trees[0], trees[1]);
    let files: Vec<&str> = trees[0].iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(
        files,
        [
            "Cargo.toml",
            "rust-toolchain.toml",
            "simt/Cargo.lock",
            "simt/Cargo.toml",
            "simt/deps/j2k-codec-math/Cargo.toml",
            "simt/deps/j2k-codec-math/generated/table.metal",
            "simt/deps/j2k-codec-math/src/jpeg/idct.rs",
            "simt/deps/j2k-codec-math/src/lib.rs",
            "simt/deps/j2k-types/Cargo.toml",
            "simt/deps/j2k-types/src/lib.rs",
            "simt/src/extra.rs",
            "simt/src/main.rs",
            "src/main.rs",
        ]
    );
    let device_manifest = &trees[0][3].1;
    assert_eq!(
        String::from_utf8_lossy(device_manifest),
        "[dependencies]\nj2k-codec-math = { path = \"deps/j2k-codec-math\" }\n"
    );
}

#[test]
fn restaging_removes_files_left_by_an_earlier_build_but_keeps_its_target_dir() {
    let dir = TestDir::new("restaging");
    let (source_dir, shared_crates) = write_packaged_sources(&dir.0);
    let project_dir = dir.0.join("out/cuda_oxide_example");
    // An earlier build script wrote a dependency patch with absolute paths.
    write_file(
        &project_dir.join(".cargo/config.toml"),
        "[patch.crates-io]\n",
    );
    write_file(&project_dir.join("simt/src/removed.rs"), "// gone\n");
    write_file(&project_dir.join("target/release/cached"), "cache\n");

    stage_project(&source_dir, &project_dir, &shared_crates, &[]).expect("stage project");

    assert!(!project_dir.join(".cargo").exists());
    assert!(!project_dir.join("simt/src/removed.rs").exists());
    assert!(project_dir.join("target/release/cached").is_file());
}

#[test]
fn staged_shared_crate_manifests_match_the_workspace_crates() {
    let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory");
    let workspace_manifest =
        fs::read_to_string(crates_dir.join("../Cargo.toml")).expect("read workspace manifest");
    let workspace_edition = workspace_manifest
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once('=')?;
            (key.trim() == "edition").then(|| value.trim().trim_matches('"').to_string())
        })
        .expect("workspace manifest sets an edition");
    assert_eq!(
        SHARED_CRATE_EDITION, workspace_edition,
        "update SHARED_CRATE_EDITION in staging.rs to the workspace edition"
    );

    // The staged manifests carry only the dependency edge between the two
    // crates. A new dependency must be added to `stage_shared_crates` too.
    for (crate_name, expected_dependencies) in [
        ("j2k-codec-math", &["j2k-types"][..]),
        ("j2k-types", &[][..]),
    ] {
        let manifest = fs::read_to_string(crates_dir.join(crate_name).join("Cargo.toml"))
            .expect("read shared crate manifest");
        assert!(
            manifest.contains("edition.workspace = true"),
            "{crate_name} must inherit the workspace edition"
        );
        assert!(
            !manifest.contains("[features]"),
            "{crate_name} gained features that the staged manifest doesn't declare"
        );
        let dependencies: Vec<&str> = manifest
            .split("[dependencies]")
            .nth(1)
            .expect("manifest has a dependencies table")
            .lines()
            .take_while(|line| !line.starts_with('['))
            .filter_map(|line| line.split_once('=').map(|(name, _)| name.trim()))
            .collect();
        assert_eq!(
            dependencies, expected_dependencies,
            "{crate_name} dependencies"
        );
    }
    assert!(shared_crate_manifest("j2k-types", "").contains("edition = \"2021\""));
    assert_eq!(STAGED_J2K_TYPES_PATH, "deps/j2k-types");
}

const PLACEHOLDER_PTX: &[u8] = b".version 7.0\n.target sm_52\n.address_size 64\n\0";
const EXAMPLE_PROJECT: CudaOxideProject = CudaOxideProject {
    feature_env: "CARGO_FEATURE_UNUSED_TEST_PROJECT",
    source_dir: "src/cuda_oxide_example",
    output_name: "cuda_oxide_example.ptx",
    artifact_name: "unused-artifact.ptx",
    display_name: "test CUDA-Oxide project",
    extra_sources: &["simt/src/extra.rs"],
    built_cfg: "test_cuda_oxide_built",
};

/// A packaged engine crate and its `OUT_DIR`, built on a host that can't run
/// cargo-oxide, so every result comes from prebuilt or placeholder PTX.
struct NonLinuxBuild {
    _dir: TestDir,
    manifest_dir: std::path::PathBuf,
    out_dir: std::path::PathBuf,
    shared_crates: SharedCrates,
}

impl NonLinuxBuild {
    fn new(label: &str) -> Self {
        let dir = TestDir::new(label);
        let (source_dir, shared_crates) = write_packaged_sources(&dir.0);
        let manifest_dir = source_dir
            .parent()
            .and_then(Path::parent)
            .expect("engine crate directory")
            .to_path_buf();
        let out_dir = dir.0.join("out");
        fs::create_dir_all(&out_dir).expect("create OUT_DIR");
        Self {
            _dir: dir,
            manifest_dir,
            out_dir,
            shared_crates,
        }
    }

    fn compile(&self, arch: &str, rebuild: bool, require: bool) -> std::io::Result<bool> {
        let settings = BuildSettings {
            arch: arch.to_string(),
            rebuild,
            require_cuda_oxide: require,
        };
        compile_project(
            &self.manifest_dir,
            &self.out_dir,
            "aarch64-apple-darwin",
            &self.shared_crates,
            EXAMPLE_PROJECT,
            &settings,
        )
    }

    fn output(&self) -> Vec<u8> {
        fs::read(self.out_dir.join(EXAMPLE_PROJECT.output_name)).expect("read output PTX")
    }

    fn recorded_digest(&self) -> String {
        fs::read_to_string(self.out_dir.join("cuda_oxide_example.sources"))
            .expect("read OUT_DIR digest")
    }

    /// Ships `ptx` as the crate's prebuilt PTX, recorded against the sources
    /// as staged now.
    fn ship_prebuilt(&self, ptx: &[u8]) {
        self.compile("sm_80", false, false).expect("stage once");
        let directory = self.manifest_dir.join("ptx");
        fs::create_dir_all(&directory).expect("create ptx dir");
        fs::write(directory.join("cuda_oxide_example.ptx"), ptx).expect("write prebuilt PTX");
        fs::write(
            directory.join("cuda_oxide_example.sources"),
            self.recorded_digest(),
        )
        .expect("write prebuilt digest");
    }
}

#[test]
fn non_linux_build_without_prebuilt_ptx_writes_the_placeholder_and_a_digest() {
    let build = NonLinuxBuild::new("non-linux-placeholder");

    assert!(!build
        .compile("sm_80", false, false)
        .expect("optional non-Linux build writes a placeholder"));
    assert_eq!(build.output(), PLACEHOLDER_PTX);
    let digest = build.recorded_digest();
    assert!(digest.starts_with("fnv1a64=") && digest.ends_with(" arch=sm_80\n"));

    let error = build
        .compile("sm_80", false, true)
        .expect_err("a required build without PTX is an error");
    assert!(error.to_string().contains("requires a Linux host"));
}

#[test]
fn fresh_prebuilt_ptx_is_used_without_cargo_oxide() {
    let build = NonLinuxBuild::new("fresh-prebuilt");
    build.ship_prebuilt(b".version 7.0\n.target sm_80\n");

    assert!(build
        .compile("sm_80", false, true)
        .expect("fresh prebuilt PTX satisfies a required build"));
    assert_eq!(build.output(), b".version 7.0\n.target sm_80\n\0");
}

#[test]
fn prebuilt_ptx_is_not_used_after_its_sources_change() {
    let build = NonLinuxBuild::new("stale-prebuilt");
    build.ship_prebuilt(b".version 7.0\n.target sm_80\n");
    let shipped_digest = build.recorded_digest();
    fs::write(
        build
            .manifest_dir
            .join("src/cuda_oxide_example/simt/src/extra.rs"),
        "// edited kernel\n",
    )
    .expect("edit kernel source");

    assert!(build
        .compile("sm_80", false, true)
        .expect_err("stale PTX must not satisfy a required build")
        .to_string()
        .contains("requires a Linux host"));
    assert_ne!(build.recorded_digest(), shipped_digest);
    assert!(!build.compile("sm_80", false, false).expect("placeholder"));
    assert_eq!(build.output(), PLACEHOLDER_PTX);
}

#[test]
fn prebuilt_ptx_without_a_digest_is_not_used() {
    let build = NonLinuxBuild::new("undigested-prebuilt");
    build.ship_prebuilt(b".version 7.0\n.target sm_80\n");
    fs::remove_file(build.manifest_dir.join("ptx/cuda_oxide_example.sources"))
        .expect("remove digest");

    assert!(!build.compile("sm_80", false, false).expect("placeholder"));
    assert_eq!(build.output(), PLACEHOLDER_PTX);
}

#[test]
fn rebuild_requests_and_other_architectures_bypass_prebuilt_ptx() {
    let build = NonLinuxBuild::new("bypass-prebuilt");
    build.ship_prebuilt(b".version 7.0\n.target sm_80\n");

    assert!(!build.compile("sm_80", true, false).expect("placeholder"));
    assert_eq!(build.output(), PLACEHOLDER_PTX);
    assert!(!build.compile("sm_89", false, false).expect("placeholder"));
    assert_eq!(build.output(), PLACEHOLDER_PTX);
    assert!(build.recorded_digest().ends_with(" arch=sm_89\n"));
}

#[test]
fn source_digests_match_across_locations_and_track_the_architecture() {
    let dir = TestDir::new("digest-locations");
    let mut digests = Vec::new();
    for location in ["one", "two/nested/deeper"] {
        let root = dir.0.join(location);
        let (source_dir, shared_crates) = write_packaged_sources(&root);
        let project_dir = root.join("out/cuda_oxide_example");
        stage_project(
            &source_dir,
            &project_dir,
            &shared_crates,
            &["simt/src/extra.rs"],
        )
        .expect("stage project");
        // A device build's cache must not change the digest.
        write_file(&project_dir.join("target/release/cache"), "cache\n");
        digests.push(
            source_digest(&project_dir, SIMT_PRELUDE, "sm_80").expect("digest staged project"),
        );
        assert_ne!(
            source_digest(&project_dir, SIMT_PRELUDE, "sm_89").expect("digest"),
            digests[digests.len() - 1]
        );
    }
    assert_eq!(digests[0], digests[1]);
}

#[test]
fn prebuilt_ptx_is_not_used_after_the_pinned_lockfile_changes() {
    let build = NonLinuxBuild::new("relocked-prebuilt");
    build.ship_prebuilt(b".version 7.0\n.target sm_80\n");
    fs::write(
        build
            .manifest_dir
            .join("src/cuda_oxide_example/simt/Cargo.lock.in"),
        "version = 4\n# updated dependencies\n",
    )
    .expect("edit pinned lockfile");

    assert!(!build.compile("sm_80", false, false).expect("placeholder"));
    assert_eq!(build.output(), PLACEHOLDER_PTX);
}

#[test]
fn a_build_that_rewrites_the_pinned_lockfile_is_rejected() {
    let dir = TestDir::new("pinned-lockfile");
    let lockfile = dir.0.join("Cargo.lock");
    fs::write(&lockfile, "version = 4\n").expect("write lockfile");

    assert_eq!(
        check_pinned_lockfile(&lockfile, b"version = 4\n", EXAMPLE_PROJECT),
        Ok(())
    );
    let error = check_pinned_lockfile(&lockfile, b"version = 3\n", EXAMPLE_PROJECT)
        .expect_err("a rewritten lockfile is an error");
    assert!(error.contains("changed its pinned dependencies"));
    assert!(error.contains("src/cuda_oxide_example/simt/Cargo.lock.in"));
}
