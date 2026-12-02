use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::json;

use super::{
    build_script_out_dirs, built_files, cuda_oxide_features, package_name, parse_mode, stale_files,
    write_committed, Mode, ModuleFiles,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "xtask-cuda-ptx-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn files(entries: &[(&str, &[u8])]) -> ModuleFiles {
    entries
        .iter()
        .map(|(name, bytes)| ((*name).to_string(), bytes.to_vec()))
        .collect()
}

#[test]
fn mode_defaults_to_check_and_rejects_conflicting_flags() {
    assert_eq!(parse_mode(std::iter::empty()), Ok(Some(Mode::Check)));
    assert_eq!(
        parse_mode(["--write".to_string()].into_iter()),
        Ok(Some(Mode::Write))
    );
    assert_eq!(
        parse_mode(["--sources-only".to_string()].into_iter()),
        Ok(Some(Mode::SourcesOnly))
    );
    assert_eq!(parse_mode(["--help".to_string()].into_iter()), Ok(None));
    assert!(parse_mode(["--write".to_string(), "--sources-only".to_string()].into_iter()).is_err());
    assert!(parse_mode(["--bogus".to_string()].into_iter()).is_err());
}

#[test]
fn package_names_come_from_either_package_id_form() {
    assert_eq!(
        package_name("path+file:///src/crates/j2k-cuda-runtime#0.15.0").as_deref(),
        Ok("j2k-cuda-runtime")
    );
    assert_eq!(
        package_name("path+file:///src/crates/runtime#j2k-cuda-runtime@0.15.0").as_deref(),
        Ok("j2k-cuda-runtime")
    );
    assert!(package_name("j2k-cuda-runtime 0.15.0").is_err());
}

#[test]
fn every_cuda_oxide_feature_of_the_ptx_crates_is_enabled() {
    let package = |name: &str, features: &[&str]| {
        let features: serde_json::Map<String, serde_json::Value> = features
            .iter()
            .map(|feature| ((*feature).to_string(), json!([])))
            .collect();
        json!({ "name": name, "features": features })
    };
    let metadata = json!({ "packages": [
        package("j2k-cuda-runtime", &["cuda-oxide", "cuda-oxide-copy-u8", "cuda-profiling"]),
        package("j2k-cuda-j2k-engine", &["cuda-oxide-j2k-idwt", "cuda-profiling"]),
        package("j2k-cuda-jpeg-engine", &["cuda-oxide-jpeg-decode"]),
        package("j2k-cuda-transcode-engine", &["cuda-oxide-transcode"]),
        package("j2k", &["cuda-oxide-unrelated"]),
    ]});

    assert_eq!(
        cuda_oxide_features(&metadata).expect("features"),
        [
            "j2k-cuda-runtime/cuda-oxide",
            "j2k-cuda-runtime/cuda-oxide-copy-u8",
            "j2k-cuda-j2k-engine/cuda-oxide-j2k-idwt",
            "j2k-cuda-jpeg-engine/cuda-oxide-jpeg-decode",
            "j2k-cuda-transcode-engine/cuda-oxide-transcode",
        ]
    );

    let missing = json!({ "packages": [package("j2k-cuda-runtime", &["cuda-oxide"])] });
    assert!(cuda_oxide_features(&missing).is_err());
}

#[test]
fn build_script_out_dirs_are_read_from_cargo_messages() {
    let messages = [
        json!({"reason": "compiler-artifact", "package_id": "path+file:///r/crates/j2k-cuda-runtime#0.15.0"}),
        json!({"reason": "build-script-executed", "package_id": "path+file:///r/crates/j2k-cuda-runtime#0.15.0", "out_dir": "/t/runtime/out"}),
        json!({"reason": "build-script-executed", "package_id": "registry+https://github.com/rust-lang/crates.io-index#libc@0.2.186", "out_dir": "/t/libc/out"}),
    ]
    .iter()
    .map(ToString::to_string)
    .chain(["warning: not json".to_string()])
    .collect::<Vec<_>>()
    .join("\n");

    let out_dirs = build_script_out_dirs(&messages).expect("parse messages");
    assert_eq!(out_dirs.len(), 1);
    assert_eq!(
        out_dirs.get("j2k-cuda-runtime"),
        Some(&PathBuf::from("/t/runtime/out"))
    );
}

#[test]
fn built_files_drop_the_trailing_nul_and_skip_ptx_in_sources_only_mode() {
    let dir = TempDir::new("built");
    fs::write(dir.0.join("cuda_oxide_copy_u8.ptx"), b".version 7.0\n\0").expect("write ptx");
    fs::write(
        dir.0.join("cuda_oxide_copy_u8.sources"),
        b"fnv1a64=1 arch=sm_80\n",
    )
    .expect("write digest");
    fs::write(dir.0.join("cuda_oxide_simt_prelude.rs"), b"// prelude\n").expect("write prelude");
    fs::create_dir_all(dir.0.join("cuda_oxide_copy_u8")).expect("staged project dir");

    assert_eq!(
        built_files(&dir.0, Mode::Check).expect("read built files"),
        files(&[
            ("cuda_oxide_copy_u8.ptx", b".version 7.0\n"),
            ("cuda_oxide_copy_u8.sources", b"fnv1a64=1 arch=sm_80\n"),
        ])
    );
    assert_eq!(
        built_files(&dir.0, Mode::SourcesOnly).expect("read built digests"),
        files(&[("cuda_oxide_copy_u8.sources", b"fnv1a64=1 arch=sm_80\n")])
    );
}

#[test]
fn stale_files_reports_changed_missing_and_leftover_modules() {
    let built = files(&[("a.ptx", b"new"), ("b.ptx", b"same"), ("c.ptx", b"added")]);
    let committed = files(&[("a.ptx", b"old"), ("b.ptx", b"same"), ("d.ptx", b"removed")]);

    assert_eq!(
        stale_files(&committed, &built),
        ["a.ptx", "c.ptx (missing)", "d.ptx (no longer built)"]
    );
    assert_eq!(stale_files(&built, &built), Vec::<String>::new());
}

#[test]
fn writing_replaces_generated_files_and_keeps_others() {
    let dir = TempDir::new("write");
    let ptx_dir = dir.0.join("ptx");
    fs::create_dir_all(&ptx_dir).expect("create ptx dir");
    fs::write(ptx_dir.join("old.ptx"), b"old").expect("write old module");
    fs::write(ptx_dir.join("old.sources"), b"old").expect("write old digest");
    fs::write(ptx_dir.join("README.md"), b"kept").expect("write unrelated file");
    let built = files(&[("new.ptx", b"ptx"), ("new.sources", b"digest")]);

    write_committed(&dir.0, &built).expect("write committed files");

    let mut names: Vec<String> = fs::read_dir(&ptx_dir)
        .expect("read ptx dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    assert_eq!(names, ["README.md", "new.ptx", "new.sources"]);
    assert_eq!(fs::read(ptx_dir.join("new.ptx")).expect("read"), b"ptx");
}
