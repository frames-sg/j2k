// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structural GitHub Actions policy with workflow YAML as the source of truth.

mod github_expression;
mod yaml;

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde_yaml_ng::{Mapping, Value};

use self::github_expression::{untrusted_event_run_tokens, value_contains_secret_reference};
use self::yaml::{
    display_key, is_numeric_zero, jobs, mapping_get, string_set, value_mapping, visit_mappings,
    workflow, workflows, Workflow,
};
use super::repo_root;

fn python_wheel_package_paths() -> BTreeSet<String> {
    let root = repo_root();
    let mut paths = BTreeSet::new();
    for (target, features) in [
        ("x86_64-unknown-linux-gnu", "extension-module"),
        ("aarch64-apple-darwin", "extension-module,metal"),
    ] {
        let output = Command::new("cargo")
            .args([
                "tree",
                "--color",
                "never",
                "--locked",
                "--depth",
                "workspace",
                "-p",
                "j2k-python",
                "--target",
                target,
                "--features",
                features,
                "-e",
                "normal,build",
                "--prefix",
                "none",
                "--format",
                "{p}",
            ])
            .current_dir(root)
            .output()
            .expect("resolve portable Python wheel Cargo tree");
        assert!(
            output.status.success(),
            "resolve {target} Python wheel Cargo tree: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        for line in String::from_utf8(output.stdout)
            .expect("Cargo tree output is UTF-8")
            .lines()
        {
            let path = line
                .trim_end_matches(" (*)")
                .split_once(" (")
                .and_then(|(_, path)| path.strip_suffix(')'))
                .expect("cargo tree workspace package has a local path");
            let relative = Path::new(path)
                .strip_prefix(root)
                .expect("workspace package is below the repository root")
                .to_str()
                .expect("workspace package path is UTF-8")
                .replace('\\', "/");
            paths.insert(format!("{relative}/**"));
        }
    }
    paths
}

#[test]
fn python_wheel_pr_paths_cover_portable_cargo_trees_and_external_fixtures() {
    let workflow = workflow("python-bindings.yml");
    let root = value_mapping(&workflow.document, &workflow.file_name);
    let triggers = mapping_get(root, "on")
        .and_then(Value::as_mapping)
        .expect("Python workflow triggers");
    let pull_request = mapping_get(triggers, "pull_request")
        .and_then(Value::as_mapping)
        .expect("Python pull_request trigger");
    let actual = string_set(
        mapping_get(pull_request, "paths").expect("Python pull_request paths"),
        "Python pull_request paths",
    );
    let mut required = python_wheel_package_paths();
    // The installed-wheel tests consume these files without a Cargo edge.
    required.insert("crates/j2k-test-support/**".to_owned());
    let missing = required.difference(&actual).collect::<Vec<_>>();
    assert!(
        missing.is_empty(),
        "Python wheel pull_request paths miss portable Cargo dependencies or fixtures: {missing:?}"
    );
}

#[test]
fn every_action_reference_is_pinned_to_a_forty_hex_sha() {
    let mut violations = Vec::new();
    for workflow in workflows() {
        visit_mappings(&workflow.document, &mut |mapping| {
            let Some(reference) = mapping_get(mapping, "uses").and_then(Value::as_str) else {
                return;
            };
            if reference.starts_with("./") || reference.starts_with("docker://") {
                return;
            }
            let pinned = reference.rsplit_once('@').is_some_and(|(_, revision)| {
                revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
            });
            if !pinned {
                violations.push(format!("{}: {reference}", workflow.file_name));
            }
        });
    }
    assert!(
        violations.is_empty(),
        "external actions must use a full forty-hex commit SHA:\n{}",
        violations.join("\n")
    );
}

#[test]
fn reusable_gpu_workflows_match_their_pinned_definitions() {
    for (caller, job) in [
        ("gpu-validation.yml", "run"),
        ("gpu-benchmarks.yml", "run"),
        ("full-validation.yml", "mac"),
        ("c-packages.yml", "mac"),
    ] {
        let caller = workflow(caller);
        let reference = caller.document["jobs"][job]["uses"]
            .as_str()
            .expect("immutable GPU workflow call");
        let (path, revision) = reference
            .strip_prefix("frames-sg/j2k/")
            .and_then(|value| value.rsplit_once('@'))
            .expect("same-repository pinned workflow");
        let pinned = std::process::Command::new("git")
            .args(["show", &format!("{revision}:{path}")])
            .current_dir(repo_root())
            .output()
            .expect("read pinned workflow definition");
        assert!(pinned.status.success(), "workflow pin must resolve locally");
        let candidate =
            std::fs::read(repo_root().join(path)).expect("candidate workflow definition");
        assert_eq!(pinned.stdout, candidate,
            "update the dispatcher pin and runner-group approval when changing trusted GPU instructions");
    }
}

#[test]
fn every_workflow_declares_default_permissions_including_contents_read() {
    let mut violations = Vec::new();
    for workflow in workflows() {
        let root = value_mapping(&workflow.document, &workflow.file_name);
        let contents = mapping_get(root, "permissions")
            .and_then(Value::as_mapping)
            .and_then(|permissions| mapping_get(permissions, "contents"))
            .and_then(Value::as_str);
        if contents != Some("read") {
            violations.push(workflow.file_name.clone());
        }
    }
    assert!(
        violations.is_empty(),
        "workflows missing top-level contents: read permission: {violations:?}"
    );
}

/// The one job in publish.yml with `contents: write`: it attaches the C packages
/// to a draft release after the approved crates.io publish, using only the
/// workflow token.
fn guarded_c_release_assets_job(workflow: &Workflow) -> &Mapping {
    let attach = &workflow.document["jobs"]["c-release-assets"];
    assert_eq!(
        attach["if"].as_str(),
        Some("${{ github.event_name == 'push' }}"),
        "only a release tag push attaches C packages"
    );
    let expected_needs: Value =
        serde_yaml_ng::from_str("[c-packages, publish]").expect("attach needs");
    assert_eq!(
        attach["needs"], expected_needs,
        "C packages are attached only after the approved crates.io publish"
    );
    let expected_permissions: Value =
        serde_yaml_ng::from_str("contents: write").expect("attach permissions");
    assert_eq!(attach["permissions"], expected_permissions);
    assert!(
        attach["environment"].is_null() && !value_contains_secret_reference(attach),
        "the attaching job uses only the workflow token"
    );
    for step in attach["steps"].as_sequence().expect("attach steps") {
        if step["uses"]
            .as_str()
            .is_some_and(|reference| reference.starts_with("actions/checkout@"))
        {
            assert_eq!(step["with"]["persist-credentials"].as_bool(), Some(false));
        }
    }
    value_mapping(attach, "C package attachment job")
}

#[test]
fn jobs_limit_write_permissions_to_guarded_exceptions() {
    let mut violations = Vec::new();
    for workflow in workflows() {
        let oidc_publisher = (workflow.file_name == "python-bindings.yml").then(|| {
            let publish = &workflow.document["jobs"]["publish"];
            assert_eq!(publish["environment"]["name"].as_str(), Some("pypi"));
            assert_eq!(
                publish["if"].as_str(),
                Some(concat!(
                    "${{ always() && github.repository == 'frames-sg/j2k' && ",
                    "github.event_name == 'workflow_dispatch' && ",
                    "github.ref == 'refs/heads/main' && github.actor == 'jcwal1516' && ",
                    "github.triggering_actor == 'jcwal1516' && inputs.publish && ",
                    "needs.cpu-wheel.result == 'success' && ",
                    "(needs.cuda.result == 'success' || needs.cuda.result == 'skipped') }}"
                ))
            );
            value_mapping(publish, "PyPI publish job")
        });
        let evidence_rerun = (workflow.file_name == "gpu-evidence-rerun.yml").then(|| {
            let expected_trigger: Value = serde_yaml_ng::from_str(
                "workflow_run: {workflows: [GPU validation], types: [completed]}",
            ).expect("GPU completion trigger");
            assert_eq!(workflow.document["on"], expected_trigger);
            let rerun = &workflow.document["jobs"]["rerun"];
            assert_eq!(rerun["if"].as_str(), Some(concat!(
                "${{ github.event.workflow_run.conclusion == 'success' && ",
                "github.event.workflow_run.event == 'workflow_dispatch' }}"
            )));
            let expected_permissions: Value = serde_yaml_ng::from_str(
                "actions: write\ncontents: read",
            ).expect("rerun permissions");
            assert_eq!(rerun["permissions"], expected_permissions);
            let steps = rerun["steps"].as_sequence().expect("rerun steps");
            assert_eq!(steps.len(), 2);
            assert!(steps[0]["uses"].as_str().expect("checkout action")
                .starts_with("actions/checkout@"));
            let expected_checkout: Value = serde_yaml_ng::from_str(
                "ref: ${{ github.workflow_sha }}\npersist-credentials: false\nsparse-checkout: scripts",
            ).expect("trusted workflow checkout");
            assert_eq!(steps[0]["with"], expected_checkout);
            assert_eq!(steps[1]["run"].as_str(), Some("python3 -m scripts.rerun_gpu_evidence"));
            value_mapping(rerun, "GPU evidence rerun job")
        });
        let release_assets =
            (workflow.file_name == "publish.yml").then(|| guarded_c_release_assets_job(workflow));
        visit_mappings(&workflow.document, &mut |mapping| {
            let Some(permissions) = mapping_get(mapping, "permissions") else {
                return;
            };
            if evidence_rerun.is_some_and(|rerun| std::ptr::eq(mapping, rerun)) {
                return;
            }
            if release_assets.is_some_and(|attach| std::ptr::eq(mapping, attach)) {
                return;
            }
            if oidc_publisher.is_some_and(|publish| std::ptr::eq(mapping, publish)) {
                let scopes = value_mapping(permissions, "PyPI publisher permissions");
                assert_eq!(scopes.len(), 1, "the publisher only needs an OIDC token");
                assert_eq!(
                    mapping_get(scopes, "id-token").and_then(Value::as_str),
                    Some("write")
                );
                return;
            }
            if permissions.as_str() == Some("write-all")
                || permissions.as_mapping().is_some_and(|scopes| {
                    scopes.values().any(|value| value.as_str() == Some("write"))
                })
            {
                violations.push(workflow.file_name.clone());
            }
        });
    }
    violations.sort();
    violations.dedup();
    assert!(
        violations.is_empty(),
        "write permissions are limited to guarded publishing and evidence reruns: {violations:?}"
    );
}

#[test]
fn every_downloaded_release_asset_is_checksum_verified() {
    let mut violations = Vec::new();
    for workflow in workflows() {
        visit_mappings(&workflow.document, &mut |mapping| {
            let Some(script) = mapping_get(mapping, "run").and_then(Value::as_str) else {
                return;
            };
            if script.contains("/releases/download/") && !script.contains("sha256sum -c") {
                violations.push(workflow.file_name.clone());
            }
        });
    }
    assert!(
        violations.is_empty(),
        "downloaded release assets need same-step SHA-256 verification: {violations:?}"
    );
}

#[test]
fn the_secret_scan_redacts_findings_and_scans_full_history() {
    let secret_scan = workflow("secret-scan.yml");
    let mut full_checkout = false;
    let mut fail_closed_scan = false;
    visit_mappings(&secret_scan.document, &mut |mapping| {
        if mapping_get(mapping, "uses")
            .and_then(Value::as_str)
            .is_some_and(|reference| reference.starts_with("actions/checkout@"))
        {
            full_checkout = mapping_get(mapping, "with")
                .and_then(Value::as_mapping)
                .and_then(|with| mapping_get(with, "fetch-depth"))
                .is_some_and(is_numeric_zero);
        }
        if let Some(script) = mapping_get(mapping, "run").and_then(Value::as_str) {
            if script.contains("gitleaks detect") {
                fail_closed_scan = script.contains("--source .") && script.contains("--redact");
            }
        }
    });
    assert!(
        full_checkout,
        "secret scan checkout must fetch full history"
    );
    assert!(
        fail_closed_scan,
        "secret scan must redact findings and scan the repository"
    );
}

#[test]
fn stable_api_job_fetches_release_tags() {
    let runner = workflow("mac-validation-runner.yml");
    let root = value_mapping(&runner.document, &runner.file_name);
    let stable_api = jobs(root, &runner.file_name)
        .get(Value::String("mac-full".to_owned()))
        .and_then(Value::as_mapping)
        .expect("stable-api job");
    let steps = mapping_get(stable_api, "steps")
        .and_then(Value::as_sequence)
        .expect("stable-api steps");
    let checkout = steps
        .iter()
        .filter_map(Value::as_mapping)
        .find(|step| {
            mapping_get(step, "uses")
                .and_then(Value::as_str)
                .is_some_and(|reference| reference.starts_with("actions/checkout@"))
        })
        .expect("stable-api checkout step");
    let fetches_full_history = mapping_get(checkout, "with")
        .and_then(Value::as_mapping)
        .and_then(|with| mapping_get(with, "fetch-depth"))
        .is_some_and(is_numeric_zero);

    assert!(
        fetches_full_history,
        "stable-api checkout must fetch release tags used by repo-lint and stable-api"
    );
}

#[test]
fn rust_quality_job_fetches_release_tags() {
    let ci = workflow("ci.yml");
    let root = value_mapping(&ci.document, &ci.file_name);
    let rust_quality = jobs(root, &ci.file_name)
        .get(Value::String("rust-quality".to_owned()))
        .and_then(Value::as_mapping)
        .expect("rust-quality job");
    let steps = mapping_get(rust_quality, "steps")
        .and_then(Value::as_sequence)
        .expect("rust-quality steps");
    let checkout = steps
        .iter()
        .filter_map(Value::as_mapping)
        .find(|step| {
            mapping_get(step, "uses")
                .and_then(Value::as_str)
                .is_some_and(|reference| reference.starts_with("actions/checkout@"))
        })
        .expect("rust-quality checkout step");
    let fetches_full_history = mapping_get(checkout, "with")
        .and_then(Value::as_mapping)
        .and_then(|with| mapping_get(with, "fetch-depth"))
        .is_some_and(is_numeric_zero);

    assert!(
        fetches_full_history,
        "rust-quality checkout must fetch release tags used by repo-lint"
    );
}

#[test]
fn pull_requests_review_the_public_api_before_merge() {
    // Full validation runs after merge, when an API change can no longer be blocked.
    let ci = workflow("ci.yml");
    let root = value_mapping(&ci.document, &ci.file_name);
    let jobs = jobs(root, &ci.file_name);
    let planner_outputs = jobs
        .get(Value::String("planner".to_owned()))
        .and_then(Value::as_mapping)
        .and_then(|planner| mapping_get(planner, "outputs"))
        .and_then(Value::as_mapping)
        .expect("planner outputs");
    assert_eq!(
        mapping_get(planner_outputs, "public_api").and_then(Value::as_str),
        Some("${{ steps.plan.outputs.public_api }}"),
        "the planner must export whether a PR can change the public API"
    );

    let public_api = jobs
        .get(Value::String("public-api".to_owned()))
        .and_then(Value::as_mapping)
        .expect("PR public-api job");
    assert_eq!(
        mapping_get(public_api, "if").and_then(Value::as_str),
        Some("${{ needs.planner.outputs.public_api == 'true' }}"),
        "the public API review must run whenever the planner says the API may change"
    );
    assert_eq!(
        mapping_get(public_api, "runs-on").and_then(Value::as_str),
        Some("macos-latest"),
        "published Metal baselines include macOS-gated public API"
    );
    let steps = mapping_get(public_api, "steps")
        .and_then(Value::as_sequence)
        .expect("public-api steps");
    let commands = steps
        .iter()
        .filter_map(Value::as_mapping)
        .filter_map(|step| mapping_get(step, "run").and_then(Value::as_str))
        .collect::<Vec<_>>();
    for command in ["cargo xtask stable-api", "cargo xtask semver"] {
        assert!(
            commands.contains(&command),
            "public-api must run `{command}`"
        );
    }
    let fetches_full_history = steps
        .iter()
        .filter_map(Value::as_mapping)
        .find(|step| {
            mapping_get(step, "uses")
                .and_then(Value::as_str)
                .is_some_and(|reference| reference.starts_with("actions/checkout@"))
        })
        .and_then(|checkout| mapping_get(checkout, "with"))
        .and_then(Value::as_mapping)
        .and_then(|with| mapping_get(with, "fetch-depth"))
        .is_some_and(is_numeric_zero);
    assert!(
        fetches_full_history,
        "public-api checkout must fetch release tags used by stable-api and semver"
    );
}

#[test]
fn manual_publish_dispatch_is_dry_run_only() {
    let publish = workflow("publish.yml");
    let root = value_mapping(&publish.document, &publish.file_name);
    let triggers = mapping_get(root, "on")
        .and_then(Value::as_mapping)
        .expect("publish workflow trigger mapping");
    assert!(
        mapping_get(triggers, "workflow_dispatch").is_some(),
        "publish workflow must keep its manual dry-run entry point"
    );
    let dry_run = mapping_get(root, "env")
        .and_then(Value::as_mapping)
        .and_then(|environment| mapping_get(environment, "DRY_RUN_ONLY"))
        .and_then(Value::as_str)
        .expect("publish DRY_RUN_ONLY expression");
    assert!(
        dry_run.contains("github.event_name == 'workflow_dispatch'"),
        "manual publish dispatch must set DRY_RUN_ONLY"
    );

    let publish_job = jobs(root, &publish.file_name)
        .get(Value::String("publish".to_owned()))
        .and_then(Value::as_mapping)
        .expect("publish job");
    let condition = mapping_get(publish_job, "if")
        .and_then(Value::as_str)
        .expect("publish job event guard");
    assert!(
        condition.contains("github.event_name == 'push'"),
        "the credentialed publish job must not run for workflow_dispatch"
    );
    let attach_condition = publish.document["jobs"]["c-release-assets"]["if"]
        .as_str()
        .expect("C package attachment event guard");
    assert!(
        attach_condition.contains("github.event_name == 'push'"),
        "a manual publish dispatch must not create a GitHub Release"
    );
}

#[test]
fn c_packages_are_a_secret_free_dry_run_or_a_called_release_step() {
    let c_packages = workflow("c-packages.yml");
    let triggers = c_packages.document["on"]
        .as_mapping()
        .expect("C packages triggers");
    let names = triggers
        .keys()
        .filter_map(Value::as_str)
        .collect::<BTreeSet<_>>();
    assert_eq!(
        names,
        BTreeSet::from(["workflow_call", "workflow_dispatch"]),
        "C packages run only as a manual dry run or from another workflow"
    );
    let root = value_mapping(&c_packages.document, &c_packages.file_name);
    for (name, job) in jobs(root, &c_packages.file_name) {
        assert!(
            job["environment"].is_null() && job["permissions"].is_null(),
            "C package job {} needs no environment or extra token scopes",
            display_key(name)
        );
    }
    assert!(!value_contains_secret_reference(&c_packages.document));

    for caller in ["publish.yml", "full-validation.yml"] {
        let call = &workflow(caller).document["jobs"]["c-packages"];
        assert_eq!(
            call["uses"].as_str(),
            Some("./.github/workflows/c-packages.yml"),
            "{caller} must build the C packages"
        );
        assert!(
            call["secrets"].is_null(),
            "{caller} must not pass secrets to C packages"
        );
    }
    let aggregate_needs = string_set(
        &workflow("full-validation.yml").document["jobs"]["release-candidate"]["needs"],
        "release candidate needs",
    );
    assert!(
        aggregate_needs.contains("c-packages"),
        "release candidates must package the C library on every platform before tagging"
    );
}

#[test]
fn every_job_that_reads_a_secret_declares_a_protected_environment() {
    let mut violations = Vec::new();
    for workflow in workflows() {
        let root = value_mapping(&workflow.document, &workflow.file_name);
        for (job_name, job) in jobs(root, &workflow.file_name) {
            if value_contains_secret_reference(job)
                && job
                    .as_mapping()
                    .and_then(|mapping| mapping_get(mapping, "environment"))
                    .is_none_or(Value::is_null)
            {
                violations.push(format!("{}:{}", workflow.file_name, display_key(job_name)));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "jobs reading secrets need a protected environment:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_workflow_uses_pull_request_target_or_interpolates_untrusted_event_fields() {
    let mut violations = Vec::new();
    for workflow in workflows() {
        let root = value_mapping(&workflow.document, &workflow.file_name);
        let triggers = mapping_get(root, "on")
            .and_then(Value::as_mapping)
            .unwrap_or_else(|| panic!("{} trigger mapping", workflow.file_name));
        if mapping_get(triggers, "pull_request_target").is_some() {
            violations.push(format!("{}: pull_request_target", workflow.file_name));
        }
        visit_mappings(&workflow.document, &mut |mapping| {
            let Some(script) = mapping_get(mapping, "run").and_then(Value::as_str) else {
                return;
            };
            for token in untrusted_event_run_tokens(script) {
                violations.push(format!("{}: {token}", workflow.file_name));
            }
        });
    }
    assert!(
        violations.is_empty(),
        "untrusted event text must not reach shell bodies:\n{}",
        violations.join("\n")
    );
}

#[test]
fn every_required_pr_gate_is_listed_in_the_aggregate_job_needs() {
    let ci = workflow("ci.yml");
    let root = value_mapping(&ci.document, &ci.file_name);
    let jobs = jobs(root, &ci.file_name);
    let aggregate_name = Value::String("pr-required-checks".to_owned());
    let aggregate = jobs
        .get(&aggregate_name)
        .and_then(Value::as_mapping)
        .expect("PR aggregate job");

    let mut expected = jobs
        .keys()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    expected.remove("pr-required-checks");
    let actual = string_set(
        mapping_get(aggregate, "needs").expect("PR aggregate needs"),
        "PR aggregate needs",
    );
    assert_eq!(
        actual, expected,
        "PR aggregate needs must cover every sibling gate"
    );
}

#[test]
fn local_reusable_workflow_references_resolve_to_files_in_this_repo() {
    let mut violations = Vec::new();
    for workflow in workflows() {
        visit_mappings(&workflow.document, &mut |mapping| {
            let Some(reference) = mapping_get(mapping, "uses").and_then(Value::as_str) else {
                return;
            };
            if !reference.starts_with("./.github/workflows/") {
                return;
            }
            let relative = reference.trim_start_matches("./");
            let path = PathBuf::from(relative);
            if path
                .components()
                .any(|component| matches!(component, Component::ParentDir))
            {
                violations.push(format!("{}: path escape {reference}", workflow.file_name));
                return;
            }
            let target = repo_root().join(&path);
            if !target.is_file() {
                violations.push(format!("{}: missing {reference}", workflow.file_name));
                return;
            }
            let Some(target_name) = target.file_name().and_then(|name| name.to_str()) else {
                violations.push(format!("{}: non-UTF-8 {reference}", workflow.file_name));
                return;
            };
            let target_workflow = yaml::workflow(target_name);
            let target_root = value_mapping(&target_workflow.document, &target_workflow.file_name);
            let callable = mapping_get(target_root, "on")
                .and_then(Value::as_mapping)
                .is_some_and(|triggers| mapping_get(triggers, "workflow_call").is_some());
            if !callable {
                violations.push(format!(
                    "{}: target is not reusable {reference}",
                    workflow.file_name
                ));
            }
        });
    }
    assert!(
        violations.is_empty(),
        "local reusable workflow references must resolve in-repo:\n{}",
        violations.join("\n")
    );
}
