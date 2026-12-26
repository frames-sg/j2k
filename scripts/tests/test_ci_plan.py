# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

from pathlib import Path
import unittest

from scripts import ci_plan


def metadata() -> dict[str, object]:
    def package(
        name: str,
        dependencies: list[str],
        *,
        published: bool = True,
        dev_dependencies: tuple[str, ...] = (),
    ) -> dict[str, object]:
        return {
            "name": name,
            "manifest_path": f"/repo/crates/{name}/Cargo.toml",
            # Cargo metadata reports `publish = false` as an empty registry list.
            "publish": None if published else [],
            "dependencies": [
                {"name": dependency, "kind": None, "target": None}
                for dependency in dependencies
            ]
            + [
                {"name": dependency, "kind": "dev", "target": None}
                for dependency in dev_dependencies
            ],
        }

    return {
        "workspace_root": "/repo",
        "packages": [
            package("j2k-core", [], dev_dependencies=("j2k-test-support",)),
            package("j2k-profile", []),
            package("j2k-cuda-runtime", ["j2k-core", "j2k-profile"]),
            package("j2k-jpeg-cuda", ["j2k-cuda-runtime", "j2k-core"]),
            package("j2k-cuda", ["j2k-cuda-runtime", "j2k-core"]),
            package("j2k-transcode-cuda", ["j2k-cuda-runtime", "j2k-core"]),
            package("j2k-metal-support", ["j2k-core"]),
            package("j2k-jpeg-metal", ["j2k-metal-support", "j2k-core"]),
            package("j2k-metal", ["j2k-metal-support", "j2k-core", "j2k-profile"]),
            package("j2k-transcode-metal", ["j2k-metal-support", "j2k-core"]),
            package("j2k-ml", ["j2k-cuda", "j2k-metal"]),
            package("j2k-python", ["j2k-core", "j2k-cuda"], published=False),
            package("j2k-cli", ["j2k-core"]),
            package("j2k", ["j2k-core", "j2k-profile"]),
            package(
                "j2k-c",
                ["j2k"],
                published=False,
                dev_dependencies=("j2k-test-support",),
            ),
            package("j2k-test-support", ["j2k-core"], published=False),
            package("j2k-compare", ["j2k-core"], published=False),
        ],
    }


def workflow(name: str) -> str:
    root = Path(__file__).resolve().parents[2]
    return (root / ".github/workflows" / name).read_text(encoding="utf-8")


class DiffParserTests(unittest.TestCase):
    def test_name_status_parser_keeps_both_rename_paths_and_deletions(self) -> None:
        raw = (
            b"R100\0crates/j2k-cuda/src/old.rs\0"
            b"crates/j2k-metal/src/new.rs\0"
            b"D\0scripts/removed.py\0M\0docs/guide.md\0"
        )

        self.assertEqual(
            ci_plan.parse_name_status(raw),
            (
                "crates/j2k-cuda/src/old.rs",
                "crates/j2k-metal/src/new.rs",
                "scripts/removed.py",
                "docs/guide.md",
            ),
        )

    def test_name_status_parser_rejects_truncated_or_unsafe_records(self) -> None:
        for raw in (
            b"R100\0old.rs\0",
            b"M\0../outside\0",
            b"M\0/absolute\0",
            b"X\0path\0",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ci_plan.PlanError):
                    ci_plan.parse_name_status(raw)


class ClassificationTests(unittest.TestCase):
    def classify(self, *paths: str) -> ci_plan.Plan:
        return ci_plan.classify_paths(paths, metadata())

    def test_cuda_and_metal_crates_are_isolated(self) -> None:
        cuda = self.classify("crates/j2k-cuda/src/lib.rs")
        metal = self.classify("crates/j2k-metal/src/lib.rs")

        self.assertTrue(cuda.rust)
        self.assertTrue(cuda.cuda)
        self.assertFalse(cuda.metal)
        self.assertTrue(metal.rust)
        self.assertTrue(metal.metal)
        self.assertFalse(metal.cuda)

    def test_shared_dependency_and_ml_changes_require_both_lanes(self) -> None:
        for path in (
            "crates/j2k-core/src/lib.rs",
            "crates/j2k-profile/src/lib.rs",
            "crates/j2k-ml/src/lib.rs",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.cuda)
                self.assertTrue(plan.metal)

    def test_pytorch_adapter_requires_cuda_validation(self) -> None:
        plan = self.classify("crates/j2k-python/src/cuda.rs")
        self.assertTrue(plan.rust)
        self.assertTrue(plan.cuda)
        self.assertFalse(plan.metal)

    def test_docs_only_change_stays_cheap(self) -> None:
        for path in (
            ".github/pull_request_template.md",
            "AGENTS.md",
            "CLAUDE.md",
            "book/decoding.md",
            "book/SUMMARY.md",
            "book/book.toml",
            "contributor-book/architecture.md",
            "docs/index.html",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.docs)
                self.assertFalse(plan.rust)
                self.assertFalse(plan.cuda)
                self.assertFalse(plan.metal)
                self.assertFalse(plan.metal_compile)
                self.assertFalse(plan.public_api)

    def test_markdown_beside_code_is_documentation(self) -> None:
        for path in (
            "crates/j2k-metal/README.md",
            "crates/j2k-cuda/README.md",
            "crates/j2k-c/docs/api.md",
            "crates/j2k-native/fixtures/htj2k/README.md",
            "crates/j2k-cuda/tests/fixtures/htj2k/README.md",
            "corpus/README.md",
            "corpus/j2k-conformance/README.md",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.docs)
                self.assertFalse(plan.rust)
                self.assertFalse(plan.cuda)
                self.assertFalse(plan.metal)
                self.assertFalse(plan.metal_compile)
                self.assertFalse(plan.public_api)
                self.assertFalse(plan.c_api)

    def test_markdown_that_code_or_release_checks_consume_stays_code(self) -> None:
        for path in (
            "xtask/src/adoption_report/golden/minimal-diagnostic-report.md",
            "crates/j2k-ml/src/notes.md",
            "xtask/release-evidence/cuda-waiver-0.13.0.md",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.rust)
                self.assertTrue(plan.cuda)
                self.assertTrue(plan.metal)

    def test_markdown_next_to_a_code_change_does_not_hide_it(self) -> None:
        plan = ci_plan.classify_paths(
            ("crates/j2k-metal/README.md", "crates/j2k-metal/src/lib.rs"), metadata()
        )

        self.assertTrue(plan.docs)
        self.assertTrue(plan.rust)
        self.assertTrue(plan.metal)

    def test_published_crate_changes_require_public_api_review(self) -> None:
        for path in (
            "crates/j2k-core/src/lib.rs",
            "crates/j2k-cuda/src/lib.rs",
            "crates/j2k-metal/Cargo.toml",
        ):
            with self.subTest(path=path):
                self.assertTrue(self.classify(path).public_api)

    def test_unpublished_and_dev_only_crates_skip_public_api_review(self) -> None:
        for path in (
            "crates/j2k-compare/src/main.rs",
            "crates/j2k-test-support/src/lib.rs",
            "crates/j2k-python/src/lib.rs",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.rust)
                self.assertFalse(plan.public_api)

    def test_unpublished_dependency_of_a_published_crate_requires_public_api_review(
        self,
    ) -> None:
        fixture = metadata()
        packages = fixture["packages"]
        assert isinstance(packages, list)
        for package in packages:
            if package["name"] == "j2k-profile":
                package["publish"] = []

        plan = ci_plan.classify_paths(("crates/j2k-profile/src/lib.rs",), fixture)

        self.assertTrue(plan.public_api)

    def test_missing_publish_metadata_requires_public_api_review(self) -> None:
        fixture = metadata()
        packages = fixture["packages"]
        assert isinstance(packages, list)
        for package in packages:
            if package["name"] == "j2k-compare":
                del package["publish"]

        plan = ci_plan.classify_paths(("crates/j2k-compare/src/main.rs",), fixture)

        self.assertTrue(plan.public_api)

    def test_unknown_top_level_documentation_folder_fails_closed(self) -> None:
        plan = self.classify("engineering/notes.md")

        self.assertFalse(plan.docs)
        self.assertTrue(plan.rust)
        self.assertTrue(plan.cuda)
        self.assertTrue(plan.metal)
        self.assertTrue(plan.metal_compile)

    def test_machine_readable_api_evidence_requires_fail_closed_quality_lanes(self) -> None:
        for path in (
            "xtask/api/stable-api-1.0.public-api.txt",
            "xtask/api/stable-api-1.0.implementation-public-api.txt",
            "xtask/release-evidence/public-api/public-api-review-0.8.1.yml",
            "xtask/release-evidence/public-api/reviewed-public-api-diff-0.8.1.md",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.docs)
                self.assertTrue(plan.rust)
                self.assertTrue(plan.cuda)
                self.assertTrue(plan.metal)
                self.assertTrue(plan.metal_compile)
                self.assertTrue(plan.public_api)

    def test_root_metadata_unknown_infrastructure_and_planner_fail_closed(self) -> None:
        for path in (
            "Cargo.lock",
            ".cargo/config.toml",
            "build-support/unknown-tool.cfg",
            "scripts/ci_plan.py",
            "xtask/src/semver.rs",
            "crates/unknown-crate/src/lib.rs",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.rust)
                self.assertTrue(plan.cuda)
                self.assertTrue(plan.metal)
                self.assertTrue(plan.metal_compile)
                self.assertTrue(plan.public_api)
                self.assertTrue(plan.c_api)

    def test_c_api_runs_for_its_crate_and_the_codec_it_links(self) -> None:
        for path in (
            "crates/j2k-c/include/j2k.h",
            "crates/j2k-c/native/tests/consumer.c",
            "crates/j2k/src/lib.rs",
            "crates/j2k-core/src/lib.rs",
            "crates/j2k-test-support/src/lib.rs",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.rust)
                self.assertTrue(plan.c_api)

        for path in (
            "crates/j2k-c/scripts/package.py",
            "crates/j2k-c/scripts/test_package.py",
            "crates/j2k-c/cmake/J2KConfig.cmake.in",
            "crates/j2k-c/native/examples/CMakeLists.txt",
            ".github/workflows/c-packages.yml",
            "scripts/c_release_assets.py",
        ):
            with self.subTest(path=path):
                plan = self.classify(path)
                self.assertTrue(plan.rust)
                self.assertTrue(plan.c_api)

        library = self.classify("crates/j2k-c/src/ffi.rs")
        self.assertFalse(library.public_api)
        self.assertFalse(library.cuda)
        self.assertFalse(library.metal)

    def test_c_api_skips_unrelated_crates_and_docs(self) -> None:
        for path in (
            "crates/j2k-metal/src/lib.rs",
            "crates/j2k-cuda/src/lib.rs",
            "crates/j2k-python/src/lib.rs",
            "contributor-book/architecture.md",
            ".github/CODEOWNERS",
        ):
            with self.subTest(path=path):
                self.assertFalse(self.classify(path).c_api)

    def test_repository_metadata_stays_out_of_public_api_review(self) -> None:
        plan = self.classify(".github/CODEOWNERS")

        self.assertTrue(plan.rust)
        self.assertFalse(plan.public_api)


class OwnMacTests(unittest.TestCase):
    def plan(self, *paths: str) -> ci_plan.Plan:
        return ci_plan.with_own_mac(ci_plan.classify_paths(paths, metadata()))

    def test_the_own_mac_replaces_every_hosted_mac_job(self) -> None:
        for path in ("crates/j2k-core/src/lib.rs", ".github/workflows/ci.yml"):
            with self.subTest(path=path):
                expectations = self.plan(path).expectations()
                self.assertTrue(expectations["mac-checks"])
                self.assertTrue(expectations["rust-quality"])
                self.assertFalse(expectations["metal-compile"])
                self.assertFalse(expectations["public-api"])

    def test_python_changes_need_the_mac_for_the_wheel(self) -> None:
        self.assertTrue(self.plan("crates/j2k-python/src/lib.rs").mac_checks)

    def test_documentation_needs_no_mac(self) -> None:
        self.assertFalse(self.plan("book/gpu.md").mac_checks)
        self.assertFalse(self.plan("crates/j2k-python/README.md").mac_checks)

    def test_other_pull_requests_keep_the_hosted_mac_jobs(self) -> None:
        plan = ci_plan.classify_paths(["crates/j2k-core/src/lib.rs"], metadata())
        self.assertFalse(plan.mac_checks)
        self.assertTrue(plan.metal_compile)
        self.assertTrue(plan.public_api)

    def test_the_aggregate_fails_without_the_mac_result(self) -> None:
        expectations = self.plan("crates/j2k-core/src/lib.rs").expectations()
        results = {
            job: {"result": "success" if required else "skipped"}
            for job, required in expectations.items()
        }
        ci_plan.validate_aggregate(expectations, results)
        for result in ("failure", "skipped", "cancelled"):
            with self.subTest(result=result):
                with self.assertRaisesRegex(ci_plan.PlanError, "mac-checks"):
                    ci_plan.validate_aggregate(
                        expectations, {**results, "mac-checks": {"result": result}}
                    )

    def test_only_the_maintainers_branches_in_this_repository_use_the_own_mac(self) -> None:
        for name in ("ci.yml", "python-bindings.yml"):
            with self.subTest(name=name):
                self.assertIn(
                    "github.event.pull_request.head.repo.full_name == github.repository "
                    "&& github.event.pull_request.user.login == 'jcwal1516'",
                    " ".join(workflow(name).split()),
                )

    def test_the_own_mac_runs_the_hosted_commands_and_versions(self) -> None:
        runner = " ".join(workflow("gpu-validation-runner.yml").replace("\\\n", " ").split())
        for hosted, shared in (
            ("ci.yml", (
                "cargo xtask metal-compile --mode quick",
                "cargo xtask stable-api",
                "cargo xtask semver",
                "cargo install cargo-semver-checks --version 0.51.0 --locked",
                "cargo install cargo-public-api --version 0.52.0 --locked",
                "cargo test -p j2k-c --locked",
                "python3 crates/j2k-c/scripts/package.py --output dist/j2k-c",
                "bash crates/j2k-c/scripts/check_package.sh",
            )),
            ("python-bindings.yml", (
                "'numpy>=2,<3'",
                "torch==2.12.1",
                "--locked --release --manifest-path crates/j2k-python/Cargo.toml"
                " --out target/python-wheels --compatibility pypi",
                "python -m unittest discover -s crates/j2k-python/tests -v",
            )),
        ):
            for command in shared:
                with self.subTest(command=command):
                    self.assertIn(command, " ".join(workflow(hosted).split()))
                    self.assertIn(command, runner)

    def test_the_cuda_wheel_check_replaces_an_installed_wheel(self) -> None:
        # The runner keeps its Python between jobs, and pip skips an installed j2k.
        self.assertIn(
            "python -m pip install --force-reinstall --no-deps --no-index"
            " --find-links target/python-cuda-wheels j2k",
            workflow("python-bindings.yml"),
        )

    def test_the_own_mac_builds_the_c_package_as_the_hosted_job_does(self) -> None:
        def commands(name: str) -> str:
            text = workflow(name).replace("\\\n", " ")
            for python in ("\"${RUNNER_TEMP}/python/bin/python\"", "python "):
                text = text.replace(python, " ")
            return " ".join(text.split())

        for command in (
            'crates/j2k-c/scripts/package.py --name "${PACKAGE}" --archive tar.gz',
            'crates/j2k-c/scripts/test_package.py "${RUNNER_TEMP}/download/${PACKAGE}.tar.gz"'
            ' --fixture "${RUNNER_TEMP}/fixture/fixture.j2c"'
            ' --work "${RUNNER_TEMP}/consumer" --max-macos 11.0',
            'MACOSX_DEPLOYMENT_TARGET: "11.0"',
        ):
            for name in ("c-packages.yml", "mac-validation-runner.yml"):
                with self.subTest(name=name, command=command):
                    self.assertIn(command, commands(name))


class AggregateTests(unittest.TestCase):
    def test_required_jobs_must_succeed_and_optional_jobs_may_skip(self) -> None:
        ci_plan.validate_aggregate(
            {"rust-quality": True, "docs": False, "metal-compile": False, "public-api": False, "c-api": False, "mac-checks": False},
            {
                "planner": {"result": "success"},
                "gpu-evidence": {"result": "success"},
                "rust-quality": {"result": "success"},
                "docs": {"result": "skipped"},
                "metal-compile": {"result": "skipped"},
                "public-api": {"result": "skipped"},
                "c-api": {"result": "skipped"},
                "mac-checks": {"result": "skipped"},
            },
            always_required=("planner", "gpu-evidence"),
        )

    def test_planned_public_api_review_cannot_be_skipped(self) -> None:
        with self.assertRaisesRegex(ci_plan.PlanError, "public-api"):
            ci_plan.validate_aggregate(
                {"rust-quality": True, "docs": False, "metal-compile": False, "public-api": True, "c-api": False, "mac-checks": False},
                {
                    "rust-quality": {"result": "success"},
                    "docs": {"result": "skipped"},
                    "metal-compile": {"result": "skipped"},
                    "public-api": {"result": "skipped"},
                    "c-api": {"result": "skipped"},
                    "mac-checks": {"result": "skipped"},
                },
            )

    def test_expectation_map_must_name_every_conditional_job(self) -> None:
        with self.assertRaisesRegex(ci_plan.PlanError, "missing conditional jobs"):
            ci_plan.validate_aggregate(
                {"rust-quality": True, "metal-compile": False, "public-api": False, "c-api": False, "mac-checks": False},
                {
                    "rust-quality": {"result": "success"},
                    "docs": {"result": "skipped"},
                    "metal-compile": {"result": "skipped"},
                },
            )

    def test_missing_malformed_failed_and_unexpected_skips_fail_closed(self) -> None:
        cases = (
            (
                {"rust-quality": True, "docs": False, "metal-compile": False, "public-api": False, "c-api": False, "mac-checks": False},
                {},
            ),
            (
                {"rust-quality": True, "docs": False, "metal-compile": False, "public-api": False, "c-api": False, "mac-checks": False},
                {"rust-quality": "success"},
            ),
            (
                {"rust-quality": True, "docs": False, "metal-compile": False, "public-api": False, "c-api": False, "mac-checks": False},
                {"rust-quality": {"result": "failure"}},
            ),
            (
                {"rust-quality": True, "docs": False, "metal-compile": False, "public-api": False, "c-api": False, "mac-checks": False},
                {"rust-quality": {"result": "skipped"}},
            ),
            (
                {"rust-quality": False, "docs": False, "metal-compile": False, "public-api": False, "c-api": False, "mac-checks": False},
                {"rust-quality": {"result": "success"}, "planner": {"result": "cancelled"}},
            ),
        )
        for expectations, results in cases:
            with self.subTest(expectations=expectations, results=results):
                with self.assertRaises(ci_plan.PlanError):
                    ci_plan.validate_aggregate(
                        expectations,
                        results,
                        always_required=("planner",) if "planner" in results else (),
                    )

    def test_success_only_aggregate_rejects_missing_malformed_and_skipped_jobs(self) -> None:
        ci_plan.validate_success_results(
            {"fmt": {"result": "success"}, "test": {"result": "success"}}
        )

        for results in (
            {},
            {"fmt": "success"},
            {"fmt": {"result": "skipped"}},
            {"fmt": {"result": "cancelled"}},
        ):
            with self.subTest(results=results):
                with self.assertRaises(ci_plan.PlanError):
                    ci_plan.validate_success_results(results)


if __name__ == "__main__":
    unittest.main()
