#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed CI change planning and aggregate-result validation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Mapping, Sequence


CUDA_ROOTS = frozenset(
    {
        "j2k-cuda-runtime",
        "j2k-jpeg-cuda",
        "j2k-cuda",
        "j2k-transcode-cuda",
        "j2k-python",
    }
)
METAL_ROOTS = frozenset(
    {
        "j2k-metal-support",
        "j2k-jpeg-metal",
        "j2k-metal",
        "j2k-transcode-metal",
    }
)
SHARED_GPU_PACKAGES = frozenset({"j2k-ml"})
# The C/C++ API (j2k-c) builds a native package and runs C and C++ consumers against it.
C_API_ROOTS = frozenset({"j2k-c"})
DOCUMENTATION_PREFIXES = ("book/", "contributor-book/", "docs/")
DOCUMENTATION_PATHS = frozenset(
    {
        ".github/pull_request_template.md",
        "AGENTS.md",
        "CHANGELOG.md",
        "CLAUDE.md",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "LICENSE-APACHE",
        "LICENSE-MIT",
        "NOTICES.md",
        "README.md",
        "SECURITY.md",
    }
)
# Markdown beside code is documentation too: crate READMEs, fixture notes, and
# the xtask guides. It is checked by the documentation job, not by GPU lanes.
MARKDOWN_DOCUMENTATION_PREFIXES = ("corpus/", "crates/", "xtask/")
# Markdown that Rust compiles in (`src/`) or that release verification reads
# is not documentation.
MARKDOWN_CODE_PREFIXES = ("xtask/release-evidence/",)
QUALITY_EVIDENCE_PREFIXES = (
    "xtask/api/stable-api-",
    "xtask/release-evidence/public-api/",
)
BROAD_PATHS = frozenset(
    {
        "Cargo.lock",
        "Cargo.toml",
        "deny.toml",
        "rust-toolchain.toml",
        "typos.toml",
    }
)
BROAD_PREFIXES = (".cargo/", ".github/workflows/", "scripts/", "xtask/")
CONDITIONAL_JOBS = (
    "rust-quality",
    "docs",
    "metal-compile",
    "public-api",
    "c-api",
    "mac-checks",
)


class PlanError(RuntimeError):
    """CI planning input or results are malformed or unsafe."""


@dataclass(frozen=True)
class Plan:
    rust: bool
    docs: bool
    cuda: bool
    metal: bool
    metal_compile: bool
    public_api: bool
    c_api: bool
    paths: tuple[str, ...]
    # Set only when the maintainer's Mac runner replaces the hosted macOS jobs.
    mac_checks: bool = False

    def expectations(self) -> dict[str, bool]:
        return {
            "rust-quality": self.rust,
            "docs": self.docs,
            "metal-compile": self.metal_compile,
            "public-api": self.public_api,
            "c-api": self.c_api,
            "mac-checks": self.mac_checks,
        }


def _safe_repo_path(value: str) -> str:
    if not value or "\0" in value or "\n" in value or "\r" in value:
        raise PlanError("changed paths must be non-empty single-line strings")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise PlanError(f"changed path escapes the repository: {value!r}")
    normalized = path.as_posix()
    if normalized in ("", "."):
        raise PlanError(f"invalid changed path: {value!r}")
    return normalized


def parse_name_status(raw: bytes) -> tuple[str, ...]:
    """Parse `git diff --name-status -z`, preserving both rename/copy paths."""

    try:
        fields = raw.decode("utf-8", errors="strict").split("\0")
    except UnicodeDecodeError as error:
        raise PlanError("git diff paths must be valid UTF-8") from error
    if fields and fields[-1] == "":
        fields.pop()
    paths: list[str] = []
    index = 0
    while index < len(fields):
        status = fields[index]
        index += 1
        if not status:
            raise PlanError("git diff contains an empty status")
        kind = status[0]
        if kind in ("R", "C"):
            path_count = 2
        elif kind in ("A", "D", "M", "T", "U"):
            path_count = 1
        else:
            raise PlanError(f"unsupported git diff status: {status!r}")
        if index + path_count > len(fields):
            raise PlanError(f"truncated git diff record for status {status!r}")
        paths.extend(_safe_repo_path(value) for value in fields[index : index + path_count])
        index += path_count
    if not paths:
        raise PlanError("git diff did not report any changed paths")
    return tuple(paths)


def _object(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise PlanError(f"{context} must be an object")
    return value


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise PlanError(f"{context} must be a non-empty string")
    return value


@dataclass(frozen=True)
class _Workspace:
    package_roots: dict[str, str]
    dependencies: dict[str, set[str]]
    # Only normal dependencies can reach a published crate's public API.
    normal_dependencies: dict[str, set[str]]
    published: frozenset[str]


def _metadata_graph(metadata: Mapping[str, Any]) -> _Workspace:
    root = Path(_string(metadata.get("workspace_root"), "metadata workspace_root"))
    packages_value = metadata.get("packages")
    if not isinstance(packages_value, list) or not packages_value:
        raise PlanError("metadata packages must be a non-empty array")

    package_roots: dict[str, str] = {}
    dependencies: dict[str, set[str]] = {}
    normal_dependencies: dict[str, set[str]] = {}
    published: set[str] = set()
    raw_packages: list[Mapping[str, Any]] = []
    for index, value in enumerate(packages_value):
        package = _object(value, f"metadata package {index}")
        name = _string(package.get("name"), f"metadata package {index} name")
        manifest = Path(
            _string(
                package.get("manifest_path"),
                f"metadata package {name} manifest_path",
            )
        )
        try:
            relative_root = manifest.parent.relative_to(root).as_posix()
        except ValueError as error:
            raise PlanError(f"workspace package {name} is outside workspace_root") from error
        if name in dependencies or relative_root in package_roots:
            raise PlanError(f"duplicate workspace package metadata for {name}")
        package_roots[relative_root] = name
        dependencies[name] = set()
        normal_dependencies[name] = set()
        # `publish = false` is an empty registry list; a missing key fails closed.
        if package.get("publish", None) != []:
            published.add(name)
        raw_packages.append(package)

    workspace_names = set(dependencies)
    for package in raw_packages:
        name = _string(package.get("name"), "metadata package name")
        raw_dependencies = package.get("dependencies")
        if not isinstance(raw_dependencies, list):
            raise PlanError(f"metadata dependencies for {name} must be an array")
        for index, value in enumerate(raw_dependencies):
            dependency = _object(value, f"metadata dependency {name}[{index}]")
            dependency_name = _string(
                dependency.get("name"), f"metadata dependency {name}[{index}] name"
            )
            if dependency_name in workspace_names:
                dependencies[name].add(dependency_name)
                if dependency.get("kind") is None:
                    normal_dependencies[name].add(dependency_name)
    return _Workspace(
        package_roots=package_roots,
        dependencies=dependencies,
        normal_dependencies=normal_dependencies,
        published=frozenset(published),
    )


def _dependency_closure(roots: Iterable[str], dependencies: Mapping[str, set[str]]) -> set[str]:
    pending = list(roots)
    closure: set[str] = set()
    while pending:
        package = pending.pop()
        if package in closure:
            continue
        if package not in dependencies:
            raise PlanError(f"root package is absent from cargo metadata: {package}")
        closure.add(package)
        pending.extend(dependencies[package] - closure)
    return closure


def _package_for_path(path: str, package_roots: Mapping[str, str]) -> str | None:
    matches = [
        (root, package)
        for root, package in package_roots.items()
        if path == root or path.startswith(f"{root}/")
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: len(item[0]))[1]


def _is_documentation(path: str) -> bool:
    if path in DOCUMENTATION_PATHS or path.startswith(DOCUMENTATION_PREFIXES):
        return True
    return (
        path.endswith(".md")
        and path.startswith(MARKDOWN_DOCUMENTATION_PREFIXES)
        and not path.startswith(MARKDOWN_CODE_PREFIXES)
        and "src" not in PurePosixPath(path).parts
    )


def _is_quality_evidence(path: str) -> bool:
    return path.startswith(QUALITY_EVIDENCE_PREFIXES)


def classify_paths(paths: Iterable[str], metadata: Mapping[str, Any]) -> Plan:
    normalized_paths = tuple(dict.fromkeys(_safe_repo_path(path) for path in paths))
    if not normalized_paths:
        raise PlanError("at least one changed path is required")
    workspace = _metadata_graph(metadata)
    cuda_dependencies = _dependency_closure(CUDA_ROOTS, workspace.dependencies)
    metal_dependencies = _dependency_closure(METAL_ROOTS, workspace.dependencies)
    c_api_dependencies = _dependency_closure(C_API_ROOTS, workspace.dependencies)
    public_api_packages = _dependency_closure(workspace.published, workspace.normal_dependencies)

    rust = False
    docs = False
    cuda = False
    metal = False
    public_api = False
    c_api = False
    for path in normalized_paths:
        if _is_quality_evidence(path):
            docs = True
            rust = True
            cuda = True
            metal = True
            public_api = True
            c_api = True
            continue
        if _is_documentation(path):
            docs = True
            continue
        if path in BROAD_PATHS or path.startswith(BROAD_PREFIXES):
            rust = True
            cuda = True
            metal = True
            public_api = True
            c_api = True
            continue

        package = _package_for_path(path, workspace.package_roots)
        if package is not None:
            rust = True
            public_api = public_api or package in public_api_packages
            c_api = c_api or package in c_api_dependencies
            if package in SHARED_GPU_PACKAGES:
                cuda = True
                metal = True
            else:
                cuda = cuda or package in cuda_dependencies
                metal = metal or package in metal_dependencies
            continue

        if path.startswith("crates/"):
            rust = True
            cuda = True
            metal = True
            public_api = True
            c_api = True
            continue

        if path.endswith((".rs", ".toml", ".lock", ".py", ".sh", ".yml", ".yaml")):
            rust = True
            cuda = True
            metal = True
            public_api = True
            c_api = True
            continue

        # Known repository metadata stays hosted-only. Everything else fails broad.
        if path in {".gitignore", ".jscpd.json", ".github/CODEOWNERS"}:
            rust = True
            continue
        rust = True
        cuda = True
        metal = True
        public_api = True
        c_api = True

    return Plan(
        rust=rust,
        docs=docs,
        cuda=cuda,
        metal=metal,
        metal_compile=metal,
        public_api=public_api,
        c_api=c_api,
        paths=normalized_paths,
    )


def with_own_mac(plan: Plan) -> Plan:
    """Replace the hosted macOS jobs with the dispatched checks on the maintainer's Mac."""

    # `python-bindings.yml` has no planner, so the wheel is planned here.
    wheel = plan.rust and any(path.startswith("crates/j2k-python/") for path in plan.paths)
    needed = plan.metal_compile or plan.public_api or plan.c_api or wheel
    return replace(plan, metal_compile=False, public_api=False, mac_checks=needed)


def validate_aggregate(
    expectations: Mapping[str, Any],
    results: Mapping[str, Any],
    *,
    always_required: Iterable[str] = (),
) -> None:
    expected_keys = set(CONDITIONAL_JOBS)
    missing = expected_keys - set(expectations)
    if missing:
        raise PlanError(f"missing conditional jobs: {', '.join(sorted(missing))}")
    unexpected = set(expectations) - expected_keys
    if unexpected:
        raise PlanError(f"unknown conditional jobs: {', '.join(sorted(unexpected))}")
    failures: list[str] = []

    def result_for(job: str) -> str:
        value = results.get(job)
        if not isinstance(value, dict):
            return "missing" if value is None else "malformed"
        result = value.get("result")
        return result if isinstance(result, str) and result else "malformed"

    for job in always_required:
        result = result_for(job)
        if result != "success":
            failures.append(f"always-required job {job}: {result}")

    for job, required in expectations.items():
        if not isinstance(required, bool):
            failures.append(f"expectation for {job}: malformed")
            continue
        result = result_for(job)
        allowed = {"success"} if required else {"success", "skipped"}
        if result not in allowed:
            requirement = "required job" if required else "optional job"
            failures.append(f"{requirement} {job}: {result}")

    if failures:
        raise PlanError("CI aggregate rejected results:\n" + "\n".join(sorted(failures)))


def validate_success_results(results: Mapping[str, Any]) -> None:
    """Require every reported dependency to be present, well formed, and successful."""

    if not results:
        raise PlanError("success-only aggregate did not receive any job results")
    failures: list[str] = []
    for job, value in results.items():
        if not isinstance(job, str) or not job:
            failures.append("malformed job name")
            continue
        if not isinstance(value, dict):
            result = "malformed"
        else:
            raw_result = value.get("result")
            result = raw_result if isinstance(raw_result, str) and raw_result else "malformed"
        if result != "success":
            failures.append(f"required job {job}: {result}")
    if failures:
        raise PlanError("CI aggregate rejected results:\n" + "\n".join(sorted(failures)))


def _load_json(value: str, context: str) -> Mapping[str, Any]:
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as error:
        raise PlanError(f"{context} is not valid JSON") from error
    return _object(decoded, context)


def _run(command: Sequence[str]) -> bytes:
    try:
        completed = subprocess.run(command, check=True, stdout=subprocess.PIPE)
    except (OSError, subprocess.CalledProcessError) as error:
        raise PlanError(f"command failed: {' '.join(command)}") from error
    return completed.stdout


def _write_outputs(plan: Plan, output_path: str | None, *, own_mac: bool) -> None:
    values = {
        "rust": plan.rust,
        "docs": plan.docs,
        "cuda": plan.cuda,
        "metal": plan.metal,
        "metal_compile": plan.metal_compile,
        "public_api": plan.public_api,
        "c_api": plan.c_api,
        "c_api_os": ["ubuntu-latest"] if own_mac else ["ubuntu-latest", "macos-latest"],
        "mac_checks": plan.mac_checks,
        "expectations": plan.expectations(),
        "plan": asdict(plan),
    }
    rendered = {
        key: json.dumps(value, separators=(",", ":"))
        if isinstance(value, (dict, list, tuple))
        else str(value).lower()
        for key, value in values.items()
    }
    if output_path:
        with open(output_path, "a", encoding="utf-8") as output:
            for key, value in rendered.items():
                output.write(f"{key}={value}\n")
    print(json.dumps(asdict(plan), indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="classify a git revision range")
    plan.add_argument("--base", required=True)
    plan.add_argument("--head", required=True)
    plan.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    plan.add_argument(
        "--own-mac",
        choices=("true", "false"),
        default="false",
        help="use the maintainer's Mac runner instead of hosted macOS jobs",
    )

    aggregate = subparsers.add_parser("aggregate", help="validate conditional CI results")
    aggregate.add_argument("--expectations-json", required=True)
    aggregate.add_argument("--needs-json", required=True)
    aggregate.add_argument("--always-required", action="append", default=[])

    success_only = subparsers.add_parser(
        "success-only", help="require every supplied CI result to be successful"
    )
    success_only.add_argument("--needs-json", required=True)
    return parser


def run_command(args: argparse.Namespace) -> None:
    if args.command == "plan":
        metadata = _load_json(
            _run(["cargo", "metadata", "--format-version", "1", "--no-deps"]).decode(),
            "cargo metadata",
        )
        paths = parse_name_status(
            _run(["git", "diff", "--name-status", "-z", f"{args.base}...{args.head}"])
        )
        own_mac = args.own_mac == "true"
        plan = classify_paths(paths, metadata)
        if own_mac:
            plan = with_own_mac(plan)
        _write_outputs(plan, args.github_output, own_mac=own_mac)
        return
    if args.command == "aggregate":
        validate_aggregate(
            _load_json(args.expectations_json, "expectations"),
            _load_json(args.needs_json, "needs"),
            always_required=args.always_required,
        )
        print("all required CI jobs succeeded and all skips matched the validated plan")
        return
    if args.command == "success-only":
        validate_success_results(_load_json(args.needs_json, "needs"))
        print("all required CI jobs succeeded")
        return
    raise PlanError(f"unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        run_command(build_parser().parse_args(argv))
    except PlanError as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
