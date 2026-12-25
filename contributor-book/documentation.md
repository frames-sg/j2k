# Writing documentation

Give each fact one home. Link to it elsewhere.

| Reader needs | Write in |
| --- | --- |
| Overview, first example and next steps | `README.md` |
| Usage, supported formats and limits | `book/` |
| Architecture, tests, benchmarks, CI and releases | `contributor-book/` |
| Crate purpose and feature flags on crates.io | `crates/*/README.md` |
| API details | Rustdoc. Link to docs.rs for signatures. |

## Voice

- Lead with the common task and a short example. Put exceptions last.
- Write for a Rust developer familiar with JPEG 2000. Use “you” for the reader
  and “we” for the project. Name the function and what it returns.
- Round figures in prose. Keep exact results in `book/performance.md`.
- Keep CI, test names and release procedures out of user docs. Link to
  test files from the contributor book.
- Describe current behavior. Put history in release notes. Reserve
  version-specific claims for the changelog and `SECURITY.md`.
- Cut hedging, filler and audit terms such as “evidence”, “promoted”,
  “signoff”, “fail-closed”, “publication-eligible”, “reviewed” and
  “canonical”. Use “contract” only for API stability. Preserve literal file,
  job and command names.
- Use bold labels only to help readers scan long lists.

## Structure

Use sentence case, relative links and 80-column prose. Split pages over
about 300 lines. Put optional README detail in `<details>`. Keep examples
short, use `?`, explain omitted setup and check that the code compiles
against this checkout. Code may exceed 80 columns.

Both books use [mdBook](https://rust-lang.github.io/mdBook/) with
`SUMMARY.md` as the index. To preview locally, run

```bash
cargo install mdbook
mdbook serve book
```

## Crate READMEs

Follow this template for crates.io.

````markdown
# J2K CUDA

> CUDA decode and encode for [J2K](https://github.com/frames-sg/j2k)

[![Current Crates.io Version](https://img.shields.io/crates/v/j2k-cuda.svg)](https://crates.io/crates/j2k-cuda)
[![Documentation](https://docs.rs/j2k-cuda/badge.svg)](https://docs.rs/j2k-cuda)
[![license](https://shields.io/badge/license-MIT%2FApache--2.0-blue)](https://github.com/frames-sg/j2k#license)

One or two paragraphs: what the crate does and when to use it instead of a
neighbouring crate.

## Usage

A short example, if the crate has an API people call directly.

## Feature flags

- `cuda-runtime`: what it turns on.

<!-- j2k-crate-footer -->

---

Part of [J2K](https://github.com/frames-sg/j2k), a JPEG 2000 and HTJ2K codec
for Rust. See the [J2K Book](https://github.com/frames-sg/j2k/tree/main/book)
and the [API documentation](https://docs.rs/j2k).
````

Identify internal support crates up front and link to the public crate.
Usage is optional. For `publish = false`, omit crates.io and docs.rs badges.

## Changelog

In the same PR, add [user-visible changes](../CONTRIBUTING.md#changelog)
to the appropriate `###` group under `Unreleased` in
[CHANGELOG.md](../CHANGELOG.md).

- Describe the effect on users in one to three sentences. Revise an existing
  entry if the same change evolves before release.
- Use **Breaking:** with migration instructions for incompatible changes.
  Use **Output change:** when output bytes change.
- End with an issue or PR link, for example
  `([#304](https://github.com/frames-sg/j2k/issues/304))`.
- Separate multiline entries with a blank line.

At [release](releasing.md#release-notes), publish those entries on
[GitHub Releases](https://github.com/frames-sg/j2k/releases). The next
version's opening PR clears `Unreleased`.
