# J2K

J2K decodes untrusted files. Correctness and bounded resource use come first.
Check APIs, features and commands against this checkout.

- Keep changes focused. Separate mechanical edits from behavior changes.
- Put benchmark results in [the docs](contributor-book/benchmark-notes.md).
  Keep them out of code comments.
- Return errors for unsupported inputs and backend failures. No silent
  fallback. An explicit GPU request requires GPU reconstruction and output.
  Classic Part 1 code-block decoding may use CPU threads.
- Every `unsafe` block needs a `// SAFETY:` comment.
- Keep passing tests. Add a regression test for each bug fix.
- Run `cargo xtask fmt`, `cargo xtask clippy` and tests for touched crates.
- CUDA and Metal changes require
  [GPU validation](contributor-book/ci.md#gpu-validation).
  Update [API snapshots](contributor-book/public-api.md#api-snapshots)
  for public API changes.

## Read by task

- Find a crate in the [crate map](contributor-book/architecture.md#crates).
  See the [user](book/SUMMARY.md) and [contributor](contributor-book/SUMMARY.md)
  indexes for individual topics.
- Follow the [writing guide](contributor-book/documentation.md) for docs.
  Record user-visible changes under
  [Unreleased](contributor-book/documentation.md#changelog).
- For PRs, follow [contribution rules](CONTRIBUTING.md#pull-requests),
  including change ownership. Read and use
  [the template](.github/pull_request_template.md) when opening or updating
  a PR. `gh pr create --body` skips it.
