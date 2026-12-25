# Contributing to J2K

## How to contribute

Find an [open issue](https://github.com/frames-sg/j2k/issues) or start with
`good first issue`. If none covers your change, open one first, especially
for large changes. Describe the problem. For setup, tests and releases, see
the [contributor book](contributor-book/README.md).

## Pull requests

Keep each PR focused. Use [the template](.github/pull_request_template.md)
to describe the problem, fix and tests. Link the issue when applicable.

### Titles and commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
for PR titles, for example `fix(native): stop an open-ended tile part at EOC`.
The scope is optional. If you break compatibility with the latest release,
add `!` before the colon and explain how to migrate.

### Before you open a pull request

1. Test observable behavior such as samples, output bytes and errors.
   Add or update tests, including a regression test for each bug fix.
2. Update the [changelog](#changelog) for user-visible changes and
   [snapshots](contributor-book/public-api.md#api-snapshots) for API changes.
3. Run the checks.

   ```bash
   cargo xtask fmt
   cargo xtask clippy
   cargo xtask test
   cargo xtask doc
   ```

Changes to CUDA or Metal crates or their dependencies require maintainer-run
[GPU validation](contributor-book/ci.md#gpu-validation) before merge.

### Code guidelines

- Follow local style. Discuss new dependencies in the issue and keep them
  to a minimum.
- Return errors for unsupported input and backend failures. Never fall back
  silently. Explicit GPU requests require GPU reconstruction and output.
  CPU threads may decode classic Part 1 code-blocks.
- Every `unsafe` block needs a `// SAFETY:` comment explaining why it's sound.
- Keep passing regression tests.
- Keep secrets, credentials and local paths out of Git. Use environment
  variables for external test and benchmark data.

### Change ownership

AI tools are allowed. You own every change. Read, test and be ready to
explain what you submit, including adapted or generated work. Keep only
accurate, necessary text.

### Review

Respond to feedback or explain disagreements. Give notice before force-pushing
during review. A PR with no author response for 14 days may be closed.

## Changelog

In the same PR, record new features, visible fixes, API or behavior changes,
output byte changes and notable performance changes under
`Unreleased` in [CHANGELOG.md](CHANGELOG.md). Skip internal refactors, tests
and doc fixes. Follow the
[entry format](contributor-book/documentation.md#changelog).

## Documentation

Read the [writing guide](contributor-book/documentation.md) before editing
docs.

## Getting help

Open an issue for help. Report security problems
[privately](SECURITY.md). Never post them in a public issue.
