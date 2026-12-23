// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{fs, path::PathBuf};

fn read(relative_path: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative_path);
    fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

fn assert_line_budget(relative_path: &str, source: &str, max_lines: usize) {
    let line_count = source.lines().count();
    assert!(
        line_count < max_lines,
        "{relative_path} has {line_count} lines; expected fewer than {max_lines}"
    );
}

fn assert_contains_all(source_name: &str, source: &str, patterns: &[&str]) {
    for pattern in patterns {
        assert!(
            source.contains(pattern),
            "{source_name} must contain `{pattern}`"
        );
    }
}

fn assert_contains_none(source_name: &str, source: &str, patterns: &[&str]) {
    for pattern in patterns {
        assert!(
            !source.contains(pattern),
            "{source_name} must not contain `{pattern}`"
        );
    }
}

struct ClassicEncodeSources {
    root: String,
    tokens: String,
    token_reader: String,
    distortion: String,
    coder: Vec<(&'static str, String)>,
}

impl ClassicEncodeSources {
    fn read() -> Self {
        Self {
            root: read("src/j2c/bitplane_encode.rs"),
            tokens: read("src/j2c/bitplane_encode/tokens.rs"),
            token_reader: read("src/j2c/bitplane_encode/tokens/reader.rs"),
            distortion: read("src/j2c/bitplane_encode/distortion.rs"),
            coder: [
                "src/j2c/block/contexts.rs",
                "src/j2c/block/decoder.rs",
                "src/j2c/block/encoder.rs",
                "src/j2c/block/grid.rs",
                "src/j2c/block/passes.rs",
                "src/j2c/block/planes.rs",
                "src/j2c/block/raw_bits.rs",
                "src/j2c/block/style.rs",
            ]
            .map(|path| (path, read(path)))
            .into(),
        }
    }

    fn assert_boundaries(&self) {
        let coder = self.coder.iter().map(|(path, source)| (*path, source));
        for (path, source) in [
            ("bitplane_encode.rs", &self.root),
            ("bitplane_encode/tokens.rs", &self.tokens),
            ("bitplane_encode/tokens/reader.rs", &self.token_reader),
            ("bitplane_encode/distortion.rs", &self.distortion),
        ]
        .into_iter()
        .chain(coder)
        {
            assert_line_budget(path, source, 700);
            assert_contains_none(path, source, &["use super::*", "include!(", "#[allow("]);
        }
    }

    /// The facade checks, plans and reports; coding, token packing and
    /// distortion live elsewhere.
    fn assert_facade(&self) {
        assert_contains_all(
            "classic encoder facade",
            &self.root,
            &[
                "mod allocation;",
                "mod distortion;",
                "mod tokens;",
                "pub(crate) use self::tokens::",
                "coder.encode(&block, samples, stride, None)",
            ],
        );
        assert_contains_none(
            "classic encoder facade",
            &self.root,
            &[
                "struct ClassicTier1TokenReader",
                "fn segment_distortion_delta(",
                "MqEncoder",
                "PassKind",
            ],
        );
    }

    fn assert_module_ownership(&self) {
        assert_contains_all(
            "Tier-1 token packing",
            &self.tokens,
            &[
                "pub(crate) fn pack_classic_selective_bypass_tier1_tokens",
                "mod reader;",
                "use reader::ClassicTier1TokenReader;",
            ],
        );
        assert_contains_all(
            "Tier-1 token reader",
            &self.token_reader,
            &["pub(super) struct ClassicTier1TokenReader", "fn read_bits"],
        );
        assert_contains_all(
            "Tier-1 PCRD accounting",
            &self.distortion,
            &[
                "pub(super) fn segment_distortion_delta",
                "fn coefficient_distortion_after_passes",
                "fn reconstructed_magnitude_after_passes",
            ],
        );
        // The coder is usable on its own: it knows nothing of the codestream,
        // the codec's errors or its memory plans.
        for (path, source) in &self.coder {
            assert_contains_none(
                path,
                source,
                &[
                    "bitplane_encode",
                    "codestream::",
                    "EncodeError",
                    "DecodeError",
                    "allocation::",
                ],
            );
        }
    }
}

#[test]
fn classic_bitplane_encoder_stays_split_by_responsibility() {
    let sources = ClassicEncodeSources::read();
    sources.assert_boundaries();
    sources.assert_facade();
    sources.assert_module_ownership();
}
