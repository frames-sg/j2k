// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fmt::Write as _,
    fs,
    path::Path,
};

use serde::Deserialize;

const REQUIRED_OPERATIONS: [&str; 6] = [
    "batch_decode",
    "full_decode",
    "lossless_encode",
    "lossy_encode",
    "roi_decode",
    "scaled_decode",
];

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    sources: Vec<EvidenceSource>,
    cuda_decode: Vec<DecodeCell>,
    cuda_host_output: Vec<HostOutputCell>,
    metal_decode: Vec<DecodeCell>,
    metal_host_output: Vec<HostOutputCell>,
    /// `null` when no lossy RGB8 encode size was measured faster on Metal.
    /// The key itself is required, like every other field.
    #[serde(deserialize_with = "Option::deserialize")]
    metal_lossy_rgb8: Option<PixelThreshold>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceSource {
    name: String,
    backend: String,
    artifact_sha256: String,
    operation_coverage: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecodeCell {
    source: String,
    source_components: u16,
    format: String,
    transfer_syntax: String,
    payload_kind: String,
    operation: String,
    minimum_width: u32,
    minimum_height: u32,
    minimum_pixels: u64,
    minimum_count: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HostOutputCell {
    source: String,
    source_components: u16,
    width: u32,
    height: u32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PixelThreshold {
    source: String,
    minimum_pixels: usize,
}

pub(crate) fn promotion_codegen(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let check = match args.next().as_deref() {
        None => false,
        Some("--check") => true,
        Some(other) => return Err(format!("unknown promotion-codegen argument `{other}`")),
    };
    if let Some(other) = args.next() {
        return Err(format!("unknown promotion-codegen argument `{other}`"));
    }
    let root = repo_root();
    let manifest_path = root.join("xtask/routing-promotion-evidence.json");
    let source = fs::read_to_string(&manifest_path)
        .map_err(|error| format!("read {}: {error}", manifest_path.display()))?;
    let manifest: Manifest = serde_json::from_str(&source)
        .map_err(|error| format!("parse {}: {error}", manifest_path.display()))?;
    validate(&manifest)?;
    let outputs = render(&manifest)?;
    if check {
        return match stale_output(root, &outputs)? {
            None => Ok(()),
            Some(relative) => Err(format!(
                "generated promotion table is stale: {}; run `cargo xtask promotion-codegen`",
                root.join(relative).display()
            )),
        };
    }
    for (relative, expected) in outputs {
        let path = root.join(relative);
        fs::write(&path, expected)
            .map_err(|error| format!("write generated output {}: {error}", path.display()))?;
    }
    Ok(())
}

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask sits in the repository root")
}

/// The first generated table under `root` that differs from `outputs`.
fn stale_output(
    root: &Path,
    outputs: &[(&'static str, String)],
) -> Result<Option<&'static str>, String> {
    for (relative, expected) in outputs {
        let path = root.join(relative);
        let actual = fs::read_to_string(&path)
            .map_err(|error| format!("read generated output {}: {error}", path.display()))?;
        if actual != *expected {
            return Ok(Some(relative));
        }
    }
    Ok(None)
}

fn validate(manifest: &Manifest) -> Result<(), String> {
    if manifest.schema_version != 1 {
        return Err("unsupported promotion evidence schema version".to_string());
    }
    let mut sources = BTreeMap::new();
    for source in &manifest.sources {
        if !matches!(source.backend.as_str(), "cuda" | "metal") {
            return Err(format!("source {} has an unsupported backend", source.name));
        }
        if !is_lower_hex_sha256(&source.artifact_sha256) {
            return Err(format!(
                "source {} has an invalid artifact SHA-256",
                source.name
            ));
        }
        let mut coverage = source
            .operation_coverage
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        coverage.sort_unstable();
        coverage.dedup();
        if coverage != REQUIRED_OPERATIONS {
            return Err(format!(
                "source {} does not cover the required operation matrix",
                source.name
            ));
        }
        if sources.insert(source.name.as_str(), source).is_some() {
            return Err(format!("duplicate evidence source {}", source.name));
        }
    }
    validate_decode_cells("cuda", &manifest.cuda_decode, &sources)?;
    validate_decode_cells("metal", &manifest.metal_decode, &sources)?;
    validate_host_output_cells("cuda", &manifest.cuda_host_output, &sources)?;
    validate_host_output_cells("metal", &manifest.metal_host_output, &sources)?;
    if let Some(threshold) = &manifest.metal_lossy_rgb8 {
        require_source(&sources, &threshold.source, "metal")?;
        if threshold.minimum_pixels == 0 {
            return Err("Metal lossy RGB8 threshold must be nonzero".to_string());
        }
    }
    Ok(())
}

fn validate_host_output_cells(
    backend: &str,
    cells: &[HostOutputCell],
    sources: &BTreeMap<&str, &EvidenceSource>,
) -> Result<(), String> {
    let mut identities = BTreeSet::new();
    for cell in cells {
        require_source(sources, &cell.source, backend)?;
        if cell.width == 0 || cell.height == 0 || !matches!(cell.source_components, 1 | 3) {
            return Err(format!("invalid {backend} host-output promotion cell"));
        }
        let identity = (cell.source_components, cell.width, cell.height);
        if !identities.insert(identity) {
            return Err(format!("duplicate {backend} host-output workload identity"));
        }
    }
    Ok(())
}

fn validate_decode_cells(
    backend: &str,
    cells: &[DecodeCell],
    sources: &BTreeMap<&str, &EvidenceSource>,
) -> Result<(), String> {
    let mut identities = BTreeSet::new();
    for cell in cells {
        require_source(sources, &cell.source, backend)?;
        pixel_format(&cell.format)?;
        transfer_syntax(&cell.transfer_syntax)?;
        payload_kind(&cell.payload_kind)?;
        operation(&cell.operation)?;
        if cell.source_components == 0
            || cell.minimum_count == 0
            || (cell.minimum_width == 0 && cell.minimum_height == 0 && cell.minimum_pixels == 0)
        {
            return Err(format!("invalid {backend} decode promotion boundary"));
        }
        let identity = (
            cell.source_components,
            cell.format.as_str(),
            cell.transfer_syntax.as_str(),
            cell.payload_kind.as_str(),
            cell.operation.as_str(),
        );
        if !identities.insert(identity) {
            return Err(format!("duplicate {backend} decode workload identity"));
        }
    }
    Ok(())
}

fn require_source<'a>(
    sources: &'a BTreeMap<&str, &EvidenceSource>,
    name: &str,
    backend: &str,
) -> Result<&'a EvidenceSource, String> {
    let source = sources
        .get(name)
        .ok_or_else(|| format!("unknown evidence source {name}"))?;
    if source.backend != backend {
        return Err(format!(
            "evidence source {name} does not belong to {backend}"
        ));
    }
    Ok(source)
}

fn is_lower_hex_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn render(manifest: &Manifest) -> Result<Vec<(&'static str, String)>, String> {
    Ok(vec![
        (
            "crates/j2k-cuda/src/generated/promotion.rs",
            render_cuda(manifest)?,
        ),
        (
            "crates/j2k-metal/src/generated/promotion.rs",
            render_metal(manifest)?,
        ),
    ])
}

fn generated_header() -> &'static str {
    "// SPDX-License-Identifier: MIT OR Apache-2.0\n// @generated by `cargo xtask promotion-codegen`; do not edit by hand.\n\n"
}

fn render_cuda(manifest: &Manifest) -> Result<String, String> {
    let mut out = String::from(generated_header());
    out.push_str("use j2k_core::{CompressedPayloadKind as Payload, CompressedTransferSyntax as Syntax, PixelFormat};\n\nuse crate::routing::promotion::{PromotionCell, PromotionOperation as Operation};\n\n");
    render_sources(&mut out, manifest, "cuda", None);
    out.push_str("\nconst fn cell(\n    surface: (u16, PixelFormat),\n    transfer_syntax: Syntax,\n    payload_kind: Payload,\n    operation: Operation,\n    minimum: (u32, u32),\n    minimum_count: usize,\n    source_evidence: &'static str,\n) -> PromotionCell {\n    PromotionCell {\n        source_components: surface.0,\n        format: surface.1,\n        transfer_syntax,\n        payload_kind,\n        operation,\n        minimum_width: minimum.0,\n        minimum_height: minimum.1,\n        minimum_count,\n        source_evidence,\n    }\n}\n\npub(crate) const PROMOTION_CELLS: &[PromotionCell] = &[\n");
    for cell in &manifest.cuda_decode {
        render_cuda_cell(&mut out, cell)?;
    }
    out.push_str("];\n\n");
    render_host_output_cells(&mut out, &manifest.cuda_host_output);
    out.push_str("\n/// Whether `Auto` sends a host-output lossless encode of this shape to CUDA.\npub(crate) fn auto_host_output_encode_qualifies(components: u16, width: u32, height: u32) -> bool {\n    HOST_OUTPUT_CELLS.iter().any(|cell| {\n        cell.0 == components\n            && cell.1 == width\n            && cell.2 == height\n            && SOURCE_EVIDENCE.contains(&cell.3)\n    })\n}\n");
    Ok(out)
}

/// Render `HOST_OUTPUT_CELLS` as rustfmt formats it, empty or not.
fn render_host_output_cells(out: &mut String, cells: &[HostOutputCell]) {
    const DECLARATION: &str = "const HOST_OUTPUT_CELLS: &[(u16, u32, u32, &str)] =";
    let items = cells
        .iter()
        .map(|cell| {
            format!(
                "({}, {}, {}, {})",
                cell.source_components,
                cell.width,
                cell.height,
                rust_source_name(&cell.source)
            )
        })
        .collect::<Vec<_>>();
    let horizontal = items.join(", ");
    if horizontal.len() > ARRAY_WIDTH {
        writeln!(out, "{DECLARATION} &[").expect("writing to a String cannot fail");
        for item in &items {
            writeln!(out, "    {item},").expect("writing to a String cannot fail");
        }
        out.push_str("];\n");
        return;
    }
    let line = format!("{DECLARATION} &[{horizontal}];");
    if line.len() <= MAX_LINE_WIDTH {
        writeln!(out, "{line}")
    } else {
        writeln!(out, "{DECLARATION}\n    &[{horizontal}];")
    }
    .expect("writing to a String cannot fail");
}

fn render_metal(manifest: &Manifest) -> Result<String, String> {
    let mut out = String::from(generated_header());
    out.push_str("#[cfg(any(test, target_os = \"macos\"))]\nuse j2k_core::{CompressedPayloadKind as Payload, CompressedTransferSyntax as Syntax, PixelFormat};\n\n#[cfg(any(test, target_os = \"macos\"))]\nuse crate::routing::promotion::{PromotionCell, PromotionOperation as Operation};\n\n");
    // Off macOS, only a measured lossy RGB8 threshold reads the evidence; the
    // decode and host-output tables that otherwise cite it are macOS-only.
    let sources_cfg = manifest
        .metal_lossy_rgb8
        .is_none()
        .then_some(MACOS_OR_TEST_CFG);
    render_sources(&mut out, manifest, "metal", sources_cfg);
    out.push_str("\n#[cfg(any(test, target_os = \"macos\"))]\nconst fn decode_cell(\n    format: PixelFormat,\n    transfer_syntax: Syntax,\n    payload_kind: Payload,\n    operation: Operation,\n    boundary: (u32, u32, u64, usize),\n    source_evidence: &'static str,\n) -> PromotionCell {\n    PromotionCell {\n        format,\n        transfer_syntax,\n        payload_kind,\n        operation,\n        minimum_width: boundary.0,\n        minimum_height: boundary.1,\n        minimum_pixels: boundary.2,\n        minimum_count: boundary.3,\n        source_evidence,\n    }\n}\n\n#[cfg(any(test, target_os = \"macos\"))]\npub(crate) const PROMOTION_CELLS: &[PromotionCell] = &[\n");
    for cell in &manifest.metal_decode {
        render_metal_cell(&mut out, cell)?;
    }
    out.push_str("];\n\n#[cfg(target_os = \"macos\")]\n");
    render_host_output_cells(&mut out, &manifest.metal_host_output);
    out.push_str("\n#[cfg(target_os = \"macos\")]\npub(crate) fn auto_host_output_encode_qualifies(components: u16, width: u32, height: u32) -> bool {\n    HOST_OUTPUT_CELLS.iter().any(|cell| {\n        cell.0 == components\n            && cell.1 == width\n            && cell.2 == height\n            && SOURCE_EVIDENCE.contains(&cell.3)\n    })\n}\n\n");
    match &manifest.metal_lossy_rgb8 {
        Some(threshold) => write!(
            out,
            "pub(crate) fn auto_lossy_rgb8_encode_qualifies(pixels: usize) -> bool {{\n    pixels >= {} && SOURCE_EVIDENCE.contains(&{})\n}}\n",
            rust_number(&threshold.minimum_pixels),
            rust_source_name(&threshold.source)
        )
        .expect("writing to a String cannot fail"),
        None => out.push_str(
            "/// No lossy RGB8 encode size was measured faster on Metal.\npub(crate) fn auto_lossy_rgb8_encode_qualifies(_pixels: usize) -> bool {\n    false\n}\n",
        ),
    }
    Ok(out)
}

/// The `cfg` of generated Metal items that only macOS builds and tests use.
const MACOS_OR_TEST_CFG: &str = "#[cfg(any(test, target_os = \"macos\"))]";

/// rustfmt's `max_width`; generated lines that would exceed it are wrapped
/// the way rustfmt wraps them, so the output is already formatted.
const MAX_LINE_WIDTH: usize = 100;

/// rustfmt's default `array_width`: an array literal whose items fit in this
/// many columns stays on one line.
const ARRAY_WIDTH: usize = 60;

/// Writes the evidence hashes for `backend` and the `SOURCE_EVIDENCE` list,
/// each item under `cfg` when one is given.
fn render_sources(out: &mut String, manifest: &Manifest, backend: &str, cfg: Option<&str>) {
    let attribute = cfg.map_or_else(String::new, |cfg| format!("{cfg}\n"));
    let names = manifest
        .sources
        .iter()
        .filter(|source| source.backend == backend)
        .map(|source| (rust_source_name(&source.name), &source.artifact_sha256))
        .collect::<Vec<_>>();
    for (name, sha256) in &names {
        let line = format!("const {name}: &str = \"{sha256}\";");
        if line.len() <= MAX_LINE_WIDTH {
            writeln!(out, "{attribute}{line}")
        } else {
            writeln!(out, "{attribute}const {name}: &str =\n    \"{sha256}\";")
        }
        .expect("writing to a String cannot fail");
    }
    let list = names
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>();
    let line = format!(
        "pub(crate) const SOURCE_EVIDENCE: &[&str] = &[{}];",
        list.join(", ")
    );
    if line.len() <= MAX_LINE_WIDTH {
        writeln!(out, "\n{attribute}{line}")
    } else {
        let mut items = String::new();
        for name in &list {
            writeln!(items, "    {name},").expect("writing to a String cannot fail");
        }
        writeln!(
            out,
            "\n{attribute}pub(crate) const SOURCE_EVIDENCE: &[&str] = &[\n{items}];"
        )
    }
    .expect("writing to a String cannot fail");
}

fn render_cuda_cell(out: &mut String, cell: &DecodeCell) -> Result<(), String> {
    write!(
        out,
        "    cell(\n        ({}, PixelFormat::{}),\n        Syntax::{},\n        Payload::{},\n        Operation::{},\n        ({}, {}),\n        {},\n        {},\n    ),\n",
        cell.source_components,
        pixel_format(&cell.format)?,
        transfer_syntax(&cell.transfer_syntax)?,
        payload_kind(&cell.payload_kind)?,
        operation(&cell.operation)?,
        cell.minimum_width,
        cell.minimum_height,
        cell.minimum_count,
        rust_source_name(&cell.source),
    )
    .expect("writing to a String cannot fail");
    Ok(())
}

fn render_metal_cell(out: &mut String, cell: &DecodeCell) -> Result<(), String> {
    write!(
        out,
        "    decode_cell(\n        PixelFormat::{},\n        Syntax::{},\n        Payload::{},\n        Operation::{},\n        ({}, {}, {}, {}),\n        {},\n    ),\n",
        pixel_format(&cell.format)?,
        transfer_syntax(&cell.transfer_syntax)?,
        payload_kind(&cell.payload_kind)?,
        operation(&cell.operation)?,
        cell.minimum_width,
        cell.minimum_height,
        rust_number(&cell.minimum_pixels),
        cell.minimum_count,
        rust_source_name(&cell.source),
    )
    .expect("writing to a String cannot fail");
    Ok(())
}

fn rust_source_name(name: &str) -> String {
    name.to_ascii_uppercase()
}

fn rust_number(value: &impl ToString) -> String {
    let digits = value.to_string();
    let mut rendered = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index != 0 && (digits.len() - index).is_multiple_of(3) {
            rendered.push('_');
        }
        rendered.push(digit);
    }
    rendered
}

fn pixel_format(value: &str) -> Result<&str, String> {
    match value {
        "Gray8" | "Rgb8" => Ok(value),
        _ => Err(format!("unsupported promotion pixel format {value}")),
    }
}

fn transfer_syntax(value: &str) -> Result<&str, String> {
    match value {
        "Jpeg2000Lossless" | "Jpeg2000Lossy" | "HtJpeg2000Lossless" | "HtJpeg2000Lossy" => {
            Ok(value)
        }
        _ => Err(format!("unsupported promotion transfer syntax {value}")),
    }
}

fn payload_kind(value: &str) -> Result<&str, String> {
    match value {
        "Jpeg2000Codestream" | "JphFile" => Ok(value),
        _ => Err(format!("unsupported promotion payload kind {value}")),
    }
}

fn operation(value: &str) -> Result<&str, String> {
    match value {
        "Full" | "Region" | "ScaledHalf" | "Repeated" => Ok(value),
        _ => Err(format!("unsupported promotion operation {value}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> Manifest {
        serde_json::from_str(include_str!("../routing-promotion-evidence.json"))
            .expect("checked-in promotion manifest")
    }

    #[test]
    fn checked_in_manifest_validates_and_renders_deterministically() {
        let manifest = manifest();
        validate(&manifest).expect("valid promotion manifest");
        assert_eq!(
            render(&manifest).expect("first render"),
            render(&manifest).expect("second render")
        );
    }

    #[test]
    fn checked_in_routing_tables_match_the_manifest() {
        let outputs = render(&manifest()).expect("render routing tables");

        assert_eq!(stale_output(repo_root(), &outputs), Ok(None));
    }

    #[test]
    fn a_table_that_differs_from_the_manifest_is_reported_stale() {
        let mut outputs = render(&manifest()).expect("render routing tables");
        outputs[0].1.push_str("// drift\n");

        assert_eq!(stale_output(repo_root(), &outputs), Ok(Some(outputs[0].0)));
    }

    fn cuda_output(manifest: &Manifest) -> String {
        render(manifest)
            .expect("render routing tables")
            .into_iter()
            .find(|(path, _)| path.contains("j2k-cuda"))
            .expect("CUDA routing table")
            .1
    }

    #[test]
    fn cuda_table_has_no_encode_cell_until_one_is_measured() {
        let manifest = manifest();

        assert!(manifest.cuda_host_output.is_empty());
        assert!(cuda_output(&manifest)
            .contains("const HOST_OUTPUT_CELLS: &[(u16, u32, u32, &str)] = &[];\n"));
    }

    #[test]
    fn a_measured_cuda_encode_cell_is_rendered_into_the_cuda_table() {
        let mut manifest = manifest();
        manifest.cuda_host_output.push(HostOutputCell {
            source: "cuda_part15".to_string(),
            source_components: 3,
            width: 2048,
            height: 2048,
        });
        validate(&manifest).expect("a CUDA cell citing CUDA evidence is valid");

        let output = cuda_output(&manifest);

        assert!(output.contains(
            "const HOST_OUTPUT_CELLS: &[(u16, u32, u32, &str)] = &[(3, 2048, 2048, CUDA_PART15)];\n"
        ));
        assert!(output.contains("pub(crate) fn auto_host_output_encode_qualifies("));
    }

    fn metal_output(manifest: &Manifest) -> String {
        render(manifest)
            .expect("render routing tables")
            .into_iter()
            .find(|(path, _)| path.contains("j2k-metal"))
            .expect("Metal routing table")
            .1
    }

    fn metal_source_name(manifest: &Manifest) -> String {
        manifest
            .sources
            .iter()
            .find(|source| source.backend == "metal")
            .expect("a Metal evidence source")
            .name
            .clone()
    }

    #[test]
    fn metal_lossy_rgb8_without_a_measured_size_never_qualifies() {
        let mut manifest = manifest();
        manifest.metal_lossy_rgb8 = None;
        validate(&manifest).expect("no lossy RGB8 threshold is valid");

        assert!(metal_output(&manifest).contains(
            "pub(crate) fn auto_lossy_rgb8_encode_qualifies(_pixels: usize) -> bool {\n    false\n}\n"
        ));
    }

    #[test]
    fn a_measured_metal_lossy_rgb8_threshold_is_rendered() {
        let mut manifest = manifest();
        let source = metal_source_name(&manifest);
        manifest.metal_lossy_rgb8 = Some(PixelThreshold {
            source: source.clone(),
            minimum_pixels: 4_194_304,
        });
        validate(&manifest).expect("a nonzero threshold citing Metal evidence is valid");

        assert!(metal_output(&manifest).contains(&format!(
            "    pixels >= 4_194_304 && SOURCE_EVIDENCE.contains(&{})\n",
            rust_source_name(&source)
        )));

        manifest.metal_lossy_rgb8 = Some(PixelThreshold {
            source,
            minimum_pixels: 0,
        });
        assert!(validate(&manifest).unwrap_err().contains("must be nonzero"));
    }

    #[test]
    fn metal_evidence_without_a_lossy_threshold_builds_only_for_macos_and_tests() {
        let mut manifest = manifest();
        manifest.metal_lossy_rgb8 = None;
        let source = rust_source_name(&metal_source_name(&manifest));

        let output = metal_output(&manifest);

        assert!(output.contains(&format!("{MACOS_OR_TEST_CFG}\nconst {source}: &str =")));
        assert!(output.contains(&format!(
            "{MACOS_OR_TEST_CFG}\npub(crate) const SOURCE_EVIDENCE: &[&str] ="
        )));
    }

    #[test]
    fn metal_evidence_for_a_lossy_threshold_builds_on_every_target() {
        let mut manifest = manifest();
        let source = metal_source_name(&manifest);
        manifest.metal_lossy_rgb8 = Some(PixelThreshold {
            source: source.clone(),
            minimum_pixels: 4_194_304,
        });

        let output = metal_output(&manifest);

        let source = rust_source_name(&source);
        assert!(output.contains(&format!("\nconst {source}: &str =")));
        assert!(!output.contains(&format!("{MACOS_OR_TEST_CFG}\nconst {source}: &str =")));
        assert!(output.contains("\n\npub(crate) const SOURCE_EVIDENCE: &[&str] ="));
    }

    #[test]
    fn cuda_evidence_builds_on_every_target() {
        assert!(!cuda_output(&manifest()).contains("#[cfg("));
    }

    #[test]
    fn the_metal_lossy_rgb8_key_is_required() {
        let mut json: serde_json::Value =
            serde_json::from_str(include_str!("../routing-promotion-evidence.json"))
                .expect("checked-in promotion manifest JSON");
        json.as_object_mut()
            .expect("manifest object")
            .remove("metal_lossy_rgb8");

        assert!(serde_json::from_value::<Manifest>(json).is_err());
    }

    #[test]
    fn host_output_cells_follow_rustfmt_array_layout() {
        let cell = |source_components, width| HostOutputCell {
            source: "metal_m4".to_string(),
            source_components,
            width,
            height: 2048,
        };
        let rendered = |cells: &[HostOutputCell]| {
            let mut out = String::new();
            render_host_output_cells(&mut out, cells);
            out
        };

        assert_eq!(
            rendered(&[cell(3, 2048)]),
            "const HOST_OUTPUT_CELLS: &[(u16, u32, u32, &str)] = &[(3, 2048, 2048, METAL_M4)];\n"
        );
        assert_eq!(
            rendered(&[cell(3, 2048), cell(1, 2048)]),
            "const HOST_OUTPUT_CELLS: &[(u16, u32, u32, &str)] =\n    &[(3, 2048, 2048, METAL_M4), (1, 2048, 2048, METAL_M4)];\n"
        );
        assert_eq!(
            rendered(&[cell(3, 1024), cell(1, 2048), cell(3, 2048)]),
            "const HOST_OUTPUT_CELLS: &[(u16, u32, u32, &str)] = &[\n    (3, 1024, 2048, METAL_M4),\n    (1, 2048, 2048, METAL_M4),\n    (3, 2048, 2048, METAL_M4),\n];\n"
        );
    }

    #[test]
    fn a_cuda_encode_cell_must_cite_cuda_evidence() {
        let mut manifest = manifest();
        let metal_source = metal_source_name(&manifest);
        manifest.cuda_host_output.push(HostOutputCell {
            source: metal_source,
            source_components: 3,
            width: 2048,
            height: 2048,
        });

        assert!(validate(&manifest)
            .unwrap_err()
            .contains("does not belong to cuda"));
    }

    #[test]
    fn invalid_hash_is_rejected() {
        let mut manifest = manifest();
        manifest.sources[0].artifact_sha256 = "not-a-hash".to_string();
        assert!(validate(&manifest)
            .unwrap_err()
            .contains("invalid artifact SHA-256"));
    }

    #[test]
    fn duplicate_workload_identity_is_rejected() {
        let mut manifest = manifest();
        manifest.cuda_decode.push(manifest.cuda_decode[0].clone());
        assert!(validate(&manifest)
            .unwrap_err()
            .contains("duplicate cuda decode workload identity"));
    }

    #[test]
    fn incomplete_operation_coverage_is_rejected() {
        let mut manifest = manifest();
        manifest.sources[0].operation_coverage.pop();
        assert!(validate(&manifest)
            .unwrap_err()
            .contains("required operation matrix"));
    }
}
