// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inputs for the routing benchmarks' diagnostic groups, which are not
//! written to the routing evidence.

use std::{
    fs,
    path::{Path, PathBuf},
};

use super::{read_bounded_regular_file, sha256_hex, AutoRoutingWorkload};

const SOC: [u8; 2] = [0xff, 0x4f];
const SOT: [u8; 2] = [0xff, 0x90];
const COM: [u8; 2] = [0xff, 0x64];
const JP2_SIGNATURE: [u8; 12] = [0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0d, 0x0a, 0x87, 0x0a];
/// Largest sibling file the distinct-batch diagnostics read.
const MAX_SIBLING_BYTES: u64 = 64 * 1024 * 1024;

/// Return `input` with a COM marker segment holding `tag` added to its
/// codestream's main header.
///
/// The segment goes before the first SOT, so the variant decodes to the same
/// pixels but is a codestream no decoder has seen. `input` is a raw
/// codestream or a JP2/JPH file. In a file, the segment goes
/// into the codestream of its `jp2c` box, whose length grows to match.
///
/// # Errors
///
/// Returns an error when `input` is neither a codestream nor a JP2/JPH file
/// with a `jp2c` box, or its main header or boxes are malformed.
pub fn auto_routing_cold_variant(input: &[u8], tag: u64) -> Result<Vec<u8>, String> {
    if input.starts_with(&SOC) {
        return codestream_with_comment(input, tag);
    }
    if input.starts_with(&JP2_SIGNATURE) {
        return file_with_comment(input, tag);
    }
    Err("input is neither a JPEG 2000 codestream nor a JP2/JPH file".to_string())
}

fn comment_segment(tag: u64) -> Vec<u8> {
    let text = format!("j2k cold-plan variant {tag:016x}");
    // Lcom counts itself, Rcom and the text. The text is a few dozen bytes.
    let length = u16::try_from(4 + text.len()).unwrap_or(u16::MAX);
    let mut segment = Vec::with_capacity(2 + usize::from(length));
    segment.extend_from_slice(&COM);
    segment.extend_from_slice(&length.to_be_bytes());
    // Rcom 1: the comment is Latin-1 text.
    segment.extend_from_slice(&1_u16.to_be_bytes());
    segment.extend_from_slice(text.as_bytes());
    segment
}

fn codestream_with_comment(codestream: &[u8], tag: u64) -> Result<Vec<u8>, String> {
    let mut offset = SOC.len();
    loop {
        let marker = codestream
            .get(offset..offset + 4)
            .ok_or_else(|| format!("main header ends at byte {offset} before the first SOT"))?;
        if marker[..2] == SOT {
            break;
        }
        if marker[0] != 0xff {
            return Err(format!("no marker at main-header byte {offset}"));
        }
        let length = usize::from(u16::from_be_bytes([marker[2], marker[3]]));
        if length < 2 {
            return Err(format!("marker segment at byte {offset} is too short"));
        }
        offset += 2 + length;
    }
    let segment = comment_segment(tag);
    let mut variant = Vec::with_capacity(codestream.len() + segment.len());
    variant.extend_from_slice(&codestream[..offset]);
    variant.extend_from_slice(&segment);
    variant.extend_from_slice(&codestream[offset..]);
    Ok(variant)
}

/// One top-level box: where it starts, its header length, and its total
/// length, which runs to the end of the file when the box says so.
struct BoxSpan {
    start: usize,
    header: usize,
    length: usize,
    to_end: bool,
    extended: bool,
}

fn next_box(file: &[u8], start: usize) -> Result<(BoxSpan, [u8; 4]), String> {
    let header = file
        .get(start..start + 8)
        .ok_or_else(|| format!("box header at byte {start} is truncated"))?;
    let declared = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let kind = [header[4], header[5], header[6], header[7]];
    let remaining = file.len() - start;
    let span = match declared {
        0 => BoxSpan {
            start,
            header: 8,
            length: remaining,
            to_end: true,
            extended: false,
        },
        1 => {
            let extended = file
                .get(start + 8..start + 16)
                .ok_or_else(|| format!("extended box length at byte {start} is truncated"))?;
            let mut bytes = [0_u8; 8];
            bytes.copy_from_slice(extended);
            BoxSpan {
                start,
                header: 16,
                length: usize::try_from(u64::from_be_bytes(bytes))
                    .map_err(|_| format!("box at byte {start} is too long"))?,
                to_end: false,
                extended: true,
            }
        }
        declared => BoxSpan {
            start,
            header: 8,
            length: usize::try_from(declared)
                .map_err(|_| format!("box at byte {start} is too long"))?,
            to_end: false,
            extended: false,
        },
    };
    if span.length < span.header || span.length > remaining {
        return Err(format!("box at byte {start} has an invalid length"));
    }
    Ok((span, kind))
}

fn file_with_comment(file: &[u8], tag: u64) -> Result<Vec<u8>, String> {
    let mut start = 0;
    while start < file.len() {
        let (span, kind) = next_box(file, start)?;
        if &kind != b"jp2c" {
            start += span.length;
            continue;
        }
        let payload = &file[span.start + span.header..span.start + span.length];
        let codestream = codestream_with_comment(payload, tag)?;
        let new_length = span.header + codestream.len();
        let mut variant = Vec::with_capacity(file.len() + codestream.len() - payload.len());
        variant.extend_from_slice(&file[..span.start]);
        if span.extended {
            variant.extend_from_slice(&1_u32.to_be_bytes());
            variant.extend_from_slice(b"jp2c");
            let new_length = u64::try_from(new_length)
                .map_err(|_| "the jp2c box length does not fit 64 bits".to_string())?;
            variant.extend_from_slice(&new_length.to_be_bytes());
        } else {
            let declared = if span.to_end {
                0
            } else {
                u32::try_from(new_length)
                    .map_err(|_| "the jp2c box would outgrow a 32-bit length".to_string())?
            };
            variant.extend_from_slice(&declared.to_be_bytes());
            variant.extend_from_slice(b"jp2c");
        }
        variant.extend_from_slice(&codestream);
        variant.extend_from_slice(&file[span.start + span.length..]);
        return Ok(variant);
    }
    Err("file has no jp2c box".to_string())
}

/// Distinct sibling files of a decode workload chosen for a diagnostic batch.
#[derive(Debug, Default)]
pub struct AutoRoutingSiblings {
    /// Accepted siblings, by path, in file-name order.
    pub inputs: Vec<(PathBuf, Vec<u8>)>,
    /// Why each other candidate was passed over.
    pub skipped: Vec<String>,
}

/// Read up to `count` siblings of `workload`: regular files with its
/// extension in its directory, by file name, whose bytes differ from the
/// workload's and from each other and which `accept` takes.
///
/// Siblings are not pinned by the manifest, so any that cannot be read, that
/// repeat an earlier input, or that `accept` refuses are skipped with a
/// reason rather than failing the run.
///
/// # Errors
///
/// Returns an error only when the workload's directory cannot be listed.
pub fn load_auto_routing_siblings(
    workload: &AutoRoutingWorkload,
    count: usize,
    mut accept: impl FnMut(&Path, &[u8]) -> Result<(), String>,
) -> Result<AutoRoutingSiblings, String> {
    let mut siblings = AutoRoutingSiblings::default();
    let mut hashes = vec![sha256_hex(&workload.bytes)];
    for path in sibling_paths(&workload.path)? {
        if siblings.inputs.len() == count {
            break;
        }
        let bytes = match read_bounded_regular_file(&path, MAX_SIBLING_BYTES, "sibling") {
            Ok(bytes) => bytes,
            Err(error) => {
                siblings.skipped.push(error);
                continue;
            }
        };
        let hash = sha256_hex(&bytes);
        if hashes.contains(&hash) {
            siblings
                .skipped
                .push(format!("{} repeats an earlier input", path.display()));
            continue;
        }
        if let Err(reason) = accept(&path, &bytes) {
            siblings
                .skipped
                .push(format!("{}: {reason}", path.display()));
            continue;
        }
        hashes.push(hash);
        siblings.inputs.push((path, bytes));
    }
    Ok(siblings)
}

fn sibling_paths(case_path: &Path) -> Result<Vec<PathBuf>, String> {
    let Some(directory) = case_path.parent() else {
        return Ok(Vec::new());
    };
    let extension = case_path.extension();
    let entries = fs::read_dir(directory)
        .map_err(|error| format!("list siblings in {}: {error}", directory.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|error| format!("list siblings in {}: {error}", directory.display()))?
            .path();
        if path.extension() == extension && path != case_path {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}
