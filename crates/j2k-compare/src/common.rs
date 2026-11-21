// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{path::Path, process::Command};

use crate::{parse_positive_usize, usize_to_f64};
pub use j2k_test_support::canonicalize_manifest_row_path;

const CORPUS_CATEGORY_RULES: &[(&str, &str)] = &[
    ("iso", "conformance"),
    ("conformance", "conformance"),
    ("openjpeg", "interop"),
    ("openjph", "interop"),
    ("jpylyzer", "parser-robustness"),
    ("kodak", "natural-image"),
    ("tecnick", "natural-image"),
    ("testimages", "natural-image"),
    ("clic", "natural-image"),
    ("div2k", "natural-image"),
    ("flickr2k", "natural-image"),
    ("sipi", "natural-image"),
    ("curiosity", "natural-image"),
    ("phoronix", "natural-image"),
    ("dicom", "medical-domain"),
    ("wsi", "medical-domain"),
    ("tcia", "medical-domain"),
    ("idc", "medical-domain"),
    ("camelyon", "medical-domain"),
    ("panda", "medical-domain"),
    ("tcga", "medical-domain"),
    ("openslide", "medical-domain"),
    ("space", "remote-sensing"),
    ("sentinel", "remote-sensing"),
    ("landsat", "remote-sensing"),
    ("nitf", "remote-sensing"),
    ("gdal", "remote-sensing"),
    ("spot", "remote-sensing"),
    ("pleiades", "remote-sensing"),
];

/// Infers the benchmark corpus category from a path.
///
/// Rules are case-insensitive and intentionally ordered: when a path contains
/// more than one known corpus marker, the first rule wins.
#[must_use]
pub fn infer_corpus_category(path: &Path) -> &'static str {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    CORPUS_CATEGORY_RULES
        .iter()
        .find_map(|(needle, category)| lower.contains(needle).then_some(*category))
        .unwrap_or("external-unspecified")
}

pub fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
}

pub fn env_falsey(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|value| matches!(value.as_str(), "0" | "false" | "FALSE" | "no" | "off"))
}

pub fn combined_batch_sizes(case_batch_sizes: &[usize], mixed_batch_sizes: &[usize]) -> Vec<usize> {
    let mut values = case_batch_sizes
        .iter()
        .chain(mixed_batch_sizes.iter())
        .copied()
        .collect::<Vec<_>>();
    values.sort_unstable();
    values.dedup();
    values
}

pub fn parse_batch_sizes(value: &str, label: &str) -> Result<Vec<usize>, String> {
    let values = value
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| parse_positive_usize(part, label))
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err(format!("{label} must include at least one batch size"));
    }
    Ok(values)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BatchSizeConfig {
    pub case_batch_sizes: Vec<usize>,
    pub mixed_batch_sizes: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchSizeEnv<'a> {
    pub case_batch_sizes: &'a str,
    pub mixed_batch_sizes: &'a str,
    pub legacy_batch_sizes: &'a str,
    pub legacy_batch_size: Option<&'a str>,
}

pub fn batch_size_config_from_env(
    env: BatchSizeEnv<'_>,
    default_case_batch_sizes: &[usize],
    default_mixed_batch_sizes: &[usize],
) -> Result<BatchSizeConfig, String> {
    let case_batch_sizes = std::env::var(env.case_batch_sizes).ok();
    let mixed_batch_sizes = std::env::var(env.mixed_batch_sizes).ok();
    let legacy = legacy_batch_sizes_from_env(env)?;
    batch_size_config_from_values(
        case_batch_sizes.as_deref(),
        mixed_batch_sizes.as_deref(),
        legacy,
        env.case_batch_sizes,
        env.mixed_batch_sizes,
        default_case_batch_sizes,
        default_mixed_batch_sizes,
    )
}

pub fn batch_size_config_from_values(
    case_batch_sizes: Option<&str>,
    mixed_batch_sizes: Option<&str>,
    legacy: Option<Vec<usize>>,
    case_batch_sizes_label: &str,
    mixed_batch_sizes_label: &str,
    default_case_batch_sizes: &[usize],
    default_mixed_batch_sizes: &[usize],
) -> Result<BatchSizeConfig, String> {
    let case_batch_sizes = if let Some(value) = case_batch_sizes {
        parse_batch_sizes(value, case_batch_sizes_label)?
    } else if let Some(values) = &legacy {
        values.clone()
    } else {
        default_case_batch_sizes.to_vec()
    };
    let mixed_batch_sizes = if let Some(value) = mixed_batch_sizes {
        parse_batch_sizes(value, mixed_batch_sizes_label)?
    } else if let Some(values) = legacy {
        values
    } else {
        default_mixed_batch_sizes.to_vec()
    };
    Ok(BatchSizeConfig {
        case_batch_sizes,
        mixed_batch_sizes,
    })
}

pub fn legacy_batch_sizes_from_env(env: BatchSizeEnv<'_>) -> Result<Option<Vec<usize>>, String> {
    if let Ok(value) = std::env::var(env.legacy_batch_sizes) {
        return parse_batch_sizes(&value, env.legacy_batch_sizes).map(Some);
    }
    if let Some(name) = env.legacy_batch_size {
        if let Ok(value) = std::env::var(name) {
            return parse_batch_sizes(&value, name).map(Some);
        }
    }
    Ok(None)
}

pub fn optional_manifest_column(headers: &[&str], name: &str) -> Option<usize> {
    headers.iter().position(|header| *header == name)
}

pub fn manifest_column(
    headers: &[&str],
    name: &str,
    manifest_label: &str,
) -> Result<usize, String> {
    optional_manifest_column(headers, name)
        .ok_or_else(|| format!("{manifest_label} manifest is missing required {name:?} column"))
}

pub fn manifest_field<'a>(
    fields: &'a [&str],
    index: usize,
    name: &str,
    row_number: usize,
    manifest_label: &str,
) -> Result<&'a str, String> {
    fields.get(index).copied().ok_or_else(|| {
        format!("{manifest_label} manifest row {row_number} is missing {name:?} field")
    })
}

pub fn manifest_required_value(
    fields: &[&str],
    index: usize,
    name: &str,
    row_number: usize,
    manifest_label: &str,
) -> Result<String, String> {
    let value = manifest_field(fields, index, name, row_number, manifest_label)?.trim();
    if value.is_empty() {
        return Err(format!(
            "{manifest_label} manifest row {row_number} has empty required {name:?} field"
        ));
    }
    validate_manifest_value(value, name, row_number, manifest_label)?;
    Ok(value.to_string())
}

pub fn manifest_optional_value(
    fields: &[&str],
    index: Option<usize>,
    name: &str,
    row_number: usize,
    manifest_label: &str,
) -> Result<Option<String>, String> {
    let Some(index) = index else {
        return Ok(None);
    };
    let value = manifest_field(fields, index, name, row_number, manifest_label)?.trim();
    if value.is_empty() {
        return Ok(None);
    }
    validate_manifest_value(value, name, row_number, manifest_label)?;
    Ok(Some(value.to_string()))
}

fn validate_manifest_value(
    value: &str,
    name: &str,
    row_number: usize,
    manifest_label: &str,
) -> Result<(), String> {
    if value.chars().any(char::is_control) {
        return Err(format!(
            "{manifest_label} manifest row {row_number} field {name:?} contains a control character"
        ));
    }
    Ok(())
}

pub fn sanitized_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("unnamed")
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

pub fn external_source_label(
    path: &Path,
    control_character_message: &str,
) -> Result<String, String> {
    let source_path = path.display().to_string();
    if source_path.chars().any(char::is_control) {
        return Err(format!(
            "{control_character_message}: {}",
            source_path.escape_debug()
        ));
    }
    Ok(format!("external:{source_path}"))
}

/// CPU time and page faults the whole process has used, from `getrusage`.
///
/// Benchmarks take a snapshot before and after timed work and report the
/// difference per decoded image, so allocator churn (system time, minor
/// faults) is visible next to wall time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProcessUsage {
    /// User CPU seconds over all threads.
    pub user_seconds: f64,
    /// System CPU seconds over all threads.
    pub system_seconds: f64,
    /// Page faults served without I/O (page reclaims on macOS).
    pub minor_faults: u64,
    /// Page faults that needed I/O.
    pub major_faults: u64,
}

impl ProcessUsage {
    /// The process's usage so far, or `None` where `getrusage` is unavailable
    /// or fails.
    #[cfg(unix)]
    #[expect(
        unsafe_code,
        reason = "getrusage writes the process usage into a caller-owned struct"
    )]
    #[must_use]
    pub fn now() -> Option<Self> {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` is a valid, writable `rusage` for the duration of
        // the call, and `RUSAGE_SELF` is a supported `who` value.
        let status = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if status != 0 {
            return None;
        }
        // SAFETY: the struct was zero-initialized, which is a valid `rusage`
        // (it holds only integers), and `getrusage` succeeded in filling it.
        let usage = unsafe { usage.assume_init() };
        let seconds = |time: libc::timeval| {
            let whole = u32::try_from(time.tv_sec).map_or(f64::MAX, f64::from);
            whole + u32::try_from(time.tv_usec).map_or(0.0, f64::from) / 1_000_000.0
        };
        Some(Self {
            user_seconds: seconds(usage.ru_utime),
            system_seconds: seconds(usage.ru_stime),
            minor_faults: u64::try_from(usage.ru_minflt).unwrap_or(0),
            major_faults: u64::try_from(usage.ru_majflt).unwrap_or(0),
        })
    }

    /// Always `None`: process usage is only read on Unix hosts.
    #[cfg(not(unix))]
    #[must_use]
    pub fn now() -> Option<Self> {
        None
    }

    /// The usage between `earlier` and `self`.
    #[must_use]
    pub fn since(self, earlier: Self) -> Self {
        Self {
            user_seconds: (self.user_seconds - earlier.user_seconds).max(0.0),
            system_seconds: (self.system_seconds - earlier.system_seconds).max(0.0),
            minor_faults: self.minor_faults.saturating_sub(earlier.minor_faults),
            major_faults: self.major_faults.saturating_sub(earlier.major_faults),
        }
    }

    /// The sum of two usage intervals.
    #[must_use]
    pub fn plus(self, other: Self) -> Self {
        Self {
            user_seconds: self.user_seconds + other.user_seconds,
            system_seconds: self.system_seconds + other.system_seconds,
            minor_faults: self.minor_faults.saturating_add(other.minor_faults),
            major_faults: self.major_faults.saturating_add(other.major_faults),
        }
    }
}

pub fn dimensions_label(width: u32, height: u32) -> String {
    format!("{width}x{height}")
}

pub fn build_profile_label() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release-like"
    }
}

pub fn git_revision_label() -> String {
    git_revision().unwrap_or_else(|error| format!("unavailable:{error}"))
}

pub fn git_revision() -> Result<String, String> {
    command_stdout("git", &["rev-parse", "--short=12", "HEAD"])
}

pub fn git_dirty_label() -> String {
    git_dirty_status().map_or_else(|error| format!("unavailable:{error}"), str::to_string)
}

pub fn git_dirty_status() -> Result<&'static str, String> {
    let output = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .map_err(|error| format!("git:{error}"))?;
    if !output.status.success() {
        return Err(format!("git:status:{}", output.status));
    }
    if output.stdout.is_empty() {
        Ok("clean")
    } else {
        Ok("dirty")
    }
}

pub fn host_hardware_label() -> String {
    host_hardware_from_platform().unwrap_or_else(|error| format!("unavailable:{error}"))
}

#[cfg(target_os = "macos")]
fn host_hardware_from_platform() -> Result<String, String> {
    command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
}

#[cfg(target_os = "linux")]
fn host_hardware_from_platform() -> Result<String, String> {
    let cpuinfo =
        std::fs::read_to_string("/proc/cpuinfo").map_err(|error| format!("cpuinfo:{error}"))?;
    cpuinfo
        .lines()
        .find_map(|line| line.strip_prefix("model name\t: "))
        .map(str::to_string)
        .ok_or_else(|| "cpuinfo:model-name-missing".to_string())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn host_hardware_from_platform() -> Result<String, String> {
    Err("unsupported-platform".to_string())
}

fn command_stdout(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|error| format!("{program}:{error}"))?;
    if !output.status.success() {
        return Err(format!("{program}:status:{}", output.status));
    }
    let stdout = String::from_utf8(output.stdout).map_err(|error| format!("{program}:{error}"))?;
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        Err(format!("{program}:empty-output"))
    } else {
        Ok(trimmed.to_string())
    }
}

pub fn is_publishable_license_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "apache-2.0"
            | "bsd"
            | "bsd-2-clause"
            | "bsd-3-clause"
            | "cc-by"
            | "cc-by-4.0"
            | "cc0"
            | "mit"
            | "open-data"
            | "permissive"
            | "permissive-test-fixture"
            | "public-domain"
            | "redistributable"
            | "redistributable-with-attribution"
    )
}

pub fn default_batch_sizes_present(batch_sizes: &[usize], default_batch_sizes: &[usize]) -> bool {
    default_batch_sizes
        .iter()
        .all(|required| batch_sizes.contains(required))
}

pub fn join_usizes(values: &[usize]) -> String {
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

pub fn join_string_labels(values: &[String]) -> String {
    if values.is_empty() {
        "none".to_string()
    } else {
        values.join(",")
    }
}

pub fn append_na_columns(row: &mut Vec<String>, count: usize) {
    row.extend((0..count).map(|_| "NA".to_string()));
}

pub fn skipped_external_mixed_prefix(
    tool_label: &str,
    batch_name: &str,
    method_label: &str,
) -> Vec<String> {
    vec![
        tool_label.to_string(),
        batch_name.to_string(),
        method_label.to_string(),
        "skipped".to_string(),
        "external:mixed".to_string(),
    ]
}

pub fn append_batch_input_columns(
    row: &mut Vec<String>,
    batch_size: usize,
    repeats: usize,
    input_bytes_per_repeat: usize,
    input_digest: String,
) {
    row.push(batch_size.to_string());
    row.push(repeats.to_string());
    row.push(input_bytes_per_repeat.to_string());
    row.push(input_digest);
}

pub fn join_tsv_row(row: &[String]) -> String {
    row.join("\t")
}

pub fn mib_per_second(bytes: usize, elapsed_us: f64) -> f64 {
    if elapsed_us <= 0.0 {
        return 0.0;
    }
    (usize_to_f64(bytes) / (1024.0 * 1024.0)) / (elapsed_us / 1_000_000.0)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{batch_size_config_from_values, infer_corpus_category, BatchSizeConfig};

    #[test]
    fn batch_size_config_preserves_defaults_and_independent_legacy_overrides() {
        for (case_sizes, mixed_sizes, legacy, expected_case, expected_mixed) in [
            (None, None, None, vec![1], vec![1, 16, 256, 1024]),
            (Some("3"), None, Some(vec![2, 4]), vec![3], vec![2, 4]),
            (
                None,
                Some("8,16"),
                Some(vec![2, 4]),
                vec![2, 4],
                vec![8, 16],
            ),
        ] {
            let config = batch_size_config_from_values(
                case_sizes,
                mixed_sizes,
                legacy,
                "case batch sizes",
                "mixed batch sizes",
                &[1],
                &[1, 16, 256, 1024],
            )
            .expect("batch size config parses");

            assert_eq!(
                config,
                BatchSizeConfig {
                    case_batch_sizes: expected_case,
                    mixed_batch_sizes: expected_mixed,
                },
                "case sizes {case_sizes:?}, mixed sizes {mixed_sizes:?}"
            );
        }
    }

    #[test]
    fn corpus_category_rules_cover_every_supported_needle() {
        for (needle, expected) in [
            ("iso", "conformance"),
            ("conformance", "conformance"),
            ("openjpeg", "interop"),
            ("openjph", "interop"),
            ("jpylyzer", "parser-robustness"),
            ("kodak", "natural-image"),
            ("tecnick", "natural-image"),
            ("testimages", "natural-image"),
            ("clic", "natural-image"),
            ("div2k", "natural-image"),
            ("flickr2k", "natural-image"),
            ("sipi", "natural-image"),
            ("curiosity", "natural-image"),
            ("phoronix", "natural-image"),
            ("dicom", "medical-domain"),
            ("wsi", "medical-domain"),
            ("tcia", "medical-domain"),
            ("idc", "medical-domain"),
            ("camelyon", "medical-domain"),
            ("panda", "medical-domain"),
            ("tcga", "medical-domain"),
            ("openslide", "medical-domain"),
            ("space", "remote-sensing"),
            ("sentinel", "remote-sensing"),
            ("landsat", "remote-sensing"),
            ("nitf", "remote-sensing"),
            ("gdal", "remote-sensing"),
            ("spot", "remote-sensing"),
            ("pleiades", "remote-sensing"),
        ] {
            let path = format!("corpora/{needle}/sample.jp2");
            assert_eq!(
                infer_corpus_category(Path::new(&path)),
                expected,
                "{needle}"
            );
        }
    }

    #[test]
    fn corpus_category_precedence_is_stable() {
        for (path, expected) in [
            (
                "iso/openjpeg/jpylyzer/kodak/wsi/sentinel.jp2",
                "conformance",
            ),
            ("openjpeg/jpylyzer/kodak/wsi/sentinel.jp2", "interop"),
            ("jpylyzer/kodak/wsi/sentinel.jp2", "parser-robustness"),
            ("kodak/wsi/sentinel.jp2", "natural-image"),
            ("wsi/sentinel.jp2", "medical-domain"),
        ] {
            assert_eq!(infer_corpus_category(Path::new(path)), expected, "{path}");
        }
    }

    #[test]
    fn corpus_category_is_case_insensitive_and_has_a_fallback() {
        assert_eq!(
            infer_corpus_category(Path::new("CORPORA/OPENJPH/IMAGE.JPH")),
            "interop"
        );
        assert_eq!(
            infer_corpus_category(Path::new("corpora/unknown/image.jp2")),
            "external-unspecified"
        );
    }
}
