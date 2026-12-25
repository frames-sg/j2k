use thiserror::Error;

#[derive(Clone, Copy, Debug)]
pub struct Component<'a> {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub signed: bool,
    /// Horizontal and vertical strides used to undo decoder-side replication.
    ///
    /// Use `(1, 1)` when the decoder retained the codestream component's
    /// native sampling grid.
    pub post_decode_subsampling: (u8, u8),
    pub samples: &'a [i64],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormalizationTarget {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub signed: bool,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum NormalizationError {
    #[error("invalid decoded component: {0}")]
    InvalidSource(&'static str),
    #[error("reference dimensions exceed decoded component dimensions")]
    Dimensions,
    #[error("reference signedness differs from decoded component signedness")]
    Signedness,
    #[error("reference bit depth exceeds decoded component bit depth")]
    BitDepth,
    #[error("cannot allocate normalized component")]
    Allocation,
}

pub fn normalize_component(
    source: Component<'_>,
    target: NormalizationTarget,
) -> Result<Vec<i64>, NormalizationError> {
    validate_source(source)?;
    let (horizontal_step, vertical_step) = source.post_decode_subsampling;
    let sampled_width = source.width.div_ceil(u32::from(horizontal_step));
    let sampled_height = source.height.div_ceil(u32::from(vertical_step));
    if target.width == 0
        || target.height == 0
        || target.width > sampled_width
        || target.height > sampled_height
    {
        return Err(NormalizationError::Dimensions);
    }
    if target.signed != source.signed {
        return Err(NormalizationError::Signedness);
    }
    if target.bit_depth == 0 || target.bit_depth > source.bit_depth {
        return Err(NormalizationError::BitDepth);
    }

    let source_width = source.width as usize;
    let target_width = target.width as usize;
    let target_height = target.height as usize;
    let horizontal_step = usize::from(horizontal_step);
    let vertical_step = usize::from(vertical_step);
    let shift = source.bit_depth - target.bit_depth;
    let (minimum, maximum) = sample_range(source.bit_depth, source.signed);
    let target_len = target_width
        .checked_mul(target_height)
        .ok_or(NormalizationError::Dimensions)?;
    let mut normalized = Vec::new();
    normalized
        .try_reserve_exact(target_len)
        .map_err(|_| NormalizationError::Allocation)?;
    for row in source
        .samples
        .chunks_exact(source_width)
        .step_by(vertical_step)
        .take(target_height)
    {
        normalized.extend(
            row.iter()
                .step_by(horizontal_step)
                .take(target_width)
                .map(|sample| sample.clamp(&minimum, &maximum) >> shift),
        );
    }
    Ok(normalized)
}

fn validate_source(source: Component<'_>) -> Result<(), NormalizationError> {
    if source.width == 0
        || source.height == 0
        || !(1..=32).contains(&source.bit_depth)
        || source.post_decode_subsampling.0 == 0
        || source.post_decode_subsampling.1 == 0
    {
        return Err(NormalizationError::InvalidSource(
            "dimensions and bit depth must be non-zero",
        ));
    }
    let expected = (source.width as usize)
        .checked_mul(source.height as usize)
        .ok_or(NormalizationError::InvalidSource("dimensions overflow"))?;
    if source.samples.len() != expected {
        return Err(NormalizationError::InvalidSource(
            "sample length does not match dimensions",
        ));
    }
    Ok(())
}

fn sample_range(bit_depth: u8, signed: bool) -> (i64, i64) {
    if signed {
        let limit = 1_i64 << (bit_depth - 1);
        (-limit, limit - 1)
    } else {
        (0, (1_i64 << bit_depth) - 1)
    }
}
