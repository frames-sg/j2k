// SPDX-License-Identifier: MIT OR Apache-2.0

/// CPU parallelism policy for JPEG 2000 decode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CpuDecodeParallelism {
    /// Allow concurrent tile and code-block decoding with the `parallel`
    /// feature. Otherwise decoding stays on the caller's thread.
    #[default]
    Auto,
    /// Keep code-block decode serial for callers that already parallelize tiles.
    Serial,
}

impl CpuDecodeParallelism {
    pub(crate) const fn to_native(self) -> j2k_native::CpuDecodeParallelism {
        match self {
            Self::Auto if cfg!(feature = "parallel") => j2k_native::CpuDecodeParallelism::Auto,
            Self::Auto | Self::Serial => j2k_native::CpuDecodeParallelism::Serial,
        }
    }

    pub(crate) fn native_context<'a>(self) -> j2k_native::DecoderContext<'a> {
        let mut context = j2k_native::DecoderContext::default();
        context.set_cpu_decode_parallelism(self.to_native());
        context
    }

    pub(crate) const fn from_native(parallelism: j2k_native::CpuDecodeParallelism) -> Self {
        match parallelism {
            j2k_native::CpuDecodeParallelism::Auto => Self::Auto,
            j2k_native::CpuDecodeParallelism::Serial => Self::Serial,
        }
    }
}
