// SPDX-License-Identifier: MIT OR Apache-2.0

macro_rules! cuda_kernel_params {
    ($($arg:ident),+ $(,)?) => {
        [$(cuda_kernel_param(&mut $arg)),+]
    };
}

macro_rules! impl_cuda_htj2k_encoded_status_accessors {
    () => {
        /// HTJ2K cleanup segment length in bytes.
        pub fn cleanup_length(&self) -> u32 {
            htj2k_encoded_cleanup_length(self.status)
        }

        /// HTJ2K refinement segment length in bytes.
        pub fn refinement_length(&self) -> u32 {
            htj2k_encoded_refinement_length(self.status)
        }

        /// HTJ2K `SigProp` prefix length in bytes.
        pub fn sigprop_length(&self) -> u32 {
            htj2k_encoded_sigprop_length(self.status)
        }

        /// HTJ2K `MagRef` suffix length in bytes.
        pub fn magref_length(&self) -> u32 {
            htj2k_encoded_magref_length(self.status)
        }

        /// Number of coding passes in the encoded payload.
        pub fn num_coding_passes(&self) -> u8 {
            htj2k_encoded_num_coding_passes(self.status)
        }

        /// Number of missing most-significant bitplanes.
        pub fn num_zero_bitplanes(&self) -> u8 {
            htj2k_encoded_num_zero_bitplanes(self.status)
        }

        /// Kernel status row downloaded after dispatch.
        pub fn status(&self) -> CudaHtj2kEncodeStatus {
            self.status
        }

        /// CUDA execution counters for the encode dispatch.
        pub fn execution(&self) -> CudaExecutionStats {
            self.execution
        }

        /// CUDA event timings for the encode dispatch.
        pub fn stage_timings(&self) -> CudaHtj2kEncodeStageTimings {
            self.stage_timings
        }
    };
}

macro_rules! prove_gpu_abi_layout {
    ($ty:ty, $offset:expr;) => {
        let _: [(); core::mem::size_of::<$ty>()] = [(); $offset];
    };
    ($ty:ty, $offset:expr; $field:ident: $field_ty:ty $(, $rest:ident: $rest_ty:ty)*) => {
        let _: [(); core::mem::offset_of!($ty, $field)] = [(); $offset];
        prove_gpu_abi_layout!($ty, $offset + core::mem::size_of::<$field_ty>(); $($rest: $rest_ty),*);
    };
}

macro_rules! impl_gpu_abi {
    ($($ty:ty { $first:ident: $first_ty:ty $(, $field:ident: $field_ty:ty)* $(,)? }),+ $(,)?) => {
        $(
            const _: () = {
                fn assert_field_types(value: &$ty) {
                    let _: &$first_ty = &value.$first;
                    $(let _: &$field_ty = &value.$field;)*
                }
                let _ = assert_field_types;
                prove_gpu_abi_layout!($ty, 0; $first: $first_ty $(, $field: $field_ty)*);
            };

            // SAFETY: compile-time offsets prove a padding-free repr(C)
            // representation composed solely of initialized numeric fields.
            unsafe impl j2k_core::accelerator::GpuAbi for $ty {
                const NAME: &'static str = stringify!($ty);
            }
        )+
    };
}
