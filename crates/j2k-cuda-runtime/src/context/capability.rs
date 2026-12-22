// SPDX-License-Identifier: MIT OR Apache-2.0

//! The GPU generation a device has and the kernels need.

use std::{ffi::c_int, fmt};

use crate::{
    driver::{CuDevice, Driver},
    error::CudaError,
};

const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// `--arch` the kernels of this build were compiled for, such as `sm_80`. The
/// build script sets it for every CUDA crate alike.
const KERNEL_ARCH: &str = env!("J2K_CUDA_KERNEL_ARCH");

/// A CUDA compute capability, such as 8.0 for Ampere.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct ComputeCapability {
    major: c_int,
    minor: c_int,
}

impl ComputeCapability {
    pub(super) fn of_device(driver: &Driver, device: CuDevice) -> Result<Self, CudaError> {
        let read = |attribute| {
            let mut value = 0;
            // SAFETY: CUDA writes one integer to the provided pointer, for a
            // device handle that cuDeviceGet returned.
            driver.check("cuDeviceGetAttribute", unsafe {
                (driver.cu_device_get_attribute)(&raw mut value, attribute, device)
            })?;
            Ok::<_, CudaError>(value)
        };
        Ok(Self {
            major: read(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            minor: read(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        })
    }

    /// An error unless a device of this capability can load the kernels. PTX
    /// runs on the capability it targets and every later one.
    pub(super) fn require_kernel_support(self) -> Result<(), CudaError> {
        self.require_arch(KERNEL_ARCH)
    }

    fn require_arch(self, arch: &str) -> Result<(), CudaError> {
        match Self::of_arch(arch) {
            Some(needed) if self < needed => Err(CudaError::Unavailable {
                message: format!(
                    "the GPU has compute capability {self}, but the kernels need {needed} or newer"
                ),
            }),
            // An architecture name this doesn't know is left to the driver.
            _ => Ok(()),
        }
    }

    /// The capability `arch` names: its last digit is the minor version, and
    /// a letter may follow, as in `sm_90a`.
    fn of_arch(arch: &str) -> Option<Self> {
        let digits = arch
            .strip_prefix("sm_")?
            .trim_end_matches(|c: char| c.is_ascii_lowercase());
        let number: c_int = digits.parse().ok()?;
        (number >= 10).then_some(Self {
            major: number / 10,
            minor: number % 10,
        })
    }
}

impl fmt::Display for ComputeCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

#[cfg(test)]
mod tests {
    use super::{ComputeCapability, KERNEL_ARCH};

    const fn capability(major: i32, minor: i32) -> ComputeCapability {
        ComputeCapability { major, minor }
    }

    #[test]
    fn architecture_names_give_their_compute_capability() {
        for (arch, expected) in [
            ("sm_75", Some(capability(7, 5))),
            ("sm_80", Some(capability(8, 0))),
            ("sm_90a", Some(capability(9, 0))),
            ("sm_103", Some(capability(10, 3))),
            ("sm_", None),
            ("sm_8", None),
            ("compute_80", None),
        ] {
            assert_eq!(ComputeCapability::of_arch(arch), expected, "{arch}");
        }
        assert!(ComputeCapability::of_arch(KERNEL_ARCH).is_some());
    }

    #[test]
    fn a_gpu_older_than_the_kernels_is_unavailable() {
        for old in [capability(7, 0), capability(7, 5)] {
            let error = old.require_arch("sm_80").expect_err("too old");
            assert!(error.is_unavailable());
            assert_eq!(
                error.to_string(),
                format!(
                    "CUDA is unavailable: the GPU has compute capability {old}, \
                     but the kernels need 8.0 or newer"
                )
            );
        }
        for supported in [capability(8, 0), capability(8, 9), capability(10, 0)] {
            supported.require_arch("sm_80").expect("new enough");
        }
        capability(7, 5).require_arch("sm_75").expect("own target");
        capability(8, 9)
            .require_arch("future")
            .expect("unknown name");
    }
}
