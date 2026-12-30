// SPDX-License-Identifier: MIT OR Apache-2.0

#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <unistd.h>

// WHY: Metal can only wrap a single VM region. The short query checks
// its boundaries without collecting residency statistics for every page.
size_t j2k_metal_input_page_size(const void *bytes, size_t length) {
    const uintptr_t start = (uintptr_t)bytes;
    mach_vm_address_t address = start;
    mach_vm_size_t size = 0;
    natural_t depth = UINT_MAX;
    vm_region_submap_short_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
    kern_return_t result = mach_vm_region_recurse(mach_task_self(), &address, &size,
        &depth, (vm_region_recurse_info_t)&info, &count);
    if (result != KERN_SUCCESS || count < VM_REGION_SUBMAP_SHORT_INFO_COUNT_64 ||
        info.is_submap || start < address || length > size || start - address > size - length) {
        return 0;
    }
    return (size_t)getpagesize();
}
