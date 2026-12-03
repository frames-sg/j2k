// SPDX-License-Identifier: MIT OR Apache-2.0

use j2k_native::{
    encode_typed_component_planes_53, inspect_j2k_reference_grid, DecodeSettings, EncodeOptions,
    EncodeTypedComponentPlane, Image,
};

fn fixture(samplings: &[(u8, u8)], size: (u32, u32)) -> Vec<u8> {
    let planes = samplings
        .iter()
        .enumerate()
        .map(|(component, &(x_rsiz, y_rsiz))| {
            let component = u32::try_from(component).expect("component index fits u32");
            let width = size.0.div_ceil(u32::from(x_rsiz));
            let height = size.1.div_ceil(u32::from(y_rsiz));
            let data = (0..width * height)
                .map(|index| {
                    u8::try_from((index + component * 37) % 256)
                        .expect("sample reduced to u8")
                })
                .collect::<Vec<_>>();
            (data, x_rsiz, y_rsiz)
        })
        .collect::<Vec<_>>();
    let planes = planes
        .iter()
        .map(|(data, x_rsiz, y_rsiz)| EncodeTypedComponentPlane {
            data,
            x_rsiz: *x_rsiz,
            y_rsiz: *y_rsiz,
            bit_depth: 8,
            signed: false,
        })
        .collect::<Vec<_>>();
    encode_typed_component_planes_53(
        &planes,
        size.0,
        size.1,
        &EncodeOptions {
            num_decomposition_levels: 1,
            use_mct: false,
            ..EncodeOptions::default()
        },
    )
    .expect("encode shared-sampling fixture")
}

#[test]
fn image_and_header_report_the_grid_decodes_write() {
    let size = (23, 17);
    for (samplings, expected) in [
        (&[(2, 1)][..], (2, 1)),
        (&[(2, 2), (2, 2), (2, 2)][..], (2, 2)),
        (&[(1, 1), (2, 2), (2, 2)][..], (1, 1)),
    ] {
        let bytes = fixture(samplings, size);
        let image = Image::new(&bytes, &DecodeSettings::default()).expect("image");
        let inspected = inspect_j2k_reference_grid(&bytes).expect("header");
        assert_eq!(image.image_area_size(), size);
        assert_eq!(image.output_sampling(), expected);
        assert_eq!(inspected.output_sampling, expected);
    }
}
