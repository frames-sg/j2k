// SPDX-License-Identifier: MIT OR Apache-2.0

//! The second byte of each marker, after 0xFF (T.800 Table A.2).

macro_rules! markers {
    ($($name:ident = $code:literal, $meaning:literal;)+) => {
        $(
            #[doc = $meaning]
            pub(crate) const $name: u8 = $code;
        )+

        /// The name of `marker`, or `"UNKNOWN"`.
        pub(crate) fn name(marker: u8) -> &'static str {
            match marker {
                $($name => stringify!($name),)+
                _ => "UNKNOWN",
            }
        }
    };
}

markers! {
    SOC = 0x4F, "The codestream starts.";
    SOT = 0x90, "A tile-part starts.";
    SOD = 0x93, "The packets of a tile-part start.";
    EOC = 0xD9, "The codestream ends.";
    CAP = 0x50, "Extended capabilities.";
    SIZ = 0x51, "Size of the image, its tiles and components.";
    COD = 0x52, "Coding style.";
    COC = 0x53, "Coding style of one component.";
    RGN = 0x5E, "Region of interest.";
    QCD = 0x5C, "Quantization.";
    QCC = 0x5D, "Quantization of one component.";
    POC = 0x5F, "Changes of the progression order.";
    TLM = 0x55, "Lengths of the tile-parts.";
    PLM = 0x57, "Lengths of the packets, in the main header.";
    PLT = 0x58, "Lengths of the packets, in a tile-part header.";
    CPF = 0x59, "Corresponding profile (T.814).";
    PPM = 0x60, "Packet headers, in the main header.";
    PPT = 0x61, "Packet headers, in a tile-part header.";
    SOP = 0x91, "A packet starts.";
    EPH = 0x92, "A packet header ends.";
    CRG = 0x63, "Registration of the components.";
    COM = 0x64, "Comment.";
}
