// SPDX-License-Identifier: MIT OR Apache-2.0

pub(super) fn generated_rgb_jpeg(
    subsampling: j2k_jpeg::JpegSubsampling,
    width: u32,
    height: u32,
    restart_interval: Option<u16>,
) -> Vec<u8> {
    let rgb = j2k_test_support::gpu_bench_rgb8(width, height);
    j2k_jpeg::encode_jpeg_baseline(
        j2k_jpeg::JpegSamples::Rgb8 {
            data: &rgb,
            width,
            height,
        },
        j2k_jpeg::JpegEncodeOptions {
            quality: 90,
            subsampling,
            restart_interval,
            backend: j2k_jpeg::JpegBackend::Cpu,
        },
    )
    .expect("generated JPEG")
    .data
}

/// One block's symbols: a DC difference and the `(run << 4 | size, value)`
/// AC symbols after it, in order. A size of zero codes no value bits.
pub(super) struct BlockSymbols {
    pub(super) dc: i32,
    pub(super) ac: Vec<(u8, i32)>,
}

/// A 16x16 baseline frame in `subsampling` whose scan codes `blocks(mcu,
/// block)` for every block, in MCU order, with the Annex K Huffman tables
/// of the CPU encoder. Luma blocks come first in each MCU, then Cb and Cr.
pub(super) fn baseline_frame_with_blocks(
    subsampling: j2k_jpeg::JpegSubsampling,
    blocks: impl Fn(usize, usize) -> BlockSymbols,
) -> Vec<u8> {
    let template = generated_rgb_jpeg(subsampling, 16, 16, None);
    let segment = j2k_test_support::jpeg_entropy_segment(&template);
    let header = &template[..template.len() - 2 - segment.len()];
    let (luma_blocks, mcus) = match subsampling {
        j2k_jpeg::JpegSubsampling::Ybr420 => (4, 1),
        j2k_jpeg::JpegSubsampling::Ybr422 => (2, 2),
        _ => (1, 4),
    };
    // The Annex K Huffman tables do not depend on the quality.
    let tables = j2k_test_support::jpeg_standard_tables(90).huffman;
    let mut writer = BitWriter::default();
    for mcu in 0..mcus {
        for block in 0..luma_blocks + 2 {
            let chroma = usize::from(block >= luma_blocks);
            let symbols = blocks(mcu, block);
            let dc_size = magnitude_size(symbols.dc);
            writer.symbol(&tables[2 * chroma], dc_size);
            writer.value(symbols.dc, dc_size);
            for (symbol, value) in symbols.ac {
                writer.symbol(&tables[2 * chroma + 1], symbol);
                writer.value(value, symbol & 0x0f);
            }
        }
    }
    let mut frame = header.to_vec();
    frame.extend_from_slice(&writer.finish());
    frame.extend_from_slice(&[0xff, 0xd9]);
    frame
}

fn magnitude_size(value: i32) -> u8 {
    u8::try_from(32 - value.unsigned_abs().leading_zeros()).expect("size fits u8")
}

/// MSB-first entropy writer that stuffs a zero after each `0xFF` and pads
/// the last byte with one bits.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    acc: u8,
    bits: u8,
}

impl BitWriter {
    fn bits(&mut self, code: u32, len: u8) {
        for shift in (0..len).rev() {
            self.acc = (self.acc << 1) | u8::from((code >> shift) & 1 == 1);
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.acc);
                if self.acc == 0xff {
                    self.bytes.push(0);
                }
                (self.acc, self.bits) = (0, 0);
            }
        }
    }

    fn symbol(&mut self, table: &j2k_test_support::JpegHuffmanBySymbol, symbol: u8) {
        let (codes, lengths) = table;
        let len = lengths[usize::from(symbol)];
        assert!(len > 0, "symbol 0x{symbol:02x} has a code");
        self.bits(u32::from(codes[usize::from(symbol)]), len);
    }

    /// The `size` magnitude bits of `value` (T.81 F.1.2.1).
    fn value(&mut self, value: i32, size: u8) {
        let bits = if value < 0 {
            value + (1 << size) - 1
        } else {
            value
        };
        self.bits(u32::try_from(bits).expect("magnitude bits"), size);
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bits != 0 {
            self.bits(1, 1);
        }
        self.bytes
    }
}
