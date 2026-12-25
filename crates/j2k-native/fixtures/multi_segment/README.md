# Multi-segment code blocks

The [decoder tests](../../src/tests/multi_segment.rs) use synthetic images
encoded with OpenJPEG 2.5.4. Low compression ratios exercise bit-planes
beyond the first four, including raw segments under selective bypass.

## Source images

Create 64 × 64 and 128 × 128 images from these unsigned 8-bit samples at
`(x, y)`. No external images are needed.

```text
r = (7x² + 13y² + 5xy + 31x) mod 256
g = (3x² + 11y² + 9xy + 29y + 64) mod 256
b = (13x² + 5y² + 3xy + 7(x xor y)) mod 256
```

Use `floor((r + 2g + b) / 4)` for gray. Write binary PPM (`P6`) and PGM
(`P5`) files with maximum value 255. Name them `rgb64.ppm`, `rgb128.ppm`,
`gray64.pgm` and `gray128.pgm`.

## Encoding

Run `opj_compress` in a scratch directory. The `-M` flags add up to select
bypass (1), context reset (2), per-pass termination (4), vertically causal
context (8), predictable termination (16) and segmentation symbols (32).

```sh
c="-n 3 -b 16,16 -p RPCL"
opj_compress -i gray128.pgm -o bypass_gray_53.j2k $c -M 1 -r 4,2,1
opj_compress -i rgb64.ppm -o bypass_rgb_97.j2k $c -I -M 1 -r 8,4,2,1
opj_compress -i gray128.pgm -o termall_gray_97.j2k $c -I -M 4 -r 16,8,3
opj_compress -i rgb128.ppm -o termall_rgb_53.j2k $c -M 4 -r 32,16,8
opj_compress -i rgb128.ppm -o reset_rgb_97.j2k $c -I -M 2 -r 32,16,8
opj_compress -i gray128.pgm -o segmark_gray_53.j2k $c -M 32 -r 16,8,3
opj_compress -i gray64.pgm -o bypass_termall_gray_97.j2k $c -I -M 5 -r 4,2,1
opj_compress -i rgb64.ppm -o bypass_termall_rgb_53.j2k $c -M 5 -r 8,4,1
opj_compress -i gray64.pgm -o all_modes_gray_97.j2k $c -I -M 63 -r 4,2,1
```

The seven-layer case also uses precincts and packet lengths.

```sh
opj_compress -i rgb128.ppm -o bypass_rgb_97_64x64.j2k -n 5 -b 64,64 -p RPCL -PLT -I -M 1 \
    -c "[128,128],[128,128],[64,64]" -r 24,16,10,6,3,2,1.5
```

## Different block sizes per component

For `bypass_rgb_53_blocks_per_component.j2k`, encode the same image twice.
Component 0 uses 32 × 64 blocks and the others use 64 × 64.

```sh
c="-n 2 -p RPCL -PLT -mct 0 -M 1 -r 6,3,1.6"
opj_compress -i rgb128.ppm -o first.j2k $c -b 32,64
opj_compress -i rgb128.ppm -o rest.j2k $c -b 64,64
```

1. Take the main header from `rest.j2k` without its comment. After COD,
   insert a COC marker for component 0 with `Scoc` zero and `SPcoc` from
   the COD in `first.j2k`.
2. Split the packets at their PLT lengths. In RPCL order, take component
   0 from `first.j2k` and the others from `rest.j2k`. Write one tile-part
   without packet lengths.
3. Check with `opj_decompress` that each component matches its source
   codestream.
