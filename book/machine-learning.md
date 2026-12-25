# Machine learning

Choose an adapter by the tensor type or coefficients your model consumes.

- [Burn](#burn) for integer tensors on CPU, CUDA, or Metal.
- [MPSGraph](#mpsgraph) for Metal buffers on Apple Silicon.
- [PyTorch and NumPy](#pytorch-and-numpy) for Python.
- [Wavelet coefficients](#wavelet-coefficients) for training directly on bands.

## Burn

`j2k-ml` adapts JPEG, JPEG 2000, and HTJ2K batches to Burn 0.21. The J2K
project maintains this integration independently of Tracel and Burn.

| Decoder | Feature | Decodes on | How pixels reach Burn |
| --- | --- | --- | --- |
| `CpuBurnDecoder<B>` | `cpu` | CPU | One `TensorData` per group, on any Burn backend. A GPU backend uploads it. |
| `CudaDirectBurnDecoder` | `cuda` | CUDA | Decoded into Burn-owned CUDA memory. No copy through the host. |
| `CudaUploadBurnDecoder` | `cuda` | CUDA | Copied to host memory, then uploaded with `Tensor::from_data`. |
| `MetalUploadBurnDecoder` | `metal` | Metal | Copied to host memory, then uploaded to Burn's wgpu device. |

No feature is on by default.

```rust
use std::sync::Arc;

use burn_flex::{Flex, FlexDevice};
use j2k::{BatchDecodeOptions, EncodedImage};
use j2k_ml::{BurnBatchTensor, CpuBurnDecoder};

let mut decoder = CpuBurnDecoder::<Flex>::new(FlexDevice, BatchDecodeOptions::default());
let inputs = files.iter().map(|bytes| EncodedImage::full(Arc::clone(bytes))).collect();
let batch = decoder.decode(inputs)?;
for group in batch.into_groups() {
    let rows = group.source_indices().to_vec(); // input index of each tensor row
    if let BurnBatchTensor::U8(tensor) = group.into_tensor() {
        let images = tensor.float().div_scalar(255.0); // [N, C, H, W]
    }
}
```

`files` holds encoded images as a `Vec<Arc<[u8]>>`.

```bash
cargo run -p j2k-ml --example training_batcher --features cpu
cargo run -p j2k-ml --example cuda_direct --features cuda
cargo run -p j2k-ml --example cuda_upload --features cuda
cargo run -p j2k-ml --example metal_upload --features metal
```

`training_batcher` pairs a `Dataset` and `DataLoader` with a `Batcher`. It
uses a mutex because `Batcher` receives `&self`, and reorders labels by each
group's `source_indices`.

### What `j2k-ml` does

`j2k-ml` returns integer tensors. Your application supplies datasets, labels,
sampling, resizing, padding, and augmentation. Cast and normalize with Burn
operations.

One training batch can produce several tensors. The codec groups items from
your `Batcher` by compatible shapes and sample types. Supply uniform images or
handle every group using `source_indices`.

### Inputs and preparation

Each `EncodedImage` pairs an `Arc<[u8]>` containing JP2, JPH, or raw
codestream bytes with a full, region, reduced, or reduced-region request.

| Workload | Calls |
| --- | --- |
| One pass | `decode` |
| Repeated epochs | Keep the `PreparedBatch` from `prepare` and call `decode_prepared` each epoch. |
| Shuffle without parsing or copying again | Use `prepare_prepared_images` or `decode_prepared_images`. Group indices refer to the new list. `PreparedImage::source_index` retains the original position. |

Regrouped images must share a strictness policy. Layout and worker settings
may change. The planner builds `Htj2kOffsetPlan` or `ClassicOffsetPlan` for
supported images. Other valid images remain `MetadataOnly` and use the general
CPU decoder.

### Mixed JPEG and JPEG 2000 input

`CpuBurnDecoder::decode_batch(&[ImageInput<'_>])` takes both codec families in
one call. `ImageInput::Jpeg` carries a `j2k_jpeg::JpegBatchInput`, and
`ImageInput::Jpeg2000` borrows an `EncodedImage`.

- JPEG decodes on the CPU, full image only, to RGB `U8`, with grayscale
  expanded to three channels. Grayscale JPEG 2000 stays one channel.
- The session's strictness applies to both codecs. JPEG color hints are kept.
- Errors and warnings say which codec they came from (`ImageDecodeError`,
  `ImageDecodeWarning`). `j2k_info()` gives a group's JPEG 2000 metadata.

### Output

Each group produces one rank-4 integer tensor in NCHW (default) or NHWC.

| Source samples | Tensor |
| --- | --- |
| Unsigned, up to 8 bits | `BurnBatchTensor::U8` |
| Unsigned, 9 to 16 bits | `BurnBatchTensor::U16` |
| Signed, up to 16 bits | `BurnBatchTensor::I16` |

Images in a group share size, channel count, sample type, layout, transform,
execution shape and alpha kind. Groups use no padding. For other layouts,
use [component planes](decoding.md).

`BurnBatchGroup` provides `source_indices` in tensor order, metadata, decoded
rectangles, and warnings. Group order can vary.

On `BurnBatchDecode`, read `groups()`, per-input `errors()`, and
`group_errors()`, or take ownership with `into_groups()`. One failed group
leaves the others usable.

Decoding defaults to strict. Lenient JPEG recovery sets `recovered()`. JPEG
2000 metadata recovery produces a group warning, but entropy errors remain
fatal. CUDA and Metal decoders return errors on unsupported input or failed
transfers.

### Synchronous and submitted decodes

`CudaDirectBurnDecoder::decode` and `decode_prepared` wait until tensors are
usable. Burn 0.21 does not expose the stream needed for safe asynchronous
submission.

Upload decoders offer `submit` and `submit_prepared`. Only decoding overlaps
with your work. `wait` finishes decoding, copies to the host, and uploads to
Burn. CUDA processes RGB and RGBA groups in chunks of 32 and waits for all but
the last chunk during submission. Dropping a submission leaves the decoder
reusable.

### GPU adapter support

“All requests” covers full images, regions, reductions, and reduced regions in
either layout.

| Output | CPU | CUDA | Metal |
| --- | --- | --- | --- |
| Gray, RGB, RGBA as `U8`, `U16`, `I16` | Classic and HTJ2K, all requests | Classic and HTJ2K, all requests, single- and multi-tile | Classic and HTJ2K, all requests, single-tile. Multi-tile: see below |

- With mixed component sampling, CUDA rejects color batches. Metal accepts
  only full-image RGB requests.
- On Metal, multi-tile images are tested for HTJ2K Gray12 and RGB8 with all
  four requests, and for classic RGB8 full-image decodes.
- Reversible 5/3 and irreversible 9/7 output match the CPU bit for bit.
- Components deeper than 16 bits don't decode on a GPU.
- Both GPU backends decode ROI maxshift (RGN markers) when the coded bitplane
  count, including the shift, is at most 31. Classic code blocks must fit in
  64 x 64; HTJ2K limits depend on the backend.
- Each group also has a dense, codec-owned buffer in GPU memory
  (`MetalBatchGroup::resident_batch`, `CudaResidentBatchBuffer`).
- A decode error on one image names that image. A Metal command-buffer
  failure can't be traced to one image, so the whole group fails and its
  error lists every source index. A single image larger than the configured
  HTJ2K chunk limits is an error. Partly written tensors are never returned.

Speed results for the Burn decoders are in
[Performance](performance.md#cuda-to-burn).

## MPSGraph

`j2k-mpsgraph` passes JPEG 2000 and HTJ2K batches directly to MPSGraph in
Metal memory. The Burn Metal adapter stages through host memory. MPSGraph
support is experimental and requires Apple Silicon and macOS 11 or later.
Other platforms return `Error::UnsupportedPlatform`.

Each successful group becomes one static rank-4 tensor:

| Codec group | NCHW | NHWC | MPS data type |
| --- | --- | --- | --- |
| Gray `U8` | `[N,1,H,W]` | `[N,H,W,1]` | `UInt8` |
| RGB `U8` | `[N,3,H,W]` | `[N,H,W,3]` | `UInt8` |
| RGBA `U8` | `[N,4,H,W]` | `[N,H,W,4]` | `UInt8` |
| Gray, RGB, RGBA `U16` | Same shapes | Same shapes | `UInt16` |
| Gray, RGB, RGBA `I16` | Same shapes | Same shapes | `Int16` |

Pass your graph, one rank-4 image placeholder matching `MpsGraphTensorSpec`,
and at least one target tensor to `MpsGraphProgram::new`. The image is the
only runtime input. Supply weights and other inputs as graph constants.

| Method on `MpsGraphBatchDecoder` | When to use it |
| --- | --- |
| `decode` | Wrap each decoded `MTLBuffer` as an `MpsGraphInputGroup` without copying. Pass a group to `MpsGraphProgram::submit_completed` on the same device. |
| `run_prepared_group` | Queue decode and inference together and wait once for both. |
| `submit_prepared_group` | Return a `SubmittedMpsGraphRun` immediately. Poll `is_complete` or call `wait` to check decode status and receive outputs. |

`SubmittedMpsGraphRun` is neither `Send` nor `Sync`. Dropping a pending run
waits for completion to keep the input buffer alive. MPSGraph may copy
data internally.

```bash
cargo run -p j2k-mpsgraph --example resident_reference_graph
```

The example normalizes and averages a batch using all three methods.

## PyTorch and NumPy

The [Python package](bindings.md) preserves sample types for individual
images, mixed CPU batches, regions, and reductions. CUDA writes to PyTorch
device memory and Metal returns `mps` tensors.

## Wavelet coefficients

Use `J2kDecoder::decode_wavelets` or Python's `j2k.decode_wavelets` to train
on selected bands without the inverse transform. Reversible 5/3 returns exact
integers and irreversible 9/7 returns dequantized floats. See [Wavelet
coefficients](decoding.md#wavelet-coefficients) for selection and memory
limits.
