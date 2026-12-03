# MaskMLX

MaskMLX brings text-prompt masking to Adobe Lightroom Classic on Apple Silicon. Instead of manually selecting an object, describe it in natural language, such as `people in foreground`, `red car` or `sky excluding clouds`. The resulting mask is editable using Lightroom's native masking tools.

## How it works

1. **Segmentation:** MedMLX SAM 3 (BF16 backbone/detector, FP32 mask head), running on MLX, identifies the regions matching the text prompt. Multiple regions can be combined or excluded using compound prompts. In HD mode, adaptive local segmentation reruns the same requested concepts on overlapping, higher-resolution image crops before matting. Crop locations are chosen from the global mask boundaries and membership uncertainty, not subject names. Local predictions must overlap the original selection; confidence and crop-edge weighting govern fusion.
2. **Edge refinement:** In HD mode, ViTMatte refines uncertain boundaries using full-resolution image tiles. An adaptive trimap uses segmentation confidence, local object size and image detail to preserve solid surfaces while recovering fine edges. HD mode uses the same image-adaptive refinement for every concept, including thin structures and intricate boundaries. It does not use category-specific prompt expansion or recovery rules.
3. **Lightroom integration:** MaskMLX encodes the mask into Lightroom's native mask metadata using lossless JPEG XL, then reloads it as an editable mask. Existing adjustments are preserved, and the original image pixels are not rewritten.

All inference runs locally on the Mac's GPU, without sending photographs to an external inference service.

### HD processing resolution

The full plugin dialog and HD quick prompt have a persistent 20–100% resolution slider. The percentage refers to the image width and height, not the pixel count: 50% uses one quarter of the pixels and 20% uses one twenty-fifth. At 100%, HD follows the original native-resolution processing path. Lower values scale the image before global SAM input preparation, local crop inference and tiled ViTMatte. For conventional RAW geometry at 50% or below, LibRaw can decode at half size directly. Already-cropped active sensor areas are recognized without cropping them again. Unambiguous sensor-relative crop coordinates are normalized to the active area; existing coordinate conventions are retained when both interpretations fit. A verified one-pixel rounding difference at 50% is resampled to the exact target size instead of triggering another RAW decode. If the half-size geometry cannot be verified, the worker falls back to full decoding before resizing. Fast and Compare (Base) keep their existing behavior.

The final alpha is resized once to Lightroom's required native mask raster during lossless encoding; original image pixels and dimensions do not change. Lower resolution can reduce RAW decoding, memory use and matting work but cannot recover fine details lost during downsampling. SAM's neural input sizes are independent of this slider, so runtime does not scale directly with pixel count. Settings persist across dialogs, and the benchmark log records the requested resolution. The private `last-alpha.png` debug image reflects the actual HD processing resolution.

### MedMLX SAM 3 backend

The default backend uses `sam3-mlx==0.4.2` from [MedMLX](https://github.com/MedMLX/sam3-mlx), with mixed BF16 precision, a 1008-pixel global encoder and a 756-pixel local encoder. Both processors share the same model weights. The existing pinned SAM 3 image checkpoint is reused from the Hugging Face cache. The adapter preserves per-instance scores, binary masks and FP32 membership probabilities; the crop cache is isolated by backend and encoder configuration. All inference remains local.

The local encoder resolution is independent of the HD image-processing slider. The default 756 is provisional, based on two real-photo benchmarks, and not a claim of equal quality on every image. Launch the worker with `MASKMLX_LOCAL_SAM_RESOLUTION=1008` for full local encoder resolution, or choose 672, 504 or 336 for experiments. `MASKMLX_SAM_PRECISION=fp32` and `MASKMLX_SAM_COMPILE=1` are optional comparison settings (compilation is off by default). `MASKMLX_SAM_BACKEND=legacy` selects the previous implementation. Changes require a worker restart. The dependency set pins Transformers 5.24.1 and Hugging Face Hub 1.33.0 for compatibility with the MedMLX shared runtime.

### Adaptive local segmentation (HD)

- Contextual and finer crops cover uncertain boundaries at two scales (approximately 55% and 33% of the longest global mask dimension).
- A maximum of six local SAM crop inferences is shared across the requested concepts. Local masks are aligned to the global mask grid before fusion; ViTMatte still produces native-resolution alpha.
- Unmatched detections cannot replace the original selection. Strongly contradictory global labels require agreement from overlapping local crops. Missing local instances are not treated as evidence to erase them.
- Compound include/exclude operations are applied after per-concept fusion.
- An explicit subset of picker matches, more than six distinct concepts, a global mask shorter than 512 pixels on its longest side, or an all-selected mask skips local re-inference. Fast and Compare (ViTMatte Base) retain their existing processing paths.
- Local inference is cancellable between crops. The prompt-independent crop image features are retained in a 1.5 GiB / 12-entry least-recently-used cache by default. The cache uses exact crop RGB pixels and dimensions, is cleared when the photo or orientation changes, and never retains text prompts or results. Identical crops can reuse features across requests and compound concepts, including metadata-only saves. Actual GPU allocator usage may exceed logical cached tensor bytes.
- Progressive inference samples the two crop scales early, then stops only when both scales cover at least 95% of the planned weighted boundary risk and accepted predictions show negligible disagreement, or when entirely unmatched crops already sampled nearly all of that risk. Otherwise it continues to the original six-crop limit. This is a conservative heuristic, not a guarantee that remaining crops could not help.
- For benchmarks, launch the worker with `MASKMLX_CROP_CACHE_MB=0` to disable crop caching, or `MASKMLX_PROGRESSIVE_CROPS=0` to evaluate the complete crop budget. Restart the worker after changing these settings.
- Local predictions can share the same semantic errors as the global prediction. This is a conservative improvement, not a guarantee that missing regions will be recovered. For troubleshooting, the HD worker saves `last-global-mask.png` and `last-mask.png` before and after local inference in the private debug folder.


## Prompting for multiple objects

When several objects should receive the same starting mask, name them together in one prompt. MaskMLX combines their regions in a single operation and writes one editable image mask into Lightroom Classic. Use `and`, `or` or commas between included objects. Use one exclusion clause introduced by `without`, `excluding`, `except for`, `minus` or `but not`, and list every object to remove in that clause.

- `red boat and dock` includes the boat and dock in one mask.
- `people and benches excluding umbrellas` combines people and benches, then removes umbrellas.
- `sky excluding clouds and trees` includes the sky and excludes both clouds and trees.

A compound result requires every named concept to be detected, including named exclusions. If a concept is missing, MaskMLX skips the generated mask. Lightroom may leave its temporary Subject mask in place. Recognition depends on the photograph, so choose descriptions that match what is clearly visible.

Multiple-object prompts work alongside Lightroom Classic's familiar masking tools. After generation, refine the resulting image mask with brushes, gradients or range controls, and add other masks when the scene needs different treatment.

## Example

**Prompt:** `people in foreground`

| Original | SAM 3 (Fast) | ViTMatte (HD) |
| --- | --- | --- |
| ![Original photograph](docs/assets/people-original.jpg) | ![Initial SAM 3 mask](docs/assets/people-sam3.jpg) | ![Refined HD mask](docs/assets/people-hd.jpg) |

Red overlays visualize the actual generated masks on the same image. HD refines the boundaries while retaining the original segmentation as a guide.

## Performance

Measured on an Apple M3 Pro with 36 GB unified memory.

### Worker processing

The benchmark submitted `people in foreground` on a fresh 1200 × 799 copy of the example JPEG for each run. It timed the worker from job submission through the validated JPEG XL and metadata write. The JPEG already had a test mask template. Lightroom's template creation, metadata save and reload are outside this measurement.

| Mode | First run | Subsequent median (4 runs) | Subsequent range |
| --- | ---: | ---: | ---: |
| Fast | 4.99 s | 3.14 s | 2.88–4.51 s |
| HD (ViTMatte Small, MLX FP16) | 7.31 s | 4.63 s | 3.89–5.40 s |

SAM 3 startup took 3.21 s with cached weights and is measured separately. The first HD run includes ViTMatte startup. These measurements predate adaptive local SAM inference and embedding reuse across JPEG metadata saves; the updated HD mode adds up to six SAM crop inferences. On a repeat prompt for the same photo, the worker now reuses its embedding when the oriented SAM input pixels and dimensions still match.

### Reduced-resolution RAW preparation

A 39.8 MP RAF at 30% previously spent 14.84 s preparing the image because an already-applied camera crop caused the geometry check to request a redundant full decode. The corrected path measured 1.13 s on the same photograph (about 13.1× faster for RAW preparation). A separate real-model comparison using the bridge prompt measured 10.85 s for half decode through matting, versus 22.57 s with full decode followed by resizing; the final thresholded alpha IoU was 98.91%. These results exclude Lightroom integration and are not ground-truth accuracy measurements. Preparation progress now distinguishes decoding, geometry fallback, resizing and global SAM encoding.

### MedMLX conversion benchmark

On the M3 Pro, two real photographs were evaluated with cold crop embeddings and the same adaptive six-crop pipeline. Global segmentation remains at 1008 in all cases. These timings cover crop planning, local inference, and fusion only; they exclude model loading, RAW decoding, matting, and Lightroom injection.

| Local backend / encoder | Sky | People |
| --- | ---: | ---: |
| Legacy 1008 | 11.49 s | 11.47 s |
| MedMLX BF16 1008 | 11.87 s | 10.04 s |
| MedMLX BF16 756 (default) | 8.50 s | 6.72 s |
| MedMLX BF16 504 | 4.02 s | 3.14 s |
| MedMLX BF16 336 | 2.09 s | 1.31 s |

At 756, the final binary masks had 99.44% (sky) and 98.31% (people) IoU with the previous implementation, and 99.55% and 98.64% with MedMLX at 1008. The 336 setting had more mask erosion, so it is not the default. IoU here measures agreement with another model output, not accuracy against annotated ground truth. The small sample does not establish general quality equivalence. Previous performance benchmarks below predate this conversion.

### Local SAM cache benchmark

On the same M3 Pro, a six-crop HD segmentation experiment on a 24 MP DNG measured 11.89 s for cold local inference and 2.86 s for repeated local inference with all six crop embeddings reused (4.16× faster for this stage). The six cached feature states occupied 1,275.8 MiB of logical tensor memory; the binary mask and confidence map were bit-identical. Timing covers crop planning, local inference and fusion, not full RAW decoding, ViTMatte or Lightroom integration. Progressive inference executed three of four planned crops in a separate two-instance selection test, producing the same mask and confidence map as the complete budget. The six-crop DNG test still needed all six; savings depend on the scene and prompt.

### Inside Lightroom

To measure the full workflow, open a disposable photo copy, start the model and click **Generate mask**. After Lightroom selects the new mask, look for a `Benchmark` line in `run/ui.log` in the project folder. The line records the total time in seconds, including template creation and metadata save (`prepare`), the worker round trip (`worker_wait`), and metadata reload through mask selection (`reload`). Record the first run and repeat with the same image, prompt and mode to measure subsequent runs. Note the image resolution and whether confirmation dialogs needed input.

### HD refinement only

| Selection | Image resolution | HD tiles | HD refinement time |
| --- | ---: | ---: | ---: |
| Face | 25.6 MP | 5 | 1.79 s |
| Portrait background | 25.6 MP | 14 | 3.33 s |
| People in foreground | 39.8 MP | 28 | 7.07 s |

These individual measurements cover ViTMatte Small (MLX FP16) tile processing and blending. Performance varies with hardware, image resolution and boundary complexity.

## Installation

Requires an Apple Silicon Mac, Lightroom Classic, Homebrew and Xcode Command Line Tools.

Install the prerequisites:

```sh
xcode-select --install
brew install uv exiftool
```

From the downloaded or cloned project folder, run:

```sh
bash install.sh
```

Enable MaskMLX in Lightroom's **File → Plug-in Manager** if necessary. If replacing an existing installation, back it up and remove the old plugin first.

## How to use

1. Select a local camera RAW, JPEG, TIFF or PNG image in Lightroom. Mosaic camera DNGs use the RAW sensor image. MaskMLX backs up the entire DNG before Lightroom saves the native Subject mask and checks the decoded sensor pixels before replacing the file. DNG support requires classic TIFF structure and a native mask table in the primary directory or an ACR sidecar. Linear DNGs are unsupported.
2. Press **Shift + P** to open the mask prompt (requires the shortcut helper), or open **File → Plug-in Extras → MaskMLX — Quick Segmentation**.
3. Click **Start model** and enter a prompt. Choose Fast or HD in the full plugin dialog as needed.
4. Click **Generate mask** or press **Return** in the quick prompt.

Model weights download on first use. Inference runs locally. Models start manually and stop when Lightroom quits.

A RAW with one same-stem JPEG companion is supported only when the JPEG has no Camera Raw or ambiguous mask/sidecar metadata. The companion is rechecked before committing the RAW sidecars. Masking the companion JPEG itself, or a RAW whose companion has Camera Raw edits, requires separating the files to avoid sharing an ACR raster sidecar. The backup dialog reports the specific validation error when a request is refused.

### Quick shortcut

From the project folder, run:

```sh
nohup ./quickkey "$PWD" > run/quickkey.log 2>&1 </dev/null &
```

Grant macOS Accessibility and Input Monitoring permissions if requested. Press **Shift + P** in Lightroom to open the quick prompt, then **Return** to generate. A single match applies immediately. For multiple matches, click the objects you want in the preview and press **Return** to apply them together, or choose **Use All**. **Invert Selection** swaps selected and unselected matches. Right-click an overlap to choose a specific match. **Cancel** skips the generated mask. Lightroom may leave its temporary Subject mask. Confirm Lightroom metadata dialogs if prompted.

The Lightroom mask overlay is hidden while the prompt is open and after the native template is saved, so an older mask or temporary Subject mask is not mistaken for a SAM preview. The match picker displays the current prompt’s detections; after successful encoding, Lightroom reopens Masking and selects the generated mask.

Closing either prompt cancels its pending MaskMLX request, including between HD refinement tiles and before metadata replacement. Lightroom may already have saved a neutral Subject template; cancellation does not automatically undo that Lightroom action. Once the final metadata commit starts, it finishes or rolls back rather than interrupting a two-file write.

### Offline regression tests

After installing the dependencies, run from the project folder:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

These tests cover request cancellation, mask selection, adaptive crop planning, progressive stopping, crop feature cache isolation and eviction, fusion, template validation and metadata staging without loading the segmentation models or editing real photos.

> Experimental plugin. Test on image copies and keep backups. Fresh installations and all camera/file formats have not been fully validated.
