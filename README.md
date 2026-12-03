# MaskMLX

MaskMLX brings text-prompt masking to Adobe Lightroom Classic on Apple Silicon. Instead of manually selecting an object, describe it in natural language, such as `people in foreground`, `red car` or `sky excluding clouds`. The resulting mask is editable using Lightroom's native masking tools.

## How it works

1. **Segmentation:** SAM 3, running on MLX, identifies the regions matching the text prompt. Multiple regions can be combined or excluded using compound prompts.
2. **Edge refinement:** In HD mode, ViTMatte refines uncertain boundaries using full-resolution image tiles. An adaptive trimap uses segmentation confidence, local object size and image detail to preserve solid surfaces while recovering fine edges. HD mode uses the same image-adaptive refinement for every concept, including thin structures and intricate boundaries. It does not use category-specific prompt expansion or recovery rules.
3. **Lightroom integration:** MaskMLX encodes the mask into Lightroom's native mask metadata using lossless JPEG XL, then reloads it as an editable mask. Existing adjustments are preserved, and the original image pixels are not rewritten.

All inference runs locally on the Mac's GPU, without sending photographs to an external inference service.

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

SAM 3 startup took 3.21 s with cached weights and is measured separately. The first HD run includes ViTMatte startup. These measurements predate embedding reuse across JPEG metadata saves. On a repeat prompt for the same photo, the worker now reuses its embedding when the oriented SAM input pixels and dimensions still match.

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

These tests cover request cancellation, mask selection, template validation and metadata staging without loading the segmentation models or editing real photos.

> Experimental plugin. Test on image copies and keep backups. Fresh installations and all camera/file formats have not been fully validated.
