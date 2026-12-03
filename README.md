# MaskMLX

MaskMLX brings text-prompt masking to Adobe Lightroom Classic on Apple Silicon. Instead of manually selecting an object, describe it in natural language, such as `people in foreground`, `red car` or `sky excluding clouds`. The resulting mask is editable using Lightroom's native masking tools.

## How it works

1. **Segmentation:** SAM 3 runs locally using MedMLX with BF16 precision to identify regions matching the text prompt. Multiple objects can be masked together or excluded using compound prompts. HD mode also refines the segmentation using local image crops.
2. **Edge refinement:** In HD mode, ViTMatte refines uncertain boundaries using image tiles at the selected processing resolution. An adaptive trimap uses segmentation confidence, local object size and image detail to preserve solid surfaces while recovering fine edges. HD mode is particularly useful for fine details such as individual hair strands, fur, intricate clothing edges and thin structures.
3. **Lightroom integration:** MaskMLX encodes the mask into Lightroom's native mask metadata using lossless JPEG XL, then reloads it as an editable mask. Existing adjustments are preserved, and the original image pixels are not rewritten.

All inference runs locally on the Mac's GPU, without sending photographs to an external inference service.

Use prompts such as `people and benches` to select multiple objects at once, or `sky excluding clouds` to exclude a region.

## Example

**Prompt:** `people in foreground`

| Original | SAM 3 (Fast) | ViTMatte (HD) |
| --- | --- | --- |
| ![Original photograph](docs/assets/people-original.jpg) | ![Initial SAM 3 mask](docs/assets/people-sam3.jpg) | ![Refined HD mask](docs/assets/people-hd.jpg) |

Red overlays visualize masks generated with an earlier version of the plugin on the same image. HD refines the boundaries while retaining the original segmentation as a guide.

## Performance

Test system: Apple M3 Pro (12-core CPU, 36 GB unified memory).

| Selection | Image resolution | HD tiles | HD refinement time |
| --- | ---: | ---: | ---: |
| Face | 25.6 MP | 5 | 1.79 s |
| Portrait background | 25.6 MP | 14 | 3.33 s |
| People in foreground | 39.8 MP | 28 | 7.07 s |

These measurements cover tiled ViTMatte Small (MLX FP16) refinement only and predate the current SAM backend. Performance varies with image resolution and boundary complexity. Repeated prompts can reuse cached image embeddings.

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

1. Select a RAW, JPEG, TIFF or PNG image in Lightroom.
2. Press **Shift + P** to open the mask prompt (requires the shortcut helper), or open **File → Plug-in Extras → MaskMLX — Quick Segmentation**.
3. Click **Start model** and enter a prompt. Choose Fast or HD in the full plugin dialog. In HD mode, adjust the processing resolution from 20% to 100% to balance speed and detail.
4. Click **Generate mask** or press **Return** in the quick prompt. Select the matching objects in the preview if prompted.

Model weights download on first use. Inference runs locally. Models start manually and stop when Lightroom quits.

### Quick shortcut

From the project folder, run:

```sh
nohup ./quickkey "$PWD" > run/quickkey.log 2>&1 </dev/null &
```

Grant macOS Accessibility and Input Monitoring permissions if requested. Press **Shift + P** in Lightroom to open the quick prompt, then **Return** to generate. Confirm Lightroom metadata dialogs if prompted.

> Experimental plugin. Test on image copies and keep backups. Some RAW+JPEG pairs and DNG variants are unsupported. Fresh installations and all camera/file formats have not been fully validated.
