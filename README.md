# MaskMLX

MaskMLX brings text-prompt masking to Adobe Lightroom Classic on Apple Silicon. Instead of manually selecting an object, describe it in natural language, such as `people in foreground`, `red car` or `sky excluding clouds`. The resulting mask is editable using Lightroom's native masking tools.

## How it works

1. **Segmentation:** SAM 3, running on MLX, identifies the regions matching the text prompt. Multiple regions can be combined or excluded using compound prompts.
2. **Edge refinement:** In HD mode, ViTMatte refines uncertain boundaries using full-resolution image tiles. An adaptive trimap uses segmentation confidence, local object size and image detail to preserve solid surfaces while recovering fine edges. HD mode is particularly useful for fine details such as individual hair strands, fur, intricate clothing edges and thin structures.
3. **Lightroom integration:** MaskMLX encodes the mask into Lightroom's native mask metadata using lossless JPEG XL, then reloads it as an editable mask. Existing adjustments are preserved, and the original image pixels are not rewritten.

All inference runs locally on the Mac's GPU, without sending photographs to an external inference service.

## Example

**Prompt:** `people in foreground`

| Original | SAM 3 (Fast) | ViTMatte (HD) |
| --- | --- | --- |
| ![Original photograph](docs/assets/people-original.jpg) | ![Initial SAM 3 mask](docs/assets/people-sam3.jpg) | ![Refined HD mask](docs/assets/people-hd.jpg) |

Red overlays visualize the actual generated masks on the same image. HD refines the boundaries while retaining the original segmentation as a guide.

## Performance

Test system: Apple M3 Pro (12-core CPU, 36 GB unified memory).

| Selection | Image resolution | HD tiles | HD refinement time |
| --- | ---: | ---: | ---: |
| Face | 25.6 MP | 5 | 1.79 s |
| Portrait background | 25.6 MP | 14 | 3.33 s |
| People in foreground | 39.8 MP | 28 | 7.07 s |

These are individual measured runs of tiled ViTMatte Small (MLX FP16) refinement, not end-to-end mask generation times. Model loading, image decoding, SAM 3 segmentation, trimap construction, mask encoding and Lightroom metadata reloading are excluded. Performance varies with hardware, image resolution and boundary complexity. Repeated prompts on the same image reuse its SAM 3 image embedding. Controlled end-to-end benchmarks are pending.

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
3. Click **Start model** and enter a prompt. Choose Fast or HD in the full plugin dialog as needed.
4. Click **Generate mask** or press **Return** in the quick prompt.

Model weights download on first use. Inference runs locally. Models start manually and stop when Lightroom quits.

### Quick shortcut

From the project folder, run:

```sh
nohup ./quickkey "$PWD" > run/quickkey.log 2>&1 </dev/null &
```

Grant macOS Accessibility and Input Monitoring permissions if requested. Press **Shift + P** in Lightroom to open the quick prompt, then **Return** to generate. Confirm Lightroom metadata dialogs if prompted.

> Experimental plugin. Test on image copies and keep backups. Fresh installations and all camera/file formats have not been fully validated.
