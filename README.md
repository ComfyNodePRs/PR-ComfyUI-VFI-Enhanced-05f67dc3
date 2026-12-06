# ComfyUI-VFI-Enhanced

Video Frame Interpolation nodes for ComfyUI using RIFE (Real-Time Intermediate Flow Estimation) with support for fractional multiplier (e.g. with 24 fps source, 1.25x to 30 fps, 2.5x to 60 fps).

![Example Workflow](./docs/example_workflow.png)

## Features

This is a fork of the original project at [GACLove/ComfyUI-VFI](https://github.com/GACLove/ComfyUI-VFI). One of its key features is the support for fractional multiplier. Most alternative RIFE frame interpolation native and custom nodes only allows integer multipliers, making it inflexible to handle different FPS interpolation requirements without resorting first interpolating to a high fps then dropping frames, which could make animations look choppy with skipped frames.

- High-quality frame interpolation using RIFE
- Support for any fractional frame interpolation multipliers
- Adjustable processing scale for performance/quality trade-off
- Model caching for efficient processing
- Progress tracking in ComfyUI
- Channels-last memory format for CUDA FP16 inference

This fork adds further enhancements. These enhancements are developed with Microsoft Copilot.

- Supported model format is now safetensors instead of pickle for better loading and security.
  - The RIFE v4.26 model (`rife_v4.26.safetensors`) is downloaded from
[Comfy-Org/Frame-Interpolation](https://huggingface.co/Comfy-Org/Frame-Interpolation/tree/main/frame_interpolation) into `ComfyUI/model/frame_interpolation` as used by ComfyUI's native frame interpolation node.
  - Only RIFE v4.26 is supported currently; the other versions are not tested.
- Improved processing speed.
  - Fixed FP16 batched inference instead of serial inference.
  - No longer calls no longer calls `torch.cuda.empty_cache()` after every batch.
  - Applied channels-last to CUDA FP16 path.
- Support TensorRT backend as an alternative to the default PyTorch backend.
  - This should generally improve processing speed when the TensorRT engine is compiled after the first run.
  - FP16 is not supported in this TensorRT implementation.
- Reduce peak memory usage.
  - Add an inference-only RIFE forward path
  - Preallocate the output tensor instead of collecting frames and stacking them
  - Bound the warp-grid cache.
- Fixed node caching so the custom node does not rerun if none of its inputs have changed.
- Added progress bar to console logs to provide more information such as number of interpolated frames processed per second.

## Installation

- The easier method is to install from ComfyUI Manager.
- Alternatively, clone this repository into your ComfyUI custom_nodes directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/LionheartSilverblade/ComfyUI-VFI-Enhanced.git
```

- There are currently no further required dependencies for the default PyTorch backend. The `requirements.txt` file is an empty placeholder. This step can be skipped.

```bash
cd ComfyUI-VFI-Enhanced
pip install -r requirements.txt
```

- The RIFE model will be automatically downloaded to `ComfyUI/models/frame_interpolation/` on first use. Alternatively, manually place `rife_v4.26.safetensors` in that directory.

### Optional TensorRT dependencies

The default PyTorch backend does not require TensorRT. To opt in to the TensorRT backend, install its dependencies into the same Python environment that runs ComfyUI. For ComfyUI Portable, run this from the custom-node directory:

```powershell
..\..\..\python_embeded\python.exe -m pip install -r requirements-tensorrt.txt
```

The optional file leaves package versions unpinned; the listed comments record the versions tested with this repository. TensorRT wheels are CUDA and Python-version-specific, so confirm the selected TensorRT release is compatible with your portable's Python, CUDA, and PyTorch environment. The backend uses TensorRT's Python API and ONNX export; it does not require `torch-tensorrt` or `onnxruntime`. Restart ComfyUI after installing the optional dependencies.

## Usage

The node will appear in the "image/animation" category as "RIFE Frame Interpolation".

### Inputs

- **images**: Image sequence tensor [N, H, W, C]
- **source_fps**: Original frame rate (default: 30.0)
- **target_fps**: Desired frame rate (default: 60.0)
- **scale**: Processing scale factor (default: 1.0)
  - Lower values (0.25-0.5) for faster processing
  - Higher values (1.0-4.0) for better quality
- **batch_size**: Batches multiple frames to be processed together in one vectorized GPU forward pass. May improve processing speed especially for lower resolution videos. High batch size may saturate the GPU and limit processing speed gains. (default: 8)
- **use_fp16**: Use half precision (FP16) for faster inference and lower VRAM usage. (default: true)
- **backend**:
  - `pytorch` uses the normal PyTorch inference path.
  - `tensorrt` uses an optional TensorRT engine. TensorRT and ONNX must be installed in ComfyUI's Python environment. The first run builds an engine for the padded image dimensions, scale, batch profile, and selected precision; later runs reuse the cached engine in `models/frame_interpolation/tensorrt_engines/`.

### Output

- **images**: Interpolated image sequence tensor

## Example Workflow

In ComfyUI, go to Templates and scroll down to ComfyUI-VFI-Enhanced extension for an example workflow.

1. Load video frames using a video loader node. [Kosinkadink/ComfyUI-VideoHelperSuite](https://github.com/kosinkadink/ComfyUI-VideoHelperSuite) is highly recommended for better video processing.
2. Connect to RIFE Frame Interpolation node.
3. Set source and target FPS.
4. Connect output to video encoder or preview.
5. For long videos, use the VideoHelperSuite Meta Batch Manager node to automatically process the video in shorter clips and stitch them into the final interpolated video. Consider select a common multiple of the source and target FPS for `frames_per_batch` to reduce jitters at clip boundaries (e.g. for 24 FPS interpolated to 60 FPS, pick multiples of 120).