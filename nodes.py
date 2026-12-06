"""ComfyUI nodes for Video Frame Interpolation using RIFE"""

import importlib
import os
import subprocess
import sys
from contextlib import nullcontext
import threading
import time

import torch

from .rife.logging_utils import get_logger
from .rife.rife_comfyui_wrapper import RIFEWrapper

try:
    import comfy.utils
    import folder_paths
except ImportError:
    folder_paths = None
    comfy = None


MODEL_CACHE = {}
_CONSOLE_PROGRESS_LOCK = threading.Lock()
logger = get_logger(__name__)
_TENSORRT_MISSING_PACKAGES = None
_TENSORRT_DISABLED_WARNING_LOGGED = False


def _get_tensorrt_missing_packages():
    global _TENSORRT_MISSING_PACKAGES

    if _TENSORRT_MISSING_PACKAGES is None:
        missing_packages = []
        for package_name in ("tensorrt", "onnx"):
            try:
                importlib.import_module(package_name)
            except (ImportError, OSError):
                missing_packages.append(package_name)
        _TENSORRT_MISSING_PACKAGES = tuple(missing_packages)

    return _TENSORRT_MISSING_PACKAGES


def _warn_tensorrt_disabled(missing_packages):
    global _TENSORRT_DISABLED_WARNING_LOGGED

    if missing_packages and not _TENSORRT_DISABLED_WARNING_LOGGED:
        logger.warning(
            "TensorRT backend disabled because these optional packages are unavailable: %s. "
            "Install requirements-tensorrt.txt in ComfyUI's Python environment and restart ComfyUI.",
            ", ".join(missing_packages),
        )
        _TENSORRT_DISABLED_WARNING_LOGGED = True


def _format_progress_duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02}:{minutes:02}:{seconds:02}"
    return f"{minutes:02}:{seconds:02}"


class _ConsoleProgress:
    BAR_WIDTH = 28

    def __init__(self):
        self.started_at = time.perf_counter()
        self.line_open = False

    def update(self, current, total, excluded_seconds=0.0):
        if total <= 0:
            return

        current = max(0, min(current, total))
        elapsed = max(0.0, time.perf_counter() - self.started_at - max(0.0, excluded_seconds))
        frames_per_second = current / elapsed if elapsed > 0 else 0.0
        eta = (total - current) / frames_per_second if frames_per_second > 0 else None
        fraction = current / total
        filled = int(self.BAR_WIDTH * fraction)
        bar = "#" * filled + "-" * (self.BAR_WIDTH - filled)
        eta_text = _format_progress_duration(eta) if eta is not None else "--:--"
        total_time_text = _format_progress_duration(elapsed + eta) if eta is not None else "--:--"
        line = (
            f"\r[VFI Enhanced] [{bar}] {fraction * 100:5.1f}% | "
            f"interpolated frames {current}/{total} | "
            f"elapsed {_format_progress_duration(elapsed)} | "
            f"ETA {eta_text} (est. total {total_time_text}) | "
            f"{frames_per_second:.2f} frames/s"
        )

        with _CONSOLE_PROGRESS_LOCK:
            sys.stdout.write(line)
            if current >= total:
                sys.stdout.write("\n")
                self.line_open = False
            else:
                self.line_open = True
            sys.stdout.flush()

    def finish(self):
        if self.line_open:
            with _CONSOLE_PROGRESS_LOCK:
                sys.stdout.write("\n")
                sys.stdout.flush()
                self.line_open = False


class RIFEInterpolation:
    """
    ComfyUI node for RIFE (Real-Time Intermediate Flow Estimation) video frame interpolation.
    Takes a sequence of images and interpolates frames to achieve a target frame rate.
    """

    @classmethod
    def INPUT_TYPES(cls):
        backend_options = ["pytorch"]
        missing_tensorrt_packages = _get_tensorrt_missing_packages()
        if missing_tensorrt_packages:
            _warn_tensorrt_disabled(missing_tensorrt_packages)
        else:
            backend_options.append("tensorrt")

        return {
            "required": {
                "images": ("IMAGE",),
                "source_fps": (
                    "FLOAT",
                    {
                        "default": 30.0,
                        "min": 1.0,
                        "max": 120.0,
                        "step": 0.1,
                        "display": "number",
                        "tooltip": "Source video frame rate",
                    },
                ),
                "target_fps": (
                    "FLOAT",
                    {
                        "default": 60.0,
                        "min": 1.0,
                        "max": 240.0,
                        "step": 0.1,
                        "display": "number",
                        "tooltip": "Target frame rate after interpolation",
                    },
                ),
                "scale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.25,
                        "max": 4.0,
                        "step": 0.25,
                        "display": "number",
                        "tooltip": "Processing scale factor. Lower values process faster but may reduce quality",
                    },
                ),
            },
            "optional": {
                "model_name": (
                    ["rife_v4.26.safetensors"],
                    {"default": "rife_v4.26.safetensors", "tooltip": "RIFE model to use for interpolation"},
                ),
                "backend": (
                    backend_options,
                    {
                        "default": "pytorch",
                        "tooltip": "TensorRT uses the precision selected by use_fp16 and caches engines by precision, resolution, scale, and batch profile",
                    },
                ),
                "batch_size": (
                    "INT",
                    {
                        "default": 8,
                        "min": 1,
                        "max": 32,
                        "step": 1,
                        "display": "number",
                        "tooltip": "Number of frames to process in parallel. Higher values are faster but use more VRAM",
                    },
                ),
                "use_fp16": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use FP16 with PyTorch or TensorRT; TensorRT uses FP32 when disabled",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)

    FUNCTION = "interpolate"

    CATEGORY = "image/animation"

    DESCRIPTION = "Interpolate video frames using RIFE (Real-Time Intermediate Flow Estimation) to increase frame rate"

    def interpolate(
        self,
        images,
        source_fps,
        target_fps,
        scale,
        model_name="rife_v4.26.safetensors",
        backend="pytorch",
        batch_size=8,
        use_fp16=True,
    ):
        # Validate inputs
        if images is None or len(images) == 0:
            raise ValueError("No images provided")

        if len(images.shape) != 4 or images.shape[-1] != 3:
            raise ValueError(f"Expected image tensor shape [N, H, W, 3], got {images.shape}")

        if source_fps <= 0 or target_fps <= 0:
            raise ValueError("Frame rates must be positive")

        if scale <= 0:
            raise ValueError("Scale must be positive")

        if backend not in ("pytorch", "tensorrt"):
            raise ValueError(f"Unsupported inference backend: {backend}")

        if backend == "tensorrt":
            missing_tensorrt_packages = _get_tensorrt_missing_packages()
            if missing_tensorrt_packages:
                _warn_tensorrt_disabled(missing_tensorrt_packages)
                raise RuntimeError(
                    f"TensorRT backend '{backend}' is unavailable; missing or unloadable packages: "
                    f"{', '.join(missing_tensorrt_packages)}."
                )

        # If source and target fps are the same, return original
        if abs(source_fps - target_fps) < 0.01:
            return (images,)

        # Get or load model
        effective_fp16 = use_fp16
        model = self._get_or_load_model(model_name, use_fp16=effective_fp16, backend=backend)

        duration = len(images) / source_fps
        total_target_frames = int(duration * target_fps)

        pbar = None
        if comfy and hasattr(comfy, "utils"):
            pbar = comfy.utils.ProgressBar(total_target_frames)
        console_progress = _ConsoleProgress()
        inference_backend = model.inference_backend
        engine_setup_baseline = getattr(inference_backend, "total_engine_setup_seconds", 0.0)

        def progress_callback(current, total):
            if pbar:
                pbar.update_absolute(current, total)
            engine_setup_seconds = (
                getattr(inference_backend, "total_engine_setup_seconds", engine_setup_baseline)
                - engine_setup_baseline
            )
            console_progress.update(current, total, excluded_seconds=engine_setup_seconds)

        # Use autocast context for mixed precision
        autocast_enabled = effective_fp16 and torch.cuda.is_available()
        autocast_context = torch.amp.autocast("cuda") if autocast_enabled else nullcontext()

        try:
            with autocast_context:
                interpolated_images = model.interpolate_frames(
                    images=images,
                    source_fps=source_fps,
                    target_fps=target_fps,
                    scale=scale,
                    progress_callback=progress_callback,
                    batch_size=batch_size,
                )

            return (interpolated_images,)

        except Exception as e:
            console_progress.finish()
            raise RuntimeError(f"Frame interpolation failed: {str(e)}")

    def _get_or_load_model(self, model_name, use_fp16=False, backend="pytorch"):
        """Load model from cache or disk"""
        global MODEL_CACHE

        if backend not in ("pytorch", "tensorrt"):
            raise ValueError(f"Unsupported inference backend: {backend}")

        cache_key = f"{model_name}_{backend}_{'fp16' if use_fp16 else 'fp32'}"

        if cache_key in MODEL_CACHE:
            return MODEL_CACHE[cache_key]

        # Use ComfyUI's standard frame interpolation model directory.
        if folder_paths and hasattr(folder_paths, "models_dir"):
            model_directory = os.path.join(folder_paths.models_dir, "frame_interpolation")
        else:
            model_directory = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "models", "frame_interpolation")
            )
        model_path = os.path.join(model_directory, model_name)

        if not os.path.exists(model_path):
            # Try to download the model automatically
            logger.info("RIFE model '%s' not found. Attempting to download...", model_name)

            try:
                # Run the download script
                download_script = os.path.join(os.path.dirname(__file__), "rife", "download_rife.py")

                if os.path.exists(download_script):
                    result = subprocess.run(
                        [sys.executable, download_script, model_directory], capture_output=True, text=True
                    )

                    if result.returncode == 0:
                        logger.info("Model downloaded successfully.")
                        if not os.path.exists(model_path):
                            raise FileNotFoundError(
                                f"Model download completed but '{model_name}' was not found at {model_path}."
                            )
                    else:
                        details = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
                        raise RuntimeError(f"Model download failed: {details}")
                else:
                    raise FileNotFoundError(
                        f"Download script not found at {download_script}. "
                        f"Please manually download the model and place it at {model_path}."
                    )

            except Exception as e:
                raise RuntimeError(
                    f"Failed to automatically download RIFE model: {str(e)}\n"
                    f"Please manually download the model and place it at {model_path}."
                )

        # Load model
        logger.info("Loading RIFE model from: %s", model_path)
        model = RIFEWrapper(model_path, use_fp16=use_fp16)
        if backend == "tensorrt":
            from .rife.tensorrt_backend import TensorRTBackend

            model.inference_backend = TensorRTBackend(
                model.model.flownet,
                model_path,
                os.path.join(model_directory, "tensorrt_engines"),
                precision="fp16" if use_fp16 else "fp32",
            )
        MODEL_CACHE[cache_key] = model

        return model

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return False


class CalculateLoadedFPS:
    """
    计算加载后的FPS，根据原始FPS和每n帧选择一帧的参数
    Calculate loaded FPS based on source FPS and select_every_nth parameter
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_fps": (
                    "FLOAT",
                    {
                        "default": 24,
                        "min": 0.1,
                        "max": 160.0,
                        "step": 0.1,
                        "display": "number",
                        "tooltip": "Source video frame rate",
                    },
                ),
                "select_every_nth": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 100,
                        "step": 1,
                        "display": "number",
                        "tooltip": "Select every Nth frame (from VideoHelperSuite)",
                    },
                ),
            },
        }

    RETURN_TYPES = ("FLOAT",)
    RETURN_NAMES = ("loaded_fps",)

    FUNCTION = "calculate_fps"

    CATEGORY = "image/animation"

    DESCRIPTION = "Calculate loaded FPS after frame selection (source_fps / select_every_nth)"

    def calculate_fps(self, source_fps, select_every_nth):
        # 验证输入
        if source_fps <= 0:
            raise ValueError("source_fps must be positive")
        if select_every_nth <= 0:
            raise ValueError("select_every_nth must be positive")

        # 计算加载后的FPS
        loaded_fps = source_fps / select_every_nth
        return (loaded_fps,)


# ComfyUI node mappings
NODE_CLASS_MAPPINGS = {
    "RIFEInterpolation": RIFEInterpolation,
    "CalculateLoadedFPS": CalculateLoadedFPS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RIFEInterpolation": "RIFE Frame Interpolation",
    "CalculateLoadedFPS": "Calculate Loaded FPS",
}
