"""Optional TensorRT FP32 inference backend for fixed-shape RIFE engines."""

import hashlib
import os
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn

from .logging_utils import get_logger


MAX_CACHED_ENGINES = 2
ENGINE_FORMAT_VERSION = "rife-fp32-v1"
logger = get_logger(__name__)


def _torch_dtype(trt, dtype):
    if dtype == trt.float16:
        return torch.float16
    if dtype == trt.float32:
        return torch.float32
    raise RuntimeError(f"Unsupported TensorRT tensor dtype: {dtype}")


class _RIFEInference(nn.Module):
    def __init__(self, flownet, scale):
        super().__init__()
        self.flownet = flownet
        self.scale = scale

    def forward(self, image0, image1, timestep):
        return self.flownet(
            torch.cat((image0, image1), dim=1),
            timestep,
            [16.0 / self.scale, 8.0 / self.scale, 4.0 / self.scale, 2.0 / self.scale, 1.0 / self.scale],
            inference_only=True,
        )


class _TensorRTEngine:
    def __init__(self, trt, runtime, engine, batch_size, height, width, device):
        self._trt = trt
        self.runtime = runtime
        self.engine = engine
        self.context = engine.create_execution_context()
        self.height = height
        self.width = width
        self.stream = torch.cuda.Stream(device=device)
        if self.context is None:
            raise RuntimeError("TensorRT failed to create the RIFE execution context.")
        for name, shape in (
            ("image0", (batch_size, 3, height, width)),
            ("image1", (batch_size, 3, height, width)),
            ("timestep", (batch_size, 1, 1, 1)),
        ):
            if not self.context.set_input_shape(name, shape):
                raise RuntimeError(f"TensorRT rejected the input shape for tensor '{name}'.")

        self.output_names = [
            engine.get_tensor_name(index)
            for index in range(engine.num_io_tensors)
            if engine.get_tensor_mode(engine.get_tensor_name(index)) == self._trt.TensorIOMode.OUTPUT
        ]
        if len(self.output_names) != 1:
            raise RuntimeError(f"Expected one TensorRT output, found {self.output_names}")
        self.output_name = self.output_names[0]
        self.output_dtype = _torch_dtype(self._trt, engine.get_tensor_dtype(self.output_name))

class TensorRTBackend:
    """Build and cache TensorRT engines for RIFE FP32 or FP16 inference."""

    def __init__(self, flownet, model_path, cache_directory, precision="fp32"):
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError(
                "The TensorRT backend was selected, but TensorRT is not importable in ComfyUI's Python environment."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("The TensorRT backend requires a CUDA GPU.")
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"Unsupported TensorRT precision: {precision}")

        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._flownet = flownet.eval()
        self._precision = precision
        self._input_dtype = torch.float16 if precision == "fp16" else torch.float32
        self._model_path = Path(model_path)
        self._cache_directory = Path(cache_directory)
        self._model_hash = self._hash_file(self._model_path)
        self._engines = OrderedDict()
        self._lock = threading.RLock()
        self.total_engine_setup_seconds = 0.0

    @staticmethod
    def _hash_file(path):
        digest = hashlib.sha256()
        with path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _engine_key(self, height, width, max_batch_size, scale):
        capability = torch.cuda.get_device_capability()
        engine_format = ENGINE_FORMAT_VERSION if self._precision == "fp32" else f"rife-{self._precision}-v1"
        key = "|".join(
            (
                engine_format,
                self._model_hash,
                str(self._trt.__version__),
                torch.__version__,
                str(capability),
                torch.cuda.get_device_name(),
                str(torch.version.cuda),
                str(height),
                str(width),
                str(max_batch_size),
                float(scale).hex(),
            )
        )
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def _load_engine(self, engine_path):
        runtime = self._trt.Runtime(self._logger)
        engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if engine is None:
            raise RuntimeError(f"TensorRT could not load its cached engine: {engine_path}")
        return runtime, engine

    def _build_engine(self, engine_path, max_batch_size, height, width, scale):
        try:
            import onnx
        except ImportError as exc:
            raise RuntimeError("Building TensorRT engines requires the optional 'onnx' package.") from exc

        builder = self._trt.Builder(self._logger)
        explicit_batch = getattr(self._trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
        network_flags = 1 << int(explicit_batch) if explicit_batch is not None else 0
        network = builder.create_network(network_flags)
        parser = self._trt.OnnxParser(network, self._logger)

        with tempfile.TemporaryDirectory(prefix="rife_tensorrt_", dir=self._cache_directory) as temp_dir:
            onnx_path = Path(temp_dir) / "rife.onnx"
            sample = torch.zeros((1, 3, height, width), device="cuda", dtype=self._input_dtype)
            timestep = torch.full((1, 1, 1, 1), 0.5, device="cuda", dtype=self._input_dtype)
            inference = _RIFEInference(self._flownet, scale).eval()
            autocast_context = torch.amp.autocast("cuda") if self._precision == "fp16" else nullcontext()
            with autocast_context:
                torch.onnx.export(
                    inference,
                    (sample, sample, timestep),
                    str(onnx_path),
                    input_names=["image0", "image1", "timestep"],
                    output_names=["output"],
                    dynamic_axes={
                        "image0": {0: "batch"},
                        "image1": {0: "batch"},
                        "timestep": {0: "batch"},
                        "output": {0: "batch"},
                    },
                    opset_version=18,
                    dynamo=False,
                )
            onnx.checker.check_model(str(onnx_path))

            if not parser.parse(onnx_path.read_bytes()):
                errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
                raise RuntimeError(f"TensorRT could not parse the exported RIFE model:\n{errors}")

            config = builder.create_builder_config()
            config.set_memory_pool_limit(self._trt.MemoryPoolType.WORKSPACE, 8 * (1 << 30))
            fp16_flag = getattr(self._trt.BuilderFlag, "FP16", None)
            if self._precision == "fp16" and fp16_flag is not None:
                config.set_flag(fp16_flag)
            profile = builder.create_optimization_profile()
            opt_batch = min(2, max_batch_size)
            profile.set_shape(
                "image0",
                (1, 3, height, width),
                (opt_batch, 3, height, width),
                (max_batch_size, 3, height, width),
            )
            profile.set_shape(
                "image1",
                (1, 3, height, width),
                (opt_batch, 3, height, width),
                (max_batch_size, 3, height, width),
            )
            profile.set_shape("timestep", (1, 1, 1, 1), (opt_batch, 1, 1, 1), (max_batch_size, 1, 1, 1))
            config.add_optimization_profile(profile)

            serialized_engine = builder.build_serialized_network(network, config)
            if serialized_engine is None:
                raise RuntimeError(f"TensorRT failed to build the RIFE {self._precision.upper()} engine.")
            engine_bytes = bytes(serialized_engine)

        temporary_engine_path = engine_path.with_suffix(".tmp")
        temporary_engine_path.write_bytes(engine_bytes)
        os.replace(temporary_engine_path, engine_path)
        return self._load_engine(engine_path)

    def _get_engine(self, batch_size, height, width, max_batch_size, scale):
        if batch_size > max_batch_size:
            raise ValueError(f"Batch size {batch_size} exceeds the TensorRT profile maximum {max_batch_size}.")
        key = self._engine_key(height, width, max_batch_size, scale)
        self._cache_directory.mkdir(parents=True, exist_ok=True)
        engine_path = self._cache_directory / f"rife_{key}.engine"

        if key in self._engines:
            self._engines.move_to_end(key)
            return self._engines[key]

        setup_started_at = time.perf_counter()
        if engine_path.is_file():
            logger.info("Loading existing TensorRT engine: %s", engine_path)
            runtime, engine = self._load_engine(engine_path)
        else:
            logger.info(
                "Compiling first-use TensorRT %s engine for %sx%s, batch profile 1-%s, scale %s.",
                self._precision.upper(),
                width,
                height,
                max_batch_size,
                scale,
            )
            logger.info("Engine will be saved to: %s", engine_path)
            runtime, engine = self._build_engine(engine_path, max_batch_size, height, width, scale)
            logger.info("TensorRT engine compilation complete: %s", engine_path)

        entry = _TensorRTEngine(self._trt, runtime, engine, max_batch_size, height, width, torch.device("cuda"))
        self.total_engine_setup_seconds += time.perf_counter() - setup_started_at
        self._engines[key] = entry
        if len(self._engines) > MAX_CACHED_ENGINES:
            self._engines.popitem(last=False)
        return entry

    def inference_batch(self, batch_img0, batch_img1, timesteps, scale=1.0, max_batch_size=1):
        if batch_img0.dtype != self._input_dtype or batch_img1.dtype != self._input_dtype:
            raise ValueError(
                f"TensorRT RIFE {self._precision.upper()} inference requires matching input tensors."
            )
        if batch_img0.device.type != "cuda" or batch_img1.device.type != "cuda":
            raise ValueError("TensorRT RIFE inference requires CUDA input tensors.")
        if batch_img0.ndim != 4 or batch_img0.shape[1] != 3:
            raise ValueError(f"Expected RIFE input shape [N, 3, H, W], got {tuple(batch_img0.shape)}.")

        batch_size, _, height, width = batch_img0.shape
        if batch_img1.shape != batch_img0.shape:
            raise ValueError("RIFE input frame batches must have identical shapes.")
        if batch_size < 1 or max_batch_size < 1:
            raise ValueError("TensorRT batch sizes must be positive.")
        batch_img0 = batch_img0.contiguous()
        batch_img1 = batch_img1.contiguous()

        with self._lock:
            entry = self._get_engine(batch_size, height, width, max_batch_size, scale)
            context = entry.context
            timestep = torch.as_tensor(timesteps, device=batch_img0.device, dtype=self._input_dtype).reshape(
                -1, 1, 1, 1
            )
            if timestep.shape[0] == 1 and batch_size > 1:
                timestep = timestep.expand(batch_size, 1, 1, 1).contiguous()
            elif timestep.shape[0] != batch_size:
                raise ValueError(f"Expected 1 or {batch_size} timesteps, got {timestep.shape[0]}")

            context.set_input_shape("image0", tuple(batch_img0.shape))
            context.set_input_shape("image1", tuple(batch_img1.shape))
            context.set_input_shape("timestep", tuple(timestep.shape))
            output = torch.empty(
                tuple(context.get_tensor_shape(entry.output_name)),
                device=batch_img0.device,
                dtype=entry.output_dtype,
            )
            addresses = {
                "image0": batch_img0.data_ptr(),
                "image1": batch_img1.data_ptr(),
                "timestep": timestep.data_ptr(),
                entry.output_name: output.data_ptr(),
            }
            for name, address in addresses.items():
                if not context.set_tensor_address(name, address):
                    raise RuntimeError(f"TensorRT rejected the address for tensor '{name}'.")

            current_stream = torch.cuda.current_stream(batch_img0.device)
            entry.stream.wait_stream(current_stream)
            if not context.execute_async_v3(entry.stream.cuda_stream):
                raise RuntimeError("TensorRT RIFE inference execution failed.")
            current_stream.wait_stream(entry.stream)
            return output
