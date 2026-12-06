"""Compare the RIFE PyTorch and TensorRT inference paths at a fixed resolution."""

import argparse
from contextlib import nullcontext
import statistics
import sys
import tempfile
import time
from pathlib import Path

import onnx
import tensorrt as trt
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rife.logging_utils import configure_console_logging, get_logger
from rife.rife_comfyui_wrapper import RIFEWrapper

logger = get_logger(__name__)


class RIFEInference(nn.Module):
    """Expose the inference-only network with stable TensorRT input names."""

    def __init__(self, flownet):
        super().__init__()
        self.flownet = flownet

    def forward(self, image0, image1, timestep):
        images = torch.cat((image0, image1), dim=1)
        return self.flownet(
            images,
            timestep,
            [16.0, 8.0, 4.0, 2.0, 1.0],
            inference_only=True,
        )


def _timed_median_ms(run, warmup, iterations, stream=None):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    timing_stream = stream or torch.cuda.current_stream()
    timings = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(timing_stream)
        run()
        end.record(timing_stream)
        timings.append((start, end))

    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in timings)


def _build_engine(onnx_path, max_batch, height, width, workspace_gib, precision):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    explicit_batch = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    network_flags = 1 << int(explicit_batch) if explicit_batch is not None else 0
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_path.read_bytes()):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse the exported RIFE model:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib * (1 << 30))
    fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
    if precision == "fp16" and fp16_flag is not None:
        config.set_flag(fp16_flag)

    profile = builder.create_optimization_profile()
    profile.set_shape("image0", (1, 3, height, width), (min(2, max_batch), 3, height, width), (max_batch, 3, height, width))
    profile.set_shape("image1", (1, 3, height, width), (min(2, max_batch), 3, height, width), (max_batch, 3, height, width))
    profile.set_shape("timestep", (1, 1, 1, 1), (min(2, max_batch), 1, 1, 1), (max_batch, 1, 1, 1))
    config.add_optimization_profile(profile)

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT failed to build the RIFE engine.")

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    if engine is None:
        raise RuntimeError("TensorRT failed to deserialize the built RIFE engine.")
    return runtime, engine


def _create_tensorrt_runner(engine, batch_size, height, width, image0, image1, timestep):
    context = engine.create_execution_context()
    context.set_input_shape("image0", (batch_size, 3, height, width))
    context.set_input_shape("image1", (batch_size, 3, height, width))
    context.set_input_shape("timestep", (batch_size, 1, 1, 1))

    output_names = [
        engine.get_tensor_name(index)
        for index in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(index)) == trt.TensorIOMode.OUTPUT
    ]
    if len(output_names) != 1:
        raise RuntimeError(f"Expected one TensorRT output, found {output_names}")

    output_dtype = {
        trt.float16: torch.float16,
        trt.float32: torch.float32,
    }.get(engine.get_tensor_dtype(output_names[0]))
    if output_dtype is None:
        raise RuntimeError(f"Unsupported TensorRT output dtype: {engine.get_tensor_dtype(output_names[0])}")
    output = torch.empty((batch_size, 3, height, width), device="cuda", dtype=output_dtype)
    for name, tensor in (
        ("image0", image0),
        ("image1", image1),
        ("timestep", timestep),
        (output_names[0], output),
    ):
        if not context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"TensorRT rejected the address for tensor '{name}'.")

    torch.cuda.synchronize()
    torch_stream = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch_stream)

    def run():
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT inference execution failed.")
        return output

    return run, output, stream


def _make_inputs(batch_size, height, width, dtype):
    # Smooth, temporally related synthetic frames keep this benchmark independent
    # of video-decoding packages while exercising the intended 16:9 image shape.
    low_resolution = torch.rand((1, 3, 90, 160), device="cuda", dtype=dtype)
    image0 = F.interpolate(low_resolution, size=(height, width), mode="bilinear", align_corners=False)
    image1 = torch.roll(image0, shifts=4, dims=3)
    image0 = image0.expand(batch_size, -1, -1, -1).contiguous(memory_format=torch.channels_last)
    image1 = image1.expand(batch_size, -1, -1, -1).contiguous(memory_format=torch.channels_last)
    timestep = torch.linspace(0.1, 0.9, batch_size, device="cuda", dtype=dtype).reshape(
        batch_size, 1, 1, 1
    )
    return image0, image1, timestep


def main():
    configure_console_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    default_comfy_models = REPO_ROOT.parents[1] / "models" / "frame_interpolation"
    parser.add_argument(
        "--model",
        type=Path,
        default=default_comfy_models / "rife_v4.26.safetensors",
        help="Path to the RIFE safetensors checkpoint.",
    )
    parser.add_argument("--height", type=int, default=1080, help="Unpadded input height (default: 1080).")
    parser.add_argument("--width", type=int, default=1920, help="Input width (default: 1920).")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Batch sizes to compare; the TensorRT engine profile covers this range.",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up inference iterations per backend.")
    parser.add_argument("--iterations", type=int, default=10, help="Timed inference iterations per backend.")
    parser.add_argument("--workspace-gib", type=int, default=8, help="TensorRT build workspace limit in GiB.")
    parser.add_argument(
        "--precision",
        choices=("fp16", "fp32"),
        default="fp32",
        help="Inference precision for PyTorch and TensorRT.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")
    if not args.model.is_file():
        raise FileNotFoundError(f"RIFE checkpoint not found: {args.model}")
    if args.height < 1 or args.width < 1:
        raise ValueError("Height and width must be positive.")
    if not args.batch_sizes or any(size < 1 for size in args.batch_sizes):
        raise ValueError("Batch sizes must all be positive.")
    if args.warmup < 0 or args.iterations < 1 or args.workspace_gib < 1:
        raise ValueError("Warm-up must be non-negative; iterations and workspace must be positive.")

    max_batch = max(args.batch_sizes)
    pad_unit = 128
    height = ((args.height - 1) // pad_unit + 1) * pad_unit
    width = ((args.width - 1) // pad_unit + 1) * pad_unit

    logger.info("GPU: %s", torch.cuda.get_device_name(0))
    logger.info("PyTorch: %s; TensorRT: %s; ONNX: %s", torch.__version__, trt.__version__, onnx.__version__)
    logger.info("Input: %sx%s; RIFE padded shape: %sx%s", args.width, args.height, width, height)
    logger.info("TensorRT batch profile: 1..%s; precision: %s", max_batch, args.precision.upper())

    use_fp16 = args.precision == "fp16"
    dtype = torch.float16 if use_fp16 else torch.float32
    autocast_context = lambda: torch.amp.autocast("cuda") if use_fp16 else nullcontext()
    wrapper = RIFEWrapper(str(args.model), use_fp16=use_fp16)
    inference = RIFEInference(wrapper.model.flownet).eval()

    with tempfile.TemporaryDirectory(prefix="rife_tensorrt_") as temp_dir:
        onnx_path = Path(temp_dir) / "rife_1080p.onnx"
        export_inputs = _make_inputs(1, height, width, dtype)
        with autocast_context():
            torch.onnx.export(
                inference,
                export_inputs,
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

        build_start = time.perf_counter()
        runtime, engine = _build_engine(
            onnx_path, max_batch, height, width, args.workspace_gib, args.precision
        )
        torch.cuda.synchronize()
        logger.info("Engine build time: %.1fs", time.perf_counter() - build_start)

        for batch_size in args.batch_sizes:
            image0, image1, timestep = _make_inputs(batch_size, height, width, dtype)
            trt_image0 = image0.contiguous(memory_format=torch.contiguous_format)
            trt_image1 = image1.contiguous(memory_format=torch.contiguous_format)

            def pytorch_run():
                with autocast_context():
                    return inference(image0, image1, timestep)

            def trt_input_copy():
                return (
                    image0.contiguous(memory_format=torch.contiguous_format),
                    image1.contiguous(memory_format=torch.contiguous_format),
                )

            torch_output = pytorch_run()
            trt_run, trt_output, trt_stream = _create_tensorrt_runner(
                engine, batch_size, height, width, trt_image0, trt_image1, timestep
            )
            # Run both backends once before timing and compare their outputs.
            torch_output = pytorch_run()
            trt_run()
            torch.cuda.synchronize()
            error = (torch_output.float() - trt_output.float()).abs()
            pytorch_finite = torch.isfinite(torch_output)
            tensorrt_finite = torch.isfinite(trt_output)
            if not pytorch_finite.all() or not tensorrt_finite.all():
                raise RuntimeError(
                    "Non-finite model output: "
                    f"PyTorch={int((~pytorch_finite).sum().item())}, "
                    f"TensorRT={int((~tensorrt_finite).sum().item())} elements."
                )

            pytorch_ms = _timed_median_ms(pytorch_run, args.warmup, args.iterations)
            tensorrt_ms = _timed_median_ms(trt_run, args.warmup, args.iterations, trt_stream)
            input_copy_ms = _timed_median_ms(trt_input_copy, args.warmup, args.iterations)
            effective_tensorrt_ms = tensorrt_ms + input_copy_ms
            logger.info(
                "Batch %s: PyTorch %s %.2f ms (%.1f interpolations/s); "
                "TensorRT %s %.2f ms + input layout copy %.2f ms "
                "(%.1f interpolations/s effective); speedup=%.2fx; "
                "MAE=%.6g; max_abs_error=%.6g",
                batch_size,
                args.precision.upper(),
                pytorch_ms,
                batch_size * 1000 / pytorch_ms,
                args.precision.upper(),
                tensorrt_ms,
                input_copy_ms,
                batch_size * 1000 / effective_tensorrt_ms,
                pytorch_ms / effective_tensorrt_ms,
                error.mean().item(),
                error.max().item(),
            )

            del image0, image1, trt_image0, trt_image1, timestep, torch_output, trt_output, trt_run, trt_stream
            torch.cuda.empty_cache()

        del engine, runtime, inference, wrapper
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
