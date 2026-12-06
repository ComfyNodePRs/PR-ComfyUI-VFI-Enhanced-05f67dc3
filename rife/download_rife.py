#!/usr/bin/env python3
# coding: utf-8

import argparse
import hashlib
import os
import sys
from pathlib import Path

import requests

if __package__:
    from .logging_utils import configure_console_logging, get_logger
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from logging_utils import configure_console_logging, get_logger


MODEL_FILENAME = "rife_v4.26.safetensors"
MODEL_SHA256 = "151874592c877740e5db11522f4514df569eeafb0a0fcb2696f16e9e8d317c94"
MODEL_URL = (
    "https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/"
    "frame_interpolation/rife_v4.26.safetensors"
)
MODEL_MIRROR_URL = MODEL_URL.replace("huggingface.co", "hf-mirror.com", 1)
logger = get_logger(__name__)


def is_huggingface_accessible():
    try:
        with requests.get("https://huggingface.co", timeout=3) as response:
            response.raise_for_status()
        return True
    except (requests.ConnectionError, requests.Timeout):
        return False


def download_file(url, save_path):
    """Download and verify the RIFE safetensors model."""
    save_path = Path(save_path)
    temporary_path = save_path.with_name(save_path.name + ".part")
    digest = hashlib.sha256()

    logger.info("Starting download: %s", url)
    try:
        with requests.get(url, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))
            downloaded_size = 0
            last_reported_progress = 0
            with temporary_path.open("wb") as model_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        model_file.write(chunk)
                        digest.update(chunk)
                        downloaded_size += len(chunk)
                        if total_size:
                            progress = downloaded_size / total_size * 100
                            progress_step = int(progress // 10) * 10
                            if progress_step >= last_reported_progress + 10:
                                logger.info("Download progress: %.1f%%", progress)
                                last_reported_progress = progress_step

        actual_sha256 = digest.hexdigest()
        if actual_sha256 != MODEL_SHA256:
            raise ValueError(
                f"Model SHA-256 mismatch: expected {MODEL_SHA256}, got {actual_sha256}"
            )

        os.replace(temporary_path, save_path)
        logger.info("Download completed and verified: %s", save_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main():
    configure_console_logging()
    parser = argparse.ArgumentParser(description="Download the RIFE safetensors model")
    parser.add_argument("target_directory", help="Target directory path")
    args = parser.parse_args()

    target_dir = Path(args.target_directory)
    if not target_dir.is_absolute():
        target_dir = Path.cwd() / target_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / MODEL_FILENAME
    model_url = MODEL_URL if is_huggingface_accessible() else MODEL_MIRROR_URL
    if model_url == MODEL_MIRROR_URL:
        logger.warning("huggingface.co is not accessible; using hf-mirror.com.")

    try:
        download_file(model_url, model_path)
        logger.info("RIFE model download and installation completed.")
        return 0
    except Exception as error:
        logger.error("RIFE model download failed: %s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
