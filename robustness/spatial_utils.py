"""
Spatial disturbance implementations — ReConMark

Three disturbance types:
  gnoise  — Gaussian noise (σ=0.05 in [0,1])
  cmprs   — MPEG/H.264 compression (CRF=35)
  blur    — Gaussian blur (5×5, σ=1.5)

Parameter selection:
  Fixed moderate settings for spatial disturbance strength.
"""

import os
import json
import subprocess
import tempfile
import numpy as np
import cv2
from PIL import Image

def gaussian_noise(frames_pil, sigma=0.05, seed=None):
    """
    Add Gaussian noise to video frames.

    Args:
        frames_pil: list of PIL.Image, uint8 [0,255]
        sigma:      noise std in normalized [0,1] range
        seed:       random seed for reproducibility

    Returns:
        list of PIL.Image (same length)
    """
    rng = np.random.RandomState(seed)
    noisy = []
    for frame in frames_pil:
        arr = np.array(frame).astype(np.float32) / 255.0
        noise = rng.normal(0, sigma, arr.shape)
        arr = arr + noise
        arr = np.clip(arr, 0, 1)
        arr = (arr * 255).astype(np.uint8)
        noisy.append(Image.fromarray(arr, mode=frame.mode))
    return noisy

def mpeg_compression(frames_pil, crf=35, preset="medium", fps=8):
    """
    Apply MPEG/H.264 compression via ffmpeg.

    Args:
        frames_pil: list of PIL.Image
        crf:        Constant Rate Factor (higher = more compression)
        preset:     ffmpeg preset
        fps:        output fps

    Returns:
        list of PIL.Image (same length)
    """
    import imageio

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        tmp_in_path = tmp_in.name

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_out:
        tmp_out_path = tmp_out.name

    try:
        writer = imageio.get_writer(tmp_in_path, fps=fps, quality=10)
        for frame in frames_pil:
            writer.append_data(np.array(frame))
        writer.close()

        cmd = [
            "ffmpeg", "-y",
            "-i", tmp_in_path,
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", preset,
            "-pix_fmt", "yuv420p",
            tmp_out_path,
        ]
        subprocess.run(cmd, capture_output=True, check=True)

        compressed = []
        cap = cv2.VideoCapture(tmp_out_path)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            compressed.append(Image.fromarray(frame_rgb))
        cap.release()

        while len(compressed) < len(frames_pil):
            compressed.append(compressed[-1] if compressed else frames_pil[-1])
        compressed = compressed[:len(frames_pil)]

        return compressed

    finally:
        for p in [tmp_in_path, tmp_out_path]:
            if os.path.exists(p):
                os.unlink(p)

def gaussian_blur(frames_pil, kernel_size=5, sigma=1.5):
    """
    Apply Gaussian blur to video frames.

    Args:
        frames_pil:  list of PIL.Image
        kernel_size: kernel size (odd integer)
        sigma:       Gaussian sigma

    Returns:
        list of PIL.Image (same length)
    """
    blurred = []
    for frame in frames_pil:
        arr = np.array(frame)
        arr = cv2.GaussianBlur(arr, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma)
        blurred.append(Image.fromarray(arr, mode=frame.mode))
    return blurred

SPATIAL_DISTURBANCES = {
    "gnoise": {
        "func": gaussian_noise,
        "kwargs": {"sigma": 0.05},
        "description": "Gaussian noise σ=0.05 (normalized [0,1])",
    },
    "cmprs": {
        "func": mpeg_compression,
        "kwargs": {"crf": 35, "preset": "medium"},
        "description": "MPEG/H.264 CRF=35 preset=medium yuv420p",
    },
    "blur": {
        "func": gaussian_blur,
        "kwargs": {"kernel_size": 5, "sigma": 1.5},
        "description": "Gaussian blur 5×5 σ=1.5",
    },
}
