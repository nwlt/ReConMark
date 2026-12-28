#!/usr/bin/env python3
"""
Spatial disturbance experiment - Gaussian noise / MPEG compression / Gaussian blur

Three attacks (all 512-bit watermark):
  cmprs:   MPEG/H.264 CRF=35 preset=medium yuv420p
  blur:    Gaussian blur 5×5 σ=1.5

Output:
  ./outputs/robustness/spatial/
  ├── gnoise/{dimension}/{video_name}.mp4
  ├── cmprs/{dimension}/{video_name}.mp4
  ├── blur/{dimension}/{video_name}.mp4
  ├── disturbance_config.json (parameter record)
  ├── gt_watermark_messages.npz (copied from source)
  └── maintained_info.pkl (copied from source)

Usage:
  python -m robustness.run_spatial --video_dir <path> --max_videos 50
"""

import os
import sys
import json
import argparse
import numpy as np
from tqdm import tqdm
from diffusers.utils import export_to_video, load_video

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from robustness.spatial_utils import (
    gaussian_noise,
    mpeg_compression,
    gaussian_blur,
    SPATIAL_DISTURBANCES,
)

def sample_videos(video_dir, max_videos=50, seed=2027, all_samples=False):
    """Uniform sampling per dimension.

    all_samples=True:  pick all mp4 files (small batch generation)
    all_samples=False: pick only -0.mp4 per prompt (large batch generation)
    """
    rng = np.random.RandomState(seed)
    videos = []
    dims = sorted([
        d for d in os.listdir(video_dir)
        if os.path.isdir(os.path.join(video_dir, d))
    ])
    per_dim = max(1, max_videos // len(dims))
    remainder = max_videos - per_dim * len(dims)

    for i, dim in enumerate(dims):
        dim_path = os.path.join(video_dir, dim)
        if all_samples:
            candidates = sorted([
                f for f in os.listdir(dim_path)
                if f.endswith(".mp4")
            ])
        else:
            candidates = sorted([
                f for f in os.listdir(dim_path)
                if f.endswith("-0.mp4")
            ])
        n_pick = per_dim + (1 if i < remainder else 0)
        if len(candidates) <= n_pick:
            picked = candidates
        else:
            picked = sorted(rng.choice(candidates, size=n_pick, replace=False))
        for mp4 in picked:
            videos.append((dim, mp4, os.path.join(dim_path, mp4)))
    return videos

def main():
    """Apply configured spatial disturbances to sampled videos."""
    parser = argparse.ArgumentParser(description="Spatial Disturbance Experiment")
    parser.add_argument("--video_dir",
                        default="./outputs",
                        help="watermarked video root directory")
    parser.add_argument("--output_dir",
                        default="./outputs/robustness/spatial",
                        help="output root directory")
    parser.add_argument("--max_videos", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--all_samples", action="store_true",
                        help="pick all mp4 files (small batch scenario)")
    parser.add_argument("--attack_all", action="store_true",
                        help="attack all videos, no sampling")
    parser.add_argument("--disturbances", nargs="+",
                        default=["gnoise", "cmprs", "blur"])
    args = parser.parse_args()

    np.random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.attack_all:
        videos = []
        dims = sorted([d for d in os.listdir(args.video_dir) if os.path.isdir(os.path.join(args.video_dir, d))])
        for dim in dims:
            dim_path = os.path.join(args.video_dir, dim)
            for mp4 in sorted(os.listdir(dim_path)):
                if mp4.endswith('.mp4'):
                    videos.append((dim, mp4, os.path.join(dim_path, mp4)))
        print(f"attack all {len(videos)}  videos")
    else:
        videos = sample_videos(args.video_dir, args.max_videos, args.seed, args.all_samples)

    for fname in os.listdir(args.video_dir):
        if "gt_watermark_messages" in fname or "maintained_info" in fname:
            src = os.path.join(args.video_dir, fname)
            dst = os.path.join(args.output_dir, fname)
            if not os.path.exists(dst):
                os.system(f"cp {src} {dst}")

    config = {
        "seed": args.seed,
        "disturbances": {},
    }
    for name, spec in SPATIAL_DISTURBANCES.items():
        config["disturbances"][name] = {
            "description": spec["description"],
            "kwargs": {k: v for k, v in spec["kwargs"].items()
                       if not callable(v)},
        }
    with open(os.path.join(args.output_dir, "disturbance_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    for dist_type in args.disturbances:
        spec = SPATIAL_DISTURBANCES[dist_type]
        func = spec["func"]
        kwargs = spec["kwargs"]
        desc = spec["description"]

        print(f"\n{'='*50}")
        print(f"Spatial disturbance: {dist_type} — {desc}")
        print(f"{'='*50}")

        out_root = os.path.join(args.output_dir, dist_type)

        os.makedirs(out_root, exist_ok=True)
        for fname in os.listdir(args.output_dir):
            if "gt_watermark_messages" in fname or "maintained_info" in fname:
                src = os.path.join(args.output_dir, fname)
                dst = os.path.join(out_root, fname)
                if not os.path.exists(dst):
                    os.system(f"cp {src} {dst}")

        for dim, mp4_name, mp4_path in tqdm(videos, desc=dist_type):
            frames = load_video(mp4_path)

            disturbed = func(frames, **kwargs)

            dim_out = os.path.join(out_root, dim)
            os.makedirs(dim_out, exist_ok=True)
            out_path = os.path.join(dim_out, mp4_name)
            export_to_video(disturbed, out_path, fps=args.fps)

    print(f"\nall done → {args.output_dir}")

if __name__ == "__main__":
    main()
