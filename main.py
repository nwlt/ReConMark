"""Shared helpers used by ReConMark generation and extraction scripts."""

import os
from inverse_scheduler import FlowMatchEulerDiscreteInverseScheduler
import random
import argparse
import numpy as np
import logging
import time
import gc

import torch
from torch.utils.data import DataLoader
from diffusers import HunyuanVideoPipeline, HunyuanVideoImageToVideoPipeline
from diffusers.quantizers import PipelineQuantizationConfig
from diffusers.utils import export_to_video, load_video, load_image

from watermarks import VideoGenWatermarkBase, ReConMarkWatermark
from prompt_set import VBench2PromptSet

def get_rank():
    """Return the process rank for the single-process runtime."""
    return 0

def all_gather(data):
    """Return data unchanged when distributed execution is disabled."""
    return data

def reduce_dict(d):
    """Return metric dictionaries unchanged in single-process mode."""
    return d

def init_distributed_mode(args):
    """Initialize arguments for single-process execution."""
    args.distributed = False
    args.rank = 0
    args.world_size = 1

def align_frames(video, num_frames):
    """Trim a video or pad it by repeating the final frame."""
    if len(video) == num_frames:
        return video
    elif len(video) > num_frames:
        return video[:num_frames]
    else:
        return video + [video[-1]] * (num_frames - len(video))
