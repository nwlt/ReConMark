"""Dataset loader for dimension-organized VBench2 prompt files."""

import os
from tqdm import tqdm

import torch


class VBench2PromptSet(torch.utils.data.Dataset):
    """Expand evaluation prompts into per-video generation samples."""

    def __init__(self,
                 prompt_set_name="VBench2_aug",
                 num_prompts_per_dimension=None,
                 num_videos_per_prompt=4,
                 num_prompts_diversity=None,
                 num_videos_per_prompt_diversity=20):
        self.prompt_set_name = prompt_set_name
        self.num_videos_per_prompt = num_videos_per_prompt
        self.num_videos_per_prompt_diversity = num_videos_per_prompt_diversity

        self.prompts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        f"{prompt_set_name}_prompt")

        txt_files = [f for f in os.listdir(self.prompts_dir) if f.endswith(".txt")]
        self.eval_dimensions = sorted([f.split(".")[0] for f in txt_files])
        self.eval_dimension_files = [os.path.join(self.prompts_dir, f) for f in txt_files]

        self.eval_prompts = []
        for dimension in tqdm(self.eval_dimensions, desc=f"Loading prompts from {self.prompts_dir}"):
            with open(os.path.join(self.prompts_dir, dimension + ".txt"), "r") as f:
                prompts = [line.strip() for line in f.readlines() if line.strip()]

            if num_prompts_per_dimension is not None:
                num = num_prompts_per_dimension if dimension != "Diversity" else (num_prompts_diversity or num_prompts_per_dimension)
                # A fixed stride keeps selected prompts spread across each file.
                step = max(1, len(prompts) // num)
                prompts = prompts[::step][:num]

            for prompt in prompts:
                sample_count = num_videos_per_prompt if dimension != "Diversity" else num_videos_per_prompt_diversity
                for i in range(sample_count):
                    self.eval_prompts.append((prompt, dimension, f"{prompt[:180]}-{i}"))

    def __len__(self):
        return len(self.eval_prompts)

    def __getitem__(self, idx):
        return self.eval_prompts[idx]
