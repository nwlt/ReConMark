# ReConMark

**Watermark-based tamper localization for video diffusion models**

ReConMark embeds a watermark in the initial noise of a video diffusion model. To locate edits, it recovers the watermark from the video under inspection and uses the recovered bits to build its own reference template. Regions that disagree with the template are more likely to have been edited.

[CPU example](#cpu-example) · [Video experiments](#video-experiments) · [Evaluation data](#evaluation-data) · [Code guide](#code-guide)

## How it works

1. **Embed.** Repeat the message across channels, time, and space. Apply a scrambling mask and encode the resulting bits in the signs of Gaussian noise. The first latent frame stays unmarked for image conditioning.
2. **Recover.** Invert the video, undo the sign scrambling, and sum the evidence across repeated copies to recover each bit.
3. **Localize.** Rebuild the expected sign pattern from the recovered bits. The `soft` method averages signed latent values across channels, smooths each frame spatially, and fits a two-component Gaussian mixture to separate high and low agreement. The `hstr` method compares binary signs at multiple scales.

## CPU example

Embed a **512-bit** message, recover it, and replace the center of each marked latent frame with fresh noise. This example uses synthetic tensors and needs no GPU, model weights, or video files.

```bash
git clone https://github.com/nwlt/ReConMark.git
cd ReConMark
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch diffusers pycryptodome tqdm
```

Run the following from the repository root. The example uses a temporary 32-byte key and 12-byte nonce. PyCryptodome rejects the 33-byte key and 9-byte nonce in [`reconmark.py`](watermarks/reconmark.py). For previously marked videos, use the original key, nonce, and repetition factors.

```bash
python - <<'PY'
from secrets import token_bytes

import numpy as np
import torch

from watermarks import ReConMarkWatermark


class DemoWatermark(ReConMarkWatermark):
    MASTER_KEY = token_bytes(32)
    MASTER_NONCE = token_bytes(12)


np.random.seed(42)
torch.manual_seed(42)
wm = DemoWatermark(
    video_h=512, video_w=512, video_f=65, latent_c=16,
    vae_scale_factor_spatial=8, vae_scale_factor_temporal=4,
    ch_factor=2, hw_factor=16, fr_factor=4,
    device=torch.device("cpu"), dtype=torch.float32,
)

message = wm.generate_random_watermark_message()
latents = wm.create_watermarked_latents(message)
assert np.array_equal(wm.extract_watermark(latents), message)
print("Recovered bits:", message.size)

patch = latents[:, :, 1:, 16:48, 16:48]
patch.copy_(torch.randn_like(patch))
agreement, info = wm.soft_tamper_localization(latents)
tampered = 1 - agreement
assert tampered[0, 0, :, 32, 32].mean() > tampered[0, 0, :, 4, 4].mean()
print("Tamper mask shape:", tuple(tampered.shape))
PY
```

The assertions check that every bit survives the initial round trip and that the center is flagged more often than an untouched corner.

```text
Recovered bits: 512
Tamper mask shape: (1, 1, 16, 64, 64)
```

Each tensor uses the axis order `(batch, channels, time, height, width)`.

| Tensor | Shape | Interpretation |
| --- | --- | --- |
| `message` | `(1, 8, 4, 4, 4)` | 512 payload bits |
| `latents` | `(1, 16, 17, 64, 64)` | One unmarked frame followed by 16 marked frames |
| `tampered` | `(1, 1, 16, 64, 64)` | A value of `1` flags a suspected edit |

The localization function returns `1` for agreement with the watermark, so the example inverts its output. Inspect `info["soft_score"]` for the continuous scores before thresholding.

## Video experiments

The video scripts target **HunyuanVideo-I2V**. The reference configuration uses 65 frames at 512 × 512, 50 sampling steps, and guidance scale 6.0. Model-based evaluation requires compatible weights, CUDA with bfloat16 support, and watermarked input clips. This repository includes prompts and conditioning images. Supply the model weights and videos separately.

> [!IMPORTANT]
> The current [`main.py`](main.py) contains shared helpers only. The generation and extraction scripts in [`sh/`](sh/) document the settings for `--mode gen` and `--mode extract`. This checkout does not include the command-line handlers or the `build_pipeline`, `build_watermark`, and `encode_videos` functions used by [`extract_spatial.py`](robustness/extract_spatial.py). The CPU example and spatial perturbation command run independently of those entry points.

### Spatial robustness

This step runs on the CPU and requires no model weights. To create perturbed clips from existing videos, put the inputs in folders such as `videos/Camera_Motion/clip-0.mp4`. Install FFmpeg with `libx264` on your `PATH` for H.264 compression. Run from the repository root with the environment above active.

```bash
python -m pip install opencv-python-headless imageio imageio-ffmpeg
python -m robustness.run_spatial \
    --video_dir ./videos --output_dir ./outputs/spatial \
    --attack_all --disturbances gnoise cmprs blur
```

This writes three sets of clips under `outputs/spatial/` and records the settings in `disturbance_config.json`. The perturbations are Gaussian noise (σ = 0.05 on a 0–1 scale), H.264 compression (CRF 35), and Gaussian blur (5 × 5 kernel, σ = 1.5).

### Localization evaluation

The [batch evaluator](tamper_localization/run_batch_tamper.py) samples 65-frame `*-0.mp4` clips from each dimension. It keeps the first frame unchanged. In `crop` mode it preserves a rectangular patch and vertically flips the surrounding image. In `drop` mode it flips only the patch. Both operations are spatial edits.

The evaluator reports pixel-level F1, precision, recall, and IoU. With matching ground-truth messages, it also reports bit accuracy. Per-video outputs include `tampered.mp4`, `mask_gt.mp4`, and `mask_pred.mp4`. White pixels in the exported masks indicate edited regions.

## Evaluation data

The [VBench2 prompt set](prompt_set/VBench2_aug_prompt/) covers 18 dimensions and comes with [100 conditioning images](prompt_set/VBench2_aug_img_prompt/). The [400-video configuration](sh/run_i2v_gen_400.sh) uses [88 prompt entries](prompt_set/VBench2_aug_prompt/VBench2_aug_400_info.json). Some texts appear in multiple dimensions, giving 84 distinct prompt texts.

| Group | Prompt entries | Videos per prompt | Total |
| --- | ---: | ---: | ---: |
| 17 dimensions, 5 prompts each | 85 | 4 | 340 |
| Diversity | 3 | 20 | 60 |
| **Total** | **88** | | **400** |

You can check the sample count from the repository root without generating videos.

```python
from prompt_set import VBench2PromptSet

samples = VBench2PromptSet(
    num_prompts_per_dimension=5, num_videos_per_prompt=4,
    num_prompts_diversity=3, num_videos_per_prompt_diversity=20,
)
assert len(samples) == 400
```

## Code guide

| File or directory | Purpose |
| --- | --- |
| [`watermarks/`](watermarks/) | Latent geometry, message embedding, extraction, and template reconstruction |
| [`inverse_scheduler.py`](inverse_scheduler.py) | Inverse Euler steps for flow matching |
| [`tamper_localization/`](tamper_localization/) | Confidence maps, hierarchical masks, frame alignment, calibration, and evaluation |
| [`robustness/`](robustness/) | Video perturbations and result aggregation |
| [`prompt_set/`](prompt_set/) | Text prompts, conditioning images, and the dataset loader |
| [`sh/`](sh/) | Experiment configurations and shell scripts |
