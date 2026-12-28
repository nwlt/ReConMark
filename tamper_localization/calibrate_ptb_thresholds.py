"""Calibrate ReConMark tamper-localization thresholds."""

import os
import random
import argparse
import json

import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

from diffusers import HunyuanVideoPipeline, HunyuanVideoImageToVideoPipeline
from diffusers.utils import load_video

from inverse_scheduler import FlowMatchEulerDiscreteInverseScheduler
from watermarks.reconmark import ReConMarkWatermark

def spatial_tamper_with_mask(video_frames):
    """Apply a spatial tamper and return its binary mask."""
    mask_frames = []
    tampered = []
    mode = random.choice([0, 1])
    H, W, _ = video_frames[0].shape
    nh, nw = int(H * 0.5), int(W * 0.5)
    sx = np.random.randint(0, H - nh + 1)
    sy = np.random.randint(0, W - nw + 1)

    for img in video_frames.copy():
        sx = sx + random.randint(-2, 2)
        sy = sy + random.randint(-2, 2)
        sx = max(0, min(sx, H - nh))
        sy = max(0, min(sy, W - nw))
        ex, ey = sx + nh, sy + nw

        m = np.zeros((H, W), dtype=np.uint8)
        if mode == 0:
            padded = np.flip(img, axis=0).copy()
            padded[sx:ex, sy:ey] = img[sx:ex, sy:ey]
            m[:] = 1
            m[sx:ex, sy:ey] = 0
        else:
            patch = img[sx:ex, sy:ey].copy()
            img[sx:ex, sy:ey] = np.flip(patch, axis=0)
            padded = img
            m[sx:ex, sy:ey] = 1

        tampered.append(padded)
        mask_frames.append(m)

    return tampered, mask_frames

def downsample_gt_to_latent_level(gt_mask_frames, vae_scale_spatial, vae_scale_temporal,
                                   local_copy_f, local_copy_hw):
    """Downsample frame masks to a hierarchical latent resolution."""
    H, W = gt_mask_frames[0].shape

    # The first image-to-video frame is not represented in watermark latents.
    watermarked = gt_mask_frames[1:]

    num_groups = len(watermarked) // vae_scale_temporal
    latent_f_masks = []
    for g in range(num_groups):
        group = watermarked[g * vae_scale_temporal: (g + 1) * vae_scale_temporal]
        latent_f_masks.append(np.mean(np.stack(group, axis=0).astype(np.float32), axis=0))
    gt_latent = np.stack(latent_f_masks, axis=0)  # (latent_f, H, W)

    latent_f, H_pix, W_pix = gt_latent.shape
    latent_h = H_pix // vae_scale_spatial
    latent_w = W_pix // vae_scale_spatial
    gt_latent_spatial = gt_latent.reshape(
        latent_f, latent_h, vae_scale_spatial, latent_w, vae_scale_spatial
    ).mean(axis=(2, 4))  # (latent_f, latent_h, latent_w)

    assert latent_f % local_copy_f == 0
    assert latent_h % local_copy_hw == 0
    assert latent_w % local_copy_hw == 0

    gt_level = gt_latent_spatial.reshape(
        latent_f // local_copy_f, local_copy_f,
        latent_h // local_copy_hw, local_copy_hw,
        latent_w // local_copy_hw, local_copy_hw,
    ).mean(axis=(1, 3, 5))  # (F_level, H_level, W_level)

    return gt_level

def main():
    """Estimate per-level thresholds from simulated tampered videos."""
    parser = argparse.ArgumentParser(description='PTB Threshold Calibration for ReConMark')
    parser.add_argument('--video_dir', type=str, required=True)
    parser.add_argument('--model_base_path', type=str, default='./models')
    parser.add_argument('--model_name', type=str, default='HunyuanVideo-I2V-community')
    parser.add_argument('--num_trials', type=int, default=30)
    parser.add_argument('--num_frames', type=int, default=65)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--ch_factor', type=int, default=2)
    parser.add_argument('--hw_factor', type=int, default=16)
    parser.add_argument('--fr_factor', type=int, default=4)
    parser.add_argument('--num_steps', type=int, default=50)
    parser.add_argument('--hierarchical_level', type=int, default=3)
    parser.add_argument('--guidance_scale', type=float, default=6.0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output_threshold_file', type=str,
                        default='./tamper_localization/calibrated_thresholds.json')
    args = parser.parse_args()

    device = torch.device(args.device)

    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)

    model_id = os.path.join(args.model_base_path, args.model_name)

    print('Loading pipeline...')
    if 'I2V' in args.model_name:
        pipe = HunyuanVideoImageToVideoPipeline.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda"
        )
    else:
        pipe = HunyuanVideoPipeline.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda"
        )

    inverse_scheduler = FlowMatchEulerDiscreteInverseScheduler.from_pretrained(
        model_id, subfolder='scheduler'
    )
    pipe.scheduler = inverse_scheduler
    pipe.enable_vae_tiling()

    vae_scale_spatial = pipe.vae_scale_factor_spatial
    vae_scale_temporal = pipe.vae_scale_factor_temporal

    watermark = ReConMarkWatermark(
        video_h=args.height, video_w=args.width, video_f=args.num_frames,
        latent_c=pipe.transformer.config.in_channels,
        vae_scale_factor_spatial=vae_scale_spatial,
        vae_scale_factor_temporal=vae_scale_temporal,
        ch_factor=args.ch_factor, hw_factor=args.hw_factor, fr_factor=args.fr_factor,
        batch_size=1, dtype=torch.bfloat16, device=device,
    )

    hierarchical_base = 2 ** (args.hierarchical_level - 1)

    level_stats = {}
    for i in range(args.hierarchical_level):
        local_copy_now = hierarchical_base // (2 ** i)
        level_stats[f'loc{local_copy_now}'] = {'tampered': [], 'clean': []}

    mp4_files = sorted([
        f for f in os.listdir(args.video_dir) if f.endswith('.mp4')
    ])
    if len(mp4_files) == 0:
        raise FileNotFoundError(f'No MP4 files found in {args.video_dir}')

    total_trials = 0
    for mp4_name in mp4_files:
        mp4_path = os.path.join(args.video_dir, mp4_name)

        try:
            video_frames_pil = load_video(mp4_path)
        except Exception as e:
            continue

        video_frames = [np.array(f) / 255.0 for f in video_frames_pil]

        for trial in tqdm(range(args.num_trials), desc=f'  {mp4_name}'):
            total_trials += 1

            tampered, gt_mask = spatial_tamper_with_mask(video_frames)

            tampered_pil = [Image.fromarray((f * 255).astype(np.uint8)) for f in tampered]
            frame_tensors = pipe.video_processor.preprocess_video([tampered_pil])
            latents = pipe.vae.encode(
                frame_tensors.to(pipe.vae.dtype).to(device)
            ).latent_dist.mode()
            latents *= pipe.vae.config.scaling_factor

            kwargs = {
                'prompt': [''],
                'guidance_scale': args.guidance_scale,
                'num_inference_steps': args.num_steps,
                'num_videos_per_prompt': 1,
                'num_frames': args.num_frames,
                'latents': latents,
                'output_type': 'latent',
                'return_dict': False,
            }
            if 'I2V' in args.model_name:
                kwargs['image'] = [video_frames_pil[0]]
                kwargs['height'] = video_frames_pil[0].height
                kwargs['width'] = video_frames_pil[0].width

            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                reversed_latents = pipe(**kwargs)[0]

            m_prime = watermark.extract_watermark(reversed_latents)

            watermarked = reversed_latents[:, :, 1:, :, :]
            IV = (watermarked > 0).to(torch.uint8)

            repeated = np.tile(
                m_prime,
                (1, watermark.ch_factor, watermark.fr_factor, watermark.hw_factor, watermark.hw_factor)
            )
            repeated = torch.as_tensor(repeated, dtype=torch.uint8, device=device)
            TP_prime = repeated ^ watermark.global_scramble_mask

            # Pool template agreement for separate clean and tampered statistics.
            cmp_bits = (IV == TP_prime).float()

            for i in range(args.hierarchical_level):
                local_copy_now = hierarchical_base // (2 ** i)
                loc_key = f'loc{local_copy_now}'

                cmp_pooled = torch.nn.functional.avg_pool3d(
                    cmp_bits.mean(dim=1, keepdim=True),  # (B, 1, F, H, W)
                    kernel_size=local_copy_now,
                    stride=local_copy_now,
                )  # (B, 1, F//loc, H//loc, W//loc)
                mga = cmp_pooled.squeeze(0).squeeze(0).cpu().numpy()
                # (F//loc, H//loc, W//loc)

                gt_level = downsample_gt_to_latent_level(
                    gt_mask, vae_scale_spatial, vae_scale_temporal,
                    local_copy_f=local_copy_now, local_copy_hw=local_copy_now
                )

                tampered_mask = gt_level > 0.5
                clean_mask = gt_level < 0.5

                tampered_vals = mga[tampered_mask]
                clean_vals = mga[clean_mask]

                level_stats[loc_key]['tampered'].extend(tampered_vals.tolist())
                level_stats[loc_key]['clean'].extend(clean_vals.tolist())

            if trial % 5 == 0:
                torch.cuda.empty_cache()

    print('\n' + '=' * 70)
    print('=' * 70)

    recommended_thresholds = {}
    sorted_keys = sorted(level_stats.keys(), key=lambda x: int(x[3:]))

    for loc_key in sorted_keys:
        tampered = np.array(level_stats[loc_key]['tampered'])
        clean = np.array(level_stats[loc_key]['clean'])

        if len(tampered) == 0 or len(clean) == 0:
            continue

        t_p5, t_p50, t_p95 = np.percentile(tampered, [5, 50, 95])
        c_p5, c_p50, c_p95 = np.percentile(clean, [5, 50, 95])

        print(f'\n--- {loc_key} ---')
        print(f'                   p5={t_p5:.4f}  p50={t_p50:.4f}  p95={t_p95:.4f}')
        print(f'                   p5={c_p5:.4f}  p50={c_p50:.4f}  p95={c_p95:.4f}')

        t_orig = float(np.percentile(tampered, 90))
        t_wm = float(np.percentile(clean, 10))

        if t_orig >= t_wm:
            overlap_ratio = np.mean(tampered > t_wm) + np.mean(clean < t_orig)
            midpoint = (t_orig + t_wm) / 2
            margin = max(0.02, (t_wm - t_orig) * 0.3)
            t_orig = round(midpoint - margin, 4)
            t_wm = round(midpoint + margin, 4)

        recommended_thresholds[loc_key] = [round(t_orig, 4), round(t_wm, 4)]

    output = {
        'description': 'ReConMark PTB thresholds calibrated on HunyuanVideo',
        'model': args.model_name,
        'watermark': 'reconmark',
        'parameters': {
            'ch_factor': args.ch_factor,
            'hw_factor': args.hw_factor,
            'fr_factor': args.fr_factor,
            'num_frames': args.num_frames,
            'width': args.width,
            'height': args.height,
            'num_trials': total_trials,
        },
        'thresholds': {
            'default': recommended_thresholds,
        },
    }

    os.makedirs(os.path.dirname(args.output_threshold_file), exist_ok=True)
    with open(args.output_threshold_file, 'w') as f:
        json.dump(output, f, indent=2)

    print('\n' + '-' * 70)
    print('-' * 70)
    print('HUNYUAN_LOC_THRESHOLD = {')
    print("    'default': {")
    for loc_key in sorted_keys:
        if loc_key in recommended_thresholds:
            print(f"        '{loc_key}': {recommended_thresholds[loc_key]},")
    print("    },")
    print("}")

if __name__ == '__main__':
    main()
