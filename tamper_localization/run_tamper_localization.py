"""Run tamper simulation, localization, and mask evaluation for one video."""

import os
import random
import argparse
import json

import cv2
import torch
import numpy as np
from PIL import Image

from diffusers import HunyuanVideoPipeline, HunyuanVideoImageToVideoPipeline
from diffusers.utils import export_to_video, load_video

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None

from inverse_scheduler import FlowMatchEulerDiscreteInverseScheduler
from watermarks.reconmark import ReConMarkWatermark

DEFAULT_THRESHOLD_FILE = os.path.join(os.path.dirname(__file__), 'calibrated_thresholds.json')

HUNYUAN_LOC_THRESHOLD = {
    'default': {
        'loc4': [0.45, 0.65],
        'loc2': [0.40, 0.70],
        'loc1': [0.25, 0.75],
    },
}

def calculate_pixel_f1(pd, gt):
    """Return F1, precision, recall, IoU, and AUC for binary masks."""
    if np.max(pd) == np.max(gt) and np.max(pd) == 0:
        return 1.0, 0.0, 0.0, 1.0, 1.0
    seg_inv, gt_inv = np.logical_not(pd), np.logical_not(gt)
    tp = float(np.logical_and(pd, gt).sum())
    fp = float(np.logical_and(pd, gt_inv).sum())
    fn = float(np.logical_and(seg_inv, gt).sum())
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    cross = np.logical_and(pd, gt)
    union = np.logical_or(pd, gt)
    iou = np.sum(cross) / (np.sum(union) + 1e-6)
    auc = roc_auc_score(gt.flatten(), pd.flatten()) if roc_auc_score is not None else 0.0
    return f1, precision, recall, iou, auc

def spatial_tamper(video_frames):
    """Apply a randomly positioned spatial tamper."""
    mask = []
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

        if mode == 0:
            padded = np.flip(img, axis=0).copy()
            padded[sx:ex, sy:ey] = img[sx:ex, sy:ey]
            m = np.ones((H, W), dtype=np.uint8)
            m[sx:ex, sy:ey] = 0
        else:
            patch = img[sx:ex, sy:ey].copy()
            img[sx:ex, sy:ey] = np.flip(patch, axis=0)
            padded = img
            m = np.zeros((H, W), dtype=np.uint8)
            m[sx:ex, sy:ey] = 1

        tampered.append(padded)
        mask.append(m)

    return tampered, mask

def temporal_tamper(video_frames, mode='random'):
    """Delete or duplicate frames and return detected break targets."""
    frames = [f.copy() for f in video_frames]
    n_orig = len(frames)

    if mode == 'random':
        mode = random.choice(['delete', 'insert'])

    if mode == 'delete':
        n_del = random.randint(1, 4)
        del_start = random.randint(1, max(1, n_orig - n_del - 1))
        gt_breaks = [del_start - 1]
        del frames[del_start:del_start + n_del]
    elif mode == 'insert':
        n_ins = random.randint(1, 3)
        ins_pos = random.randint(1, max(1, n_orig - 2))
        gt_breaks = [ins_pos - 1]
        dup_frame = frames[ins_pos].copy()
        for i in range(n_ins):
            frames.insert(ins_pos + 1 + i, dup_frame.copy())
    else:
        gt_breaks = []

    return frames, gt_breaks

def video_mask_postprocess(mask_latent, video_pipe):
    """Decode a latent mask into binary image frames."""
    B, _, F, H_lat, W_lat = mask_latent.shape
    C_vae = video_pipe.vae.config.latent_channels
    mask_latent_full = mask_latent.repeat(1, C_vae, 1, 1, 1)

    mask_latent_full = mask_latent_full.to(video_pipe.vae.dtype).to('cuda')
    mask_latent_full = mask_latent_full / video_pipe.vae.config.scaling_factor
    decoded = video_pipe.vae.decode(mask_latent_full, return_dict=False)[0]

    frames = video_pipe.video_processor.postprocess_video(decoded, output_type="pil")
    binary_frames = []
    for vid in frames:
        for img in vid:
            gray = img.convert('L')
            bw = gray.point(lambda p: 0 if p > 128 else 255)
            binary_frames.append(np.array(bw))

    return binary_frames

def main():
    """Run the single-video tamper-localization workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--model_base_path', default='./models')
    parser.add_argument('--model_name', default='HunyuanVideo-I2V-community')
    parser.add_argument('--video_frames_dir', default=None)
    parser.add_argument('--video_name', default=None)
    parser.add_argument('--num_steps', type=int, default=50)
    parser.add_argument('--hierarchical_level', type=int, default=3)
    parser.add_argument('--ch_factor', type=int, default=2)
    parser.add_argument('--hw_factor', type=int, default=16)
    parser.add_argument('--fr_factor', type=int, default=4)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--num_frames', type=int, default=65)
    parser.add_argument('--guidance_scale', type=float, default=6.0)
    parser.add_argument('--output_dir', default='./outputs/tamper_test')
    parser.add_argument('--threshold_file', type=str, default=None)
    parser.add_argument('--method', default='soft', choices=['hstr', 'soft'])
    parser.add_argument('--kernel_size', type=int, default=5)
    parser.add_argument('--sigma', type=float, default=1.5)
    parser.add_argument('--postprocess', default='upsample', choices=['upsample', 'vae'])
    parser.add_argument('--temporal_tamper', default='none',
                        choices=['none', 'delete', 'insert', 'random'])
    parser.add_argument('--align', action='store_true')
    args = parser.parse_args()

    thresholds = HUNYUAN_LOC_THRESHOLD
    # Prefer explicit calibration data, then the package default.
    if args.threshold_file and os.path.exists(args.threshold_file):
        print(f'Loading calibrated thresholds from {args.threshold_file}')
        with open(args.threshold_file, 'r') as f:
            calib = json.load(f)
        thresholds = calib.get('thresholds', HUNYUAN_LOC_THRESHOLD)
    elif os.path.exists(DEFAULT_THRESHOLD_FILE):
        print(f'Loading calibrated thresholds from {DEFAULT_THRESHOLD_FILE}')
        with open(DEFAULT_THRESHOLD_FILE, 'r') as f:
            calib = json.load(f)
        thresholds = calib.get('thresholds', HUNYUAN_LOC_THRESHOLD)

    device = args.device
    model_id = os.path.join(args.model_base_path, args.model_name)
    os.makedirs(args.output_dir, exist_ok=True)

    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)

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

    if args.video_name:
        mp4_path = os.path.join(args.video_frames_dir, args.video_name + '.mp4')
    else:
        files = sorted([f for f in os.listdir(args.video_frames_dir) if f.endswith('.mp4')])
        mp4_path = os.path.join(args.video_frames_dir, files[0])

    print(f'Loading video: {mp4_path}')
    video_frames_pil = load_video(mp4_path)
    video_frames = [np.array(f) / 255.0 for f in video_frames_pil]

    pipeline_latent_c = pipe.transformer.config.in_channels
    watermark = ReConMarkWatermark(
        video_h=args.height, video_w=args.width, video_f=args.num_frames,
        latent_c=pipeline_latent_c,
        vae_scale_factor_spatial=pipe.vae_scale_factor_spatial,
        vae_scale_factor_temporal=pipe.vae_scale_factor_temporal,
        ch_factor=args.ch_factor, hw_factor=args.hw_factor, fr_factor=args.fr_factor,
        batch_size=1, dtype=torch.bfloat16, device=device,
    )

    video_frames_tampered, gt_mask = spatial_tamper(video_frames)

    if args.temporal_tamper != 'none':
        print(f'Applying temporal tamper: {args.temporal_tamper}...')
        video_frames_tampered, gt_breaks = temporal_tamper(
            video_frames_tampered, args.temporal_tamper)
        gt_mask = [gt_mask[i] for i in range(len(gt_mask)) if i < len(video_frames_tampered)]
        while len(gt_mask) < len(video_frames_tampered):
            gt_mask.append(np.zeros_like(gt_mask[0]))
        print(f'  frames after tamper: {len(video_frames_tampered)} (was 65)')

    if args.align:
        print('Running frame alignment...')
        from tamper_localization.frame_alignment import find_best_alignment

        n_before = len(video_frames_tampered)
        video_frames_tampered, num_filled = find_best_alignment(video_frames_tampered)
        print(f'  alignment: {n_before} → {len(video_frames_tampered)} frames '
              f'({"+" if num_filled > 0 else ""}{num_filled} filled)')

        gt_mask_aligned, _ = find_best_alignment(gt_mask)
        gt_mask = gt_mask_aligned

    tampered_pil = [Image.fromarray((f * 255).astype(np.uint8)) for f in video_frames_tampered]
    export_to_video(tampered_pil, os.path.join(args.output_dir, 'tampered.mp4'), fps=8)
    gt_pil = [Image.fromarray((m * 255).astype(np.uint8)) for m in gt_mask]
    export_to_video(gt_pil, os.path.join(args.output_dir, 'mask_gt.mp4'), fps=8)

    print('Running FlowMatch Inversion...')
    tampered_pil = [Image.fromarray((f * 255).astype(np.uint8)) for f in video_frames_tampered]
    frame_tensors = pipe.video_processor.preprocess_video([tampered_pil])
    latents = pipe.vae.encode(
        frame_tensors.to(pipe.vae.dtype).to(device)
    ).latent_dist.mode()
    latents *= pipe.vae.config.scaling_factor

    kwargs = {
        'prompt': [''] * 1,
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

    # Localize in latent space before mapping the mask back to video resolution.
    print(f'Running tamper localization (method={args.method})...')
    if args.method == 'soft':
        video_mask_latent, loc_info = watermark.soft_tamper_localization(
            reversed_latents,
            kernel_size=args.kernel_size,
            sigma=args.sigma,
            save_path=os.path.join(args.output_dir, 'debug'),
        )
        print(f'  Otsu threshold: {loc_info.get("threshold", "N/A"):.4f}')
    else:
        video_mask_latent, loc_info = watermark.tamper_localization(
            reversed_latents,
            thresholds['default'],
            hierarchical_level=args.hierarchical_level,
            save_path=os.path.join(args.output_dir, 'debug'),
        )

    print(f'Postprocessing ({args.postprocess})...')
    if args.postprocess == 'vae':
        pred_mask_frames = video_mask_postprocess(video_mask_latent, pipe)
    else:
        mask_np = video_mask_latent.squeeze().cpu().numpy()  # (16, 64, 64)
        pred_mask_frames = []
        vae_ts = pipe.vae_scale_factor_temporal  # 4
        vae_ss = pipe.vae_scale_factor_spatial   # 8
        for i in range(mask_np.shape[0]):
            frame = np.repeat(np.repeat(mask_np[i], vae_ss, axis=0), vae_ss, axis=1)
            for _ in range(vae_ts):
                pred_mask_frames.append(((1.0 - frame) * 255).astype(np.uint8))
        pred_mask_frames = [np.zeros_like(pred_mask_frames[0])] + pred_mask_frames

    pred_pil = [Image.fromarray(f) for f in pred_mask_frames]
    export_to_video(pred_pil, os.path.join(args.output_dir, 'mask_pred.mp4'), fps=8)

    pred_arr = np.stack(pred_mask_frames, axis=0) > 128
    gt_arr = np.stack(gt_mask, axis=0) > 0
    min_f = min(pred_arr.shape[0], gt_arr.shape[0])
    pred_flat = pred_arr[:min_f].flatten()
    gt_flat = gt_arr[:min_f].flatten()
    f1, precision, recall, iou, auc = calculate_pixel_f1(pred_flat, gt_flat)

    print(f'\n=== Localization Performance ===')
    print(f'F1:        {f1:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall:    {recall:.4f}')
    print(f'IoU:       {iou:.4f}')
    print(f'AUC:       {auc:.4f}')

if __name__ == '__main__':
    main()
