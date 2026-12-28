"""Batch spatial tamper detection."""

import os, sys, json, argparse, time
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from diffusers import HunyuanVideoImageToVideoPipeline
from diffusers.utils import load_video, export_to_video
from inverse_scheduler import FlowMatchEulerDiscreteInverseScheduler
from watermarks.reconmark import ReConMarkWatermark

def spatial_tamper_vae_aware(video_frames, mode='crop', vae_ts=4):
    """Apply one spatial tamper location to each temporal group."""
    H, W, _ = video_frames[0].shape
    nh, nw = int(H * 0.5), int(W * 0.5)

    result = [video_frames[0].copy()]               # first frame unchanged
    gt = [np.zeros((H, W), dtype=np.uint8)]          # first frame = clean

    sx = np.random.randint(0, H - nh + 1)
    sy = np.random.randint(0, W - nw + 1)
    ex, ey = sx + nh, sy + nw

    for group_start in range(1, 65, vae_ts):
        for offset in range(vae_ts):
            idx = group_start + offset
            if idx >= 65:
                break
            img = video_frames[idx].copy()

            if mode == 'crop':
                padded = np.flip(img, axis=0).copy()
                padded[sx:ex, sy:ey] = img[sx:ex, sy:ey]
                m = np.ones((H, W), dtype=np.uint8)
                m[sx:ex, sy:ey] = 0
            else:  # drop
                patch = img[sx:ex, sy:ey].copy()
                img[sx:ex, sy:ey] = np.flip(patch, axis=0)
                padded = img
                m = np.zeros((H, W), dtype=np.uint8)
                m[sx:ex, sy:ey] = 1

            result.append(padded)
            gt.append(m)

    return result, gt

def calculate_pixel_f1(pd, gt):
    """Per-pixel F1 / Precision / Recall / IoU."""
    pd, gt = pd.astype(bool), gt.astype(bool)
    tp = float(np.logical_and(pd, gt).sum())
    fp = float(np.logical_and(pd, ~gt).sum())
    fn = float(np.logical_and(~pd, gt).sum())
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    iou = tp / (tp + fp + fn + 1e-6)
    return f1, precision, recall, iou

def collect_videos_uniform(video_dir, dimensions, videos_per_dim, seed=42):
    """Sample the first generated video for each prompt by dimension."""
    rng = np.random.RandomState(seed)
    videos = []
    for dim in sorted(dimensions):
        dim_path = os.path.join(video_dir, dim)
        if not os.path.isdir(dim_path):
            continue
        all_mp4s = sorted([f for f in os.listdir(dim_path) if f.endswith('-0.mp4')])
        if len(all_mp4s) <= videos_per_dim:
            picked = all_mp4s
        else:
            picked = sorted(rng.choice(all_mp4s, size=videos_per_dim, replace=False))
        for mp4 in picked:
            videos.append((dim, mp4, os.path.join(dim_path, mp4)))
    return videos

def main():
    """Run tamper localization over a dimension-balanced video sample."""
    parser = argparse.ArgumentParser(description='Batch spatial tamper detection')
    parser.add_argument('--video_dir', required=True, help='watermarked video root directory')
    parser.add_argument('--dimensions', nargs='+', default=None)
    parser.add_argument('--videos_per_dim', type=int, default=3)
    parser.add_argument('--mode', default='crop', choices=['crop', 'drop'])
    parser.add_argument('--method', default='soft', choices=['soft', 'hstr'])
    parser.add_argument('--kernel_size', type=int, default=5)
    parser.add_argument('--sigma', type=float, default=1.5)
    parser.add_argument('--model_base_path', default='./models')
    parser.add_argument('--model_name', default='HunyuanVideo-I2V')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num_steps', type=int, default=50)
    parser.add_argument('--guidance_scale', type=float, default=6.0)
    parser.add_argument('--ch_factor', type=int, default=2)
    parser.add_argument('--hw_factor', type=int, default=16)
    parser.add_argument('--fr_factor', type=int, default=4)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--num_frames', type=int, default=65)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--save_per_video', action='store_true', default=True)
    parser.add_argument('--no_save', action='store_false', dest='save_per_video')
    args = parser.parse_args()

    device = torch.device(args.device)
    model_id = os.path.join(args.model_base_path, args.model_name)

    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(args.video_dir.rstrip('/')),
                                       'tamper')
    mode_dir = os.path.join(args.output_dir, args.mode)
    log_dir = os.path.join(mode_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)

    if args.dimensions is None:
        args.dimensions = sorted([
            d for d in os.listdir(args.video_dir)
            if os.path.isdir(os.path.join(args.video_dir, d))
        ])
    videos = collect_videos_uniform(args.video_dir, args.dimensions,
                                     args.videos_per_dim)

    print('Loading pipeline...')
    pipe = HunyuanVideoImageToVideoPipeline.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    inverse_scheduler = FlowMatchEulerDiscreteInverseScheduler.from_pretrained(
        model_id, subfolder='scheduler'
    )
    pipe.scheduler = inverse_scheduler
    pipe.enable_vae_tiling()

    pipeline_latent_c = pipe.transformer.config.in_channels
    watermark = ReConMarkWatermark(
        video_h=args.height, video_w=args.width, video_f=args.num_frames,
        latent_c=pipeline_latent_c,
        vae_scale_factor_spatial=pipe.vae_scale_factor_spatial,
        vae_scale_factor_temporal=pipe.vae_scale_factor_temporal,
        ch_factor=args.ch_factor, hw_factor=args.hw_factor,
        fr_factor=args.fr_factor,
        batch_size=1, dtype=torch.bfloat16, device=device,
    )

    threshold_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'calibrated_thresholds.json')
    # Fall back to conservative thresholds when no calibration file is packaged.
    if os.path.exists(threshold_file):
        with open(threshold_file) as f:
            thresholds = json.load(f)['thresholds']['default']
    else:
        thresholds = {'loc4': [0.5, 0.6], 'loc2': [0.5, 0.6], 'loc1': [0.5, 0.6]}

    gt_wm_path = None
    for fname in os.listdir(args.video_dir):
        if 'gt_watermark_messages.npz' in fname:
            gt_wm_path = os.path.join(args.video_dir, fname)
            break
    if gt_wm_path and os.path.exists(gt_wm_path):
        gt_wm_dict = dict(np.load(gt_wm_path, allow_pickle=True))
        print(f'Loaded GT watermarks: {len(gt_wm_dict)} entries')
    else:
        gt_wm_dict = {}
        print('[WARN] GT watermark file not found, bit acc will be skipped')

    results = []
    pbar = tqdm(videos, desc=f'[{args.mode}]')
    for dim, mp4_name, mp4_path in pbar:
        video_id = f'{dim}/{mp4_name}'
        start_t = time.time()

        try:
            frames_pil = load_video(mp4_path)
            frames = [np.array(f) / 255.0 for f in frames_pil]

            np.random.seed(abs(hash(video_id)) % (2**31))
            tampered, gt_mask = spatial_tamper_vae_aware(frames, args.mode)

            t_pil = [Image.fromarray((f * 255).astype(np.uint8)) for f in tampered]
            frame_tensors = pipe.video_processor.preprocess_video([t_pil])
            latents = pipe.vae.encode(
                frame_tensors.to(pipe.vae.dtype).to(device)
            ).latent_dist.mode()
            latents *= pipe.vae.config.scaling_factor

            kwargs = {
                'prompt': [''], 'guidance_scale': args.guidance_scale,
                'num_inference_steps': args.num_steps,
                'num_videos_per_prompt': 1, 'num_frames': args.num_frames,
                'latents': latents, 'output_type': 'latent', 'return_dict': False,
                'image': [frames_pil[0]], 'height': args.height, 'width': args.width,
            }
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                reversed_latents = pipe(**kwargs)[0]

            m_prime = watermark.extract_watermark(reversed_latents)
            gt_key = f'{dim}/{mp4_name.replace(".mp4", "")}'
            if gt_key in gt_wm_dict:
                bit_acc = float((m_prime == gt_wm_dict[gt_key]).mean())
            else:
                bit_acc = None

            vid_out = os.path.join(mode_dir, 'per_video', dim,
                                   mp4_name.replace('.mp4', ''))
            debug_dir = os.path.join(vid_out, 'debug')

            if args.method == 'soft':
                video_mask, loc_info = watermark.soft_tamper_localization(
                    reversed_latents,
                    kernel_size=args.kernel_size, sigma=args.sigma,
                    save_path=debug_dir)
            else:
                video_mask, loc_info = watermark.tamper_localization(
                    reversed_latents, thresholds, hierarchical_level=3,
                    save_path=debug_dir)

            mask_np = video_mask.squeeze().cpu().numpy()
            pred_frames = []
            vts = pipe.vae_scale_factor_temporal
            vss = pipe.vae_scale_factor_spatial
            for i in range(mask_np.shape[0]):
                frame = np.repeat(np.repeat(mask_np[i], vss, axis=0), vss, axis=1)
                for _ in range(vts):
                    pred_frames.append(((1.0 - frame) * 255).astype(np.uint8))
            pred_frames = [np.zeros_like(pred_frames[0])] + pred_frames

            pred_arr = np.stack(pred_frames) > 128
            gt_arr = np.stack(gt_mask) > 0
            min_f = min(len(pred_frames), len(gt_mask))
            f1, prec, rec, iou = calculate_pixel_f1(
                pred_arr[:min_f].flatten(), gt_arr[:min_f].flatten())

            elapsed = time.time() - start_t
            r = {
                'video': video_id, 'dimension': dim, 'mode': args.mode,
                'bit_acc': round(bit_acc, 4) if bit_acc is not None else None,
                'f1': round(f1, 4), 'precision': round(prec, 4),
                'recall': round(rec, 4), 'iou': round(iou, 4),
                'threshold': loc_info.get('threshold', 0),
                'time_s': round(elapsed, 1),
            }
            results.append(r)
            pbar.set_postfix({'F1': f'{f1:.3f}', 'IoU': f'{iou:.3f}'})

            if args.save_per_video:
                vid_out = os.path.join(mode_dir, 'per_video', dim,
                                       mp4_name.replace('.mp4', ''))
                os.makedirs(vid_out, exist_ok=True)
                export_to_video(t_pil,
                                os.path.join(vid_out, 'tampered.mp4'), fps=8)
                export_to_video([Image.fromarray(f) for f in pred_frames],
                                os.path.join(vid_out, 'mask_pred.mp4'), fps=8)
                export_to_video([Image.fromarray((m * 255).astype(np.uint8))
                                 for m in gt_mask],
                                os.path.join(vid_out, 'mask_gt.mp4'), fps=8)

        except Exception as e:
            print(f'\n[ERROR] {video_id}: {e}')
            results.append({
                'video': video_id, 'dimension': dim, 'mode': args.mode,
                'error': str(e),
            })
            torch.cuda.empty_cache()

        with open(os.path.join(mode_dir, 'results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        if len(results) % 5 == 0:
            torch.cuda.empty_cache()

    ok = [r for r in results if 'f1' in r]
    if ok:
        f1s = [r['f1'] for r in ok]
        precs = [r['precision'] for r in ok]
        recs = [r['recall'] for r in ok]
        ious = [r['iou'] for r in ok]
        baccs = [r['bit_acc'] for r in ok if r.get('bit_acc') is not None]

        summary = (
            f'=== {args.mode.upper()} — {len(ok)}/{len(results)} videos ===\n'
            f'F1:        mean={np.mean(f1s):.4f}  std={np.std(f1s):.4f}  '
            f'min={np.min(f1s):.4f}  max={np.max(f1s):.4f}\n'
            f'Precision: mean={np.mean(precs):.4f}  std={np.std(precs):.4f}\n'
            f'Recall:    mean={np.mean(recs):.4f}  std={np.std(recs):.4f}\n'
            f'IoU:       mean={np.mean(ious):.4f}  std={np.std(ious):.4f}\n'
        )
        if baccs:
            summary += (
                f'Bit Acc:   mean={np.mean(baccs):.4f}  std={np.std(baccs):.4f}  '
                f'min={np.min(baccs):.4f}  max={np.max(baccs):.4f}\n'
            )
        print('\n' + summary)
        with open(os.path.join(mode_dir, 'summary.txt'), 'w') as f:
            f.write(summary)

    errs = [r for r in results if 'error' in r]
    if errs:
        print(f'[WARN] {len(errs)} videos failed')

    print(f'Done. Results: {mode_dir}')

if __name__ == '__main__':
    main()
