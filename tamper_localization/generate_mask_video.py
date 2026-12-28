"""Convert latent tamper masks into grayscale and binary videos."""
import numpy as np, json, os, argparse
import torch
from PIL import Image
from diffusers import AutoencoderKLHunyuanVideo
from diffusers.utils import export_to_video

from tamper_localization.tamper_localization import hstr_ptb_from_cmp

def upsample_to_video(mask, vae_scale_temporal=4, vae_scale_spatial=8):
    """Repeat latent mask cells over their corresponding video pixels and frames."""
    mask_np = mask.squeeze().cpu().numpy()
    frames = []
    for i in range(mask_np.shape[0]):
        frame = np.repeat(np.repeat(mask_np[i], vae_scale_spatial, axis=0),
                          vae_scale_spatial, axis=1)
        for _ in range(vae_scale_temporal):
            frames.append(((1.0 - frame) * 255).astype(np.uint8))
    return [np.zeros_like(frames[0])] + frames

def vae_decode_to_video(mask, vae, scaling_factor):
    """Decode a latent-resolution mask with the video VAE."""
    C = vae.config.latent_channels
    mask_latent = mask.unsqueeze(0).expand(1, C, mask.shape[1], mask.shape[2], mask.shape[3])
    mask_latent = mask_latent.to(vae.dtype).to(vae.device) / scaling_factor
    with torch.inference_mode():
        decoded = vae.decode(mask_latent, return_dict=False)[0]
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    decoded = decoded.squeeze(0).permute(1, 2, 3, 0).cpu().float().numpy()
    decoded = (decoded * 255).astype(np.uint8)
    return [np.mean(f, axis=2).astype(np.uint8) for f in decoded]

def binarize_frames(frames, threshold=128):
    """Threshold grayscale frames into uint8 binary masks."""
    binaries = []
    for f in frames:
        bw = (f > threshold).astype(np.uint8) * 255
        binaries.append(bw)
    return binaries

def main():
    """Generate mask videos from a saved comparison tensor."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cmp_dir', required=True, help='directory containing CMP.npy')
    parser.add_argument('--thresholds', default='tamper_localization/calibrated_thresholds.json')
    parser.add_argument('--output_dir', required=True, help='output directory')
    parser.add_argument('--method', default='upsample', choices=['upsample', 'vae'])
    parser.add_argument('--hard_bin', action='store_true', help='hard binarize after HSTR fusion')
    parser.add_argument('--bin_threshold', type=int, default=128, help='binarization threshold (0-255), default 128')
    parser.add_argument('--model_path', default='./models/HunyuanVideo-I2V')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cmp = torch.from_numpy(np.load(os.path.join(args.cmp_dir, 'CMP.npy')))
    cmp = cmp.unsqueeze(0).float().to(args.device)

    with open(args.thresholds) as f:
        thresholds = json.load(f)['thresholds']['default']

    mask, _ = hstr_ptb_from_cmp(cmp, thresholds, hard_bin=args.hard_bin)
    mask = mask.unsqueeze(0)

    if args.method == 'upsample':
        gray_frames = upsample_to_video(mask)
    else:
        print('Loading VAE...')
        vae = AutoencoderKLHunyuanVideo.from_pretrained(
            args.model_path, subfolder='vae', torch_dtype=torch.bfloat16
        ).to(args.device)
        print('Done')
        gray_frames = vae_decode_to_video(mask, vae, vae.config.scaling_factor)

    gray_path = os.path.join(args.output_dir, 'mask_pred_gray.mp4')
    export_to_video([Image.fromarray(f) for f in gray_frames], gray_path, fps=8)
    print(f'Saved {gray_path} ({len(gray_frames)} frames)')

    bw_frames = binarize_frames(gray_frames, args.bin_threshold)
    bw_path = os.path.join(args.output_dir, 'mask_pred_bw.mp4')
    export_to_video([Image.fromarray(f) for f in bw_frames], bw_path, fps=8)
    print(f'Saved {bw_path} ({len(bw_frames)} frames, threshold={args.bin_threshold})')

if __name__ == '__main__':
    main()
