#!/usr/bin/env python3
"""Extract watermarks from spatially disturbed videos."""

import os, sys, json, time, numpy as np, torch
from tqdm import tqdm
from diffusers.utils import load_video

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import build_pipeline, build_watermark, encode_videos

class Args:
    """Runtime defaults expected by the shared pipeline builders."""
    height = 512; width = 512; num_frames = 65
    ch_factor = 2; hw_factor = 16; fr_factor = 4
    batch_size = 1; guidance_scale = 6.0; num_steps = 50
    watermark_method = "repeat"; seed = 42; debug = False
    dtype = torch.bfloat16; device = "cuda:0"
    distributed = False; rank = 0; quant_text_encoder = 0

def extract_dir(disturbance_dir, gt_dir, model_base, model_name, device_str):
    """Extract messages for one disturbance directory and record accuracy."""
    device = torch.device(device_str)
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)

    args = Args()
    args.device = device_str
    model_id = os.path.join(model_base, model_name)

    print("Loading pipeline...")
    pipeline = build_pipeline(args, model_id, inverse=True)
    watermark = build_watermark(args, pipeline)

    gt_path = None
    for f in os.listdir(gt_dir):
        if "gt_watermark_messages" in f:
            gt_path = os.path.join(gt_dir, f); break
    gt_all = dict(np.load(gt_path, allow_pickle=True))

    videos = []
    for dim in sorted(os.listdir(disturbance_dir)):
        dp = os.path.join(disturbance_dir, dim)
        if not os.path.isdir(dp): continue
        for mp4 in sorted(os.listdir(dp)):
            if mp4.endswith(".mp4"):
                videos.append((dim, mp4, os.path.join(dp, mp4)))
    print(f"Videos: {len(videos)}")

    out_path = os.path.join(disturbance_dir, "extraction_results.json")
    done = set()
    results = []
    if os.path.exists(out_path):
        # Existing results provide a restart point for long extraction runs.
        with open(out_path) as f:
            results = json.load(f)
        done = {r["video"] for r in results}

    mode = os.path.basename(disturbance_dir.rstrip("/"))
    log_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "outputs", f"extract_spatial_{mode}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    for dim, mp4_name, mp4_path in tqdm(videos, desc=mode):
        key = f"{dim}/{mp4_name}"
        if key in done: continue
        try:
            t0 = time.time()
            frames = load_video(mp4_path)

            with torch.inference_mode(), torch.autocast("cuda", dtype=args.dtype):
                latents = encode_videos(args, pipeline, [frames])
                kwargs = dict(prompt=[""], guidance_scale=args.guidance_scale,
                              num_inference_steps=args.num_steps,
                              num_videos_per_prompt=1, num_frames=len(frames),
                              latents=latents, output_type="latent", return_dict=False,
                              image=[frames[0]], height=args.height, width=args.width)
                reversed_latents = pipeline(**kwargs)[0]
            m_prime = watermark.extract_watermark(reversed_latents)

            gt_key = key.replace(".mp4", "")
            gt_m = gt_all.get(gt_key)
            if gt_m is not None:
                bit_acc = float((m_prime == gt_m).mean())
            else:
                bit_acc = None

            elapsed = time.time() - t0
            r = {"video": key, "bit_acc": round(bit_acc, 6) if bit_acc is not None else None,
                 "elapsed_s": round(elapsed, 1)}
            results.append(r)
            with open(log_path, "a") as lf:
                s = f"{bit_acc:.6f}" if bit_acc is not None else "FAIL"
                lf.write(f"[{len(results)}/{len(videos)}] {key} bit_acc={s}\n")

        except Exception as e:
            print(f"\n[ERR] {key}: {e}")
            results.append({"video": key, "bit_acc": None, "error": str(e)})
            with open(log_path, "a") as lf:
                lf.write(f"[{len(results)}/{len(videos)}] {key} ERROR: {str(e)[:120]}\n")

        if len(results) % 5 == 0:
            # Persist partial progress before releasing cached GPU memory.
            with open(out_path, "w") as f: json.dump(results, f, indent=2)
        torch.cuda.empty_cache()

    with open(out_path, "w") as f: json.dump(results, f, indent=2)
    valid = [r["bit_acc"] for r in results if r.get("bit_acc") is not None]
    print(f"\nDone: {len(valid)}/{len(results)}")
    if valid:
        print(f"Bit Acc: mean={np.mean(valid):.6f} std={np.std(valid):.6f}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--disturbance_dir", required=True)
    p.add_argument("--gt_dir", default="./outputs")
    p.add_argument("--model_base", default="./models")
    p.add_argument("--model_name", default="HunyuanVideo-I2V")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    extract_dir(a.disturbance_dir, a.gt_dir, a.model_base, a.model_name, a.device)
