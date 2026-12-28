#!/bin/bash
PYTHON_PATH="python"
SCRIPT_PATH="./main.py"
OUTPUT_DIR="./outputs"
GPU_ID=2
echo "==========================================="
echo " ReConMark — 400Blind Watermark Extraction (extract)"
echo "==========================================="
echo " Input:     $OUTPUT_DIR"
echo " GPU:      CUDA_VISIBLE_DEVICES=$GPU_ID"
echo " Start time: $(date)"
echo "==========================================="
CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON_PATH $SCRIPT_PATH \
    --mode extract \
    --watermark_method repeat \
    --prompt_set VBench2_aug \
    --num_prompts_per_dimension 5 \
    --num_videos_per_prompt 4 \
    --num_prompts_diversity 3 \
    --num_videos_per_prompt_diversity 20 \
    --ch_factor 2 \
    --hw_factor 16 \
    --fr_factor 4 \
    --width 512 \
    --height 512 \
    --num_frames 65 \
    --num_steps 50 \
    --guidance_scale 6.0 \
    --model_base_path ./models \
    --model_name HunyuanVideo-I2V \
    --image_prompt_dir ./prompt_set/VBench2_aug_img_prompt \
    --output_path $OUTPUT_DIR \
    --small_scale_test 0 \
    --seed 2025
EXIT_CODE=$?
echo "End time: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "   GT:        $OUTPUT_DIR/*-gt_watermark_messages.npz"
    echo "   Extracted: $OUTPUT_DIR/*-extracted_messages.npz"
    echo "   Accuracy:  $OUTPUT_DIR/*-bit_accuracy.npz"
else
    echo "❌ Extraction failed (exit code: $EXIT_CODE)"
fi
