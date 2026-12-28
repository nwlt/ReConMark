#!/bin/bash
PYTHON_PATH="python"
PROJECT_DIR="."
VIDEO_DIR="./outputs"
GPU_ID=3
MODE="crop"
LOG_DIR="$PROJECT_DIR/outputs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/tamper_crop_50.log"
cd "$PROJECT_DIR"
{
echo "==========================================="
echo "==========================================="
echo " Tamper method: Center preserved + periphery flipped"
echo " Video directory: $VIDEO_DIR"
echo " GPU:      CUDA_VISIBLE_DEVICES=$GPU_ID"
echo " Start time: $(date)"
echo "==========================================="
CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON_PATH -m tamper_localization.run_batch_tamper \
    --video_dir "$VIDEO_DIR" \
    --mode "$MODE" \
    --method soft \
    --videos_per_dim 3 \
    --model_base_path ./models \
    --model_name HunyuanVideo-I2V \
    --save_per_video
EXIT_CODE=$?
echo "End time: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Crop Tamper detection finished"
else
    echo "❌ Run failed (exit code: $EXIT_CODE)"
fi
} 2>&1 | tee "$LOG_FILE"
