#!/bin/bash
PYTHON_PATH="python"
PROJECT_DIR="."
VIDEO_DIR="./outputs"
OUTPUT_DIR="./outputs/robustness/spatial"
GPU_ID=2
SEED=2027
MAX_VIDEOS=50
LOG_DIR="$PROJECT_DIR/outputs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/robustness_spatial_attack.log"
cd "$PROJECT_DIR"
{
echo "==========================================="
echo " Spatial Disturbance Attack — gnoise / cmprs / blur"
echo "==========================================="
echo " Args:  G.noise σ=0.05 [0,1]"
echo "        Cmprs   CRF=35 libx264 yuv420p"
echo "        Blur    k=5 σ=1.5"
echo " Video directory:  $VIDEO_DIR"
echo " output directory:  $OUTPUT_DIR"
echo " Video count:    $MAX_VIDEOS"
echo " Seed:      $SEED"
echo " GPU:       CUDA_VISIBLE_DEVICES=$GPU_ID"
echo " Start time:  $(date)"
echo "==========================================="
echo ""
CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON_PATH -m robustness.run_spatial \
    --video_dir "$VIDEO_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --max_videos "$MAX_VIDEOS" \
    --seed "$SEED" \
    --disturbances gnoise cmprs blur
EXIT_CODE=$?
echo ""
echo "End time: $(date)"
if [ $EXIT_CODE -ne 0 ]; then
    echo "❌ Run failed (exit code: $EXIT_CODE)"
fi
} 2>&1 | tee "$LOG_FILE"
