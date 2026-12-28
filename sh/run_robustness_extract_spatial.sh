#!/bin/bash
PYTHON_PATH="python"
PROJECT_DIR="."
ROBUSTNESS_DIR="./outputs/robustness/spatial"
ORIG_DIR="./outputs"
GPU_ID=2
LOG_DIR="$PROJECT_DIR/outputs"
mkdir -p "$LOG_DIR"
cd "$PROJECT_DIR"
for MODE in gnoise cmprs blur; do
    DIST_DIR="$ROBUSTNESS_DIR/$MODE"
    echo "========================================="
    echo " Spatial Disturbance Extraction: $MODE"
    echo "========================================="
    CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON_PATH -m robustness.extract_spatial \
        --disturbance_dir "$DIST_DIR" \
        --gt_dir "$ORIG_DIR" \
        --model_base ./models \
        --model_name HunyuanVideo-I2V \
        --device cuda:0
    echo "[$(date)] $MODE Done (exit: $?)"
    echo ""
done
echo ""
echo "========================================="
echo " Summary Results"
echo "========================================="
SUMMARY_FILE="$ROBUSTNESS_DIR/spatial_bit_accuracy_summary.txt"
echo "ReConMark Spatial Disturbance - Bit Accuracy Summary" > "$SUMMARY_FILE"
echo "Model: HunyuanVideo I2V | Watermark: ReConMark 512bit" >> "$SUMMARY_FILE"
echo "==========================================" >> "$SUMMARY_FILE"
echo "" >> "$SUMMARY_FILE"
for MODE in gnoise cmprs blur; do
    DIST_DIR="$ROBUSTNESS_DIR/$MODE"
    JSON="$DIST_DIR/extraction_results.json"
    if [ -f "$JSON" ]; then
        AVG=$(python3 -c "
import json, numpy as np
with open('$JSON') as f: data = json.load(f)
vals = [r['bit_acc'] for r in data if r.get('bit_acc') is not None]
if vals:
    print(f'{np.mean(vals):.6f} {np.std(vals):.6f} {len(vals)}')
else:
    print('FAIL')
")
        if [ "$AVG" != "FAIL" ] && [ -n "$AVG" ]; then
            MEAN=$(echo $AVG | cut -d' ' -f1)
            STD=$(echo $AVG | cut -d' ' -f2)
            N=$(echo $AVG | cut -d' ' -f3)
            echo "$MODE: mean=$MEAN  std=$STD  n=$N"
            echo "$MODE: mean=$MEAN  std=$STD  n=$N" >> "$SUMMARY_FILE"
        else
            echo "$MODE: No valid results"
            echo "$MODE: No valid results" >> "$SUMMARY_FILE"
        fi
    else
        echo "$MODE: $JSON does not exist"
        echo "$MODE: $JSON does not exist" >> "$SUMMARY_FILE"
    fi
done
echo ""
echo "all done"
