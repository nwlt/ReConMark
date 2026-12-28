PYTHON_PATH="python"
SCRIPT_PATH="./main.py"
OUTPUT_DIR="./outputs"
GPU_ID=2
mkdir -p $OUTPUT_DIR
CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON_PATH $SCRIPT_PATH \
    --mode gen \
    --watermark_method repeat \
    --ch_factor 2 \
    --hw_factor 16 \
    --fr_factor 4 \
    --output_path $OUTPUT_DIR \
    --small_scale_test 1
if [ $? -ne 0 ]; then
    exit 1
fi
echo "------------------------------------------------"
CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON_PATH $SCRIPT_PATH \
    --mode extract \
    --watermark_method repeat \
    --ch_factor 2 \
    --hw_factor 16 \
    --fr_factor 4 \
    --output_path $OUTPUT_DIR \
    --small_scale_test 1
if [ $? -ne 0 ]; then
    exit 1
fi
