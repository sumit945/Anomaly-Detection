#!/bin/bash
# Script to execute the 3-stage training pipeline for AnomalyAudioNet

CONFIG_FILE="configs/training.yaml"

echo "=========================================================="
echo "Starting AnomalyAudioNet Training Pipeline"
echo "=========================================================="

# Ensure environment is set
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "Warning: No Conda environment detected. Ensure dependencies are installed."
fi

# Set PYTHONPATH to root directory to resolve module imports
export PYTHONPATH=$(pwd)

echo "[1/3] Initiating Training Script (Stages defined in $CONFIG_FILE)"

# Run training
python training/train.py --config $CONFIG_FILE

echo "=========================================================="
echo "Training Pipeline Completed."
echo "Best checkpoints are saved in the logs/ directory."
echo "To evaluate, run: python evaluation/evaluate.py --config configs/config.yaml"
echo "=========================================================="
