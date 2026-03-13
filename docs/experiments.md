# Experiments

## Benchmark Datasets

This repository provides logic intended to be run across seven major publicly available benchmarks reflecting diverse, open-set acoustic applications:

1. **MAD (AudioSet-Military)**: Emphasis on long-range gunfire, UAVs, explosions, and heavy vehicles. Measured source distances span 10m to 500m.
2. **UrbanSound8K**: Urban safety. Contains 10 classes of urban anomalies (drilling, engine idling, sirens).
3. **ESC-50**: Environmental Sound Classification (50 balanced classes). Used to evaluate broad representation.
4. **FSD50K**: Open-domain noisy soundscapes.
5. **DCASE 2020 (Task 1A)**: Acoustic scene classification across varying acoustic devices and indoor environments (distances 1 to 5 meters).
6. **VGGSound**: Huge collection of mixed in-the-wild audio.
7. **MIMII**: Machine malfunction diagnostics for non-natural/industrial acoustic generalization.

## Key Hyperparameters

| Parameter | Value | Stage |
| --- | --- | --- |
| Input sampling rate | 16 kHz mono | All |
| Input length | 4s (64,000 samples) | All |
| Batch size | 64 per GPU | All |
| Optimizer | AdamW | All |
| Weight decay | $1 \times 10^{-4}$ | All |
| Gradient clipping | 5.0 | All |
| Learning Rate (Stage 2) | $3 \times 10^{-4}$ | Stage 2 |
| MACLM Memory Bank Count | 5,000 | Stage 2 |
| Contrastive parameter $\tau$ | 0.07 | Stage 2 |

## Evaluation Metrics

- **Classification**: Macro-Accuracy, Precision, Recall, F1-Score, and AUC-ROC to prevent dominance by majority classes.
- **Calibration**: Expected Calibration Error (ECE) and Brier Score, penalizing heavily over-confident wrong predictions.
- **Distance Estimation**: Root Mean Squared Error (RMSE) and Normalized Mean Absolute Error (NMAE) evaluating physically sound propagation curves.

## Replicating the Results
1. Use `scripts/download_dataset.sh` to construct the data paths.
2. Prepare features via `utils/preprocessing.py`.
3. Modify `configs/training.yaml` to point to specific datasets.
4. Run `bash scripts/run_training.sh`.
