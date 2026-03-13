# A Multi-Domain Graph-Integrated Neural Framework for Robust Acoustic Anomaly Detection Under Adverse Environmental Conditions

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)

## Abstract
Acoustic event understanding and anomaly detection play a critical role in security monitoring, defense applications, and urban safety, yet current approaches struggle to generalize across noisy environments, rare event categories, and varying distances. To address these limitations, we propose a multi-domain, graph-integrated neural framework that unifies spectral, temporal, and phase representations for robust acoustic modeling. The architecture combines a triple-stream decomposition — wavelet, gammatone, and complex spectrogram encoders — with a hierarchical cross-modal transformer for multi-scale fusion. Graph-theoretic feature integration, informed by physical propagation constraints, enables robust representation learning, while a memory-augmented contrastive module enhances recognition of rare events. The framework is trained with multi-task objectives encompassing classification, uncertainty-aware distance estimation, and environment-conditioned adaptation.

## Key Contributions
- **Triple-Stream Multi-Domain Encoding**: Jointly models acoustic waveforms through *wavelet decompositions* (multi-scale time-frequency detail), *gammatone filters* (human auditory processing), and *complex spectrograms* (phase-sensitive cues for localization).
- **Hierarchical Cross-Modal Transformer (HCMT) Fusion**: Aligns and integrates heterogeneous domains at multiple scales, outperforming single-modality or naïve concatenation.
- **Graph-Theoretic Feature Integration (GTMAFI)**: Embeds features into a graph structure with a dual-adjacency matrix combining learned affinities and physics-based acoustic propagation constraints.
- **Memory-Augmented Contrastive Learning (MACLM)**: Captures long-tail acoustic patterns for improved recognition of rare signals.
- **Multi-Task Capabilities**: Simultaneously performs robust classification, uncertainty-aware distance estimation, and environment-conditioned adaptation (via E-FiLM).

## Architecture Overview
The AnomalyAudioNet framework consists of five primary components:
1. **Triple-Stream Input Processing**: Wavelet, Gammatone, and Complex Spectrogram encoding streams.
2. **Hierarchical Cross-Modal Transformer (HCMT)**: Pairwise cross-attention, triadic self-alignment, and gated modality refinement.
3. **Graph-Theoretic Multi-Aspect Feature Integration (GTMAFI)** & **Environmental Conditioning (E-FiLM)**.
4. **Memory-Augmented Contrastive Learning Module (MACLM)**.
5. **Multi-Task Output Heads**: Event Classification, Distance Estimation, and Calibrated Uncertainty.

## Repository Structure
```
anomaly-audio-net/
├── configs/             # Configuration files for training and model parameters
├── data/                # Data processing and storage (raw/processed)
├── docs/                # Detailed documentation (architecture, methodology, experiments)
├── evaluation/          # Metrics and evaluation pipelines
├── inference/           # Modules for running predictions
├── models/              # Neural network architectures (backbone, fusion, memory)
├── notebooks/           # Exploratory analysis and results visualization
├── scripts/             # Shell scripts for setup, downloading data, and training
├── tests/               # Unit and integration tests
├── training/            # Training loops and trainer class
├── utils/               # Preprocessing, logging, and helper functions
├── README.md            # Project overview
├── requirements.txt     # Python dependencies
├── environment.yml      # Conda environment file
└── setup.py             # Package installation
```

## Installation Guide
1. **Clone this repository** (anonymized for review).
2. **Set up the Conda environment**:
   ```bash
   conda env create -f environment.yml
   conda activate anomalyaudionet
   ```
3. **Alternatively, use pip**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

## Dataset Instructions
The framework is evaluated on several benchmarks (MAD, UrbanSound8K, ESC-50, FSD50K, DCASE 2020, VGGSound, MIMII). 
To prepare the datasets:
1. Place raw audio in `data/raw/`.
2. Run the provided script to download benchmarks (if applicable):
   ```bash
   bash scripts/download_dataset.sh
   ```
3. Use the preprocessing scripts to resample (16kHz), normalize, and extract features:
   ```bash
   python utils/preprocessing.py --data_dir data/raw --out_dir data/processed
   ```

## Training Instructions
Training is conducted in three stages:
1. Pretraining of domain encoders
2. Multi-Task Joint Optimization
3. Fine-tuning with Environmental Adaptation

**Run training using the provided script**:
```bash
# Execute the full training pipeline using default configs
bash scripts/run_training.sh
```
Or directly via Python:
```bash
python training/train.py --config configs/training.yaml
```

## Evaluation Instructions
To evaluate a trained model on a test set to obtain classification metrics, ECE, RMSE, and NMAE:
```bash
python evaluation/evaluate.py --config configs/config.yaml --checkpoint path/to/checkpoint.pt
```

## Example Inference Command
To process a single audio file and predict event class, distance, and uncertainty score:
```bash
python inference/predict.py \
    --audio_path sample.wav \
    --checkpoint checkpoints/best_model.pt \
    --temperature 20.0 \
    --humidity 50.0 \
    --wind_speed 2.5 \
    --wind_direction 1.0
```

## Expected Results
Based on the experimental evaluations, the framework is expected to achieve robust classification under degraded conditions (0–10 dB SNR) and superior out-of-distribution performance.
* **MAD Dataset**: ~95.7% Accuracy
* **UrbanSound8K**: ~88.1% Accuracy
* **Distance Estimation (MAE)**: ~0.73m under clear conditions (20°C, 50% humidity).
* **Calibration (ECE)**: <0.04 on core military datasets.

---
*Note: This repository is an anonymous implementation of the framework proposed in the accompanying research paper.*
