# Methodology

This project translates the mathematical problem formulation of robust acoustic anomaly detection into a fully modular PyTorch training pipeline.

## Multi-Task Formulation

The framework jointly optimizes for:
1. Event Classification: $f_c : x \rightarrow \hat{y} \in \{1, ..., C\}$ optimized via Cross-Entropy.
2. Distance Estimation: $f_d : x \rightarrow \hat{d} \in R^+$ optimized via Mean Squared Error (MSE).
3. Uncertainty Quantification: $f_u : x \rightarrow \hat{\Sigma}$ regularized via KL Divergence tracking prediction entropy.

## Anomaly Criterion

An acoustic event $x$ is flagged as anomalous if it satisfies either:
1. The predictive entropy $H(\hat{y})$ exceeds a set threshold $\theta_H$ (indicating low model confidence).
2. The minimum distance of its latent embedding $z$ to all stored memory bank class prototypes $m_c$ exceeds a spatial threshold $\theta_d$: $\min_c ||z - m_c||_2 > \theta_d$.

The combined anomaly score is computed as:
$$ A(x) = \lambda_H \cdot H(\hat{y}) + \lambda_d \cdot \min_c ||z - m_c||_2 $$

## Training Paradigm

Training consists of three highly structured stages to ensure stability, physically consistent representations, and domain generalization:

### Stage 1: Pretraining of Domain Encoders
- Independent self-supervised representation learning for the Wavelet, Gammatone, and Complex Spectrogram streams.
- Objective: Reconstruct signals (autoencoding) combined with infoNCE compacting (contrastive loss).
- Duration: 50 Epochs.

### Stage 2: Multi-Task Joint Optimization
- Total system unfreezing. 
- Loss function encompasses:
  - $L_{CE}$ (Classification)
  - $L_{MSE}$ (Distance)
  - $L_{physics}$ (Graph adjacency penalty)
  - $L_{MACLM}$ (Memory bank separation)
- Optimization is scheduled using Cosine Annealing.
- Duration: 100 Epochs (with Early Stopping).

### Stage 3: Fine-tuning with Environmental Adaptation
- Freezing the main network but unlocking the **E-FiLM** layer.
- Paired samples from distinctly different environmental conditions (e.g., Clear vs. Humid/Windy) are contrasted to learn robust, invariant feature scaling and bias shifting. 
- Focuses heavily on reducing Expected Calibration Error (ECE).
- Duration: 20 Epochs.
