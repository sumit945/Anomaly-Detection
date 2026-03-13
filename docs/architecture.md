# Architecture Documentation

This repository implements the AnomalyAudioNet architecture: A Multi-Domain Graph-Integrated Neural Framework.

## Core Modules

### 1. Triple-Stream Encoding (`models/backbone.py`)
- **Wavelet Stream**: Leverages a 4-level discrete wavelet transform (Daubechies-8) processed through exponentially dilated 1D convolutions to capture transient, multi-scale temporal events.
- **Gammatone Stream**: Mimics the human auditory basilar membrane using a 64-band gammatone filterbank. The resulting auditory spectrogram is processed via a modified ResNet-18 structure to capture perceptually relevant spectral envelopes.
- **Complex Spectrogram Stream**: Converts STFT magnitudes and phases into a 3D tensor `[Magnitude, Cos(Phase), Sin(Phase)]` which explicitly preserves spatial coherence and distance cues lost in standard magnitude spectrograms.

### 2. Hierarchical Cross-Modal Transformer (HCMT) (`models/fusion.py`)
Takes the three 512-dimensional embeddings and aligns them:
1. **Level 1**: Bidirectional Pairwise Cross-Attention. Allows each modality to act as a query against the others, capturing inter-domain dependencies.
2. **Level 2**: Triadic Self-Alignment. Fuses the aligned pairs into a joint dimensional space using a specialized Triadic Fusion Block.
3. **Level 3**: Gated Modality Refinement. Adaptively filters irrelevant cross-modal noise based on dynamic context.

### 3. Graph-Theoretic Multi-Aspect Feature Integration (GTMAFI) (`models/fusion.py`)
Builds a batch-level Bayesian Graph Convolutional Network (B-GCN). 
- **Nodes**: Fused feature embeddings.
- **Edges (Adjacency)**: A convex combination of *Semantic Affinity* (learned feature similarity) and *Physical Constraint* (inverse-square law distance proxies).

### 4. Environmental Conditioning (E-FiLM) (`models/memory.py`)
Environmentally conditioned Feature-wise Linear Modulation dynamically adapts graph representations based on ambient metadata (Temperature, Humidity, Wind). It statistically corrects phase distortions and attenuation introduced by acoustic propagation.

### 5. Memory-Augmented Contrastive Learning Module (MACLM) (`models/memory.py`)
Maintains a differentiable memory bank storing prototypes of normal and rare event classes.
Applies:
- **Instance-Level Contrastive Loss**: InfoNCE between corrupted views of an audio segment.
- **Prototype-Level Contrastive Loss**: Aligns sample features with global class momentum centroids.
- **Rare Event Generalization**: Samples from an explicitly maintained subset of the memory bank to over-sample the classification boundary for long-tail military/anomaly events.

### 6. Multi-Task Output Heads (`models/model_architecture.py`)
- **Event Classification**: Softmax distribution over $C$ acoustic categories.
- **Distance Estimation**: Softplus output predicting the true source-sensor separation ($d$) guided by phase features.
- **Calibrated Uncertainty**: Predicts variance/entropy limits to compute confidence boundary anomalies.
