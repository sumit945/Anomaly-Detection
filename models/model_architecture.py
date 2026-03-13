import torch
import torch.nn as nn
from .backbone import TripleStreamEncoder
from .fusion import HCMT, GTMAFI
from .memory import EFiLM, MACLM

class AnomalyAudioNet(nn.Module):
    """
    Main AnomalyAudioNet Model integrating:
    1. Triple-Stream Encoders (Wavelet, Gammatone, Complex Spectrogram)
    2. Hierarchical Cross-Modal Transformer (HCMT)
    3. Graph-Theoretic Multi-Aspect Feature Integration (GTMAFI)
    4. Environmentally conditioned Feature-wise Linear Modulation (E-FiLM)
    5. Multi-Task Output Heads
    """
    def __init__(self, 
                 num_classes=15, 
                 feature_dim=512,
                 env_dim=4,
                 gnn_layers=3,
                 num_heads=8):
        super().__init__()
        
        self.num_classes = num_classes
        
        # 1. Encoders
        self.encoders = TripleStreamEncoder(hidden_dim=feature_dim)
        
        # 2. HCMT Fusion
        self.hcmt = HCMT(dim=feature_dim, num_heads=num_heads)
        
        # 3. Graph Integration
        self.gtmafi = GTMAFI(dim=feature_dim, gnn_layers=gnn_layers)
        
        # 4. Environment Conditioning
        self.efilm = EFiLM(feature_dim=feature_dim, env_dim=env_dim)
        
        # 5. Output Heads (Eq 66)
        # Classification Head
        self.head_cls = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(feature_dim // 2, num_classes)
        )
        
        # Distance Estimation Head
        self.head_dist = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Linear(feature_dim // 2, 1),
            nn.Softplus() # Distance is positive
        )
        
        # Calibrated Uncertainty Head (Predicts variance/entropy proxy)
        self.head_unc = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Linear(feature_dim // 2, 1),
            nn.Softplus()
        )

    def forward(self, x_wav, x_gam, x_spec, env_features, batch=None):
        """
        Forward pass of AnomalyAudioNet.
        
        Args:
            x_wav: [B, C_w, T_w] Wavelet coefficient maps
            x_gam: [B, 1, M, T_g] Gammatone spectrogram
            x_spec: [B, 3, F, T_s] Complex spectrogram (Mag, Cos, Sin)
            env_features: [B, 4] Environmental metadata
        """
        
        # 1. Triple-Stream Encoding
        z_w, z_g, z_c = self.encoders(x_wav, x_gam, x_spec)
        
        # 2. Hierarchical Fusion
        h_hcmt = self.hcmt(z_w, z_g, z_c)
        
        # 3. Graph Integration
        # GTMAFI returns the refined node features, physical adjacency, and predicted graph distances.
        z_graph, A_phys, d_graph = self.gtmafi(h_hcmt, batch)
        
        # 4. Environmental Conditioning (E-FiLM)
        z_tilde = self.efilm(z_graph, env_features)
        
        # 5. Task Heads
        y_cls = self.head_cls(z_tilde)
        y_dist = self.head_dist(z_tilde).squeeze(-1)
        y_unc = self.head_unc(z_tilde).squeeze(-1)
        
        return {
            "logits": y_cls,
            "distance": y_dist,
            "uncertainty": y_unc,
            "z_fused": z_tilde, # Retained for MACLM contrastive learning during training
            "graph_adj": A_phys,
            "graph_dist": d_graph
        }

    def compute_anomaly_score(self, logits, z_fused, maclm_module, thresh_entropy=0.8, thresh_dist=10.0):
        """
        Anomaly Detection Criterion (Problem Formulation Section).
        An acoustic event is anomalous if:
        1. Predictive entropy exceeds threshold (low confidence)
        2. Minimum embedding distance to all stored class prototypes > threshold
        """
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        
        is_anom_entropy = entropy > thresh_entropy
        
        # Distance to prototypes
        z_norm = F.normalize(z_fused, dim=-1)
        p_norm = F.normalize(maclm_module.prototypes, dim=-1)
        
        # Distance calculation
        dists = torch.cdist(z_norm, p_norm) # [B, C]
        min_dists, _ = torch.min(dists, dim=-1)
        
        is_anom_dist = min_dists > thresh_dist
        
        # Combined anomaly flag
        is_anom = is_anom_entropy | is_anom_dist
        
        # Combined Anomaly Score: A(x) = \lambda_H * H(y) + \lambda_d * min ||z - m_c||_2
        # As per the paper (lambda_H = 1.0, lambda_d = 1.0 nominally)
        score = entropy + min_dists
        
        return is_anom, score
