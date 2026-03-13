import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class PairwiseCrossAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x_i, x_j):
        """ Cross attention from modality i targeting j """
        q = self.q_proj(x_i)
        k = self.k_proj(x_j)
        v = self.v_proj(x_j)

        # q, k, v are [B, dim], so we treat sequence length as 1
        q = q.unsqueeze(1) # [B, 1, dim]
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
        
        attn = torch.bmm(q, k.transpose(1, 2)) / (self.dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        
        c_ij = torch.bmm(attn, v).squeeze(1) # [B, dim]
        return self.ln(x_i + c_ij)

class TriadicFusionBlock(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.dim = dim
        self.multihead_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, z_w, z_g, z_c):
        # T tensor [B, 3, dim]
        x = torch.stack([z_w, z_g, z_c], dim=1)
        
        attn_out, _ = self.multihead_attn(x, x, x)
        x = self.ln1(x + attn_out)
        
        ffn_out = self.ffn(x)
        x = self.ln2(x + ffn_out)
        
        # Output is still [B, 3, dim]
        return x[:, 0, :], x[:, 1, :], x[:, 2, :]

class HCMT(nn.Module):
    """
    Hierarchical Cross-Modal Transformer
    """
    def __init__(self, dim=512, num_heads=8):
        super().__init__()
        self.dim = dim
        
        # Level 1: Pairwise Bidirectional
        self.w2g = PairwiseCrossAttention(dim)
        self.g2w = PairwiseCrossAttention(dim)
        
        self.g2c = PairwiseCrossAttention(dim)
        self.c2g = PairwiseCrossAttention(dim)
        
        self.c2w = PairwiseCrossAttention(dim)
        self.w2c = PairwiseCrossAttention(dim)
        
        # Level 2: Triadic Fusion
        self.triadic = TriadicFusionBlock(dim, num_heads)
        
        # Gated Modality Refinement
        self.gate_w = nn.Linear(dim * 2, dim)
        self.gate_g = nn.Linear(dim * 2, dim)
        self.gate_c = nn.Linear(dim * 2, dim)
        self.final_ln = nn.LayerNorm(dim)

    def forward(self, z_w, z_g, z_c):
        # Level 1: Pairwise
        z_w_g = self.w2g(z_w, z_g)
        z_g_w = self.g2w(z_g, z_w)
        
        z_g_c = self.g2c(z_g, z_c)
        z_c_g = self.c2g(z_c, z_g)
        
        z_c_w = self.c2w(z_c, z_w)
        z_w_c = self.w2c(z_w, z_c)
        
        # Aggregate symmetric pairs via addition for input to triadic
        z_w_align = z_w_g + z_w_c
        z_g_align = z_g_w + z_g_c
        z_c_align = z_c_w + z_c_g
        
        # Level 2: Triadic
        h_w, h_g, h_c = self.triadic(z_w_align, z_g_align, z_c_align)
        
        # Level 3: Gated Refinement
        g_w = torch.sigmoid(self.gate_w(torch.cat([h_w, z_w], dim=-1)))
        g_g = torch.sigmoid(self.gate_g(torch.cat([h_g, z_g], dim=-1)))
        g_c = torch.sigmoid(self.gate_c(torch.cat([h_c, z_c], dim=-1)))
        
        h_hat_w = g_w * h_w + (1 - g_w) * z_w
        h_hat_g = g_g * h_g + (1 - g_g) * z_g
        h_hat_c = g_c * h_c + (1 - g_c) * z_c
        
        # Hierarchical Fused Embedding [B, dim]
        h_hcmt = self.final_ln((h_hat_w + h_hat_g + h_hat_c) / 3.0)
        return h_hcmt


class GTMAFI(nn.Module):
    """
    Graph-Theoretic Multi-Aspect Feature Integration
    Uses Bayesian GCN logic to integrate fused representations across a batch.
    Nodes are the mini-batch items (audio clips). Edges are learned similarity 
    combined with distance proxy physics.
    """
    def __init__(self, dim=512, gnn_layers=3, sigma=1.0):
        super().__init__()
        self.dim = dim
        self.gnn_layers = nn.ModuleList([
            GCNConv(dim, dim) for _ in range(gnn_layers)
        ])
        
        self.mlp_dist = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1) # Outputs a distance proxy for the node
        )
        self.sigma_sq = sigma ** 2
        
        # Learnable attenuation for physical graph
        self.alpha = nn.Parameter(torch.tensor(0.1))
        
        # Global pooling attention
        self.w_g = nn.Linear(dim, dim)
        self.q = nn.Linear(dim, 1, bias=False)

    def forward(self, h_hcmt, batch=None):
        """
        h_hcmt: [B, dim]
        """
        B = h_hcmt.shape[0]
        device = h_hcmt.device
        
        # 1. Feature Affinity Graph (Semantic semantic_adj)
        # Calculate pairwise Euclidean distances
        h_norm = torch.sum(h_hcmt ** 2, dim=-1, keepdim=True)
        dist_sq = h_norm + h_norm.t() - 2 * torch.mm(h_hcmt, h_hcmt.t())
        A_feat = torch.exp(-dist_sq / self.sigma_sq)
        
        # 2. Physics-Informed Graph
        d_pred = self.mlp_dist(h_hcmt) # [B, 1]
        dist_diff = torch.abs(d_pred - d_pred.t()) # [B, B]
        A_phys = torch.exp(-self.alpha * dist_diff)
        
        # Composite Adjacency (lambda weighting could be learnable, here simple 0.5 fallback)
        A = 0.5 * A_feat + 0.5 * A_phys
        
        # Convert dense adjacency to edge_index and edge_weight for PyG GCNConv
        edge_index = A.nonzero(as_tuple=False).t().contiguous()
        edge_weight = A[edge_index[0], edge_index[1]]
        
        x = h_hcmt
        for gcn in self.gnn_layers:
            # Bayesian injection of uncertainty (Eq 44)
            eps = torch.randn_like(x) * 0.01
            x = F.leaky_relu(gcn(x, edge_index, edge_weight) + eps)
            
        # Global Graph Pooling (Eq 47)
        # Compute attention weights
        alpha_weights = F.softmax(self.q(torch.tanh(self.w_g(x))), dim=0)
        z_gtmafi = torch.sum(alpha_weights * x, dim=0, keepdim=True).expand(B, -1)
        
        # Note: Depending on whether task is batch-level or node-level,
        # we might just return the refined nodes `x` or the global pooling `z_gtmafi`.
        return x, A_phys, d_pred
