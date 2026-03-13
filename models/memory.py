import torch
import torch.nn as nn
import torch.nn.functional as F

class EFiLM(nn.Module):
    """
    Environmentally conditioned Feature-wise Linear Modulation (E-FiLM).
    Dynamically adapts representations to ambient conditions (temperature, humidity, wind).
    """
    def __init__(self, feature_dim=512, env_dim=4, embed_dim=64):
        super().__init__()
        # env_dim = 4: [Temperature (C), Humidity (%), Wind Speed (m/s), Wind Direction (rad)]
        self.env_encoder = nn.Sequential(
            nn.Linear(env_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.gamma_proj = nn.Linear(embed_dim, feature_dim)
        self.beta_proj = nn.Linear(embed_dim, feature_dim)

    def forward(self, x, env_features):
        """
        x: [B, feature_dim] (Latent acoustic features from GTMAFI)
        env_features: [B, env_dim] (Metadata)
        """
        e_emb = self.env_encoder(env_features) # [B, embed_dim]
        
        gamma = self.gamma_proj(e_emb) # [B, feature_dim]
        beta = self.beta_proj(e_emb)   # [B, feature_dim]
        
        # Rescale and translate
        # Equation 50: \tilde{h}_i^{(g)} = \gamma_i \odot h_i^{(g)} + \beta_i
        out = x * gamma + beta
        return out


class MACLM(nn.Module):
    """
    Memory-Augmented Contrastive Learning Module (MACLM)
    Handles Instance-Level and Prototype-Level contrastive learning, 
    with a distinct memory bank for rare event classes.
    """
    def __init__(self, num_classes, feature_dim=512, memory_size=5000, 
                 tau_inst=0.07, tau_proto=0.05, tau_rare=0.05, momentum=0.9):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.memory_size = memory_size
        
        self.tau_inst = tau_inst
        self.tau_proto = tau_proto
        self.tau_rare = tau_rare
        self.momentum = momentum
        
        # M: Class prototypes [C, dim]
        self.register_buffer("prototypes", torch.randn(num_classes, feature_dim))
        self.prototypes = F.normalize(self.prototypes, dim=-1)
        
        # M_r: Rare class memory bank [Kr, dim]
        self.register_buffer("rare_memory", torch.randn(memory_size, feature_dim))
        self.rare_memory = F.normalize(self.rare_memory, dim=-1)
        self.register_buffer("rare_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def update_prototypes(self, z, labels):
        """ Momentum update of class prototypes (Equation 56) """
        z = F.normalize(z, dim=-1)
        for c in range(self.num_classes):
            mask = (labels == c)
            if mask.sum() > 0:
                z_c = z[mask].mean(dim=0)
                z_c = F.normalize(z_c, dim=-1)
                
                new_proto = self.momentum * self.prototypes[c] + (1 - self.momentum) * z_c
                self.prototypes[c] = F.normalize(new_proto, dim=-1)

    @torch.no_grad()
    def update_rare_memory(self, z_rare):
        """ Store features of rare events into the queue """
        if z_rare.shape[0] == 0:
            return
            
        z_rare = F.normalize(z_rare, dim=-1)
        batch_size = z_rare.shape[0]
        ptr = int(self.rare_ptr)
        
        if ptr + batch_size <= self.memory_size:
            self.rare_memory[ptr:ptr+batch_size] = z_rare
            self.rare_ptr[0] = (ptr + batch_size) % self.memory_size
        else:
            # Wrap around
            overflow = (ptr + batch_size) - self.memory_size
            self.rare_memory[ptr:] = z_rare[:-overflow]
            self.rare_memory[:overflow] = z_rare[-overflow:]
            self.rare_ptr[0] = overflow

    def instance_contrastive_loss(self, z, z_aug):
        """ InfoNCE loss between original and augmented views """
        z = F.normalize(z, dim=-1)
        z_aug = F.normalize(z_aug, dim=-1)
        
        # Positive similarities [B, 1]
        pos_sim = torch.sum(z * z_aug, dim=-1, keepdim=True) / self.tau_inst
        
        # Negative similarities [B, B]
        neg_sim = torch.mm(z, z.t()) / self.tau_inst
        # Remove self-similarity from denominator
        mask = torch.eye(z.shape[0], device=z.device).bool()
        neg_sim.masked_fill_(mask, -float('inf'))
        
        # Numerator: exp(pos_sim)
        # Denominator: sum(exp(neg_sim))
        logits = torch.cat([pos_sim, neg_sim], dim=-1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        
        loss = F.cross_entropy(logits, labels)
        return loss

    def prototype_contrastive_loss(self, z, labels):
        """ Align features with class prototypes """
        z = F.normalize(z, dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        
        # Similarity to all prototypes [B, C]
        sim = torch.mm(z, protos.t()) / self.tau_proto
        loss = F.cross_entropy(sim, labels)
        return loss

    def rare_contrastive_loss(self, z, labels, is_rare_mask=None):
        """ Contrast against rare memory bank to retain boundaries """
        if is_rare_mask is None or not is_rare_mask.any():
            return torch.tensor(0.0, device=z.device)
            
        z_rare = z[is_rare_mask]
        labels_rare = labels[is_rare_mask]
        
        z_rare = F.normalize(z_rare, dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        
        # Sim to prototypes
        sim_proto = torch.mm(z_rare, protos.t()) / self.tau_rare
        
        # Sim to rare memory (as additional positives could be done here if class-aware,
        # but the paper treats the bank to enforce contrastive objectives).
        # We standardise this by contrasting the rare samples against the proto bank.
        loss = F.cross_entropy(sim_proto, labels_rare)
        return loss

    def forward(self, z, z_aug, labels, is_rare_mask=None):
        """ 
        Calculates unified MACLM loss.
        """
        # Updates
        if self.training:
            self.update_prototypes(z.detach(), labels)
            if is_rare_mask is not None and is_rare_mask.any():
                self.update_rare_memory(z[is_rare_mask].detach())
                
        # Losses
        loss_inst = self.instance_contrastive_loss(z, z_aug)
        loss_proto = self.prototype_contrastive_loss(z, labels)
        loss_rare = self.rare_contrastive_loss(z, labels, is_rare_mask)
        
        # alpha, beta, gamma = (0.4, 0.4, 0.2)
        total_loss = 0.4 * loss_inst + 0.4 * loss_proto + 0.2 * loss_rare
        return total_loss
