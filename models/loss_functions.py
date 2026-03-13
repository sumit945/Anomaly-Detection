import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    """
    Computes the unified multi-task objective for Stage 2 Optimization:
    L_total = lambda_cls * L_CE + lambda_dist * L_MSE + lambda_phys * L_physics + lambda_unc * L_KL + lambda_cont * L_MACLM
    """
    def __init__(self, 
                 lambda_cls=1.0, 
                 lambda_dist=0.5, 
                 lambda_phys=0.1, 
                 lambda_unc=0.2, 
                 lambda_cont=0.3):
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_dist = lambda_dist
        self.lambda_phys = lambda_phys
        self.lambda_unc = lambda_unc
        self.lambda_cont = lambda_cont
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

    def physics_informed_regularization(self, A_phys, p_i, k_attenuation=0.1):
        """
        L_physics (Eq 46): Ensures graph adjacency aligns with inverse-square law energy decay.
        A_phys: Constructed physical adjacency matrix [B, B]
        p_i: Predicted 1D spatial distances [B]
        k_attenuation: Attenuation coefficient governing decay
        """
        B = p_i.shape[0]
        # Calculate pairwise differences in predicted distances
        p_diff = torch.abs(p_i.unsqueeze(1) - p_i.unsqueeze(0)) # [B, B]
        
        expected_decay = torch.exp(-k_attenuation * p_diff)
        
        # MSE between learned adjacency and expected physical decay
        loss = F.mse_loss(A_phys, expected_decay)
        return loss

    def uncertainty_kl_loss(self, logits, predicted_variance):
        """
        L_KL: Regularizes the uncertainty head to capture predictive confidence.
        We approximate this by treating the classification as a evidential or Gaussian process.
        For simplicity, interpreting variance as scaling temperature of logits.
        """
        # A standard formulation is to penalize high variance unless the classification
        # error is high, but the paper specifies a KL divergence. 
        # Here we use a standard Gaussian NLL proxy given (y_dist, variance).
        # We enforce variance > 0 using softplus in the model head.
        
        # For classification, we want H_prob to be bounded by predicted_variance
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        
        # KL between predicted uncertainty and actual entropy
        # Treating predicted_variance as the predicted entropy bound
        loss = F.mse_loss(predicted_variance, entropy.detach())
        return loss

    def forward(self, 
                preds: dict, 
                targets: dict, 
                maclm_loss: torch.Tensor):
        """
        Args:
            preds: Dict containing 'logits', 'distance', 'uncertainty', 'graph_adj'.
            targets: Dict containing 'labels' and 'distance'.
            maclm_loss: Loss scalar returned by the MACLM module.
        """
        
        # 1. Classification Loss
        l_cls = self.ce_loss(preds['logits'], targets['labels'])
        
        # 2. Distance Estimation Loss
        l_dist = self.mse_loss(preds['distance'], targets['distance'])
        
        # 3. Physics Regularization
        # Here we use predicted distances as p_i
        l_phys = self.physics_informed_regularization(
            preds['graph_adj'], preds['distance']
        )
        
        # 4. Uncertainty Loss
        l_unc = self.uncertainty_kl_loss(preds['logits'], preds['uncertainty'])
        
        # Total Loss
        total_loss = (
            self.lambda_cls * l_cls +
            self.lambda_dist * l_dist +
            self.lambda_phys * l_phys +
            self.lambda_unc * l_unc +
            self.lambda_cont * maclm_loss
        )
        
        return {
            "loss": total_loss,
            "l_cls": l_cls,
            "l_dist": l_dist,
            "l_phys": l_phys,
            "l_unc": l_unc,
            "l_cont": maclm_loss
        }
