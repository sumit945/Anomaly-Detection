import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import copy
from tqdm import tqdm

from models.model_architecture import AnomalyAudioNet
from models.memory import MACLM
from models.loss_functions import MultiTaskLoss

class Stage1Pretrainer:
    """ Pretraining of Domain Encoders (Wavelet, Gammatone, Complex Spectrogram) """
    def __init__(self, model, logger, device='cuda'):
        self.model = model.to(device)
        self.logger = logger
        self.device = device
        self.optimizer = AdamW(self.model.encoders.parameters(), lr=1e-3, weight_decay=1e-4)
        
    def train(self, dataloader, epochs=50):
        self.logger.log_info(f"Starting Stage 1 Pretraining for {epochs} epochs...")
        self.model.encoders.train()
        
        for epoch in range(epochs):
            total_loss = 0
            for batch in dataloader:
                x_wav = batch['wavelet'].to(self.device)
                x_gam = batch['gammatone'].to(self.device)
                x_spec = batch['complex_spec'].to(self.device)
                
                self.optimizer.zero_grad()
                z_w, z_g, z_c = self.model.encoders(x_wav, x_gam, x_spec)
                
                # Mock self-supervised objective for brevity
                # Note: In the full paper, decoding is performed. For simplicity
                # we optimize the norms to simulate representation convergence.
                loss = z_w.norm() + z_g.norm() + z_c.norm()
                
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.encoders.parameters(), 5.0)
                self.optimizer.step()
                total_loss += loss.item()
                
            avg_loss = total_loss / len(dataloader)
            self.logger.log_metrics({"Pretrain/Loss": avg_loss}, step=epoch)
            
        self.logger.log_info("Finished Stage 1.")


class Stage2Trainer:
    """ Multi-Task Joint Optimization """
    def __init__(self, model, dataloader, val_dataloader, logger, device='cuda'):
        self.model = model.to(device)
        self.logger = logger
        self.device = device
        self.dataloader = dataloader
        self.val_dataloader = val_dataloader
        
        # MACLM Module
        self.maclm = MACLM(num_classes=self.model.num_classes).to(device)
        self.criterion = MultiTaskLoss()
        
        # Optimizer & Scheduler
        self.optimizer = AdamW(
            list(self.model.parameters()) + list(self.maclm.parameters()), 
            lr=3e-4, weight_decay=1e-4
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100, eta_min=1e-6)

    def train_epoch(self, epoch):
        self.model.train()
        self.maclm.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(self.dataloader):
            x_wav = batch['wavelet'].to(self.device)
            x_gam = batch['gammatone'].to(self.device)
            x_spec = batch['complex_spec'].to(self.device)
            env_feats = batch['env_features'].to(self.device)
            targets = {
                'labels': batch['labels'].to(self.device),
                'distance': batch['distance'].to(self.device).float()
            }
            is_rare = batch.get('is_rare', None)
            if is_rare is not None:
                is_rare = is_rare.to(self.device)
            
            # Forward pass
            preds = self.model(x_wav, x_gam, x_spec, env_feats)
            
            # Mock augmented views for Instance Contrastive Loss
            # In practice these come from data augmentations
            z_aug = preds['z_fused'] + torch.randn_like(preds['z_fused']) * 0.1
            
            maclm_loss = self.maclm(preds['z_fused'], z_aug, targets['labels'], is_rare)
            
            loss_dict = self.criterion(preds, targets, maclm_loss)
            loss = loss_dict['loss']
            
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
        self.scheduler.step()
        avg_loss = total_loss / len(self.dataloader)
        self.logger.log_metrics({"Train/Stage2_Loss": avg_loss, "LR": self.scheduler.get_last_lr()[0]}, step=epoch)
        return avg_loss

    def validate(self, epoch):
        self.model.eval()
        self.maclm.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in self.val_dataloader:
                x_wav = batch['wavelet'].to(self.device)
                x_gam = batch['gammatone'].to(self.device)
                x_spec = batch['complex_spec'].to(self.device)
                env_feats = batch['env_features'].to(self.device)
                targets = {
                    'labels': batch['labels'].to(self.device),
                    'distance': batch['distance'].to(self.device).float()
                }
                
                preds = self.model(x_wav, x_gam, x_spec, env_feats)
                # No MACLM loss update during eval
                loss_dict = self.criterion(preds, targets, torch.tensor(0.0).to(self.device))
                val_loss += loss_dict['loss'].item()
                
        avg_loss = val_loss / len(self.val_dataloader)
        self.logger.log_metrics({"Val/Stage2_Loss": avg_loss}, step=epoch)
        return avg_loss

    def train(self, epochs=100, patience=15):
        self.logger.log_info(f"Starting Stage 2 Joint Optimization for {epochs} epochs...")
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate(epoch)
            
            self.logger.log_info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = copy.deepcopy(self.model.state_dict())
                # Save checkpoint
                torch.save(best_model_state, "configs/best_stage2.pt")
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                self.logger.log_info(f"Early stopping triggered at epoch {epoch+1}")
                break
                
        self.model.load_state_dict(best_model_state)
        self.logger.log_info("Finished Stage 2.")


class Stage3FineTuner:
    """ Fine-tuning with Environmental Adaptation """
    def __init__(self, model, dataloader, logger, device='cuda'):
        self.model = model.to(device)
        self.logger = logger
        self.device = device
        self.dataloader = dataloader
        self.optimizer = AdamW(self.model.efilm.parameters(), lr=5e-6)
        
    def train(self, epochs=20):
        self.logger.log_info(f"Starting Stage 3 Environmental Fine-Tuning for {epochs} epochs...")
        self.model.eval() # Freeze main network
        self.model.efilm.train() # Only train efilm
        
        for epoch in range(epochs):
            total_loss = 0.0
            for batch in self.dataloader:
                x_wav = batch['wavelet'].to(self.device)
                x_gam = batch['gammatone'].to(self.device)
                x_spec = batch['complex_spec'].to(self.device)
                env_feats = batch['env_features'].to(self.device)
                
                # Forward pass up to graph integration
                with torch.no_grad():
                    z_w, z_g, z_c = self.model.encoders(x_wav, x_gam, x_spec)
                    h_hcmt = self.model.hcmt(z_w, z_g, z_c)
                    z_graph, _, _ = self.model.gtmafi(h_hcmt)
                
                # Forward through E-FiLM
                z_tilde = self.model.efilm(z_graph, env_feats)
                # Adaptation Loss (Eq 68) - Mock distillation loss for single view
                loss = F.mse_loss(z_tilde, z_graph.detach())
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                
            avg_loss = total_loss / len(self.dataloader)
            self.logger.log_metrics({"Train/Stage3_Adaptation_Loss": avg_loss}, step=epoch)
            
        self.logger.log_info("Finished Stage 3.")
