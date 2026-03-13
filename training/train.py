import argparse
import yaml
import torch
from torch.utils.data import DataLoader, Dataset

from models.model_architecture import AnomalyAudioNet
from training.trainer import Stage1Pretrainer, Stage2Trainer, Stage3FineTuner
from utils.logger import ExperimentLogger

class DummyDataset(Dataset):
    """
    Dummy Dataset for structural validation of the pipeline.
    Replaces the dataloader logic which would normally load from data/processed.
    """
    def __init__(self, size=128):
        self.size = size
        
    def __len__(self):
        return self.size
        
    def __getitem__(self, idx):
        # 4-level db8 wavelet -> 5 coefficients. 
        # T_w depends on resampling, say T_w=125 for 4s
        wavelet = torch.randn(5, 125)
        
        # 64 gammatone bands. T_g=400 (4s / 10ms hop) 
        gammatone = torch.randn(1, 64, 400)
        
        # 512 n_fft -> 257 bins. T_s = 400. 3 channels (Mag, Cos, Sin)
        complex_spec = torch.randn(3, 257, 400)
        
        # 4 env feats
        env_features = torch.randn(4)
        
        label = torch.randint(0, 15, (1,)).item()
        distance = torch.rand(1) * 100.0 # 0 to 100m
        is_rare = torch.rand(1) < 0.1 # 10% rare
        
        return {
            "wavelet": wavelet,
            "gammatone": gammatone,
            "complex_spec": complex_spec,
            "env_features": env_features,
            "labels": label,
            "distance": distance,
            "is_rare": is_rare
        }

def main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    logger = ExperimentLogger(exp_name=config.get('exp_name', 'AnomalyAudioNet_Experiment'), 
                              use_tensorboard=True)
                              
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.log_info(f"Using device: {device}")

    # Build Model
    model = AnomalyAudioNet(
        num_classes=config.get('num_classes', 15),
        feature_dim=config.get('feature_dim', 512),
        env_dim=config.get('env_dim', 4)
    )
    
    # Dataloaders
    train_dataset = DummyDataset(size=512)
    val_dataset = DummyDataset(size=128)
    
    train_loader = DataLoader(train_dataset, batch_size=config.get('batch_size', 16), shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.get('batch_size', 16), shuffle=False)

    # Stage 1: Pretraining
    if config.get('run_stage_1', True):
        trainer_stage1 = Stage1Pretrainer(model, logger, device)
        trainer_stage1.train(train_loader, epochs=config.get('stage1_epochs', 50))
        
    # Stage 2: Joint Training
    if config.get('run_stage_2', True):
        trainer_stage2 = Stage2Trainer(model, train_loader, val_loader, logger, device)
        trainer_stage2.train(epochs=config.get('stage2_epochs', 100))
        
    # Stage 3: Fine-tuning
    if config.get('run_stage_3', True):
        trainer_stage3 = Stage3FineTuner(model, train_loader, logger, device)
        trainer_stage3.train(epochs=config.get('stage3_epochs', 20))
        
    logger.log_info("All training stages completed successfully.")
    logger.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML")
    args = parser.parse_args()
    main(args.config)
