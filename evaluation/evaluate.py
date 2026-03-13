import argparse
import sys
import torch
from torch.utils.data import DataLoader

from models.model_architecture import AnomalyAudioNet
from evaluation.metrics import compute_classification_metrics, compute_distance_metrics, expected_calibration_error

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model on {device}...")
    
    # Load model (mock config)
    model = AnomalyAudioNet(num_classes=15, feature_dim=512, env_dim=4)
    if args.checkpoint:
        try:
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        except FileNotFoundError:
            print(f"Checkpoint {args.checkpoint} not found. Running with untrained weights for demonstration.")
            
    model.to(device)
    model.eval()
    
    # Needs a real dataloader for actual use
    print("Evaluating over dataset (Mock Mode)...")
    
    all_logits = []
    all_targets = []
    all_dists_pred = []
    all_dists_target = []
    
    # Mock data generation
    with torch.no_grad():
        for _ in range(5): # 5 dummy batches
            x_wav = torch.randn(16, 5, 125).to(device)
            x_gam = torch.randn(16, 1, 64, 400).to(device)
            x_spec = torch.randn(16, 3, 257, 400).to(device)
            env_feats = torch.randn(16, 4).to(device)
            labels = torch.randint(0, 15, (16,)).to(device)
            dists = (torch.rand(16) * 100.0).to(device)
            
            preds = model(x_wav, x_gam, x_spec, env_feats)
            
            all_logits.append(preds['logits'])
            all_targets.append(labels)
            all_dists_pred.append(preds['distance'])
            all_dists_target.append(dists)
            
    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    dists_pred = torch.cat(all_dists_pred, dim=0)
    dists_target = torch.cat(all_dists_target, dim=0)
    
    cls_metrics = compute_classification_metrics(logits, targets, num_classes=15)
    dist_metrics = compute_distance_metrics(dists_pred, dists_target)
    ece_metric = expected_calibration_error(logits, targets)
    
    print("\n--- Evaluation Results ---")
    for k, v in cls_metrics.items():
        print(f"{k}: {v:.4f}")
    for k, v in dist_metrics.items():
        print(f"{k}: {v:.4f}")
    for k, v in ece_metric.items():
        print(f"{k}: {v:.4f}")
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to model checkpoint")
    args = parser.parse_args()
    main(args)
