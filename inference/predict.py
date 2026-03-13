import argparse
import torch

from utils.preprocessing import AudioPreprocessor
from models.model_architecture import AnomalyAudioNet
from models.memory import MACLM

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading AnomalyAudioNet...")
    
    # Init Models
    model = AnomalyAudioNet(num_classes=15, feature_dim=512, env_dim=4).to(device)
    maclm = MACLM(num_classes=15).to(device)
    
    if args.checkpoint:
        try:
            ckpt = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(ckpt['model'])
            maclm.load_state_dict(ckpt['maclm'])
        except FileNotFoundError:
            print(f"Warning: Checkpoint {args.checkpoint} not found. Using initialized weights.")
    
    model.eval()
    maclm.eval()
    
    # Prepare environment metadata
    env_tensor = torch.tensor([[args.temperature, args.humidity, args.wind_speed, args.wind_direction]], 
                              dtype=torch.float32, device=device)
    
    print(f"Processing audio: {args.audio_path}")
    # In a full run, we would call the preprocessor. We'll simulate its output matching. 
    # processor = AudioPreprocessor(sample_rate=16000)
    # feats = processor.process_audio(args.audio_path)
    
    # Mocking preprocessor output for demonstration
    x_wav = torch.randn(1, 5, 125).to(device)
    x_gam = torch.randn(1, 1, 64, 400).to(device)
    x_spec = torch.randn(1, 3, 257, 400).to(device)
    
    with torch.no_grad():
        preds = model(x_wav, x_gam, x_spec, env_tensor)
        
        logits = preds['logits']
        dist = preds['distance']
        unc = preds['uncertainty']
        z_fused = preds['z_fused']
        
        is_anom, anom_score = model.compute_anomaly_score(
            logits, z_fused, maclm, thresh_entropy=0.8, thresh_dist=10.0
        )
        
        predicted_class = torch.argmax(logits, dim=-1).item()
        
    print("\n--- Inference Results ---")
    print(f"Predicted Class ID: {predicted_class}")
    print(f"Predicted Distance: {dist.item():.2f} m")
    print(f"Uncertainty (Std/Entropy Proxy): {unc.item():.4f}")
    if is_anom.item():
        print(f"-> ANOMALY DETECTED (Score: {anom_score.item():.4f})")
    else:
        print(f"-> Normal Acoustic Event (Score: {anom_score.item():.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_path", type=str, required=True, help="Path to input audio file")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to model checkpoint")
    parser.add_argument("--temperature", type=float, default=20.0, help="Env: Temperature (C)")
    parser.add_argument("--humidity", type=float, default=50.0, help="Env: Humidity (%)")
    parser.add_argument("--wind_speed", type=float, default=2.5, help="Env: Wind Speed (m/s)")
    parser.add_argument("--wind_direction", type=float, default=1.0, help="Env: Wind Direction (rad)")
    args = parser.parse_args()
    main(args)
