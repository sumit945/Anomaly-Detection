import unittest
import torch

from models.model_architecture import AnomalyAudioNet

class TestAnomalyAudioNet(unittest.TestCase):
    
    def setUp(self):
        # Hyperparameters matching config
        self.batch_size = 4
        self.num_classes = 15
        self.feature_dim = 128 # Smaller dim for faster testing
        self.env_dim = 4
        self.device = torch.device('cpu')
        
        self.model = AnomalyAudioNet(
            num_classes=self.num_classes, 
            feature_dim=self.feature_dim, 
            env_dim=self.env_dim,
            gnn_layers=2,
            num_heads=4
        ).to(self.device)
        
    def test_forward_pass(self):
        # 1. Dummy Wavelet: [B, 5 levels, T_w]
        x_wav = torch.randn(self.batch_size, 5, 125).to(self.device)
        
        # 2. Dummy Gammatone: [B, 1 channel, M bands, T_g]
        x_gam = torch.randn(self.batch_size, 1, 64, 400).to(self.device)
        
        # 3. Dummy Complex Spec: [B, 3 channels, F, T_s]
        x_spec = torch.randn(self.batch_size, 3, 257, 400).to(self.device)
        
        # 4. Dummy Env Features [B, 4]
        env_features = torch.randn(self.batch_size, 4).to(self.device)
        
        # Forward Pass
        out = self.model(x_wav, x_gam, x_spec, env_features)
        
        # Verify outputs
        self.assertTrue('logits' in out)
        self.assertTrue('distance' in out)
        self.assertTrue('uncertainty' in out)
        self.assertTrue('z_fused' in out)
        self.assertTrue('graph_adj' in out)
        self.assertTrue('graph_dist' in out)
        
        # Match shapes
        self.assertEqual(out['logits'].shape, (self.batch_size, self.num_classes))
        self.assertEqual(out['distance'].shape, (self.batch_size,))
        self.assertEqual(out['uncertainty'].shape, (self.batch_size,))
        self.assertEqual(out['z_fused'].shape, (self.batch_size, self.feature_dim))
        self.assertEqual(out['graph_adj'].shape, (self.batch_size, self.batch_size))
        self.assertEqual(out['graph_dist'].shape, (self.batch_size, 1))
        
        print("AnomalyAudioNet forward pass successful with correct tensor shapes.")

if __name__ == '__main__':
    unittest.main()
