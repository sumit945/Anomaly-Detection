import torch
import torch.nn as nn
import torch.nn.functional as F

class WaveletEncoder(nn.Module):
    """
    Multi-Resolution Time-Frequency Decomposition.
    Dilated 1D convolutions over wavelet coefficient maps.
    """
    def __init__(self, in_channels, hidden_dim=512):
        super().__init__()
        # Dilations: d = {1, 2, 4, 8, 16}
        dilations = [1, 2, 4, 8, 16]
        layers = []
        
        # We start with 5 in_channels (4-level DB8 wavedec gives 5 coefficient arrays: cA4, cD4, cD3, cD2, cD1)
        # after resampling they are stacked.
        c_in = in_channels
        c_out = 64
        
        for d in dilations:
            layers.append(nn.Conv1d(c_in, c_out, kernel_size=3, padding=d, dilation=d))
            layers.append(nn.BatchNorm1d(c_out))
            layers.append(nn.GELU())
            c_in = c_out
            c_out = min(hidden_dim, c_out * 2)

        self.dilated_stack = nn.Sequential(*layers)
        self.proj = nn.Linear(c_in, hidden_dim)
        
    def forward(self, x):
        # x: [B, in_channels (e.g. 5), T]
        out = self.dilated_stack(x) # [B, C, T']
        # Global average pooling over time for a compact representation
        out = out.mean(dim=-1) # [B, C]
        out = self.proj(out)   # [B, hidden_dim]
        return out


class GammatoneEncoder(nn.Module):
    """
    Auditory-Perceptual Representation (Modified ResNet-18 Backbone).
    Processes log-energy gammatone filterbank responses.
    """
    def __init__(self, in_channels=1, hidden_dim=512):
        super().__init__()
        # Simplified ResNet-style block for auditory spectrograms
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3))
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.GELU()
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, 128, stride=2)
        self.layer2 = self._make_layer(128, 256, stride=2)
        self.layer3 = self._make_layer(256, hidden_dim, stride=2)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
    def _make_layer(self, in_c, out_c, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.GELU()
        )

    def forward(self, x):
        # x: [B, 1, M_bands, T]
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        x = self.global_pool(x).flatten(1) # [B, hidden_dim]
        return x


class ComplexConv2d(nn.Module):
    """
    Complex convolutional layer mimicking operation on real and imaginary parts.
    Since phase is reparameterized as (Magnitude, Cos, Sin), this layer works on 3 channel inputs
    and learns grouped mappings equivalent to complex correlation.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # In a strict algebraic sense, true complex convolutions operate on Re/Im.
        # Here we map [Mag, Cos, Sin] (3 channels) using a standard 2D conv with 3 input channels
        # which effectively learns phase-amplitude couplings.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.cbn = nn.BatchNorm2d(out_channels) # Complex Batch Norm simplified to 2D standard
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.cbn(self.conv(x)))


class ComplexSpectrogramEncoder(nn.Module):
    """
    Phase-Preserving Representation.
    Operates on [Magnitude, Cos(Phase), Sin(Phase)] using 'Complex' Convolutions.
    """
    def __init__(self, channels=3, hidden_dim=512):
        super().__init__()
        # Input channels = 3
        self.conv1 = ComplexConv2d(channels, 64, kernel_size=(5, 5), stride=(2, 2), padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = ComplexConv2d(64, 128, kernel_size=3, stride=2)
        self.conv3 = ComplexConv2d(128, 256, kernel_size=3, stride=2)
        self.conv4 = ComplexConv2d(256, hidden_dim, kernel_size=3, stride=2)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
    def forward(self, x):
        # x: [B, 3, F, T]
        x = self.pool1(self.conv1(x))
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        x = self.global_pool(x).flatten(1) # [B, hidden_dim]
        return x


class TripleStreamEncoder(nn.Module):
    """
    Unifies Wavelet, Gammatone, and Complex Spectrogram streams into a 
    common embedding manifold geometry via learned cross-domain projections.
    """
    def __init__(self, hidden_dim=512):
        super().__init__()
        # Using 5 input channels for Daubechies 4-level decomposition (cA4, cD4, cD3, cD2, cD1)
        self.wavelet_enc = WaveletEncoder(in_channels=5, hidden_dim=hidden_dim)
        
        # Using 1 channel for the approximated 2D Gammatone-like spectrogram
        self.gammatone_enc = GammatoneEncoder(in_channels=1, hidden_dim=hidden_dim)
        
        # Using 3 channels for Magnitude, Cos(Phase), Sin(Phase)
        self.complex_enc = ComplexSpectrogramEncoder(channels=3, hidden_dim=hidden_dim)
        
        # Cross-Domain Harmonization and Projection
        self.ln_w = nn.LayerNorm(hidden_dim)
        self.ln_g = nn.LayerNorm(hidden_dim)
        self.ln_c = nn.LayerNorm(hidden_dim)
        
        self.proj_w = nn.Linear(hidden_dim, hidden_dim)
        self.proj_g = nn.Linear(hidden_dim, hidden_dim)
        self.proj_c = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_wav, x_gam, x_spec):
        z_w = self.wavelet_enc(x_wav)
        z_g = self.gammatone_enc(x_gam)
        z_c = self.complex_enc(x_spec)
        
        # Harmonize and Project (Eq 24)
        z_w = self.ln_w(self.proj_w(z_w))
        z_g = self.ln_g(self.proj_g(z_g))
        z_c = self.ln_c(self.proj_c(z_c))
        
        return z_w, z_g, z_c
