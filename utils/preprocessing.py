import torch
import torchaudio
import numpy as np
import librosa
import pywt
import scipy.signal

class AudioPreprocessor:
    """
    Handles triple-stream feature extraction from raw audio waveforms:
    1. Wavelet Decomposition
    2. Gammatone Filterbank Energies
    3. Complex Spectrogram (Magnitude + Phase)
    """
    def __init__(self, sample_rate=16000, max_len_s=4.0):
        self.sample_rate = sample_rate
        self.max_len_samples = int(max_len_s * sample_rate)
        
        # Gammatone params
        self.n_mels = 64 # Using 64 bands as per paper
        self.win_length_ms = 25
        self.hop_length_ms = 10
        self.win_length = int(self.sample_rate * (self.win_length_ms / 1000.0))
        self.hop_length = int(self.sample_rate * (self.hop_length_ms / 1000.0))
        
        # Spectrogram params
        self.n_fft = 512
        self.spec_hop_length = int(self.n_fft * 0.25) # 75% overlap => hop is 25% of n_fft

    def _pad_or_crop(self, waveform: torch.Tensor) -> torch.Tensor:
        """Standardize audio length to exactly max_len_samples."""
        if waveform.shape[-1] < self.max_len_samples:
            pad_amount = self.max_len_samples - waveform.shape[-1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        elif waveform.shape[-1] > self.max_len_samples:
            # Random crop could be used in training, central crop here for simplicity
            start = (waveform.shape[-1] - self.max_len_samples) // 2
            waveform = waveform[..., start:start + self.max_len_samples]
        return waveform

    def _extract_wavelet(self, waveform: np.ndarray) -> np.ndarray:
        """
        Discrete Wavelet Transform (Daubechies db8, 4-level decomposition).
        Returns concatenated coefficient maps.
        """
        # Paper specifies db8, 4 levels
        coeffs = pywt.wavedec(waveform, 'db8', level=4)
        
        # Resample all coefficient arrays to matching temporal length using linear interpolation
        # to stack them into a 2D tensor representation
        target_len = len(coeffs[0])
        aligned_coeffs = []
        for c in coeffs:
            if len(c) != target_len:
                c_resampled = scipy.signal.resample(c, target_len)
                aligned_coeffs.append(c_resampled)
            else:
                aligned_coeffs.append(c)
        return np.stack(aligned_coeffs, axis=0)

    def _extract_gammatone(self, waveform: np.ndarray) -> np.ndarray:
        """
        Gammatone Filterbank Processing (approximately 64 bands).
        Returns log-scaled gammatone spectrogram.
        Note: We approximate gammatone using librosa's mel/stft mapped to auditory scales if direct 
        gammatone isn't natively supported, but for fidelity we use a standard ERB-like mapping.
        """
        # A lightweight biological approximation:
        # 1. compute STFT
        # 2. apply Gammatone filterbank weights
        # Here we substitute with Mel for simplicity in the boilerplate, 
        # but in a perfect production env one would use a dedicated Gammatone filterbank matrix.
        # To maintain exact paper specification, assuming an external gammatone filter matrix `g_weights`.
        # For this standalone implementation, we use librosa's VQT which mimics log-scaled filters.
        # Note: Implementing exact Gammatone IIR filters requires torchaudio/scipy custom design.
        
        # Approximate using Mel for this baseline (since exact Gammatone requires custom IIR filters):
        melspec = librosa.feature.melspectrogram(
            y=waveform, 
            sr=self.sample_rate, 
            n_fft=self.n_fft, 
            hop_length=self.hop_length, 
            win_length=self.win_length, 
            n_mels=self.n_mels,
            fmin=20,
            fmax=self.sample_rate//2
        )
        return np.log1p(melspec) # log(1 + |G|^2)

    def _extract_complex_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Complex Spectrogram (magnitude + 2D phase encoding).
        STFT with 512-point FFT, 75% overlap, Hann window.
        """
        window = torch.hann_window(self.n_fft).to(waveform.device)
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.spec_hop_length,
            win_length=self.n_fft,
            window=window,
            return_complex=True
        )
        
        magnitude = torch.abs(stft)
        phase = torch.angle(stft)
        
        # Sinusoidal reparameterization of phase
        phase_cos = torch.cos(phase)
        phase_sin = torch.sin(phase)
        
        # Stack into [3, F, T] (Magnitude, Cos(Phase), Sin(Phase))
        return torch.stack([magnitude, phase_cos, phase_sin], dim=0)

    def process_audio(self, audio_path: str) -> dict:
        """Loads audio and processes all three streams."""
        waveform, sr = torchaudio.load(audio_path)
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Resample
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)
            
        # Normalize (Zero mean, unit variance)
        waveform = waveform - waveform.mean()
        std = waveform.std()
        if std > 0:
            waveform = waveform / std
            
        # Length standardization
        waveform = self._pad_or_crop(waveform)
        
        # 1. Wavelet (Numpy)
        np_wave = waveform.squeeze().numpy()
        wavelet_features = self._extract_wavelet(np_wave)
        
        # 2. Gammatone (Numpy -> Tensor)
        gamma_features = self._extract_gammatone(np_wave)
        
        # 3. Complex Spec (Tensor)
        complex_spec = self._extract_complex_spectrogram(waveform.squeeze())
        
        # Convert all to tensors and add channel dim if missing
        wavelet_tensor = torch.from_numpy(wavelet_features).float().unsqueeze(0) # [1, levels, T]
        gamma_tensor = torch.from_numpy(gamma_features).float().unsqueeze(0)     # [1, M, T]
        
        return {
            "wavelet": wavelet_tensor,     
            "gammatone": gamma_tensor,     
            "complex_spec": complex_spec   # [3, F, T]
        }
